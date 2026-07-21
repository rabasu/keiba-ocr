"""
ocr.py

列画像1枚を Claude API に単発（会話履歴なし）で渡し、構造化JSONを得る。

重要: 呼び出しは必ず「履歴を持たない単発リクエスト」にすること。
同じ会話/セッションで複数列を続けて処理すると、前の列の内容を連想的に
引きずってしまう現象が人手検証で確認されている
（例: 全く別の列なのに直前に見た列とほぼ同じ内容を返してしまう）。
そのため本モジュールは列ごとに新規の messages.create 呼び出しを行い、
過去のやりとりを一切含めない。

なお system には prompt caching を掛けているが、これは上記の禁止事項には
当たらない（キャッシュされるのは全列で同一の system だけで、行画像も
過去のやりとりも一切キャッシュされない）。根拠は _cached_system を参照。
"""

import base64
import json
import os
import time
from dataclasses import dataclass

import anthropic
import cv2
import numpy as np

from .prompts import (
    build_cell_layout,
    build_cell_system_prompt,
    build_cell_user_content,
    build_multi_column_user_content,
    build_system_prompt,
    build_user_text,
    load_field_schema,
    ocr_field_keys,
)

# モデルA/B実験用に環境変数で上書きできる。
#
# 既定は claude-opus-4-8（2026-07-17 切り替え。正解データ2ページ×各2回のA/B）:
#   sonnet-4-6: 主要12項目 84.5%平均 / opus-4-8: 88.8%平均（+4.3pt、ゆらぎ
#   ±2〜3pt超）。誤りセル数 page05_left で 33〜37→20。体高の厳密一致
#   50〜57%→71〜79%（五↔三の誤読が減る）。セル単位でも安定修正23/安定悪化12。
#   コストは実測 約$0.19/ページ（sonnet比 約1.9倍。system 2,469トークンの
#   キャッシュは opus でも実測で効いている）。Batch API 導入（§4-0）で
#   $0.10/ページ相当まで下がる見込み。
# claude-sonnet-5 は不採用: 同条件で 78.4%。視覚精度でなく「行画像1枚=1要素」
#   の配列規約の遵守が悪化する（字単位分割・要素脱落・空返答）。また thinking
#   未指定だと adaptive thinking が既定で有効になり max_tokens を食い潰す
#   （_EXTRA_KW 参照）。
# sonnet-4-6 への回帰を再検討し、Opus 継続を再確認（2026-07-18）: NDL 2度読み
#   （§3.16）併用で検知recallは sonnet でも opus でも実測 約99%（すり抜けは各
#   1件/2ページ、モデル依存でセルが入れ替わるが量は同等）。ただし翻刻の実質誤り
#   総数は sonnet 72 / opus 45（2ページ）で、opus に替えると人手修正が約25回/2ページ
#   減る。うち sonnet 固有の系統誤差（牡↔牝8件・長音「丨」化）を opus は出さない。
#   価格差は約$0.09/ページ（Batch後 $0.05）で、追加修正の手間に対する損益分岐は
#   時給 約$1.5〜3。品質最優先（§3.15）と合わせて opus 継続。sonnet に戻す条件は
#   「絶対額の出費そのものを抑えたい」場合のみ。
MODEL = os.environ.get("KEIBA_OCR_MODEL", "claude-opus-4-8")

# claude-sonnet-5 以降は thinking 未指定だと adaptive thinking が既定で有効になり、
# 思考が max_tokens=1024 の大半を費やして本文が空になる（実測 2026-07-17:
# A/B実行で col13 が3実行連続で空応答）。文字起こしに思考は不要なので明示的に
# 無効化する。sonnet-4-6 は未指定＝思考なしが既定なので、キーワードを渡さず
# 現行の呼び出しを変えない（リクエストのバイト列が変わるとキャッシュも無効に
# なるため）。
_EXTRA_KW = {} if MODEL == "claude-sonnet-4-6" else {"thinking": {"type": "disabled"}}
MAX_RETRIES = 3


@dataclass
class ColumnOcrResult:
    column_index: int
    data: dict
    raw_response: str
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    # prompt caching の実績（_cached_system 参照）。input_tokens は
    # キャッシュ分を**含まない**ので、課金計算には3つ全部が要る。
    # cache_read が常に0なら、キャッシュが黙って効いていない兆候。
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    latency_sec: float = 0.0
    # 要素数不一致を寛容パースで救済した場合の注記（該当項目は「／」の
    # 位置・数が保証されない。CSVの error 列に残して検証・レビューに回す）
    warnings: list[str] | None = None


def encode_image_b64(img_bgr: np.ndarray, ext: str = ".png") -> str:
    ok, buf = cv2.imencode(ext, img_bgr)
    if not ok:
        raise ValueError("画像のエンコードに失敗しました")
    return base64.b64encode(buf).decode("utf-8")


def _media_type(ext: str) -> str:
    return {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}[
        ext.lstrip(".").lower()
    ]


def transcribe_column(
    client: "anthropic.Anthropic",
    img_bgr: np.ndarray,
    column_index: int,
    ext: str = ".png",
) -> ColumnOcrResult:
    """
    1列分の画像をClaude APIに送り、構造化データを得る。
    会話履歴は持たない（毎回まっさらな1メッセージのみ）。
    """
    img_b64 = encode_image_b64(img_bgr, ext)
    system_prompt = build_system_prompt()
    user_text = build_user_text()

    last_error = None
    raw_text = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            t0 = time.monotonic()
            response = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=system_prompt,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": _media_type(ext),
                                    "data": img_b64,
                                },
                            },
                            {"type": "text", "text": user_text},
                        ],
                    }
                ],
                **_EXTRA_KW,
            )
            latency = time.monotonic() - t0
            raw_text = "".join(
                block.text for block in response.content if block.type == "text"
            )
            data = _parse_json_response(raw_text)
            return ColumnOcrResult(
                column_index=column_index,
                data=data,
                raw_response=raw_text,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                latency_sec=latency,
            )
        except (json.JSONDecodeError, ValueError) as e:
            last_error = f"{e} | raw: {raw_text[:120]}"
            time.sleep(1.5 * attempt)
        except anthropic.APIError as e:
            last_error = str(e)
            time.sleep(2.0 * attempt)

    return ColumnOcrResult(
        column_index=column_index, data={}, raw_response="", error=last_error
    )


CELL_UPSCALE = 2  # セル・行画像は小さいので拡大して判読性を上げる


def _cached_system(system_prompt: str) -> list[dict]:
    """
    system プロンプトを prompt caching 付きのブロックとして返す。

    セル方式の system は列・ページ・コマを通じて完全に同一（fields.yaml から
    生成され、画像は一切含まない）でありながら、入力トークンの約3分の2
    （実測 2,394 / 3,589 tokens）を占める。キャッシュすると2列目以降は
    その分が1/10の単価になる（実測: 1列 $0.0139 → $0.0074）。

    **§3.3 の独立性は保たれる**。キャッシュ対象は cache_control を置いた
    ブロックまでの接頭辞、すなわち system だけで、行画像は必ずその後ろの
    messages にあるためキャッシュされない。列ごとに履歴なしの新規
    messages.create を投げる点も、モデルが受け取るトークン列も現行と
    同一で、変わるのは同一接頭辞の prefill を再利用するかどうかだけ。
    前の列の内容が次の列に混入する経路はない。

    **注意: キャッシュ最小長は Sonnet 4.6 で 2,048 tokens**。現在の system は
    2,394 tokens（2,861文字）とマージンが 350 程度しかない。プロンプトや
    fields.yaml を削って下回ると、**エラーも警告も出ず、出力も一切変わらないまま
    課金だけが約1.9倍に戻る**。検知は2段構え:
    - 編集時: tests/test_ocr.py::test_cell_system_prompt_stays_cacheable（文字数の
      下限。トークン数の代理指標なので、余裕が減ったら count_tokens で実測すること）
    - 実行時: pipeline.py が cache_read=0 のまま1ページ終わったら警告する
      （最小長割れに限らず、あらゆる原因のキャッシュ不発を拾う本命の検査）

    旧 --mode column の system は 1,786 tokens で最小長を下回るため、
    transcribe_column 側には付けていない（付けても無効）。
    """
    return [{
        "type": "text",
        "text": system_prompt,
        "cache_control": {"type": "ephemeral"},
    }]


def _upscale(img: np.ndarray) -> np.ndarray:
    # ぶら下げ注記などの細い行画像（幅30px未満）はさらに拡大する
    factor = 3 if img.shape[1] < 30 else CELL_UPSCALE
    return cv2.resize(
        img, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC
    )


def _prepare_cell_request(
    cell_line_images: list[list[np.ndarray]], ext: str = ".png",
) -> tuple[str, list[dict], dict[str, int]]:
    """
    1列分のセル・行画像から (system_prompt, user_content, expected_counts) を作る。
    sync（transcribe_column_cells）と batch（transcribe_columns_batch）で共有。

    expected_counts は「項目→送った行画像の枚数」。「／」区切りをモデルに任せると
    行の途中に余計な／を挿す誤りが頻発したため、値を行画像1枚=1要素の配列で
    返させ、要素数が送った枚数と一致することを機械検証した上で結合する
    （§3.1。母ノ父母の whole_cell は「画像1枚→要素1個」で／は文字列内＝この
    枚数一致検証は 1==1 で通る。§3.5）。
    """
    cell_b64 = [
        [encode_image_b64(_upscale(img), ext) for img in lines]
        for lines in cell_line_images
    ]
    system_prompt = build_cell_system_prompt()
    content = build_cell_user_content(cell_b64, _media_type(ext))
    layout = build_cell_layout()
    # exclude=True の欄は送信も出力もしないので expected_counts からも外す
    expected_counts = {
        c["keys"][0]: len(lines)
        for c, lines in zip(layout, cell_line_images)
        if not c.get("exclude")
    }
    return system_prompt, content, expected_counts


def transcribe_column_cells(
    client: "anthropic.Anthropic",
    cell_line_images: list[list[np.ndarray]],
    column_index: int,
    ext: str = ".png",
) -> ColumnOcrResult:
    """
    機械分割済みのセル・行画像群（1列分）を1回のAPI呼び出しで書き起こす。

    cell_line_images: セルごとの行画像リスト（外側は build_cell_layout() と
    同順、内側は読み順=右→左。segment.split_cell_lines() の出力）。
    空セルは空リスト。

    列ごとに独立した単発リクエストである点は transcribe_column と同じ
    （他の列の情報は一切含めない。CLAUDE.md §3.3）。
    """
    system_prompt, content, expected_counts = _prepare_cell_request(
        cell_line_images, ext)

    last_error = None
    raw_text = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            t0 = time.monotonic()
            response = client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=_cached_system(system_prompt),
                messages=[{"role": "user", "content": content}],
                **_EXTRA_KW,
            )
            latency = time.monotonic() - t0
            raw_text = "".join(
                block.text for block in response.content if block.type == "text"
            )
            # 最終試行だけ要素数不一致を寛容に受理する（列全体を捨てるより
            # 「値あり＋警告」でレビューに回す方が良い。docstring 参照）
            data, warnings = _parse_cell_json_response(
                raw_text, expected_counts, lenient=(attempt == MAX_RETRIES)
            )
            return ColumnOcrResult(
                column_index=column_index,
                data=data,
                raw_response=raw_text,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                cache_write_tokens=response.usage.cache_creation_input_tokens or 0,
                cache_read_tokens=response.usage.cache_read_input_tokens or 0,
                latency_sec=latency,
                warnings=warnings or None,
            )
        except (json.JSONDecodeError, ValueError) as e:
            last_error = f"{e} | raw: {raw_text[:120]}"
            time.sleep(1.5 * attempt)
        except anthropic.APIError as e:
            last_error = str(e)
            time.sleep(2.0 * attempt)

    return ColumnOcrResult(
        column_index=column_index, data={}, raw_response="", error=last_error
    )


# ---------------------------------------------------------------------------
# Message Batches API ＋「複数列を1リクエスト」版（CLAUDE.md §3.3改定・§4-0）
#
# コスト削減の本命。2つを掛け合わせる:
#  (A) 1リクエストに複数列を「### 列 N ###」区切りで詰める → 毎回同じ system
#      （opus 約2,469トークン）の繰り返し送信が列数分の1になる（コストの支配項。
#      §3.14）。画像上限のため実際は約5列/リクエスト・3リクエスト/ページ。
#  (B) それをバッチ投入 → 全トークン50%引き。
#  実測（opus・3ページA/B、2026-07-20）: 精度は単列と同等（列またぎ混同なし。
#  86.2% vs 単列〜85%）、コスト **$0.213→約$0.108/page（−49%）**。
#
# §3.3 の改定: 「1列=1リクエスト」は旧チャットOCR時代の会話履歴による連想
# ハルシネーション回避策だった。現方式はセル単位（機械分割済みのラベル付き
# 画像を読むだけ）で、単発リクエストに複数列を入れても会話履歴の共有は起きない。
# A/B で列またぎ混同が出ないことを確認済み。禁じるのは「文脈（会話履歴）の共有」で
# あって「リクエストへのまとめ」ではない、と読み替える。
#
# バッチでは prompt caching を使わない（cache_control なし）。並行処理でキャッシュが
# ベストエフォートになり複数リクエストが system を重複**書き込み**（1.25倍）して
# 逆に高くつくため（実測 2026-07-20）。複数列化で system 送信自体が激減するので
# キャッシュ不要。sync 経路は従来どおり cache_control を使う。
#
# リトライ: バッチ内でインラインに回せないので「投入→パース→要素数不一致の列
# だけ次ラウンドで再パック・再投入（最終ラウンドは寛容パース）」の複数ラウンド。
# 要素数=行画像の枚数 の機械検証は各列・各ラウンドで死守（§3.1。緩めると「／」の
# 保証が崩れる）。結果は順不同なので custom_id（グループ単位）で引き、応答JSONは
# 列番号キーで列に割り当てる。
# ---------------------------------------------------------------------------
BATCH_POLL_INTERVAL = 15   # 秒。バッチ完了ポーリング間隔
BATCH_MAX_ROUNDS = 3       # sync の MAX_RETRIES=3 に対応（2ラウンド厳格＋最終寛容）
# 1リクエストの画像枚数上限（APIは~100枚。余裕を見て90。A/Bで88枚まで成功実績）。
# 1列あたり14〜22枚なので実際は約5列/リクエストになる。
MULTI_MAX_IMAGES_PER_REQUEST = 90
MULTI_MAX_TOKENS = 8192    # 複数列ぶんの出力（1列~280×最大~7列）に足りる上限


def _pack_columns(order: list[str], img_counts: dict[str, int],
                  max_images: int) -> list[list[str]]:
    """列を、1グループの画像合計が max_images 以下になるよう貪欲にまとめる。
    1列だけで超える場合はその列単独のグループにする（列は分割できない）。"""
    groups: list[list[str]] = []
    cur: list[str] = []
    cur_imgs = 0
    for cid in order:
        n = img_counts[cid]
        if cur and cur_imgs + n > max_images:
            groups.append(cur)
            cur, cur_imgs = [], 0
        cur.append(cid)
        cur_imgs += n
    if cur:
        groups.append(cur)
    return groups


def _prepare_multi_column_request(
    group: list[tuple[str, list[list[np.ndarray]]]], ext: str = ".png",
) -> tuple[str, list[dict], dict[str, dict[str, int]]]:
    """
    複数列を1リクエストにまとめる (system, user_content, 列ごとのexpected_counts)。
    列は「### 列 col_id ###」で区切って並べる。
    """
    layout = build_cell_layout()
    columns_b64 = []
    expected: dict[str, dict[str, int]] = {}
    for col_id, cell_lines in group:
        b64 = [[encode_image_b64(_upscale(im), ext) for im in lines]
               for lines in cell_lines]
        columns_b64.append((col_id, b64))
        expected[col_id] = {c["keys"][0]: len(lines)
                            for c, lines in zip(layout, cell_lines)
                            if not c.get("exclude")}
    system = build_cell_system_prompt(multi_column=True)
    content = build_multi_column_user_content(columns_b64, _media_type(ext))
    return system, content, expected


def transcribe_columns_batch(
    client: "anthropic.Anthropic",
    columns: list[tuple[str, list[list[np.ndarray]]]],
    ext: str = ".png",
    poll_interval: float = BATCH_POLL_INTERVAL,
    max_rounds: int = BATCH_MAX_ROUNDS,
    max_images_per_request: int = MULTI_MAX_IMAGES_PER_REQUEST,
    log=print,
) -> dict[str, "ColumnOcrResult"]:
    """
    複数列を「画像上限内でまとめたリクエスト」の集合として Message Batches API で
    書き起こす（このモジュール冒頭のコメント参照）。

    columns: [(col_id, cell_line_images), ...]。col_id は列番号など一意な文字列
             （応答JSONのキー・"### 列 col_id ###" 見出しに使う）。返り値は
             {col_id: ColumnOcrResult}。
    コスト按分: 1リクエスト（グループ）の usage はグループ内の列数で等分して各列の
    ResultのトークンにのせるのでΣが概ね総量になる（表示用。端数と再試行分は微小）。
    """
    lines_by_id = dict(columns)
    img_counts = {cid: sum(len(lines) for lines in cell_lines)
                  for cid, cell_lines in columns}

    results: dict[str, ColumnOcrResult] = {}
    pending = [cid for cid, _ in columns]
    for rnd in range(1, max_rounds + 1):
        if not pending:
            break
        lenient = (rnd == max_rounds)
        groups = _pack_columns(pending, img_counts, max_images_per_request)
        # グループごとに1リクエスト（custom_id=グループ識別子）。応答は列番号キー。
        group_cols: dict[str, list[str]] = {}
        group_expected: dict[str, dict[str, dict[str, int]]] = {}
        requests = []
        for k, g in enumerate(groups):
            gcid = f"r{rnd}g{k}"
            system, content, expected = _prepare_multi_column_request(
                [(cid, lines_by_id[cid]) for cid in g], ext)
            requests.append({"custom_id": gcid, "params": {
                "model": MODEL,
                "max_tokens": MULTI_MAX_TOKENS,
                "system": system,  # cache_control は付けない（冒頭コメント）
                "messages": [{"role": "user", "content": content}],
                **_EXTRA_KW,
            }})
            group_cols[gcid] = g
            group_expected[gcid] = expected
        log(f"[batch] ラウンド{rnd}: {len(pending)}列を{len(groups)}リクエストで投入"
            f"{'（最終・寛容パース）' if lenient else ''}")
        batch = client.messages.batches.create(requests=requests)
        # 完了までポーリング（バッチは通常1時間以内・最大24時間。§4-0）
        while True:
            b = client.messages.batches.retrieve(batch.id)
            if b.processing_status == "ended":
                break
            time.sleep(poll_interval)
        entries = {e.custom_id: e for e in client.messages.batches.results(batch.id)}

        next_pending: list[str] = []
        for gcid, g in group_cols.items():
            entry = entries.get(gcid)
            if entry is None or entry.result.type != "succeeded":
                err = (f"batch result {entry.result.type}" if entry
                       else "batch result missing")
                for cid in g:
                    if lenient:
                        results[cid] = ColumnOcrResult(
                            column_index=-1, data={}, raw_response="", error=err)
                    else:
                        next_pending.append(cid)
                continue
            msg = entry.result.message
            raw = "".join(bl.text for bl in msg.content if bl.type == "text")
            try:
                data = _extract_json(raw)  # {col_id: {field: [...]}}（外側はキー検証しない）
            except (json.JSONDecodeError, ValueError) as e:
                # グループ全体のJSONが壊れている。全列を再試行（最終なら error）
                for cid in g:
                    if lenient:
                        results[cid] = ColumnOcrResult(
                            column_index=-1, data={}, raw_response=raw,
                            error=f"group JSON parse: {e} | raw: {raw[:120]}")
                    else:
                        next_pending.append(cid)
                continue
            # usage をグループ内の列で等分（表示用の按分。冒頭コメント）
            per_in = msg.usage.input_tokens // len(g)
            per_out = msg.usage.output_tokens // len(g)
            for cid in g:
                coldata = data.get(str(cid))
                if coldata is None:
                    # モデルがこの列を落とした → 再試行（最終なら error）
                    if lenient:
                        results[cid] = ColumnOcrResult(
                            column_index=-1, data={}, raw_response=raw,
                            error=f"列 {cid} が応答に無い")
                    else:
                        next_pending.append(cid)
                    continue
                try:
                    joined, warnings = _parse_cell_json_response(
                        json.dumps(coldata, ensure_ascii=False),
                        group_expected[gcid][cid], lenient=lenient)
                except (json.JSONDecodeError, ValueError, KeyError) as e:
                    if lenient:
                        results[cid] = ColumnOcrResult(
                            column_index=-1, data={}, raw_response=raw,
                            error=f"{e} | col {cid}")
                    else:
                        next_pending.append(cid)
                    continue
                results[cid] = ColumnOcrResult(
                    column_index=-1, data=joined, raw_response=raw,
                    input_tokens=per_in, output_tokens=per_out,
                    warnings=warnings or None)
        pending = next_pending
    return results


def _parse_cell_json_response(
    text: str, expected_counts: dict[str, int], lenient: bool = False
) -> tuple[dict, list[str]]:
    """
    セル方式のレスポンス（値=行ごとの文字列配列）を検証し、
    「／」で機械結合した dict[str, str] と警告のリストを返す。

    - 要素数が送った行画像の枚数と一致しない項目があれば ValueError
      （リトライさせる）。行の統合・分割をモデルがした兆候なので受理しない。
    - lenient=True では要素数不一致を「そのまま結合＋警告」で受理する。
      リトライを使い切っても不一致が直らないケース（モデルが1枚の画像を
      一貫して複数要素に割る等、実データで観測済み）で列全体を捨てないため
      の最終フォールバック。該当項目は「／」の位置・数が保証されないが、
      書式が壊れていれば検証層（validate_csv）が拾う。
      JSON壊れ・キー不足は lenient でも救済しない（データにならないため）。
    - 読める文字が無い行（""）は結合時に落とす（値としては存在しない行）。
    - 文字列で返してきた場合は1要素の配列とみなす（空欄セルの "" は空配列）。
    """
    data = _parse_json_response(text)
    joined = {}
    warnings: list[str] = []
    for key, expected in expected_counts.items():
        v = data[key]
        if isinstance(v, str):
            v = [] if (expected == 0 and v == "") else [v]
        if not isinstance(v, list) or any(not isinstance(e, str) for e in v):
            raise ValueError(f"{key}: 値が文字列配列ではありません: {v!r}")
        if len(v) != expected:
            msg = f"{key}: 行画像 {expected} 枚に対し {len(v)} 要素が返されました"
            if not lenient:
                raise ValueError(msg)
            warnings.append(msg + "（そのまま結合）")
        joined[key] = "／".join(e.strip() for e in v if e.strip())
    return joined, warnings


def _extract_json(text: str) -> dict:
    """
    モデルが誤ってコードフェンスや前置き・後置きテキストを付けてきた場合の
    サニタイズ込みで JSON をパースする（キー検証はしない）。複数列応答の外側
    ｛列番号: {...}｝のパースにも使う。
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # 前置き・後置きが付いた場合: 最初の '{' から最後の '}' までを試す
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(cleaned[start:end + 1])


def _parse_json_response(text: str) -> dict:
    """1列分の応答をパースし、必須の項目キーが揃っているか検証する。
    exclude=True の欄はモデルに出力させていないので検証キーからも外す。"""
    data = _extract_json(text)
    expected_keys = set(ocr_field_keys())
    missing = expected_keys - set(data.keys())
    if missing:
        raise ValueError(f"レスポンスに必要なキーが不足しています: {missing}")
    return data

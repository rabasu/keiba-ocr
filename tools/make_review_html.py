"""
make_review_html.py

OCR出力CSVを人手でレビュー・修正するための自己完結HTMLを生成する。

使い方:
    python -m tools.make_review_html --image samples/default.jpg --page right \
        --header-band "0.14,0.22" --csv output/page02_right_cells2.csv \
        --out output/review_page02_right.html [--skip-columns 0] [--flagged-only]

設計方針:
    - **サーバ不要・完全自己完結。** レビュー担当（=原本を確認できる人間）が
      ブラウザで開くだけで使えること。画像はPNGのdata URIで埋め込み、
      CSS/JSもすべてインライン。外部リソースへの参照は一切持たない。
    - セル画像はOCRに渡したものと同じ切り出しを**画像から再現**する。
      セグメンテーション（列検出→行グリッド→セル→行分割）は決定的なので、
      中間画像を保存していなくてもCSVと元画像だけから復元できる。
      行の x 範囲（split_cell_line_spans）を色付き枠で可視化するのは、
      「文字の誤読」だけでなく「行分割・行順の誤り」も目視で発見できる
      ようにするため（セル方式移行前の支配的エラーがこれだった経緯による。
      CLAUDE.md §3.1）。
    - フラグは tools/validate_csv.py の検証ロジックをそのままimportして
      適用する（ルールの二重実装をしない。ルール変更は validation.yaml
      1箇所で済む）。
    - Layer 3（血統名辞書、CLAUDE.md §3.10/§3.11）の修正提案も
      tools/name_dict.py をそのままimportして統合する。血統3欄の該当セルに
      「辞書候補」ボタンを出し、クリックで入力欄の該当部分に**個別適用**できる
      （自動修正はしない＝提案。ボタンの押下は人間の判断＝手修正と同じ扱い。
      採否は原本で確認する前提。§3.11）。--no-suggest で無効化できる。
    - **幻列の除外**（CLAUDE.md §4-9）。馬名脇の改名注記（「（改名 キング
      ホース）」等）の小字が独立した列として検出され、同じ馬が2度OCRされる
      （実例: page09_left の col2/col3、col11/col12）。列見出しのチェックで
      その列を除外でき、修正版CSVから**行ごと落ちる**。正解データは
      (a) 最終データ (b) eval の正解 (c) Layer 3 辞書の供給源 を兼ねるので、
      重複行を残すと3つとも汚染される。除外は値を書き換えないので §3.4 の
      「自動修正はしない」原則とも矛盾しない（人間の明示操作かつ可逆）。
    - 修正結果はブラウザの localStorage に自動保存し、
      「修正版CSV」（正解データとしてそのまま保存できる同スキーマのCSV）と
      「差分CSV」（誤読パターン収集用の ocr_value / corrected_value 対）を
      ダウンロードできる。値の自動修正はここでも行わない（§3.4）。
      修正はすべて人間の入力による。
    - tools/review_server.py 経由（http/https）で開いた場合のみ
      「サーバに保存」ボタンが現れ、修正版CSV・差分CSVをサーバに直接
      POST できる（スマホレビュー用。file: で開くPC運用は従来どおり
      ダウンロード＋手動配置で、後方互換を保つ）。HTML生成の本体は
      build_html() で、サーバはこれをリクエスト時に呼んで配信する。
"""

import argparse
import html
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import segment  # noqa: E402
from src import ocr  # noqa: E402  拡大・エンコード規則をOCRと共有するため
from src import normalize as src_normalize  # noqa: E402  NDL側の(1)機械変換
from src.prompts import build_cell_layout  # noqa: E402
from tools import validate_csv as vcsv  # noqa: E402
from tools import ndl_text as ndl  # noqa: E402
from tools.eval_csv import normalize as eval_normalize  # noqa: E402
from tools import name_dict as nd  # noqa: E402  Layer 3 の提案をレビューに統合
from tools import misreadings as mr  # noqa: E402  実観測誤読＋字形表（提案の質）
from tools import name_autofix as af  # noqa: E402  種牡馬名 replay 自動修正の overlay
from tools import repair as rpr  # noqa: E402  機能3: フラグ解消リペア提案
from tools.eval_csv import _GLYPH_VARIANTS  # noqa: E402  字体正規化を提案照合と共有

# 行枠のオーバーレイ色（BGR）。読み順（右→左）に 1, 2, ... と循環して使う。
# 隣り合う行が同色にならないよう、彩度の高い色を交互に並べてある。
SPAN_COLORS = [
    (0, 0, 220),    # 赤
    (0, 150, 255),  # 橙
    (0, 160, 0),    # 緑
    (200, 0, 160),  # 紫
    (255, 120, 0),  # 青
    (140, 140, 0),  # 青緑
]


# ---------------------------------------------------------------------------
# 画像まわり
# ---------------------------------------------------------------------------

def draw_line_spans(cell_bgr: np.ndarray,
                    spans: list[tuple[int, int]]) -> np.ndarray:
    """
    セル画像のコピーに、検出された行の x 範囲を色付き枠で描き、
    右から 1, 2, ... の行番号を付けて返す。

    crop_cells が返すセルは列画像のビュー（スライス）なので、
    そのまま描くと元の列画像を汚してしまう。必ずコピーに描く。
    """
    img = cell_bgr.copy()
    h = img.shape[0]
    for i, (x0, x1) in enumerate(spans):
        color = SPAN_COLORS[i % len(SPAN_COLORS)]
        cv2.rectangle(img, (x0, 2), (x1, h - 3), color, 1)
        # 行番号はASCII数字なので putText で描ける（読み順の確認用）
        cv2.putText(img, str(i + 1), (x0 + 1, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    return img


def img_to_data_uri(img_bgr: np.ndarray) -> str:
    """PNGにエンコードして data URI にする（HTML自己完結化のため）。"""
    return "data:image/png;base64," + ocr.encode_image_b64(img_bgr, ".png")


def render_cell_image(cell_bgr: np.ndarray,
                      spans: list[tuple[int, int]]) -> str:
    """行枠オーバーレイ → 拡大（ocr._upscale と同じ規則）→ data URI。"""
    return img_to_data_uri(ocr._upscale(draw_line_spans(cell_bgr, spans)))


# ---------------------------------------------------------------------------
# レビュー用データの組み立て（画像に依存しない純粋関数。テスト対象）
# ---------------------------------------------------------------------------

def build_flag_index(flags: list[dict]) -> dict[tuple[str, str], list[str]]:
    """validate_rows の結果を (column_index, field) 引きの辞書にする。"""
    return {
        (str(fl["column_index"]), fl["field"]): fl["reasons"] for fl in flags
    }


# 牛耕式スクランブルが起きやすいフィールド（2列セルで NDL が上段の左右2字を
# 横に融合して返し、改行を失う。CLAUDE.md §3.16）。ユーザー指摘の実例は
# 登録区分・産地・種類（例 page31_left 列4: Claude「内／サラ」→ NDL「サ内ラ」＝
# 内 と サラ の改行を失い字を並べ替え）。ここ以外には敷衍しない（勝手に広げない方針）。
_BOUSTRO_FIELDS = {"kubun_touroku", "sanchi", "shurui"}


def _is_boustrophedon_scramble(claude: str, ndl: str) -> bool:
    """NDLが2列セルの改行を失い牛耕式に字を並べ替えた「同内容・順序違い」か。

    条件（実例 page28_right の登録区分・産地で確認、2026-07-20）:
    - Claude に「／」(改行) があり、NDL に「／」が無い（NDLは上段を横に融合し
      改行を失っている）。**NDLが改行を検知している(／を持つ)なら独立した読みとして
      従来どおり比較する**（NDLが正しくClaude誤りの可能性を残す。ユーザー方針）。
    - 正規化後（／・空白除去・旧字体/小書き/括弧fold）の**文字集合が一致**し、
      文字列としては異なる（＝順序だけ違う）。NDLの上段融合トークンは分割不能で
      正しい列順に戻せないため、厳密な牛耕式並びの生成ではなく**文字集合の一致**で
      検知する（再構成のタイブレイク差に不変。§3.16 の議論）。
    - 集合が違えば（＝別の誤読）False＝従来どおりフラグ。牛耕式以外に敷衍しない。
    """
    if "／" not in claude or "／" in ndl:
        return False
    c = eval_normalize(claude, fold_variants=True)
    n = eval_normalize(ndl, fold_variants=True)
    if len(c) < 3 or c == n:
        return False
    return sorted(c) == sorted(n)


def _is_ndl_breed_only_misread(
    claude: str, ndl: str, breed_vocab: set[str]
) -> bool:
    """血統欄で、Claude と NDL の相違が「NDL側の語彙外の種類トークン」だけに
    限られるか（＝Claude は妥当な品種を読めており、NDL だけが品種を誤読）。

    種類表記は閉語彙（breed_prefix_vocab）なので、Claude のトークンが語彙内で
    NDL のトークンが語彙外なら、NDL の読みは意味のない誤読（例 廿つ・すっゝ）で
    第二の読みとして無価値＝NDL不一致を抑制してよい（ユーザー方針 2026-07-20）。
    値は書き換えない（レビューでの表示抑制のみ。§3.4）。呼び出し側で血統欄に
    限定する（`src_normalize._BREED_FIELDS`）。

    抑制の条件（1つでも外れれば False＝従来どおり不一致フラグ）:
    - 物理行（／）の数が一致（構造が違えば要レビュー）。
    - 各セグメントの**名前部**（最初の「、」より後）が一致（名前の食い違いは
      本物の不一致）。「、」の有無もセグメント間で一致。
    - 種類部が違うセグメントは、Claude∈語彙 かつ NDL∉語彙 のときだけ許す
      （NDLも別の語彙内品種なら本物の不一致＝要レビュー）。
    - 少なくとも1セグメントで「NDLだけ語彙外」の相違が起きている
      （全一致は agree 側で既に処理済み）。
    """
    cs = claude.split("／")
    ns = ndl.split("／")
    if len(cs) != len(ns) or not cs:
        return False
    saw_ndl_garbage = False
    for cseg, nseg in zip(cs, ns):
        c_has = "、" in cseg
        n_has = "、" in nseg
        if c_has != n_has:
            return False
        if not c_has:  # 種類なしの純名セグメント: 完全一致を要求
            if (eval_normalize(cseg, fold_variants=True)
                    != eval_normalize(nseg, fold_variants=True)):
                return False
            continue
        cb, cn = cseg.split("、", 1)
        nb, nn = nseg.split("、", 1)
        if (eval_normalize(cn, fold_variants=True)
                != eval_normalize(nn, fold_variants=True)):
            return False  # 名前が違う＝本物の不一致
        cbn = eval_normalize(cb, fold_variants=True)
        nbn = eval_normalize(nb, fold_variants=True)
        if cbn == nbn:
            continue  # この記載の種類は一致
        if cbn in breed_vocab and nbn not in breed_vocab:
            saw_ndl_garbage = True
            continue  # Claude が妥当・NDL が語彙外の誤読
        return False  # 両方語彙内（別品種）等は要レビュー
    return saw_ndl_garbage


# ---------------------------------------------------------------------------
# Layer 3（血統名辞書）の提案をレビューに統合するための解決
# ---------------------------------------------------------------------------

# name_dict.normalize が取り除く文字（「／」= 物理行区切り、空白、低信頼の「?」）。
# 提案照合と同じ正規化をここでも使うが、**NFC は掛けない**。生の CSV 値
# （＝入力欄が保持する文字列）上の実部分文字列を返し、ブラウザ側で単純な
# indexOf 置換が確実に効くようにするため（この資料の値は NFC 安定なので
# name_dict 側の NFC 付き正規化との差は実害がない）。
_NORMALIZE_REMOVE = {"／", "/", " ", "　", "\t", "?", "？"}


def resolve_raw_span(raw_value: str, target: str) -> str | None:
    """
    正規化済みの提案該当部分 `target`（name_dict の ocr_text）に対応する、
    **生の値 raw_value 上の実部分文字列**を返す（見つからなければ None）。

    name_dict.normalize と同じ規則（「／」等の除去・"[不明]"→〓・字体正規化）で
    raw_value を1文字ずつ写しながら、正規化後の各文字が生のどの範囲から来たかを
    記録する。target を正規化文字列上で探し、対応する生の範囲を切り出す。
    こうして得た部分文字列は入力欄の値の literal な部分文字列なので、HTML側は
    それを候補で置換するだけでよい（"[不明]" リテラルも範囲に含まれるため、
    候補への置換がそのまま判読不能字の復元になる）。
    """
    norm_chars: list[str] = []
    spans: list[tuple[int, int]] = []  # 正規化後の各文字 → 生の [start, end)
    i, n = 0, len(raw_value)
    while i < n:
        if raw_value.startswith("[不明]", i):
            norm_chars.append(nd.WILDCARD)
            spans.append((i, i + len("[不明]")))
            i += len("[不明]")
            continue
        ch = raw_value[i]
        i += 1
        if ch in _NORMALIZE_REMOVE:
            continue
        for c in ch.translate(_GLYPH_VARIANTS):  # 1字が複数字に展開されうる
            norm_chars.append(c)
            spans.append((i - 1, i))
    norm = "".join(norm_chars)
    pos = norm.find(target)
    if pos < 0 or not target:
        return None
    start = spans[pos][0]
    end = spans[pos + len(target) - 1][1]
    return raw_value[start:end]


# 折り返し「／」の位置保存・再挿入は name_dict と共有する（辞書候補の適用と
# replay 自動修正の双方で同じ復元をするため。循環 import 回避で name_dict に置く）。
_norm_break_offsets = nd._norm_break_offsets
reinsert_breaks = nd.reinsert_breaks


def build_suggestion_index(
    suggestions: list[dict], rows: list[dict]
) -> dict[tuple[str, str], list[dict]]:
    """
    name_dict.find_suggestions の結果を (column_index, field) 引きの辞書にし、
    各提案の該当部分を生値上の実部分文字列（raw_ocr）に解決して積む。

    raw_ocr が None の提案は「入力値のどこを直すか」を機械で特定できなかった
    ものなので、HTML側では候補をヒント表示するだけ（クリック適用はしない）。
    """
    value_of = {
        (str(r.get("column_index", "")), f): (r.get(f, "") or "")
        for r in rows for f in nd.PEDIGREE_FIELDS
    }
    index: dict[tuple[str, str], list[dict]] = {}
    for s in suggestions:
        key = (str(s["column_index"]), s["field"])
        raw_ocr = resolve_raw_span(value_of.get(key, ""), s["ocr_text"])
        index.setdefault(key, []).append({
            "kind": s["kind"],
            "ocr_text": s["ocr_text"],
            "raw_ocr": raw_ocr,                 # None なら適用不可（ヒントのみ）
            "candidates": s["suggestion"].split("|"),
            "distance": s["distance"],
            "dict_freq": s["dict_freq"],
        })
    return index


def _suggestion_applied_values(
    value: str, suggestions: list[dict]
) -> set[str]:
    """
    機能2（辞書候補ボタン）を value に適用した結果の集合。機能3のリペア候補が
    これと同じ値になるなら二重表示になるので、除外集合として使う。
    ボタンは data-from（raw_ocr）を data-to（reinsert_breaks 済み候補）で
    1回置換する＝JS側と同じ計算をここで再現する。
    """
    out: set[str] = set()
    for sg in suggestions:
        raw = sg.get("raw_ocr")
        if not raw:
            continue
        for cand in sg.get("candidates", []):
            out.add(value.replace(raw, reinsert_breaks(raw, cand), 1))
    return out


def build_repair_index(
    rows: list[dict],
    layout: list[dict],
    flag_index: dict[tuple[str, str], list[str]],
    rules: dict,
    vocab: list[str],
    names=None,
    tokens=None,
    conf_pairs: set[tuple[str, str]] | None = None,
    suggest_index: dict[tuple[str, str], list[dict]] | None = None,
    ndl_index: dict[tuple[str, str], dict] | None = None,
) -> dict[tuple[str, str], list[dict]]:
    """
    フラグの立ったセルごとに機能3のリペア候補（tools/repair.propose_repairs）を
    集めて (column_index, field) 引きの辞書にする。フラグの無いセルは対象外。

    NDL値（機能1で一撃なので除外）と、機能2の辞書候補適用結果（二重表示回避）を
    propose_repairs に渡して重複を抑える。
    """
    suggest_index = suggest_index or {}
    field_of = {j: c["keys"][0] for j, c in enumerate(layout)}
    index: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        idx = str(row.get("column_index", ""))
        for field in field_of.values():
            reasons = flag_index.get((idx, field))
            if not reasons:
                continue
            value = row.get(field, "") or ""
            ndl_cell = (ndl_index or {}).get((idx, field))
            ndl_val = ndl_cell["text"] if ndl_cell else ""
            exclude = _suggestion_applied_values(
                value, suggest_index.get((idx, field), []))
            reps = rpr.propose_repairs(
                field, value, rules, reasons=reasons, ndl_value=ndl_val,
                names=names, tokens=tokens, vocab=vocab, conf_pairs=conf_pairs,
                row=row, exclude_values=frozenset(exclude))
            if reps:
                index[(idx, field)] = reps
    return index


def apply_autofix_overlay(rows: list[dict], vocab: list[str],
                          ledger: dict, corpus: set,
                          ndl_cell_text: dict[tuple[str, str], str] | None = None,
                          corpus_freq=None) -> dict[tuple[str, str], dict]:
    """rows の血統3欄に自動修正（tools/name_autofix）を当て、**rows をその場で
    書き換える**。返り値 autofix_index: (col, field) -> {original, corrections, tier}。

    2種の修正を順に当てる:
      1. **replay**（correct_cell）: 台帳の確定した誤読→修正。tier=silent(≥3)/review(==2)。
      2. **NDL穴埋め**（ndl_fill_cell）: [不明] を NDL一致ゲート付きで NDL 読みに埋める
         （ndl_cell_text と corpus_freq がある時のみ）。tier=ndlfill（要確認）。
    replay は非[不明]・穴埋めは[不明]で対象が排他なので競合しない。

    output/{page}.csv（生OCR）は不変で、ここでは表示・保存用の rows だけを直す
    （§3.4 の例外＝可逆。監査は output対manual の差分で常に取れる）。セルの tier は
    含まれる修正のうち最も要確認寄り（review/ndlfill があれば要確認）にする。
    """
    index: dict[tuple[str, str], dict] = {}
    for row in rows:
        col = str(row.get("column_index", ""))
        for field in af.PEDIGREE_FIELDS:
            orig = row.get(field, "") or ""
            corrs: list[dict] = []
            ntext = (ndl_cell_text or {}).get((col, field), "")
            # replay（台帳support≥2＋NDL一致ゲート付き support==1）
            new_val, replay_corrs = af.correct_cell(
                orig, field, vocab, ledger, corpus, ndl_text=ntext)
            corrs.extend(replay_corrs)
            # NDL穴埋め（[不明] のみ。replay 済みの値に対して当てる）
            if ndl_cell_text is not None and corpus_freq is not None:
                new_val, fills = af.ndl_fill_cell(
                    new_val, field, vocab, ntext, corpus_freq)
                corrs.extend(fills)
            if not corrs:
                continue
            row[field] = new_val
            tier = ("review"
                    if any(c["tier"] in ("review", "ndlfill") for c in corrs)
                    else "silent")
            index[(col, field)] = {
                "original": orig, "corrections": corrs, "tier": tier}
    return index


def build_review_data(
    rows: list[dict],
    layout: list[dict],
    flag_index: dict[tuple[str, str], list[str]],
    flagged_only: bool = False,
    suggest_index: dict[tuple[str, str], list[dict]] | None = None,
    errata_index: dict[tuple[str, str], dict] | None = None,
    ndl_index: dict[tuple[str, str], dict] | None = None,
    repair_index: dict[tuple[str, str], list[dict]] | None = None,
    autofix_index: dict[tuple[str, str], dict] | None = None,
) -> list[dict]:
    """
    CSVの行（現行キー）とフラグ・Layer 3 の提案を、HTML描画用の列ごとの
    構造にまとめる。

    cell_pos はセル画像リスト（crop_cells の結果）への添字。
    --flagged-only では**フラグ（validation違反）・NDL不一致・エラッタのある
    セルだけ**を残し、注目セルの無い列はセクションごと落とす（選別レビュー）。
    **辞書提案「だけ」のセルは残さない**（ユーザー方針 2026-07-19）: 何万頭も
    いる競走馬の名前は辞書に無いだけで距離1提案が必ず出るため、それをフラグ
    扱いすると選別の意味が薄れる。Claude と NDL の2度読み（§3.16）で十分な
    検知recallが出ている。辞書提案は、フラグ／NDL不一致で残ったセルには
    併記される（全項目表示 ?all=1 では従来どおり提案だけのセルも見える）。
    """
    suggest_index = suggest_index or {}
    errata_index = errata_index or {}
    repair_index = repair_index or {}
    autofix_index = autofix_index or {}
    data = []
    for row in rows:
        idx = str(row.get("column_index", ""))
        cells = []
        for j, cell_def in enumerate(layout):
            field = cell_def["keys"][0]
            # データセット除外欄（体高・特徴など）はレビューに出さない
            # （fields.yaml の exclude。NDL不一致でも注目セルにしない）
            if cell_def.get("exclude"):
                continue
            reasons = flag_index.get((idx, field), [])
            suggestions = suggest_index.get((idx, field), [])
            repairs = repair_index.get((idx, field), [])
            errata = errata_index.get((idx, field))
            # NDLの2度読み（§3.16）。ndl_index が None のページは非対応
            # （キャッシュ無し等）なので、セルにも None を入れて表示なしにする
            ndl_cell = (ndl_index or {}).get((idx, field)) \
                if ndl_index is not None else None
            ndl_disagree = ndl_cell is not None and not ndl_cell["agree"]
            autofix = autofix_index.get((idx, field))
            # 自動修正の要確認 tier（support==2）は注目セルにする（暗黙修正
            # ＝support≥3 は出さない。値は既に補正済みで manual に載る）。
            autofix_review = autofix is not None and autofix["tier"] == "review"
            # 登録済みエラッタのあるセル・NDL不一致セル・要確認自動修正セルは
            # flagged_only でも残す（レビューで見るべき箇所）。辞書提案「だけ」の
            # セルは残さない（何万頭の馬名で必ず距離1提案が出るため。Claude と NDL の
            # 2度読みで十分なrecall。docstring / §6 参照）。提案は、フラグ・
            # NDL不一致で残ったセルには併記される（下で cell に載る）。
            if (flagged_only and not reasons and not errata and not ndl_disagree
                    and not autofix_review):
                continue
            cells.append({
                "cell_pos": j,
                "field": field,
                "label": cell_def["label"],
                "max_lines": cell_def.get("max_lines"),
                "ocr": row.get(field, "") or "",
                "reasons": reasons,
                "suggestions": suggestions,
                # 機能3: フラグ解消リペア候補（検証層を通る＝フラグを消すもの
                # だけ。tools/repair.py）。フラグの無いセルには積まれない。
                "repairs": repairs,
                # サーバ側（samples/errata.csv）の登録内容。入力欄のプリフィルに
                # 使う（localStorage の値があればJS側でそちらが勝つ）
                "errata": ({"corrected": errata.get("corrected", ""),
                            "evidence": errata.get("evidence", ""),
                            "kind": errata.get("kind", "誤字")}
                           if errata else None),
                # NDLの読み（第二の独立した読み。§3.16）。None=このページは
                # NDL非対応。agree=正規化後にOCR出力と一致（≒ほぼ正しい）
                "ndl": ndl_cell,
                # 種牡馬名 replay 自動修正（§3.4 の例外）。None=補正なし。
                # {original, corrections, tier}。要確認(review)はバッジ＋撤回で
                # 目視、暗黙(silent)は控えめ表示（?all=1 でのみ見える）
                "autofix": autofix,
                "img_uri": None,  # 画像は後段（attach_images）で埋める
            })
        if flagged_only and not cells:
            continue
        data.append({
            "column_index": idx,
            "uma_mei": row.get("uma_mei", "") or "",
            "cells": cells,
        })
    return data


# ---------------------------------------------------------------------------
# HTML生成（テンプレート置換。str.format は CSS/JS の {} と衝突するため使わない）
# ---------------------------------------------------------------------------

_TEMPLATE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  /* HackGen（白源）: 平仮名「べ」/片仮名「ベ」など酷似する仮名を判別しやすく
     するため、OCR値・入力欄・候補ボタン等の**データ文字**にだけ適用する
     （ラベル・本文は既定のゴシックのまま）。フォントは review_server が
     ../font/hackgen.woff2 で配信（assets/fonts/ が無ければ既定にフォールバック。
     file: 運用でも同様にフォールバック）。font-display:swap で読込中も即表示。 */
  @font-face {
    font-family: 'HackGen';
    src: url('../font/hackgen.woff2') format('woff2');
    font-display: swap;
  }
  .ocrval, input.fix, .fills button, button.apply, .afnote,
  .cand-noapply { font-family: 'HackGen', "Hiragino Sans", monospace; }
  body { font-family: "Hiragino Sans", "Yu Gothic", Meiryo, sans-serif;
         margin: 0; background: #f5f5f2; color: #222; }
  header { position: sticky; top: 0; z-index: 10; background: #fff;
           border-bottom: 2px solid #ccc; padding: 10px 16px; }
  /* 常時見えるのはこのバーだけ（見出し・進捗・保存・開閉トグル）。
     残りのボタンと注意書きは #menu に畳む。スマホは画面を原本画像と
     入力欄に使いたいので既定で閉じる（開閉の選択は localStorage に残す）。 */
  .bar { display: flex; align-items: baseline; flex-wrap: wrap; gap: 6px 10px; }
  .bar h1 { font-size: 16px; margin: 0; }
  #progress { font-size: 13px; color: #555; }
  #menu-toggle { margin-left: auto; margin-right: 0; }
  #menu { margin-top: 8px; }
  button { font-size: 13px; padding: 4px 10px; margin-right: 6px;
           cursor: pointer; }
  .help { font-size: 12px; color: #777; margin: 4px 0 0; }
  section.col { background: #fff; margin: 14px 16px; padding: 10px 14px;
                border: 1px solid #ddd; border-radius: 6px; }
  section.col h2 { font-size: 15px; margin: 2px 0 8px;
                   border-bottom: 1px solid #eee; padding-bottom: 4px;
                   display: flex; align-items: baseline; flex-wrap: wrap;
                   gap: 4px 10px; }
  /* 幻列の除外（CLAUDE.md §4-9）。改名注記の小字が独立した列として検出され、
     同じ馬が2度OCRされた重複列を、修正版CSVから行ごと落とすための操作。
     除外した列はレビュー対象から外れるので、セル行を淡くし操作も止める
     （見出しのチェックボックスだけは残す＝取り消せる）。 */
  h2 .excl { margin-left: auto; font-size: 12px; font-weight: normal;
             color: #666; cursor: pointer; user-select: none;
             display: flex; align-items: center; gap: 5px; }
  h2 .excl input { width: 16px; height: 16px; cursor: pointer; }
  section.col.excluded { background: #f0f0ee; border-color: #bbb; }
  section.col.excluded .coltitle { color: #999; text-decoration: line-through; }
  section.col.excluded .cellrow { opacity: .35; pointer-events: none; }
  .cellrow { display: flex; align-items: flex-start; gap: 12px;
             padding: 6px 4px; border-bottom: 1px dashed #eee; }
  .cellrow.flagged { background: #fdecec; }
  /* フラグは無いが辞書提案があるセル（提案もレビュー対象）を淡く強調 */
  .cellrow.suggested { background: #eef4fb; }
  /* 種牡馬名 replay 自動修正（§3.4 の例外）。要確認=橙・暗黙=灰の控えめ */
  .cellrow.autofix-review { background: #fff6e9; }
  .afrow { align-items: center; }
  .afbadge { display: inline-block; font-size: 11px; color: #fff;
             border-radius: 3px; padding: 1px 6px; margin: 1px 6px 1px 0; }
  .afbadge.review { background: #d98014; }
  .afbadge.silent { background: #9aa0a6; }
  .afnote { font-size: 12px; color: #666; margin-right: 6px;
            word-break: break-all; }
  button.afundo { font-size: 12px; padding: 1px 8px; }
  .label { width: 120px; flex: none; font-size: 13px; padding-top: 2px; }
  .label .key { color: #999; font-size: 11px; }
  .imgwrap { flex: none; max-height: 320px; max-width: 340px;
             overflow: auto; border: 1px solid #ccc; background: #fff; }
  .imgwrap img { display: block; }
  .vals { flex: 1; min-width: 220px; }
  .ocrval { font-size: 13px; color: #555; margin-bottom: 4px;
            word-break: break-all; }
  .ocrval b { color: #999; font-weight: normal; font-size: 11px; }
  input.fix { width: 95%; font-size: 15px; padding: 3px 6px;
              border: 1px solid #bbb; border-radius: 3px; }
  input.fix.modified { background: #fff3c4; border-color: #d4a017; }
  .badges { margin-top: 4px; }
  .badge { display: inline-block; font-size: 11px; background: #c0392b;
           color: #fff; border-radius: 3px; padding: 1px 6px;
           margin: 1px 4px 1px 0; }
  /* NDLの2度読み（§3.16）。不一致=紫（どちらかが誤読の疑い）、一致=緑
     （独立エンジン一致セルの誤り率は実測で約0〜3%＝ほぼ確認済み扱い） */
  .cellrow.ndl-dis { background: #f4effb; }
  .ndlbadge { display: inline-block; font-size: 11px; background: #6a4fa3;
              color: #fff; border-radius: 3px; padding: 1px 6px;
              margin: 1px 4px 1px 0; }
  .ndlok { display: inline-block; font-size: 11px; color: #2e7d32;
           border: 1px solid #bcd8bc; border-radius: 3px; padding: 0 5px;
           margin: 1px 4px 1px 0; }
  /* Layer 3（血統名辞書）の修正提案。候補ボタンをクリックで入力欄に個別適用 */
  .suggest { margin-top: 5px; font-size: 12px; color: #34506e;
             display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }
  .stag { background: #34506e; color: #fff; border-radius: 3px;
          padding: 1px 6px; font-size: 11px; }
  .sfrom { color: #666; }
  .sfrom code { background: #f0f0ec; padding: 0 3px; border-radius: 2px; }
  .sarrow { color: #999; }
  button.apply { font-size: 12px; padding: 1px 8px; margin: 0;
                 border: 1px solid #34506e; background: #fff; color: #34506e;
                 border-radius: 3px; cursor: pointer; }
  button.apply:hover { background: #34506e; color: #fff; }
  button.apply.applied { background: #2e7d32; border-color: #2e7d32;
                         color: #fff; cursor: default; }
  button.apply.nomatch { border-color: #bbb; color: #bbb; cursor: not-allowed;
                         text-decoration: line-through; }
  .cand-noapply { color: #34506e; border: 1px dashed #9db4cc;
                  border-radius: 3px; padding: 1px 6px; }
  .smeta { color: #99a; font-size: 11px; }
  /* 入力欄の値差し替えボタン（機能1: Claude OCR ⇔ NDL OCR）。NDLの方が
     そのまま使える／NDLを土台に直す方が楽なセルのための、原本確認を
     前提としたワンタップ補助（自動修正ではない＝§3.4）。性の閉語彙チップ
     （牡/牝/騸）も同じ仕組み（data-val を入力欄へ入れるだけ）。 */
  .fills { margin-top: 5px; display: flex; flex-wrap: wrap; gap: 5px;
           align-items: center; }
  button.fill { font-size: 12px; padding: 1px 8px; margin: 0; max-width: 100%;
                border: 1px solid #7a7; background: #fff; color: #2e6b2e;
                border-radius: 3px; cursor: pointer; overflow: hidden;
                text-overflow: ellipsis; white-space: nowrap; }
  button.fill:hover { background: #2e7d32; color: #fff; }
  .fills.vocab button.fill { border-color: #b58; color: #843e6b;
                             font-size: 14px; padding: 2px 12px; }
  .fills.vocab button.fill:hover { background: #843e6b; color: #fff; }
  /* 機能3: フラグ解消リペアの「推奨」（検証層を通る候補のみ）。最も目立たせる。 */
  .fills.recommend-row { margin-top: 6px; }
  .rectag { background: #1b7f2e; color: #fff; border-radius: 3px;
            padding: 1px 7px; font-size: 11px; font-weight: bold; }
  button.fill.recommend { border-color: #1b7f2e; background: #e7f6ea;
                          color: #145a20; font-weight: bold; }
  button.fill.recommend:hover { background: #1b7f2e; color: #fff; }
  /* セル単位の「確認済み」（選別レビューの進捗管理。フラグが誤検知だった
     と確認した／修正を済ませたセルの印。値には触れず、CSV出力にも出さない
     ＝クライアント側のメタ情報のみ）。 */
  label.reviewed { display: flex; align-items: center; gap: 5px; margin-top: 6px;
                   font-size: 12px; color: #567; cursor: pointer;
                   user-select: none; }
  label.reviewed input { width: 15px; height: 15px; cursor: pointer; }
  .cellrow.reviewed-done { opacity: .5; }
  #mode-toggle { font-size: 12px; }
  #next-unreviewed { background: #1b7f2e; color: #fff; border-color: #145a20; }
  /* 「次の未確認へ」でジャンプしたセルを一時的に強調（見失わないように） */
  .cellrow.jump-focus { outline: 3px solid #1b7f2e; outline-offset: -2px;
                        animation: jumpflash 1.6s ease-out; }
  @keyframes jumpflash { from { background: #d3efd9; } }
  /* エラッタ（確認済みの原本側誤字の登録。CLAUDE.md §3.15）。
     翻刻の入力欄は原本どおりのまま、「正しくは何か」だけを別レイヤー
     （samples/errata.csv）へ送るための欄。翻刻の修正と混ざらないよう、
     琥珀色の点線で「注記」らしい見た目にする。 */
  details.errata { margin-top: 6px; font-size: 12px; color: #8a6d1a; }
  details.errata summary { cursor: pointer; user-select: none; color: #a08020; }
  details.errata.has summary { font-weight: bold; }
  details.errata .enote { color: #999; margin: 3px 0 1px; }
  input.errata-fix, input.errata-ev {
      width: 95%; font-size: 13px; padding: 3px 6px; margin-top: 3px;
      border: 1px dashed #c9a227; border-radius: 3px; background: #fffdf3; }
  details.errata .ekind { display: flex; align-items: center; gap: 5px;
      margin-top: 4px; cursor: pointer; user-select: none; }
  details.errata .ekind input { width: 15px; height: 15px; cursor: pointer; }
  /* サーバ保存の結果表示トースト（review_server 経由で開いたときのみ使う） */
  #toast { position: fixed; left: 50%; bottom: 24px; transform: translateX(-50%);
           max-width: 90%; padding: 10px 18px; border-radius: 6px;
           background: #2e7d32; color: #fff; font-size: 14px;
           box-shadow: 0 2px 8px rgba(0,0,0,.3); z-index: 100;
           opacity: 0; pointer-events: none; transition: opacity .3s; }
  #toast.show { opacity: 1; }
  #toast.error { background: #c0392b; }
  /* スマホ（狭幅）: セル行を縦積みにし、画像・入力欄を幅いっぱいに。
     PCの横並びレイアウトはそのまま（レビューは原本と見比べる作業なので
     広い画面での一覧性を落とさない）。 */
  @media (max-width: 700px) {
    header { padding: 8px 10px; }
    .bar h1 { font-size: 14px; }
    section.col { margin: 10px 6px; padding: 8px 10px; }
    /* 除外チェックは見出しの下に折り返して幅いっぱいの押しやすい帯にする */
    h2 .excl { margin-left: 0; width: 100%; font-size: 13px;
               padding: 8px 0 4px; }
    h2 .excl input { width: 20px; height: 20px; }
    .cellrow { flex-direction: column; gap: 6px; }
    .label { width: auto; }
    .imgwrap { max-width: 100%; max-height: none; }
    .imgwrap img { max-width: 100%; height: auto; }
    .vals { width: 100%; min-width: 0; }
    /* 16px 未満だと iOS がフォーカス時に画面全体をズームしてしまう */
    input.fix { width: 100%; box-sizing: border-box;
                font-size: 16px; padding: 8px; }
    input.errata-fix, input.errata-ev { width: 100%; box-sizing: border-box;
                font-size: 16px; padding: 8px; }
    button { padding: 10px 14px; font-size: 14px; margin: 2px 6px 2px 0; }
    button.apply { padding: 6px 12px; font-size: 13px; }
    button.fill { padding: 8px 12px; font-size: 14px; max-width: 100%; }
    .fills.vocab button.fill { font-size: 17px; padding: 8px 18px; }
    label.reviewed { font-size: 14px; padding: 4px 0; }
    label.reviewed input { width: 20px; height: 20px; }
  }
</style>
</head>
<body>
<header>
  <div class="bar">
    <h1>__TITLE__</h1>
    <span id="progress"></span>
    <a id="mode-toggle" href="#" style="display:none"></a>
    <button id="next-unreviewed" type="button" style="display:none">次の未確認 ▶</button>
    <button id="save-server" style="display:none">サーバに保存</button>
    <button id="menu-toggle" type="button" aria-controls="menu"
            aria-expanded="true">メニュー ▼</button>
  </div>
  <div id="menu">
    <button id="dl-corrected">修正版CSVをダウンロード</button>
    <button id="dl-diff">差分CSVをダウンロード</button>
    <button id="reset">修正をリセット</button>
    <p class="help">入力欄の値は自動的にブラウザ（localStorage）に保存されます。
    枠色の数字はセル内の行の読み順（右→左）です。「／」は物理行の区切りとして
    維持してください。値の確信が持てない場合は原本画像と見比べてください。
    青い「辞書候補」ボタンは Layer 3（血統名辞書）の修正提案で、クリックすると
    その候補を入力欄の該当部分に適用します（自動修正ではなく提案。採否は必ず
    原本で確認してください）。改名注記が独立した列として検出され、同じ馬が
    2度出ている「幻列」は、列見出しの「幻列として除外」にチェックすると
    修正版CSVから行ごと除かれます（レビュー不要）。
    <b>原本の印字が誤っている・字が潰れて読めない</b>と確認できたセルは、
    「エラッタ」欄を使います。<b>上の入力欄は常に原本どおり</b>（読めた字は
    そのまま／読めない字は[不明]）にしたうえで、①正しい値（原本と違えば
    誤字修正も推定もまとめて記入・空で登録解除）、②潰れて読めない字を含むなら
    <b>「判読不能を含む」にチェック</b>、を登録します（samples/errata.csv に
    保存され、以後そのセルのフラグは消えます）。
    「NDL不一致」（紫）は国会図書館の独立したOCRと読みが食い違うセルで、
    どちらかが誤読の可能性が高いため必ず原本画像と見比べてください。
    「NDL一致」（緑）は独立した2つのOCRが同じ読みをしたセルで、
    実測の誤り率は約0〜3%です（ただし両方が同じ誤読をする稀な例もあるため
    確認を完全に省略しない）。</p>
  </div>
</header>
__SECTIONS__
<div id="toast"></div>
<script>
const CSV_NAME = __CSV_NAME__;
const BASE_NAME = __BASE_NAME__;
const HEADER = __HEADER__;
const ROWS = __ROWS__;
const FLAG_TOTAL = __FLAG_TOTAL__;
// localStorage のキーは CSV_NAME 基準のまま（変えると保存済みの修正が
// 見えなくなる）。BASE_NAME はダウンロードのファイル名にだけ使う。
const PREFIX = CSV_NAME + "::";

function keyOf(col, field) { return PREFIX + col + "::" + field; }
function savedValue(col, field) { return localStorage.getItem(keyOf(col, field)); }

// 幻列の除外（CLAUDE.md §4-9）。改名注記が独立列として検出され同じ馬が2度
// OCRされた重複列を、修正版CSVから行ごと落とす。キーは実フィールドと衝突
// しない名前で **PREFIX 配下**に置く: 「修正をリセット」は PREFIX 配下の
// キーだけを消すので、除外状態もリセット対象になるのが正しい。
// HEADER に現れない名前なので countModified / currentValue とも干渉しない。
const EXCL_FIELD = "__excluded__";
function isExcluded(col) {
  return localStorage.getItem(keyOf(col, EXCL_FIELD)) === "1";
}
function countExcluded() {
  return ROWS.filter(r => isExcluded(r.column_index)).length;
}
// 修正値（保存済みがあればそれ、なければOCR値）。CSV再構成に使う。
function currentValue(row, field) {
  const s = savedValue(row.column_index, field);
  return s !== null ? s : (row[field] || "");
}

function refreshInput(inp) {
  inp.classList.toggle("modified", inp.value !== inp.dataset.ocr);
}

function countModified() {
  let n = 0;
  for (const row of ROWS) {
    for (const f of HEADER) {
      if (f === "column_index" || f === "error") continue;
      const s = savedValue(row.column_index, f);
      if (s !== null && s !== (row[f] || "")) n++;
    }
  }
  return n;
}

// 確認済み（選別レビューの進捗）。「注目セル」に付いたチェックの済/総を数える。
function countReviewed() {
  const cbs = document.querySelectorAll("input.reviewed-cb");
  let done = 0;
  cbs.forEach(cb => { if (cb.checked) done++; });
  return {done: done, total: cbs.length};
}

function updateProgress() {
  const nx = countExcluded();
  const rv = countReviewed();
  document.getElementById("progress").textContent =
    "修正済み " + countModified() + " セル ／ フラグ " + FLAG_TOTAL + " 件"
    + (rv.total ? " ／ 確認 " + rv.done + "/" + rv.total : "")
    + (nx ? " ／ 除外 " + nx + " 列" : "");
}

// CSVのエスケープ（値に , " 改行 を含む場合のみクオート）
function csvEscape(s) {
  s = String(s);
  return /[",\\n\\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}

function download(name, text) {
  // BOM付きUTF-8（Excelでの文字化け防止。既存CSVと同じ流儀）
  const blob = new Blob(["\\ufeff" + text], {type: "text/csv;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

function buildCorrectedCsv() {
  const lines = [HEADER.map(csvEscape).join(",")];
  for (const row of ROWS) {
    // 幻列は行ごと出力しない。この修正版CSVは (a) 最終データ、(b) eval の
    // 正解、(c) Layer 3 辞書の供給源を兼ねるので、重複行を残すと3つとも
    // 汚染される。eval_csv は manual 側の行を基準に回すため、行が無ければ
    // その列は単に評価対象外になる。
    if (isExcluded(row.column_index)) continue;
    lines.push(HEADER.map(f =>
      (f === "column_index" || f === "error")
        ? csvEscape(row[f] || "")
        : csvEscape(currentValue(row, f))
    ).join(","));
  }
  return lines.join("\\r\\n") + "\\r\\n";
}

function buildDiffCsv() {
  const lines = ["column_index,field,ocr_value,corrected_value"];
  for (const row of ROWS) {
    if (isExcluded(row.column_index)) {
      // 除外した事実だけをレビュー履歴として残す。幻列のセル値は同じ馬の
      // 2度目の読みなので、誤読パターン（Layer 3 辞書の種）としては採らない。
      lines.push([row.column_index, EXCL_FIELD, row.uma_mei || "", "(除外)"]
                 .map(csvEscape).join(","));
      continue;
    }
    for (const f of HEADER) {
      if (f === "column_index" || f === "error") continue;
      const s = savedValue(row.column_index, f);
      if (s !== null && s !== (row[f] || "")) {
        lines.push([row.column_index, f, row[f] || "", s]
                   .map(csvEscape).join(","));
      }
    }
  }
  return lines.join("\\r\\n") + "\\r\\n";
}

document.getElementById("dl-corrected").addEventListener("click", () =>
  download(BASE_NAME + "_manual.csv", buildCorrectedCsv()));
document.getElementById("dl-diff").addEventListener("click", () =>
  download(BASE_NAME + "_diff.csv", buildDiffCsv()));

// サーバ保存（tools/review_server.py 経由で開いたときだけ有効化する）。
// file: で開く従来のPC運用ではボタン自体を出さず、ダウンロード＋手動配置の
// 後方互換を保つ。レビューページは /t/<token>/review/<page_id> で配信される
// ので、pathname の置換だけで対応する保存エンドポイントになる。
let toastTimer = null;
function showToast(msg, ok) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.toggle("error", !ok);
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), ok ? 4000 : 8000);
}
const saveBtn = document.getElementById("save-server");
if (location.protocol === "http:" || location.protocol === "https:") {
  saveBtn.style.display = "";
  saveBtn.addEventListener("click", async () => {
    saveBtn.disabled = true;
    try {
      const res = await fetch(location.pathname.replace("/review/", "/save/"), {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({manual_csv: buildCorrectedCsv(),
                              diff_csv: buildDiffCsv(),
                              errata_csv: buildErrataCsv()}),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.ok) {
        throw new Error(data.error || ("HTTP " + res.status));
      }
      showToast("サーバに保存しました: " + data.path, true);
    } catch (e) {
      showToast("保存に失敗しました: " + e.message, false);
    } finally {
      saveBtn.disabled = false;
    }
  });
}
document.getElementById("reset").addEventListener("click", () => {
  if (!confirm("このCSVに対する修正をすべて破棄します。よろしいですか？")) return;
  const doomed = [];
  for (let i = 0; i < localStorage.length; i++) {
    const k = localStorage.key(i);
    if (k && k.startsWith(PREFIX)) doomed.push(k);
  }
  doomed.forEach(k => localStorage.removeItem(k));
  location.reload();
});

// 上部メニューの開閉。既定はスマホ（狭幅）で閉・PCで開。キーは PREFIX 配下に
// 置かない＝ページ横断で選択が残り、「修正をリセット」でも消えない。
const MENU_KEY = "review-ui::menu-open";
const menuEl = document.getElementById("menu");
const menuBtn = document.getElementById("menu-toggle");
function renderMenu(open) {
  menuEl.hidden = !open;
  menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
  menuBtn.textContent = open ? "メニューを閉じる ▲" : "メニュー ▼";
}
const savedMenu = localStorage.getItem(MENU_KEY);
let menuOpen = savedMenu !== null
  ? savedMenu === "1"
  : !window.matchMedia("(max-width: 700px)").matches;
renderMenu(menuOpen);
menuBtn.addEventListener("click", () => {
  menuOpen = !menuOpen;
  localStorage.setItem(MENU_KEY, menuOpen ? "1" : "0");
  renderMenu(menuOpen);
});

for (const inp of document.querySelectorAll("input.fix")) {
  const s = savedValue(inp.dataset.col, inp.dataset.field);
  if (s !== null) inp.value = s;
  refreshInput(inp);
  inp.addEventListener("input", () => {
    localStorage.setItem(keyOf(inp.dataset.col, inp.dataset.field), inp.value);
    refreshInput(inp);
    updateProgress();
  });
}

// 幻列の除外チェック。状態は localStorage（PREFIX 配下）に持ち、
// セクションの見た目（グレーアウト）と修正版CSVの出力に反映する。
// 外すと元に戻せるよう、値そのものには一切触れない（§3.4）。
for (const cb of document.querySelectorAll("input.exclude")) {
  const sec = cb.closest("section.col");
  const render = () => sec.classList.toggle("excluded", cb.checked);
  cb.checked = isExcluded(cb.dataset.col);
  render();
  cb.addEventListener("change", () => {
    const k = keyOf(cb.dataset.col, EXCL_FIELD);
    if (cb.checked) localStorage.setItem(k, "1");
    else localStorage.removeItem(k);   // 既定は「除外しない」＝キーを残さない
    render();
    updateProgress();
  });
}

// エラッタ入力（確認済みの原本側誤字。CLAUDE.md §3.15）。翻刻の入力欄とは
// 別レイヤーで、「原本の印字自体が誤り」と確認できたセルの正しい値・根拠を
// 記録する。値は localStorage（PREFIX 配下＝「修正をリセット」の対象）に持ち、
// 保存時に errata_csv としてサーバへ送る。サーバ側 samples/errata.csv の
// 既存登録は、この端末で触っていない限り維持される（触ったセルだけ
// upsert、corrected を空にした行は登録解除）。
function errataKey(inp) {
  const kind = inp.classList.contains("errata-fix") ? "__errata_c__"
    : inp.classList.contains("errata-ev") ? "__errata_e__" : "__errata_k__";
  return keyOf(inp.dataset.col, kind + "::" + inp.dataset.field);
}
function refreshErrata(det) {
  const fix = det.querySelector("input.errata-fix");
  const kind = det.querySelector("input.errata-kind");
  det.classList.toggle("has", fix.value !== "" || kind.checked);
}
for (const inp of document.querySelectorAll("input.errata-fix, input.errata-ev")) {
  const s = localStorage.getItem(errataKey(inp));
  if (s !== null) inp.value = s;   // localStorage がサーバ登録のプリフィルに勝つ
  inp.addEventListener("input", () => {
    localStorage.setItem(errataKey(inp), inp.value);
    refreshErrata(inp.closest("details.errata"));
  });
}
// 推定判読チェック（版面が潰れて判読不能・他資料から推定。CLAUDE.md §3.15）
for (const cb of document.querySelectorAll("input.errata-kind")) {
  const s = localStorage.getItem(errataKey(cb));
  if (s !== null) cb.checked = s === "推定";
  cb.addEventListener("change", () => {
    localStorage.setItem(errataKey(cb), cb.checked ? "推定" : "");
    refreshErrata(cb.closest("details.errata"));
  });
}
for (const det of document.querySelectorAll("details.errata")) refreshErrata(det);

function buildErrataCsv() {
  // この端末で触ったセルだけを送る（サーバが upsert し、送られなかった
  // セルの既存登録は保持される）。printed（翻刻値）は保存時点の修正後の
  // 値＝レビュー済みの表記を採る。値は localStorage でなく入力欄のDOMから
  // 読む（サーバ登録のプリフィルにチェックだけ足した場合等でも、画面に
  // 見えている内容がそのまま送られる）。
  const lines = ["column_index,field,kind,printed,corrected,evidence"];
  for (const row of ROWS) {
    if (isExcluded(row.column_index)) continue;
    for (const f of HEADER) {
      if (f === "column_index" || f === "error") continue;
      const kc = localStorage.getItem(keyOf(row.column_index, "__errata_c__::" + f));
      const ke = localStorage.getItem(keyOf(row.column_index, "__errata_e__::" + f));
      const kk = localStorage.getItem(keyOf(row.column_index, "__errata_k__::" + f));
      if (kc === null && ke === null && kk === null) continue;  // 未編集
      const sel = '[data-col="' + row.column_index + '"][data-field="' + f + '"]';
      const fix = document.querySelector("input.errata-fix" + sel);
      const ev = document.querySelector("input.errata-ev" + sel);
      const kind = document.querySelector("input.errata-kind" + sel);
      let c = fix ? fix.value : (kc || "");
      const e = ev ? ev.value : (ke || "");
      const sui = kind ? kind.checked : kk === "推定";
      // 推定は「チェック＋根拠」だけで登録できる: 「正しい値」が空なら
      // 翻刻値（＝採用した推定値）を corrected として記録する
      if (sui && c === "") c = currentValue(row, f);
      lines.push([row.column_index, f, sui ? "推定" : "誤字",
                  currentValue(row, f), c, e].map(csvEscape).join(","));
    }
  }
  return lines.join("\\r\\n") + "\\r\\n";
}

// 辞書候補ボタン: 候補（data-to）を、同じセルの入力欄の該当部分（data-from）に
// 個別適用する。data-from は生値上の実部分文字列なので単純な置換で足りる。
// 該当部分が見つからない（既に手修正された等）場合は取り消し線で無効化する。
for (const btn of document.querySelectorAll("button.apply")) {
  btn.addEventListener("click", () => {
    if (btn.classList.contains("applied")) return;
    const inp = btn.closest(".vals").querySelector("input.fix");
    const from = btn.dataset.from, to = btn.dataset.to;
    const pos = inp.value.indexOf(from);
    if (pos < 0) { btn.classList.add("nomatch"); return; }
    inp.value = inp.value.slice(0, pos) + to + inp.value.slice(pos + from.length);
    localStorage.setItem(keyOf(inp.dataset.col, inp.dataset.field), inp.value);
    refreshInput(inp);
    updateProgress();
    // 同じセルの他候補ボタンは押下済み状態を解除して再適用できるようにする
    for (const sib of inp.closest(".vals").querySelectorAll("button.apply")) {
      sib.classList.remove("applied", "nomatch");
    }
    btn.classList.add("applied");
  });
}

// 値差し替えボタン（機能1: Claude OCR ⇔ NDL OCR、および性の閉語彙チップ）。
// data-val を入力欄に入れて保存するだけ（辞書候補と同じく手修正扱い）。
for (const btn of document.querySelectorAll("button.fill")) {
  btn.addEventListener("click", () => {
    const inp = btn.closest(".vals").querySelector("input.fix");
    inp.value = btn.dataset.val;
    localStorage.setItem(keyOf(inp.dataset.col, inp.dataset.field), inp.value);
    refreshInput(inp);
    updateProgress();
  });
}

// セル単位の「確認済み」（選別レビューの進捗管理）。状態は localStorage
// （PREFIX 配下＝「修正をリセット」の対象）に持ち、行を淡くして進捗に数える。
// 値には触れず、修正版CSV・差分CSVにも出さない（純粋なレビューのメタ情報）。
for (const cb of document.querySelectorAll("input.reviewed-cb")) {
  const k = keyOf(cb.dataset.col, "__reviewed__::" + cb.dataset.field);
  const row = cb.closest(".cellrow");
  const render = () => row.classList.toggle("reviewed-done", cb.checked);
  cb.checked = localStorage.getItem(k) === "1";
  render();
  cb.addEventListener("change", () => {
    if (cb.checked) localStorage.setItem(k, "1");
    else localStorage.removeItem(k);
    render();
    updateProgress();
  });
}

// 「次の未確認へ」ジャンプ（選別レビューの確認漏れを潰す）。注目セル
// （reviewed-cb を持つ行）が1つでもあればボタンを出す。押すたびに現在の
// スクロール位置より下の最初の未確認へ、末尾まで来たら先頭へ循環する。
const nextBtn = document.getElementById("next-unreviewed");
function attentionRows() {
  return Array.from(document.querySelectorAll(".cellrow"))
    .filter(r => r.querySelector("input.reviewed-cb"));
}
if (attentionRows().length) {
  nextBtn.style.display = "";
  nextBtn.addEventListener("click", () => {
    const pending = attentionRows()
      .filter(r => !r.querySelector("input.reviewed-cb").checked);
    if (!pending.length) { showToast("すべて確認済みです", true); return; }
    const y = window.scrollY + 90;   // sticky ヘッダのぶんだけ下げて判定
    const below = pending.filter(
      r => r.getBoundingClientRect().top + window.scrollY > y);
    const target = below.length ? below[0] : pending[0];  // 末尾で先頭へ循環
    target.scrollIntoView({behavior: "smooth", block: "center"});
    target.classList.remove("jump-focus");
    void target.offsetWidth;         // reflow でハイライトのアニメを再発火
    target.classList.add("jump-focus");
    setTimeout(() => target.classList.remove("jump-focus"), 1600);
  });
}

// 表示モードの切り替え（選別レビュー ⇔ 全項目）。サーバ（http/https）は
// 既定でフラグ付き等の注目セルだけを出す。?all=1 で全項目に戻せる。
// file: の事前生成HTMLではトグルしても再生成されないので出さない。
const modeToggle = document.getElementById("mode-toggle");
if (location.protocol === "http:" || location.protocol === "https:") {
  const url = new URL(location.href);
  if (url.searchParams.get("all") === "1") {
    url.searchParams.delete("all");
    modeToggle.textContent = "フラグのみ表示";
  } else {
    url.searchParams.set("all", "1");
    modeToggle.textContent = "全項目表示";
  }
  modeToggle.href = url.pathname + url.search;
  modeToggle.style.display = "";
}
updateProgress();
</script>
</body>
</html>
"""


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def _render_suggestion(sg: dict) -> str:
    """
    1件の辞書提案を、候補ごとの適用ボタン付きの1行にする。
    raw_ocr が解決できた提案は入力欄に個別適用できるボタン、できなかった
    ものは適用不可のヒント表示（点線枠）にする。
    """
    label = "辞書候補" if sg["kind"] == "name" else "種別候補"
    if sg.get("raw_ocr") is not None:
        # 候補には raw_ocr の「／」（折り返し）を同じ位置に再挿入する。
        # data-to はそのまま入力欄へ入る値、ボタン表示もその値にして
        # 「何が入るか」を見えるようにする（JSは単純置換のまま無改修）。
        chips = "".join(
            f'<button type="button" class="apply" '
            f'data-from="{_esc(sg["raw_ocr"])}" data-to="{_esc(applied)}">'
            f'{_esc(applied)}</button>'
            for cand in sg["candidates"]
            for applied in (reinsert_breaks(sg["raw_ocr"], cand),)
        )
    else:
        chips = "".join(
            f'<span class="cand-noapply">{_esc(cand)}</span>'
            for cand in sg["candidates"]
        )
    meta = f'距離{sg["distance"]}・辞書頻度{sg["dict_freq"]}'
    return (
        f'<div class="suggest"><span class="stag">{label}</span>'
        f'<span class="sfrom">該当 <code>{_esc(sg["ocr_text"])}</code></span>'
        f'<span class="sarrow">→</span>{chips}'
        f'<span class="smeta">{_esc(meta)}</span></div>'
    )


def _json_embed(obj) -> str:
    # "</script>" 等でHTMLが壊れないよう "<" をエスケープして埋め込む
    return json.dumps(obj, ensure_ascii=False).replace("<", "\\u003c")


def manual_base_name(csv_name: str) -> str:
    """
    ダウンロードファイル名の基底部を入力CSV名から導く。

    「修正版CSV」はそのまま samples/ に置いて正解データにする運用なので、
    正解データの命名規約 "pageXX_right_manual.csv" に合わせ、実行世代の
    サフィックス（_cells, _cells2 等）を落とす:
      page02_right_cells2.csv → page02_right（→ page02_right_manual.csv）
      page04_right.csv        → page04_right（→ page04_right_manual.csv）
    """
    stem = Path(csv_name).stem
    return re.sub(r"_cells\d*$", "", stem)


def render_html(
    data: list[dict],
    csv_name: str,
    header: list[str],
    rows: list[dict],
    flag_total: int,
    flagged_only: bool = False,
) -> str:
    """レビュー用HTML文字列を組み立てる（純粋関数。テスト対象）。"""
    sections = []
    for col in data:
        idx = col["column_index"]
        cell_html = []
        for cell in col["cells"]:
            badges = "".join(
                f'<span class="badge">{_esc(r)}</span>' for r in cell["reasons"]
            )
            # NDLの2度読み（§3.16）: 不一致は紫バッジ+NDLの読みを併記
            # （独立エンジンとの不一致＝どちらかが誤読の強いシグナル）。
            # 一致は控えめな緑マーク（実測で一致セルの誤り率は約0〜3%）。
            ndl_cell = cell.get("ndl")
            if ndl_cell is not None:
                if ndl_cell["agree"]:
                    badges += '<span class="ndlok">NDL一致</span>'
                else:
                    # NDLの読みは機能1の「NDL: …」切替ボタンで確認・採用できる
                    # ので、バッジだけ出して本文の併記（旧 ndl_hint）は省く
                    badges += '<span class="ndlbadge">NDL不一致</span>'
            suggests = "".join(
                _render_suggestion(sg) for sg in cell.get("suggestions", [])
            )
            # 機能1: 入力欄の値を Claude OCR / NDL OCR で切り替えるボタン。
            # NDLの読みがあり Claude と異なるときだけ出す（同一なら不要）。
            # 「Claude:」は**生の Claude OCR**（補正前の読み）を出す。自動修正セルでは
            # cell["ocr"]（＝補正後・入力欄の初期値）ではなく original を示さないと、
            # 補正後の値を「Claude」と誤表示してしまう（ユーザー指摘 2026-07-26。
            # 例: Claudeは「ゼヴアイキング」と誤読、自動修正で「ゼ、ヴアイキング」に
            # したのに Claude ボタンが後者を出すと矛盾して見える）。
            ndl_text = ndl_cell["text"] if ndl_cell is not None else ""
            af_cell = cell.get("autofix")
            claude_raw = af_cell["original"] if af_cell else cell["ocr"]
            fills = ""
            if ndl_text and ndl_text != claude_raw:
                fills = (
                    f'<div class="fills">'
                    f'<button type="button" class="fill" '
                    f'data-val="{_esc(claude_raw)}">Claude: '
                    f'{_esc(claude_raw or "（空）")}</button>'
                    f'<button type="button" class="fill" '
                    f'data-val="{_esc(ndl_text)}">NDL: {_esc(ndl_text)}</button>'
                    f'</div>'
                )
            # 閉語彙チップ: 性（牡/牝/騸）のフラグセルに候補ボタン。字形が
            # 酷似し誤読しやすい牡/牝（CLAUDE.md §3.6）を1タップで直せる。
            if cell["field"] == "sei" and cell["reasons"]:
                fills += (
                    '<div class="fills vocab">'
                    + "".join(
                        f'<button type="button" class="fill" data-val="{v}">'
                        f'{v}</button>' for v in ("牡", "牝", "騸")
                    )
                    + '</div>'
                )
            # 機能3: フラグ解消リペアの「推奨」チップ。検証層を通る（＝この
            # セルのフラグを消す）候補だけが積まれている。辞書（コーパス）で
            # 裏付けの取れた候補は「辞書一致」を併記する。button.fill 機構で
            # 値全体を差し替える（手修正扱い。自動修正ではない。§3.4）。
            repair_html = ""
            reps = cell.get("repairs") or []
            if reps:
                chips = "".join(
                    f'<button type="button" class="fill recommend" '
                    f'data-val="{_esc(r["value"])}">'
                    f'{_esc(r["kind"])}'
                    f'{"・辞書一致" if r.get("corpus") else ""}: '
                    f'{_esc(r["value"])}</button>'
                    for r in reps
                )
                repair_html = (
                    f'<div class="fills recommend-row">'
                    f'<span class="rectag">推奨</span>{chips}</div>'
                )
            # 種牡馬名の自動修正（§3.4 の例外）のバッジ＋撤回ボタン。要確認
            # （replay support2・NDL穴埋め）は目立つバッジ＋「元に戻す」で目視・撤回、
            # 暗黙（replay support≥3）は控えめバッジのみ（値は既に補正済み・保存に載る）。
            # 撤回は button.fill 機構でセルの元値(original)を入力欄に戻す（手修正扱い）。
            autofix = cell.get("autofix")
            autofix_review = autofix is not None and autofix["tier"] == "review"
            autofix_html = ""
            if autofix is not None:
                is_ndlfill = any(c.get("tier") == "ndlfill"
                                 for c in autofix["corrections"])
                is_ndl_gated = any(c.get("ndl_gated")
                                   for c in autofix["corrections"])
                # replay は台帳support、NDL穴埋めはコーパス頻度を注記に出す
                sup = max((c.get("support") or c.get("corpus_freq") or 0)
                          for c in autofix["corrections"])
                pairs = "、".join(
                    f'{_esc(c["from"])}→{_esc(c["to"])}'
                    for c in autofix["corrections"])
                cls = "afbadge review" if autofix_review else "afbadge silent"
                label = ("NDL穴埋め・要確認" if is_ndlfill
                         else "自動修正・要確認" if autofix_review else "自動修正")
                undo = (
                    f'<button type="button" class="fill afundo" '
                    f'data-val="{_esc(autofix["original"])}">元に戻す</button>'
                )
                autofix_html = (
                    f'<div class="fills afrow">'
                    f'<span class="{cls}">{label}</span>'
                    f'<span class="afnote">{pairs}'
                    f'（{"コーパス" if is_ndlfill else "台帳"}{sup}'
                    f'{"・NDL一致" if is_ndl_gated else ""}）</span>'
                    f'{undo}</div>'
                )
            # セル単位の「確認済み」チェック（選別レビューの進捗管理）。
            # フラグ・NDL不一致・提案・エラッタ・要確認自動修正のある「注目セル」に出す。
            attention = bool(
                cell["reasons"] or cell.get("suggestions")
                or (ndl_cell is not None and not ndl_cell["agree"])
                or cell.get("errata") or autofix_review
            )
            reviewed_html = (
                f'<label class="reviewed"><input type="checkbox" '
                f'class="reviewed-cb" data-col="{_esc(idx)}" '
                f'data-field="{_esc(cell["field"])}">'
                f'確認済み（フラグは誤検知／対応済み）</label>'
            ) if attention else ""
            img = (
                f'<img src="{cell["img_uri"]}" alt="{_esc(cell["label"])}">'
                if cell["img_uri"] else "（画像なし）"
            )
            # フラグ > NDL不一致 > 要確認自動修正 > 辞書提案 の順に強調する
            if cell["reasons"]:
                rowcls = " flagged"
            elif ndl_cell is not None and not ndl_cell["agree"]:
                rowcls = " ndl-dis"
            elif autofix_review:
                rowcls = " autofix-review"
            elif cell.get("suggestions"):
                rowcls = " suggested"
            else:
                rowcls = ""
            # エラッタ欄（確認済みの原本側誤字・推定判読の登録。CLAUDE.md
            # §3.15）。サーバ側 samples/errata.csv の登録内容をプリフィルし、
            # 登録があるセルは <details> を開いた状態で目立たせる。
            # localStorage の値があればJS側で上書きされる。
            err = cell.get("errata") or {}
            sui = err.get("kind") == "推定"
            done = ("・登録済み（判読不能あり）" if sui else "・登録済み") \
                if err else ""
            errata_html = (
                f'<details class="errata{" has" if err else ""}'
                f'"{" open" if err else ""}>'
                f'<summary>エラッタ（原本の誤字・判読不能）{done}</summary>'
                f'<div class="enote">'
                f'① <b>上の入力欄</b>＝常に原本どおり（読めた字はそのまま／'
                f'読めない字は[不明]）。'
                f'② <b>正しい値</b>（この欄）＝原本と違えば埋める（誤字修正も'
                f'推定もまとめて正しい全文。空にすると登録解除）。'
                f'③ <b>判読不能を含む</b>にチェック＝潰れて読めない字が1つでも'
                f'あれば入れる（eval対象外にする）。誤字と推定が混在する'
                f'セルは、正しい値に両方を反映しチェックも入れる。</div>'
                f'<input class="errata-fix" data-col="{_esc(idx)}" '
                f'data-field="{_esc(cell["field"])}" '
                f'placeholder="正しい値（原本と違うとき）" '
                f'value="{_esc(err.get("corrected", ""))}">'
                f'<input class="errata-ev" data-col="{_esc(idx)}" '
                f'data-field="{_esc(cell["field"])}" '
                f'placeholder="根拠（例: 他巻の同馬記載と突合）" '
                f'value="{_esc(err.get("evidence", ""))}">'
                f'<label class="ekind"><input type="checkbox" '
                f'class="errata-kind" data-col="{_esc(idx)}" '
                f'data-field="{_esc(cell["field"])}"{" checked" if sui else ""}>'
                f'判読不能な字を含む</label>'
                f'</details>'
            )
            # 「OCR:」表示は生の値（自動修正セルは補正前の original）を出して
            # 透明にする。入力欄・data-ocr は補正後（＝保存値。手修正なしなら
            # modified 扱いにしない）。
            ocr_display = autofix["original"] if autofix is not None else cell["ocr"]
            cell_html.append(
                f'<div class="cellrow{rowcls}">'
                f'<div class="label">{_esc(cell["label"])}<br>'
                f'<span class="key">{_esc(cell["field"])}</span></div>'
                f'<div class="imgwrap">{img}</div>'
                f'<div class="vals">'
                f'<div class="ocrval"><b>OCR:</b> {_esc(ocr_display)}</div>'
                f'<input class="fix" data-col="{_esc(idx)}" '
                f'data-field="{_esc(cell["field"])}" '
                f'data-ocr="{_esc(cell["ocr"])}" value="{_esc(cell["ocr"])}">'
                f'{autofix_html}'
                f'{repair_html}'
                f'{fills}'
                f'<div class="badges">{badges}</div>'
                f'{suggests}'
                f'{errata_html}'
                f'{reviewed_html}'
                f'</div></div>'
            )
        # 除外チェックの初期状態は localStorage にしか無い（サーバ／生成側は
        # 知らない）ので、excluded クラスの付与はJSの復元に任せる
        sections.append(
            f'<section class="col"><h2>'
            f'<span class="coltitle">列 {_esc(idx)}: {_esc(col["uma_mei"])}</span>'
            f'<label class="excl"><input type="checkbox" class="exclude" '
            f'data-col="{_esc(idx)}">幻列として除外</label>'
            f'</h2>{"".join(cell_html)}</section>'
        )

    title = f"OCRレビュー: {csv_name}" + ("（フラグのみ）" if flagged_only else "")
    return (
        _TEMPLATE
        .replace("__TITLE__", _esc(title))
        .replace("__CSV_NAME__", _json_embed(csv_name))
        .replace("__BASE_NAME__", _json_embed(manual_base_name(csv_name)))
        .replace("__HEADER__", _json_embed(header))
        .replace("__ROWS__", _json_embed(rows))
        .replace("__FLAG_TOTAL__", str(flag_total))
        .replace("__SECTIONS__", "\n".join(sections))
    )


# ---------------------------------------------------------------------------
# 画像からのセル再現とHTML出力
# ---------------------------------------------------------------------------

def attach_images(
    data: list[dict],
    columns: list[np.ndarray],
    cell_grid: list[list[int]],
    layout: list[dict],
) -> None:
    """
    build_review_data の結果に、画像から再現したセル画像（行枠付き・
    拡大済み・data URI）を書き込む。パイプラインと同じ関数
    （crop_cells / split_cell_line_spans + max_lines ヒント）を使うことで、
    OCRが見たものと同じ切り出しをレビューに出す。
    """
    for col in data:
        idx = int(col["column_index"])
        if idx >= len(columns):
            raise ValueError(
                f"CSVの column_index={idx} が検出列数 {len(columns)} を超えて"
                "います。--image / --page / --header-band がCSV生成時と同じか"
                "確認してください。"
            )
        cells = segment.crop_cells(columns[idx], cell_grid[idx])
        for cell in col["cells"]:
            img = cells[cell["cell_pos"]]
            spans = segment.split_cell_line_spans(
                img, max_lines=layout[cell["cell_pos"]]["max_lines"]
            )
            cell["img_uri"] = render_cell_image(img, spans)


def build_html(
    image_path: Path,
    csv_path: Path,
    page: str = "single",
    header_band: tuple[float, float] = (0.09, 0.15),
    skip_columns: set[int] | None = None,
    flagged_only: bool = False,
    suggest: bool = True,
) -> tuple[str, dict]:
    """
    レビュー用HTMLをメモリ上で組み立て、(HTML文字列, 統計dict) を返す。

    ファイルに書かないのは、tools/review_server.py がリクエスト時に
    その場で生成して配信するため（＝常に最新の Layer 3 辞書・Layer 2
    ルールが提案・フラグに反映される）。file: で開くPC運用は run() が
    これを呼んでファイルに書く。
    """
    skip_columns = skip_columns or set()

    rows = vcsv.load_ocr_csv(csv_path)
    rows = [r for r in rows
            if str(r.get("column_index", "")) not in {str(s) for s in skip_columns}]
    rules = vcsv.load_rules()
    # エラッタ（確認済みの原本側誤字。CLAUDE.md §3.15）: 登録セルはフラグを
    # 免除し、レビューUIの「エラッタ」欄にプリフィルする
    page_id = vcsv.page_id_from_csv_name(csv_path.name)
    errata = vcsv.load_errata()
    errata_index = {(k[1], k[2]): e for k, e in errata.items()
                    if k[0] == page_id}

    # vocab（種類トークンの閉語彙）は rules 由来で常に用意する（機能3の
    # トークン補完に使う。辞書 names/tokens は正解データ由来なので suggest 時のみ）。
    vocab = nd.load_breed_vocab(rules)

    # 画像のセグメンテーション（列境界・行グリッド）。NDLの2度読みのセル割当と
    # 画像オーバーレイに使う（§3.16）。NDL穴埋め（後述）が overlay 段で NDL の
    # セル読みを要るため、セグメンテーションと NDL 生テキスト抽出を overlay の前に置く。
    spread_bgr = cv2.imread(str(image_path))
    if spread_bgr is None:
        raise FileNotFoundError(f"画像を読み込めませんでした: {image_path}")
    if page in ("right", "left"):
        right, left = segment.split_spread(spread_bgr)
        page_bgr = right if page == "right" else left
    else:
        page_bgr = spread_bgr
    bounds = segment.build_column_bounds(page_bgr, header_band_frac=header_band)
    columns = [segment.crop_column_dewarped(page_bgr, b) for b in bounds]
    layout = build_cell_layout()
    cell_grid = segment.build_row_grid(
        columns, len(layout), header_band_frac=header_band
    )
    # データセット除外欄はNDL照合もしない（fields.yaml の exclude）
    field_of = {j: c["keys"][0] for j, c in enumerate(layout)
                if not c.get("exclude")}

    # NDL の生セル読み（§3.16 の機械変換適用済み）を (col, field) 引きで用意する。
    # samples/ndl/ にキャッシュがあるページだけ（無ければ None＝NDL表示・穴埋めなし）。
    ndl_cell_text: dict[tuple[str, str], str] | None = None
    if page in ("right", "left"):
        ndl_cells = ndl.page_cell_texts(
            image_path, page, bounds, cell_grid,
            page_w=page_bgr.shape[1], page_h=page_bgr.shape[0],
            full_w=spread_bgr.shape[1],
        )
        if ndl_cells is not None:
            ndl_cell_text = {}
            for row in rows:
                idx = str(row.get("column_index", ""))
                for j, field in field_of.items():
                    # NDL固有の明白な誤読を比較前に機械変換（小書き→大書き・縦棒/
                    # 横棒/ホモグリフのフィールド依存変換・種類トークン閉語彙スナップ）
                    # 名前の表記の統一（血統名の読点・固定的な誤読）も Claude 側と同じく当てる
                    ndl_cell_text[(idx, field)] = src_normalize.unify_names(
                        src_normalize.snap_breed_prefix(
                            src_normalize.normalize_ndl(
                                src_normalize.fold_kogaki(ndl_cells.get((idx, j), "")),
                                field),
                            field),
                        field)

    # Layer 3.5: 種牡馬・繁殖牝馬名の自動修正 overlay（§3.4 の例外＝可逆・全ログ。
    # autofix-unlock）。errata適用 manual 由来の台帳の「確定した誤読→修正」を replay で
    # 当て、さらに [不明] は NDL一致ゲート付きで NDL の読みに穴埋めする。rows を書き換え
    # （生OCRは output/{page}.csv に不変で残る＝可逆・監査は output対manual 差分）、
    # 二層運用: support≥3=暗黙修正・==2=要確認・NDL穴埋め=要確認。これを flags/NDL照合/
    # suggest より前に当て、以降は補正後の値を見る（保存も埋め込み ROWS 経由で補正値が
    # manual に載る）。
    autofix_index: dict[tuple[str, str], dict] = {}
    try:
        af_ledger, af_corpus, _ = af.load_ledger_corpus(vocab=vocab)
        corpus_freq = af.build_corpus_freq(vocab=vocab)
        autofix_index = apply_autofix_overlay(
            rows, vocab, af_ledger, af_corpus,
            ndl_cell_text=ndl_cell_text, corpus_freq=corpus_freq)
    except Exception:  # 台帳構築に失敗してもレビュー本流は止めない
        autofix_index = {}

    flags = vcsv.validate_rows(rows, rules, page_id=page_id, errata=errata)
    flag_index = build_flag_index(flags)

    # Layer 3（血統名辞書）の修正提案を samples/*_manual.csv から生成して統合。
    # 正解データが無い等で辞書が空でも提案ゼロで動く（HTML生成は止めない）。
    # 母ノ父母の母父/母母が一意に分割できないセルを、既存のレビュー画面に
    # 「注目セル」として出す（別HTMLを作らずフラグに合流させる。ユーザー方針
    # 2026-07-25）。改行(／)を畳んで母父／母母の2エントリに整えれば解消する。
    # split は派生層で 447/448 が自動成功。残る境界不定だけをここで人手に回す。
    for row in rows:
        hv = row.get("haha_no_fubo", "") or ""
        if hv.strip() and nd.is_haha_fubo_ambiguous(hv, vocab):
            key = (str(row.get("column_index", "")), "haha_no_fubo")
            flag_index.setdefault(key, [])
            if not any("母父母の境界" in r for r in flag_index[key]):
                flag_index[key] = flag_index[key] + [
                    "母父母の境界が不確定（改行／を畳んで母父／母母の2つに"
                    "整えてください）"]
    # 種類トークン閉語彙の集合（NDL不一致抑制の判定用。eval_normalize と同じ
    # 正規化で作り、セグメントのトークンと同じ土俵で照合する）。
    breed_vocab = {
        eval_normalize(t, fold_variants=True)
        for t in rules["fields"]["chichi_uma"]["breed_prefix_vocab"]
    }
    # 実観測誤読＋字形表（提案・NDL品種マージの字形類似の裏付け。§3.15）。
    # 機能3のリペアでも使うので suggest の有無に依らず用意する。
    conf_pairs = mr.build_confusable_pairs(rules)
    names = tokens = None
    suggest_index: dict[tuple[str, str], list[dict]] = {}
    if suggest:
        names, tokens = nd.build_dictionary(vocab=vocab)
        # 名前の照合は種牡馬辞書（父馬・母の父）に絞り、実観測誤読＋字形表で
        # 「あり得る誤読」だけを提案する（§3.10。繁殖牝馬は名寄せしない）。
        sires = nd.build_sire_dictionary(vocab=vocab)
        sgs = nd.find_suggestions(rows, sires, tokens, vocab,
                                  conf_pairs=conf_pairs)
        suggest_index = build_suggestion_index(sgs, rows)

    # NDLの2度読みの一致判定（§3.16）。ndl_cell_text は overlay 前に用意済み。
    # 補正後の rows の値と突き合わせる（＝表示・保存する最終値との一致を示す）。
    ndl_index: dict[tuple[str, str], dict] | None = None
    if ndl_cell_text is not None:
        ndl_index = {}
        for row in rows:
            idx = str(row.get("column_index", ""))
            for _j, field in field_of.items():
                ntext = ndl_cell_text.get((idx, field), "")
                ov = src_normalize.unify_names(row.get(field, "") or "", field)
                agree = (eval_normalize(ntext, fold_variants=True)
                         == eval_normalize(ov, fold_variants=True))
                # 牛耕式スクランブル（NDLが2列の改行を失い字を並べ替えただけ）は
                # 誤読ではなく同内容なので、NDL不一致の誤検知を抑制する（§3.16）。
                if (not agree and field in _BOUSTRO_FIELDS
                        and _is_boustrophedon_scramble(ov, ntext)):
                    agree = True
                # 血統欄で、相違が「NDL側の語彙外の種類トークン」だけに限られる
                # （＝Claudeは妥当な品種を読めており、NDLだけ品種を誤読）なら、
                # NDLの読みは第二の読みとして無意味なので不一致を抑制する。
                # 名前部の食い違い・NDL側も別の語彙内品種、は従来どおりフラグ。
                if (not agree and field in src_normalize._BREED_FIELDS
                        and _is_ndl_breed_only_misread(ov, ntext, breed_vocab)):
                    agree = True
                ndl_index[(idx, field)] = {"text": ntext, "agree": agree}

    # 機能3（フラグ解消リペア提案。tools/repair.py）。フラグの立ったセルにだけ
    # 「validation を通る（＝フラグを消す）候補」を作る。NDLそのまま（機能1）・
    # 機能2の辞書候補適用結果は除外して二重表示を避ける。
    repair_index = build_repair_index(
        rows, layout, flag_index, rules, vocab,
        names=names, tokens=tokens, conf_pairs=conf_pairs,
        suggest_index=suggest_index, ndl_index=ndl_index,
    )

    data = build_review_data(rows, layout, flag_index, flagged_only=flagged_only,
                             suggest_index=suggest_index,
                             errata_index=errata_index,
                             ndl_index=ndl_index,
                             repair_index=repair_index,
                             autofix_index=autofix_index)
    attach_images(data, columns, cell_grid, layout)

    header = list(rows[0].keys()) if rows else ["column_index"]
    html_text = render_html(
        data, csv_name=csv_path.name, header=header, rows=rows,
        flag_total=len(flags), flagged_only=flagged_only,
    )
    n_cells = sum(len(c["cells"]) for c in data)
    n_suggest = sum(len(c["suggestions"]) for col in data for c in col["cells"])
    n_repair = sum(len(c.get("repairs") or [])
                   for col in data for c in col["cells"])
    n_ndl_dis = (sum(1 for e in ndl_index.values() if not e["agree"])
                 if ndl_index is not None else None)
    stats = {"columns": len(data), "cells": n_cells, "flags": len(flags),
             "suggestions": n_suggest, "repairs": n_repair,
             "ndl_disagree": n_ndl_dis}
    return html_text, stats


def run(
    image_path: Path,
    csv_path: Path,
    out_path: Path,
    page: str = "single",
    header_band: tuple[float, float] = (0.09, 0.15),
    skip_columns: set[int] | None = None,
    flagged_only: bool = False,
    suggest: bool = True,
) -> dict:
    """HTMLを生成して書き出す。統計（列数・セル数・フラグ数・提案数）を返す。"""
    html_text, stats = build_html(
        image_path, csv_path, page=page, header_band=header_band,
        skip_columns=skip_columns, flagged_only=flagged_only, suggest=suggest,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")

    ndl_note = (f" / NDL不一致 {stats['ndl_disagree']} 件"
                if stats.get("ndl_disagree") is not None else "")
    print(f"[review] 列 {stats['columns']} / セル {stats['cells']}"
          f" / フラグ {stats['flags']} 件 / 提案 {stats['suggestions']} 件"
          f" / 推奨 {stats.get('repairs', 0)} 件"
          f"{ndl_note}"
          f" -> {out_path}（{out_path.stat().st_size / 1e6:.1f} MB）")
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="OCR結果の人手レビュー用HTML生成（自己完結・サーバ不要）")
    parser.add_argument("--image", type=Path, required=True,
                        help="CSV生成時と同じ入力画像")
    parser.add_argument("--csv", type=Path, required=True, help="OCR出力CSV")
    parser.add_argument("--out", type=Path, required=True, help="出力HTMLパス")
    parser.add_argument("--page", choices=["single", "right", "left"],
                        default="single", help="src/pipeline.py と同じ意味")
    parser.add_argument("--header-band", type=str, default="0.09,0.15",
                        help="src/pipeline.py と同じ意味")
    parser.add_argument("--skip-columns", type=str, default="",
                        help="レビューに含めない列番号（カンマ区切り）")
    parser.add_argument("--flagged-only", action="store_true",
                        help="フラグ付き・提案付きセルの行だけを含める（軽量レビュー用）")
    parser.add_argument("--no-suggest", action="store_true",
                        help="Layer 3（血統名辞書）の修正提案を統合しない")
    args = parser.parse_args()

    band = tuple(float(v) for v in args.header_band.split(","))
    skips = {int(v) for v in args.skip_columns.split(",") if v.strip() != ""}
    run(args.image, args.csv, args.out, page=args.page, header_band=band,
        skip_columns=skips, flagged_only=args.flagged_only,
        suggest=not args.no_suggest)


if __name__ == "__main__":
    main()

"""
batch.py

ウェーブ方式のバッチドライバ（CLAUDE.md の運用手順の実体）。

使い方:
    python -m tools.batch ocr --count 5        # 次の5コマを取得→OCR→検証
    python -m tools.batch ocr --koma 113-117   # コマ番号を明示指定
    python -m tools.batch ocr --redo-stale     # 未レビュー・旧パイプラインの再OCR
    python -m tools.batch review               # レビューHTMLの一括生成（PC用）
    python -m tools.batch status               # 進捗表・eval・辞書の状況

設計（プランで合意済み）:
- マニフェスト output/manifest.json にページ単位の処理状態を記録する。
  レビュー済みかどうかは samples/pageXX_side_manual.csv の存在で自動判定
  （ユーザーがレビューUIで保存するだけで反映される）。
- `ocr` は冪等: 出力CSVが既にあるページはスキップする。--redo-stale は
  「未レビュー かつ pipeline_fp が現行と異なる」ページだけを再OCRする
  （レビュー済みページは正解データがあるので再OCR不要）。
- 終端の自動検出: OCR前に列検出・行グリッド構築だけを走らせ（API無料）、
  名簿レイアウトから外れたコマで停止して目視確認を促す。
- スマホレビューの主経路は tools/review_server.py（レビューHTMLは
  リクエスト時に生成＝常に最新の辞書・ルール）。`review` サブコマンドは
  file: で開くPC用フォールバック。
"""

import argparse
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2  # noqa: E402

from src import segment  # noqa: E402
from src.prompts import build_cell_layout, load_field_schema  # noqa: E402
from tools import eval_csv as ec  # noqa: E402
from tools import validate_csv as vcsv  # noqa: E402
from tools.fetch_iiif import fetch_koma, output_path as iiif_path  # noqa: E402

ROOT = Path(__file__).parent.parent
SAMPLES_DIR = ROOT / "samples"
OUTPUT_DIR = ROOT / "output"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"

PID = "1031742"          # 『競馬成績書 昭和6年秋季』
FIRST_KOMA = 111         # 登録馬名簿の先頭コマ（§3.8）
WAVE_SIZE = 5            # 1ウェーブのコマ数（ユーザー決定）
HEADER_BAND = (0.14, 0.22)
FETCH_DELAY_SEC = 1.0    # 公共APIへの配慮（fetch_iiif と同じ）

# 名簿レイアウトの列数の許容範囲。実測: 右12列（凡例込み）・左14列、
# イロハのセクション区切りがpage内にあると区切り列の分だけ増える
# （実測: koma115右=17列）。これを外れたら「名簿ではない疑い」=
# 終端の可能性としてOCR前に停止する。
REGISTRY_COLUMNS_MIN = 10
REGISTRY_COLUMNS_MAX = 18

# 変更されたら再OCRが必要になるファイル（Layer 1・プロンプト・項目スキーマ）。
# gitコミットハッシュはドキュメント変更でも変わるため、内容ハッシュを使う。
FINGERPRINT_FILES = (
    "src/segment.py",
    "src/ocr.py",
    "src/prompts.py",
    "config/fields.yaml",
)


# ---------------------------------------------------------------------------
# コマ↔誌面ページの対応・パス規約
# ---------------------------------------------------------------------------

def koma_to_page_no(koma: int, side: str) -> int:
    """コマ番号と左右から誌面ページ番号を返す（§3.8: コマ111=page02/03）。"""
    if side not in ("right", "left"):
        raise ValueError(f"side は right/left: {side!r}")
    base = 2 + (koma - FIRST_KOMA) * 2
    return base if side == "right" else base + 1


def page_id_of(koma: int, side: str) -> str:
    return f"page{koma_to_page_no(koma, side):02d}_{side}"


def new_entry(koma: int, side: str) -> dict:
    """ページ1枚分のマニフェストエントリの雛形（パスはROOT相対で保持）。"""
    pid = page_id_of(koma, side)
    return {
        "koma": koma,
        "side": side,
        "page_no": koma_to_page_no(koma, side),
        "page_id": pid,
        "image": f"samples/{iiif_path(Path(''), PID, koma).name}",
        "csv": f"output/{pid}.csv",
        "ocr_at": None,
        "pipeline_fp": None,
        "flags": None,
        "manual_csv": None,
    }


def pipeline_fingerprint(root: Path = ROOT) -> str:
    """再OCRが必要な変更の検出用に、対象ファイルの内容ハッシュを返す。"""
    h = hashlib.sha1()
    for rel in FINGERPRINT_FILES:
        h.update(rel.encode())
        h.update((root / rel).read_bytes())
    return h.hexdigest()[:8]


# ---------------------------------------------------------------------------
# マニフェスト
# ---------------------------------------------------------------------------

def load_manifest(path: Path = MANIFEST_PATH) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(entries: list[dict], path: Path = MANIFEST_PATH) -> None:
    entries = sorted(entries, key=lambda e: (e["koma"], e["side"] == "left"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def find_entry(entries: list[dict], page_id: str) -> dict | None:
    for e in entries:
        if e["page_id"] == page_id:
            return e
    return None


def refresh_manual_status(entries: list[dict], root: Path = ROOT) -> None:
    """samples/pageXX_side_manual.csv の存在からレビュー済みを自動判定する。"""
    for e in entries:
        manual = f"samples/{e['page_id']}_manual.csv"
        e["manual_csv"] = manual if (root / manual).exists() else None


def _pick_existing_csv(page_id: str, root: Path = ROOT) -> str | None:
    """
    ブートストラップ用: 既存の出力CSVを探す。実行世代サフィックスが
    付いたもの（page02_right_cells4.csv 等）があれば最大世代を優先し、
    なければ無印（page04_right.csv 等）を使う。無印には旧列方式時代の
    出力が残っている場合があるため（page02/03）、世代付きを優先する。
    """
    out = root / "output"
    generations = sorted(out.glob(f"{page_id}_cells*.csv"))
    if generations:
        return f"output/{generations[-1].name}"
    plain = out / f"{page_id}.csv"
    return f"output/{plain.name}" if plain.exists() else None


def bootstrap_manifest(root: Path = ROOT) -> list[dict]:
    """
    マニフェストが無い初回に、既存の取得画像・出力CSV（koma 111/112 =
    page02〜05）からエントリを再構成する。
    """
    entries = []
    koma = FIRST_KOMA
    while True:
        image_rel = Path("samples") / iiif_path(Path(""), PID, koma).name
        pages = [new_entry(koma, side) for side in ("right", "left")]
        csvs = [_pick_existing_csv(p["page_id"], root) for p in pages]
        if not (root / image_rel).exists() and not any(csvs):
            break
        for entry, csv_rel in zip(pages, csvs):
            if csv_rel:
                entry["csv"] = csv_rel
                entry["ocr_at"] = "(bootstrap)"
            entries.append(entry)
        koma += 1
    refresh_manual_status(entries, root)
    return entries


def load_or_bootstrap_manifest() -> list[dict]:
    entries = load_manifest()
    if not entries:
        entries = bootstrap_manifest()
        if entries:
            save_manifest(entries)
            print(f"[manifest] 既存ファイルから {len(entries)} ページを登録しました")
    refresh_manual_status(entries)
    return entries


# ---------------------------------------------------------------------------
# 終端の自動検出（OCR前・API無料）
# ---------------------------------------------------------------------------

def classify_layout(n_columns: int | None, error: str | None) -> tuple[bool, str]:
    """列検出結果から「名簿レイアウトか」を判定する（純粋関数。テスト対象）。"""
    if error is not None:
        return False, f"レイアウト解析が失敗: {error}"
    if not (REGISTRY_COLUMNS_MIN <= n_columns <= REGISTRY_COLUMNS_MAX):
        return False, (
            f"列数 {n_columns} が名簿の範囲"
            f"（{REGISTRY_COLUMNS_MIN}〜{REGISTRY_COLUMNS_MAX}）外"
        )
    return True, f"列数 {n_columns}"


def precheck_page(page_bgr) -> tuple[bool, str]:
    """
    片ページ画像に対し、OCRを掛ける前に列検出＋行グリッド構築だけを試す。
    名簿レイアウトでなければ (False, 理由) を返す（終端検出。§プラン）。
    """
    try:
        columns = segment.segment_page(page_bgr, header_band_frac=HEADER_BAND)
        segment.build_row_grid(
            columns, len(build_cell_layout()), header_band_frac=HEADER_BAND
        )
    except Exception as e:  # noqa: BLE001 — 何の例外でも「名簿でない疑い」扱い
        return classify_layout(None, f"{type(e).__name__}: {e}")
    return classify_layout(len(columns), None)


# ---------------------------------------------------------------------------
# 検証（Layer 2）のフラグ数
# ---------------------------------------------------------------------------

def count_flags(csv_path: Path) -> int:
    rows = vcsv.load_ocr_csv(csv_path)
    rules = vcsv.load_rules()
    # page_id を渡すと samples/errata.csv（確認済みの原本側誤字）の登録セルが
    # フラグ数から除かれる（レビューUI・validate CLI と同じ判定）
    return len(vcsv.validate_rows(
        rows, rules, page_id=vcsv.page_id_from_csv_name(csv_path.name)))


# ---------------------------------------------------------------------------
# ocr サブコマンド
# ---------------------------------------------------------------------------

def _next_komas(entries: list[dict], count: int) -> list[int]:
    done = [e["koma"] for e in entries]
    start = max(done) + 1 if done else FIRST_KOMA
    return list(range(start, start + count))


def _ensure_image(koma: int) -> Path:
    dest = ROOT / "samples" / iiif_path(Path(""), PID, koma).name
    if not dest.exists():
        time.sleep(FETCH_DELAY_SEC)
        size = fetch_koma(PID, koma, dest)
        print(f"[fetch] コマ {koma} -> {dest.name}（{size / 1024:.0f} KB）")
    _ensure_ndl(koma)
    return dest


def _ensure_ndl(koma: int) -> None:
    """NDLのOCRテキストをベストエフォートで取得（レビューUIの2度読み表示用。
    CLAUDE.md §3.16）。失敗してもOCRは止めない: NDL側の欠落・障害は
    そのページのレビューにNDL表示が出ないだけで、翻刻フローには影響しない。"""
    from tools import ndl_text  # 遅延import（statusをネットワーク無しで動かす）
    try:
        ndl_text.fetch_koma(koma, pid=PID)
    except Exception as e:  # noqa: BLE001 — 何が起きても本流を止めない
        print(f"  ! NDLテキスト取得失敗（続行）: koma{koma}: {e}")


def _ocr_one_page(entry: dict, page_bgr, redo: bool = False) -> bool:
    """
    1ページ分のOCR＋検証＋エントリ更新。実行したら True。
    冪等性: CSVが既にあれば redo=True でない限りスキップする。
    """
    csv_path = ROOT / entry["csv"]
    if csv_path.exists() and not redo:
        print(f"[skip] {entry['page_id']}（CSV既存）")
        return False

    ok, reason = precheck_page(page_bgr)
    if not ok:
        raise LayoutMismatch(entry, reason)

    # pipeline.run は画像パスを取るため、切り出し済みページを一時保存せず
    # 見開き画像＋page指定で呼ぶ（run側で同じ分割をする）
    from src import pipeline  # 遅延import（statusをAPIキー無しでも動かす）
    pipeline.run(
        ROOT / entry["image"], csv_path,
        page=entry["side"], header_band=HEADER_BAND,
    )
    entry["csv"] = f"output/{csv_path.name}"
    entry["ocr_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    entry["pipeline_fp"] = pipeline_fingerprint()
    entry["flags"] = count_flags(csv_path)
    print(f"[ocr] {entry['page_id']} 完了（フラグ {entry['flags']} 件）")
    return True


class LayoutMismatch(Exception):
    """名簿レイアウトから外れたページ（終端の可能性）を検出した。"""

    def __init__(self, entry: dict, reason: str):
        self.entry = entry
        self.reason = reason
        super().__init__(f"{entry['page_id']}: {reason}")


def cmd_ocr(args) -> None:
    entries = load_or_bootstrap_manifest()

    if args.redo_stale:
        current_fp = pipeline_fingerprint()
        targets = [
            e for e in entries
            if e["manual_csv"] is None and e["ocr_at"] is not None
            and e["pipeline_fp"] != current_fp
        ]
        if not targets:
            print("[redo-stale] 対象ページはありません（すべて最新または"
                  "レビュー済み）")
            return
        print(f"[redo-stale] {len(targets)} ページを現行パイプライン"
              f"（fp={current_fp}）で再OCRします")
        for entry in targets:
            image = ROOT / entry["image"]
            spread = cv2.imread(str(image))
            right, left = segment.split_spread(spread)
            page_bgr = right if entry["side"] == "right" else left
            # 再OCRは世代を分けず同じCSVに上書き（レビュー前なので安全）
            _ocr_one_page(entry, page_bgr, redo=True)
            save_manifest(entries)
        return

    if args.koma:
        from tools.fetch_iiif import parse_pages
        komas = parse_pages(args.koma)
    else:
        komas = _next_komas(entries, args.count)

    print(f"[ocr] 対象コマ: {komas}")
    for koma in komas:
        try:
            image = _ensure_image(koma)
        except Exception as e:  # noqa: BLE001
            print(f"[stop] コマ {koma} の取得に失敗: {e}\n"
                  f"       資料の終端（総コマ数超過）の可能性があります。"
                  f"目視で確認してください。")
            break
        spread = cv2.imread(str(image))
        if spread is None:
            print(f"[stop] コマ {koma} の画像を読み込めません: {image}")
            break
        right, left = segment.split_spread(spread)
        stopped = False
        for side, page_bgr in (("right", right), ("left", left)):
            entry = find_entry(entries, page_id_of(koma, side))
            if entry is None:
                entry = new_entry(koma, side)
                entries.append(entry)
            try:
                _ocr_one_page(entry, page_bgr)
            except LayoutMismatch as e:
                print(f"[stop] {e}\n"
                      f"       登録馬名簿の終端の可能性があります。画像を目視"
                      f"確認してください: {image}")
                entries.remove(entry)
                stopped = True
                break
            save_manifest(entries)
        if stopped:
            break
    save_manifest(entries)
    print("[done] batch ocr 終了。python -m tools.review_server で"
          "レビューできます")


# ---------------------------------------------------------------------------
# review サブコマンド（PC用フォールバック。主経路は review_server）
# ---------------------------------------------------------------------------

def pending_entries(entries: list[dict]) -> list[dict]:
    """OCR済み・レビュー待ちのページ。"""
    return [e for e in entries if e["ocr_at"] is not None and not e["manual_csv"]]


def cmd_review(args) -> None:
    from tools import make_review_html as review
    entries = load_or_bootstrap_manifest()
    targets = pending_entries(entries)
    if not targets:
        print("[review] レビュー待ちのページはありません")
        return
    out_dir = OUTPUT_DIR / "review"
    for e in targets:
        out = out_dir / f"{e['page_id']}.html"
        review.run(
            ROOT / e["image"], ROOT / e["csv"], out,
            page=e["side"], header_band=HEADER_BAND,
        )
    print(f"[review] {len(targets)} ページを {out_dir} に生成しました"
          "（常に最新の辞書・ルールで作り直しています）")


# ---------------------------------------------------------------------------
# status サブコマンド
# ---------------------------------------------------------------------------

def eval_page(entry: dict) -> tuple[float, float] | None:
    """manual.csv があるページの主要12項目一致率（厳密, 字体正規化後）%。"""
    if not entry["manual_csv"]:
        return None
    # データセット除外欄（体高・特徴など）は eval 対象外（fields.yaml の exclude）
    field_keys = [f["key"] for f in load_field_schema() if not f.get("exclude")]
    ocr_rows = ec.load_ocr_csv(ROOT / entry["csv"])
    manual_rows = ec.load_manual_csv(ROOT / entry["manual_csv"], field_keys)
    strict = folded = total = 0
    for idx, manual in manual_rows.items():
        ocr = ocr_rows.get(idx)
        if ocr is None:
            continue
        for key in field_keys:
            if key in ec.LOW_PRIORITY:
                continue
            expected, actual = manual.get(key, ""), ocr.get(key, "") or ""
            total += 1
            strict += ec.normalize(expected) == ec.normalize(actual)
            folded += (ec.normalize(expected, fold_variants=True)
                       == ec.normalize(actual, fold_variants=True))
    if total == 0:
        return None
    return strict / total * 100, folded / total * 100


def wave_of(koma: int) -> int:
    """コマ番号からウェーブ番号を返す（Wave 0 = 手作業期の koma 111/112）。"""
    if koma < FIRST_KOMA + 2:
        return 0
    return (koma - FIRST_KOMA - 2) // WAVE_SIZE + 1


def cmd_status(args) -> None:
    entries = load_or_bootstrap_manifest()
    save_manifest(entries)  # manual_csv の存在反映を永続化
    if not entries:
        print("ページが登録されていません。まず batch ocr を実行してください")
        return

    print(f"{'wave':>4} {'koma':>5} {'page':<14} {'OCR':<4} {'フラグ':>4} "
          f"{'レビュー':<6} {'主要12項目(厳密/正規化)'}")
    per_wave: dict[int, list[tuple[float, float]]] = {}
    for e in entries:
        ev = eval_page(e)
        if ev:
            per_wave.setdefault(wave_of(e["koma"]), []).append(ev)
        print(f"{wave_of(e['koma']):>4} {e['koma']:>5} {e['page_id']:<14} "
              f"{'済' if e['ocr_at'] else '-':<4} "
              f"{e['flags'] if e['flags'] is not None else '-':>4} "
              f"{'済' if e['manual_csv'] else '待ち' if e['ocr_at'] else '-':<6} "
              f"{f'{ev[0]:.1f}% / {ev[1]:.1f}%' if ev else '-'}")

    n_pending = len(pending_entries(entries))
    print(f"\n登録 {len(entries)} ページ / レビュー待ち {n_pending} ページ")
    for wave, evs in sorted(per_wave.items()):
        s = sum(e[0] for e in evs) / len(evs)
        f = sum(e[1] for e in evs) / len(evs)
        print(f"Wave {wave}: 主要12項目 {s:.1f}% / {f:.1f}%"
              f"（{len(evs)}ページ平均。±2〜3ptのゆらぎ注意 §3.9）")

    # 辞書の成長と、原本確認が要る表記揺れ疑い（Layer 3）
    try:
        from tools import name_dict as nd
        vocab = nd.load_breed_vocab(vcsv.load_rules())
        names, tokens = nd.build_dictionary(vocab=vocab)
        pairs = nd.audit_pairs(names)
        print(f"辞書: 名前 {len(names)} 種 / 種別トークン {len(tokens)} 種"
              f" / 近接対（表記揺れ疑い） {len(pairs)} 組")
        for d, a, b in pairs[:10]:
            print(f"  距離{d}: {a} / {b}")
    except Exception as e:  # noqa: BLE001 — 辞書は参考情報。statusは止めない
        print(f"辞書の集計に失敗: {e}")


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ウェーブ方式バッチドライバ")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ocr = sub.add_parser("ocr", help="コマの取得→OCR→検証")
    p_ocr.add_argument("--count", type=int, default=WAVE_SIZE,
                       help=f"マニフェストの続きから処理するコマ数（既定: {WAVE_SIZE}）")
    p_ocr.add_argument("--koma", type=str, default=None,
                       help="コマ番号を明示指定（例: 113-117）")
    p_ocr.add_argument("--redo-stale", action="store_true",
                       help="未レビューかつ旧パイプラインのページを再OCR")

    sub.add_parser("review", help="レビュー待ちページのHTML一括生成（PC用）")
    sub.add_parser("status", help="進捗表・eval・辞書の状況")

    args = parser.parse_args()
    {"ocr": cmd_ocr, "review": cmd_review, "status": cmd_status}[args.command](args)


if __name__ == "__main__":
    main()

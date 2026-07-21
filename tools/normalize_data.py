"""
normalize_data.py

**既存CSVへの (1) データ更新正規化の遡及適用**（CLAUDE.md の正規化3段の (1)）。
小書きカナ→大書き（全欄）＋ 種類トークンの閉語彙スナップ（血統3欄・内祥→内洋等）
を適用する（src/normalize.normalize_cell）。パイプラインは出力時にこれを適用するが
（src/pipeline.py）、それ以前に生成済みの output/*.csv には旧い値が残っているため、
このスクリプトで一括変換する。

使い方:
    python -m tools.normalize_data output/*.csv          # 実行
    python -m tools.normalize_data --dry-run output/*.csv # 件数だけ表示

設計:
    - ヘッダ（1行目）から列→フィールドを引き、フィールド依存の変換
      （血統欄のスナップ）を正しい列にだけ掛ける。ヘッダは英字キーなので
      変換対象にならず、値の列だけが変わる。列順・改行コードは保つ。
    - ヘッダの無い旧形式CSV（1列目が column_index でない）は全セルに
      フィールド非依存の fold_kogaki だけを掛ける（従来動作）。
    - 冪等（変換対象が無ければ何も書かない）。変更があったファイルだけ書き戻す。
    - 既定は samples/*_manual.csv を**対象外**にする安全策（正解データは
      過去に変換済み・レビューの基準なので、明示的に指定したときだけ触る）。
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.normalize import fold_kogaki, normalize_cell  # noqa: E402


def normalize_file(path: Path, dry_run: bool) -> int:
    """1ファイルの全セルに (1) 正規化を適用する。変換したセル数を返す。

    ヘッダ付きCSVは列→フィールドを引いて `normalize_cell`（fold＋血統スナップ）を、
    ヘッダ無しの旧形式は全セルに `fold_kogaki` を掛ける。
    """
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return 0
    header = rows[0]
    has_header = header and header[0].strip() == "column_index"
    changed = 0
    samples = []
    for ri, r in enumerate(rows):
        if has_header and ri == 0:
            continue  # ヘッダ行は変換しない
        for i, cell in enumerate(r):
            field = header[i].strip() if has_header and i < len(header) else ""
            new = normalize_cell(cell, field) if has_header else fold_kogaki(cell)
            if new != cell:
                changed += 1
                if len(samples) < 5:
                    samples.append(f"{cell!r}→{new!r}")
                r[i] = new
    if changed and not dry_run:
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows)
    if changed:
        tag = "[dry]" if dry_run else "[fix]"
        print(f"{tag} {path}: {changed} セル  例: {', '.join(samples)}")
    return changed


def _is_record_file(name: str) -> bool:
    """差分・2度読み等の「記録ファイル」か（§3.17 で遡及の対象外とされる）。
    翻刻本体ではなく、diff（column_index,field,ocr_value,corrected_value）や
    verify（2度読みの独立記録。§3.16）等。既定でスキップする。"""
    return (name.endswith("_diff.csv") or name.startswith("verify_"))


def main():
    parser = argparse.ArgumentParser(
        description="既存CSVへの (1) データ更新正規化の遡及適用"
                    "（小書きfold＋血統トークンの閉語彙スナップ）")
    parser.add_argument("paths", nargs="+", type=Path, help="対象CSV（複数可）")
    parser.add_argument("--dry-run", action="store_true",
                        help="書き換えず、変換されるセル数だけ表示")
    parser.add_argument("--include-manual", action="store_true",
                        help="samples/*_manual.csv も対象にする（既定は除外）")
    parser.add_argument("--include-records", action="store_true",
                        help="差分・verify等の記録ファイルも対象にする（既定は除外。§3.17）")
    args = parser.parse_args()

    total_cells, total_files = 0, 0
    for path in args.paths:
        if not path.exists():
            continue
        if (not args.include_manual and path.name.endswith("_manual.csv")):
            print(f"[skip] {path}（正解データ。--include-manual で対象化）")
            continue
        if not args.include_records and _is_record_file(path.name):
            print(f"[skip] {path}（記録ファイル。--include-records で対象化）")
            continue
        n = normalize_file(path, args.dry_run)
        if n:
            total_cells += n
            total_files += 1
    verb = "変換対象" if args.dry_run else "変換"
    print(f"\n{verb}: {total_files} ファイル / {total_cells} セル")


if __name__ == "__main__":
    main()

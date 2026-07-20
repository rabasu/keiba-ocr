"""
normalize_data.py

**既存CSVへの (1) データ更新正規化の遡及適用**（CLAUDE.md の正規化3段の (1)）。
今は小書きカナ→大書き（src/normalize.fold_kogaki）のみ。パイプラインは出力時に
これを適用するが（src/pipeline.py）、それ以前に生成済みの output/*.csv には
小書きが残っているため、このスクリプトで一括変換する。

使い方:
    python -m tools.normalize_data output/*.csv          # 実行
    python -m tools.normalize_data --dry-run output/*.csv # 件数だけ表示

設計:
    - 生のセル文字列に対して変換する（キー読み替えをせず、ヘッダ・列順・
      改行コードをそのまま保つ）。ヘッダは英字なので変換対象にならない。
    - 冪等（小書きが無ければ何も書かない）。変更があったファイルだけ書き戻す。
    - 既定は samples/*_manual.csv を**対象外**にする安全策（正解データは
      過去に変換済み・レビューの基準なので、明示的に指定したときだけ触る）。
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.normalize import fold_kogaki  # noqa: E402


def normalize_file(path: Path, dry_run: bool) -> int:
    """1ファイルの全セルに fold_kogaki を適用する。変換したセル数を返す。"""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    changed = 0
    samples = []
    for r in rows:
        for i, cell in enumerate(r):
            new = fold_kogaki(cell)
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


def main():
    parser = argparse.ArgumentParser(
        description="既存CSVへの小書きカナ→大書き (1)正規化の遡及適用")
    parser.add_argument("paths", nargs="+", type=Path, help="対象CSV（複数可）")
    parser.add_argument("--dry-run", action="store_true",
                        help="書き換えず、変換されるセル数だけ表示")
    parser.add_argument("--include-manual", action="store_true",
                        help="samples/*_manual.csv も対象にする（既定は除外）")
    args = parser.parse_args()

    total_cells, total_files = 0, 0
    for path in args.paths:
        if not path.exists():
            continue
        if (not args.include_manual and path.name.endswith("_manual.csv")):
            print(f"[skip] {path}（正解データ。--include-manual で対象化）")
            continue
        n = normalize_file(path, args.dry_run)
        if n:
            total_cells += n
            total_files += 1
    verb = "変換対象" if args.dry_run else "変換"
    print(f"\n{verb}: {total_files} ファイル / {total_cells} セル")


if __name__ == "__main__":
    main()

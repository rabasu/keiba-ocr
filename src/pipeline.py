"""
pipeline.py

CLIエントリポイント。
使い方:
    python -m src.pipeline --image samples/page.jpg --out output/page.csv

処理の流れ:
    1. 画像を読み込み、segment.segment_page() で列ごとに切り出す
       （右端が1列目。実際の資料は右→左に読むため、この順序で列番号を振る）
    2. デバッグ用に各列の切り出し画像を output/columns/ に保存する
       （後から目視で列境界を確認できるようにするため）
    3. 列ごとに ocr.transcribe_column() を呼び出す。
       各呼び出しは独立しており、他の列の結果は一切共有しない。
    4. 結果を1つのCSVにまとめて保存する。信頼度が低い項目
       （末尾に "?" が付いた値）を含む行はコンソールに警告表示する。
"""

import argparse
import csv
from pathlib import Path

import anthropic
import cv2

from . import segment, ocr
from .env import load_env
from .prompts import load_field_schema


def run(image_path: Path, out_csv: Path, columns_dir: Path | None = None) -> None:
    load_env()
    page_bgr = cv2.imread(str(image_path))
    if page_bgr is None:
        raise FileNotFoundError(f"画像を読み込めませんでした: {image_path}")

    columns = segment.segment_page(page_bgr)
    print(f"[segment] {len(columns)} 列を検出しました")

    if columns_dir:
        columns_dir.mkdir(parents=True, exist_ok=True)
        for i, col_img in enumerate(columns):
            cv2.imwrite(str(columns_dir / f"col_{i:02d}.png"), col_img)

    client = anthropic.Anthropic()  # .env または ANTHROPIC_API_KEY 環境変数
    field_keys = [f["key"] for f in load_field_schema()]

    rows = []
    for i, col_img in enumerate(columns):
        print(f"[ocr] 列 {i} を処理中...")
        result = ocr.transcribe_column(client, col_img, column_index=i)
        if result.error:
            print(f"  ! 列 {i} でエラー: {result.error}")
            rows.append({"column_index": i, "error": result.error})
            continue

        row = {"column_index": i, **{k: result.data.get(k, "") for k in field_keys}}
        low_conf = [k for k, v in row.items() if isinstance(v, str) and v.endswith("?")]
        if low_conf:
            print(f"  ! 列 {i}: 信頼度が低い項目 -> {low_conf}")
        rows.append(row)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["column_index", *field_keys, "error"]
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] {out_csv} に書き出しました")


def main():
    parser = argparse.ArgumentParser(description="競馬名簿OCRパイプライン")
    parser.add_argument("--image", type=Path, required=True, help="見開きの片ページ画像")
    parser.add_argument("--out", type=Path, required=True, help="出力CSVパス")
    parser.add_argument(
        "--save-columns", type=Path, default=None,
        help="切り出した列画像を保存するディレクトリ（デバッグ用、省略可）",
    )
    args = parser.parse_args()
    run(args.image, args.out, args.save_columns)


if __name__ == "__main__":
    main()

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

from . import segment, ocr, normalize
from .env import load_env
from .prompts import build_cell_layout, load_field_schema


def run(
    image_path: Path,
    out_csv: Path,
    columns_dir: Path | None = None,
    page: str = "single",
    header_band: tuple[float, float] = (0.09, 0.15),
    mode: str = "cells",
    skip_columns: set[int] | None = None,
    use_batch: bool = True,
) -> None:
    load_env()
    skip_columns = skip_columns or set()
    page_bgr = cv2.imread(str(image_path))
    if page_bgr is None:
        raise FileNotFoundError(f"画像を読み込めませんでした: {image_path}")

    if page in ("right", "left"):
        right, left = segment.split_spread(page_bgr)
        page_bgr = right if page == "right" else left
        print(f"[split] 見開きから{('右' if page == 'right' else '左')}ページを切り出しました")

    columns = segment.segment_page(page_bgr, header_band_frac=header_band)
    print(f"[segment] {len(columns)} 列を検出しました")

    cell_grid = None
    if mode == "cells":
        n_cells = len(build_cell_layout())
        cell_grid = segment.build_row_grid(
            columns, n_cells, header_band_frac=header_band
        )
        print(f"[grid] 罫線 {n_cells + 1} 本 × {len(columns)} 列の行グリッドを構築しました")

    if columns_dir:
        columns_dir.mkdir(parents=True, exist_ok=True)
        for i, col_img in enumerate(columns):
            cv2.imwrite(str(columns_dir / f"col_{i:02d}.png"), col_img)
            if cell_grid:
                layout = build_cell_layout()
                for j, cell in enumerate(segment.crop_cells(col_img, cell_grid[i])):
                    cv2.imwrite(str(columns_dir / f"col_{i:02d}_cell_{j:02d}.png"), cell)
                    lines = segment.split_cell_lines(
                        cell, max_lines=layout[j]["max_lines"]
                    )
                    for k, line in enumerate(lines):
                        cv2.imwrite(
                            str(columns_dir / f"col_{i:02d}_cell_{j:02d}_line_{k}.png"),
                            line,
                        )

    client = anthropic.Anthropic()  # .env または ANTHROPIC_API_KEY 環境変数
    field_keys = [f["key"] for f in load_field_schema()]

    total_in, total_out = 0, 0
    total_cache_write, total_cache_read = 0, 0
    n_ocr_calls = 0

    active = [i for i in range(len(columns)) if i not in skip_columns]
    for i in sorted(s for s in skip_columns if s < len(columns)):
        print(f"[ocr] 列 {i} はスキップ指定のため飛ばします")

    # OCR: 結果を列番号で引けるようにまとめて取得（batch は順不同で返るため）。
    # §3.3（列1つ=独立リクエスト・履歴なし）は sync/batch とも維持している。
    results_by_i: dict[int, ocr.ColumnOcrResult] = {}
    if mode == "cells":
        layout = build_cell_layout()
        col_lines: dict[int, list] = {}
        for i in active:
            cells = segment.crop_cells(columns[i], cell_grid[i])
            cell_lines = []
            for c, cl in zip(cells, layout):
                if cl.get("exclude"):
                    # データセット除外欄は送信も出力もしない（fields.yaml の
                    # exclude ヘッダ / §3.18）。位置を保つため空リストを置く。
                    cell_lines.append([])
                    continue
                lines = segment.split_cell_lines(c, max_lines=cl["max_lines"])
                if cl.get("whole_cell"):
                    # 母ノ父母だけは行分割せずセル全体1枚を渡す（合流問題対策。
                    # fields.yaml の whole_cell / §3.5）。空セル（行帯なし）は
                    # 従来どおり空リスト、非空ならセル全体1枚（／はモデルが入れる）。
                    cell_lines.append([c] if lines else [])
                else:
                    cell_lines.append(lines)
            col_lines[i] = cell_lines
        if use_batch:
            print(f"[ocr] {len(active)} 列を複数列まとめ＋Message Batches API で"
                  "処理します（system 償却×50%引き・完了までポーリング。§3.3/§4-0）...")
            batch_res = ocr.transcribe_columns_batch(
                client, [(str(i), col_lines[i]) for i in active])
            results_by_i = {i: batch_res[str(i)] for i in active}
        else:
            for i in active:
                print(f"[ocr] 列 {i} を処理中...")
                results_by_i[i] = ocr.transcribe_column_cells(
                    client, col_lines[i], column_index=i)
    else:
        for i in active:
            print(f"[ocr] 列 {i} を処理中...")
            results_by_i[i] = ocr.transcribe_column(client, columns[i], column_index=i)

    rows = []
    for i in active:
        result = results_by_i[i]
        if result.error:
            print(f"  ! 列 {i} でエラー: {result.error}")
            rows.append({"column_index": i, "error": result.error})
            continue
        total_in += result.input_tokens
        total_out += result.output_tokens
        total_cache_write += result.cache_write_tokens
        total_cache_read += result.cache_read_tokens
        n_ocr_calls += 1
        print(
            f"  列 {i}: in={result.input_tokens} out={result.output_tokens} "
            f"cache(w/r)={result.cache_write_tokens}/{result.cache_read_tokens} tokens"
        )

        # (1) データ更新正規化を出力段で適用（翻刻に残さず潰す。src/normalize.py）:
        #   - 小書きカナ→大書き（全欄・原本に無い字種で1:1・100%誤り。§3.12）
        #   - 種類トークンの閉語彙スナップ（血統3欄・字形類似で一意到達する
        #     明白な誤読のみ。例 内祥→内洋。§3.17 追補）
        row = {"column_index": i,
               **{k: normalize.normalize_cell(result.data.get(k, ""), k)
                  for k in field_keys}}
        low_conf = [k for k, v in row.items() if isinstance(v, str) and v.endswith("?")]
        if low_conf:
            print(f"  ! 列 {i}: 信頼度が低い項目 -> {low_conf}")
        if result.warnings:
            # 寛容パースの注記（該当項目は「／」の位置・数が保証されない）。
            # error 列に残してレビュー・検証に引き継ぐ。
            print(f"  ! 列 {i}: 警告 -> {result.warnings}")
            row["error"] = "warning: " + "; ".join(result.warnings)
        rows.append(row)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["column_index", *field_keys, "error"]
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    # モデル別単価（input, output $/MTok）。ocr.MODEL の切り替え（A/B実験の
    # 環境変数上書き含む）に追従する。以前は sonnet-4-6 の単価が直書きで、
    # opus-4-8 のA/B実行時に実コストの約6割で表示されていた（2026-07-17 修正）。
    # prompt caching の単価は書き込み1.25倍・読み出し0.1倍（ocr._cached_system）。
    # input_tokens はキャッシュ分を含まないので、3つを別々に積む。
    _prices = {
        "claude-sonnet-4-6": (3.0, 15.0),
        "claude-sonnet-5": (3.0, 15.0),
        "claude-opus-4-8": (5.0, 25.0),
    }
    if ocr.MODEL not in _prices:
        print(f"  ! 未知のモデル {ocr.MODEL}: コスト表示は opus-4-8 単価で概算")
    price_in, price_out = _prices.get(ocr.MODEL, (5.0, 25.0))
    # Message Batches API は全トークン50%引き（§4-0）。キャッシュの単価倍率
    # （write 1.25倍・read 0.1倍）と乗算で効くので、通常計算に 0.5 を掛ける。
    batch_factor = 0.5 if use_batch else 1.0
    cost_usd = batch_factor * (
        total_in * price_in / 1e6
        + total_cache_write * price_in * 1.25 / 1e6
        + total_cache_read * price_in * 0.1 / 1e6
        + total_out * price_out / 1e6
    )
    print(
        f"[usage] input={total_in} cache_write={total_cache_write} "
        f"cache_read={total_cache_read} output={total_out} tokens, "
        f"約 ${cost_usd:.4f}{'（batch 50%引き適用）' if use_batch else ''}"
    )
    if mode == "cells" and n_ocr_calls >= 2 and not total_cache_read:
        # system は全列で同一なので、2列以上OCRしたなら cache_read は必ず
        # 正になる（1列目が書き込み→以降が読み出し、またはキャッシュが既に
        # 温まっていて全列が読み出し）。read が0のままなら不発。
        #
        # 判定に cache_write を使わないこと: 最小長割れでキャッシュが完全に
        # 不発になったときは **write も read も両方0** になるため、
        # 「write があるのに read がない」という条件では検知できない。
        # 課金だけが約1.9倍に戻り出力は変わらないので、他に兆候はない。
        #
        # batch は意図的に prompt caching を使わない（並行処理で重複書き込みに
        # なり逆に高くつくため cache_control を外している。ocr.transcribe_columns_batch
        # のコメント参照）。よって cache_read=0 は正常＝警告は sync 経路に限定する。
        if not use_batch:
            print(
                "[warn] prompt caching が効いていません（cache_read=0）。"
                "system が最小長2048トークンを割った可能性があります。"
                "src/ocr.py の _cached_system を参照してください。"
            )
    print(f"[done] {out_csv} に書き出しました")


def main():
    parser = argparse.ArgumentParser(description="競馬名簿OCRパイプライン")
    parser.add_argument("--image", type=Path, required=True, help="見開きの片ページ画像")
    parser.add_argument("--out", type=Path, required=True, help="出力CSVパス")
    parser.add_argument(
        "--save-columns", type=Path, default=None,
        help="切り出した列画像を保存するディレクトリ（デバッグ用、省略可）",
    )
    parser.add_argument(
        "--page", choices=["single", "right", "left"], default="single",
        help="single=片ページ画像をそのまま処理 / right・left=見開き画像から該当ページを切り出して処理",
    )
    parser.add_argument(
        "--header-band", type=str, default="0.09,0.15",
        help="見出し行（馬名）の帯の位置（ページ高さに対する割合、例: 0.14,0.22）",
    )
    parser.add_argument(
        "--mode", choices=["cells", "column"], default="cells",
        help="cells=罫線でセルに機械分割してから読む（推奨） / column=列画像1枚を渡す旧方式",
    )
    parser.add_argument(
        "--skip-columns", type=str, default="",
        help="APIに送らない列番号（カンマ区切り。例: 凡例列を飛ばすなら 0）",
    )
    parser.add_argument(
        "--no-batch", action="store_true",
        help="Message Batches API を使わず列ごとの同期呼び出しにする"
             "（既定は batch=全トークン50%%引き。cells モードのみ有効）",
    )
    args = parser.parse_args()
    band = tuple(float(v) for v in args.header_band.split(","))
    skips = {int(v) for v in args.skip_columns.split(",") if v.strip() != ""}
    run(
        args.image, args.out, args.save_columns,
        page=args.page, header_band=band, mode=args.mode, skip_columns=skips,
        use_batch=not args.no_batch,
    )


if __name__ == "__main__":
    main()

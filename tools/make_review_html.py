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
    - 修正結果はブラウザの localStorage に自動保存し、
      「修正版CSV」（正解データとしてそのまま保存できる同スキーマのCSV）と
      「差分CSV」（誤読パターン収集用の ocr_value / corrected_value 対）を
      ダウンロードできる。値の自動修正はここでも行わない（§3.4）。
      修正はすべて人間の入力による。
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
from src.prompts import build_cell_layout  # noqa: E402
from tools import validate_csv as vcsv  # noqa: E402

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


def build_review_data(
    rows: list[dict],
    layout: list[dict],
    flag_index: dict[tuple[str, str], list[str]],
    flagged_only: bool = False,
) -> list[dict]:
    """
    CSVの行（現行キー）とフラグを、HTML描画用の列ごとの構造にまとめる。

    cell_pos はセル画像リスト（crop_cells の結果）への添字。
    --flagged-only ではフラグ付きセルだけを残し、フラグが1つもない列は
    セクションごと落とす（軽量レビュー用）。
    """
    data = []
    for row in rows:
        idx = str(row.get("column_index", ""))
        cells = []
        for j, cell_def in enumerate(layout):
            field = cell_def["keys"][0]
            reasons = flag_index.get((idx, field), [])
            if flagged_only and not reasons:
                continue
            cells.append({
                "cell_pos": j,
                "field": field,
                "label": cell_def["label"],
                "max_lines": cell_def.get("max_lines"),
                "ocr": row.get(field, "") or "",
                "reasons": reasons,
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
<title>__TITLE__</title>
<style>
  body { font-family: "Hiragino Sans", "Yu Gothic", Meiryo, sans-serif;
         margin: 0; background: #f5f5f2; color: #222; }
  header { position: sticky; top: 0; z-index: 10; background: #fff;
           border-bottom: 2px solid #ccc; padding: 10px 16px; }
  header h1 { font-size: 16px; margin: 0 0 6px; }
  #progress { font-size: 13px; color: #555; margin-right: 12px; }
  button { font-size: 13px; padding: 4px 10px; margin-right: 6px;
           cursor: pointer; }
  .help { font-size: 12px; color: #777; margin: 4px 0 0; }
  section.col { background: #fff; margin: 14px 16px; padding: 10px 14px;
                border: 1px solid #ddd; border-radius: 6px; }
  section.col h2 { font-size: 15px; margin: 2px 0 8px;
                   border-bottom: 1px solid #eee; padding-bottom: 4px; }
  .cellrow { display: flex; align-items: flex-start; gap: 12px;
             padding: 6px 4px; border-bottom: 1px dashed #eee; }
  .cellrow.flagged { background: #fdecec; }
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
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <span id="progress"></span>
  <button id="dl-corrected">修正版CSVをダウンロード</button>
  <button id="dl-diff">差分CSVをダウンロード</button>
  <button id="reset">修正をリセット</button>
  <p class="help">入力欄の値は自動的にブラウザ（localStorage）に保存されます。
  枠色の数字はセル内の行の読み順（右→左）です。「／」は物理行の区切りとして
  維持してください。値の確信が持てない場合は原本画像と見比べてください。</p>
</header>
__SECTIONS__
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

function updateProgress() {
  document.getElementById("progress").textContent =
    "修正済み " + countModified() + " セル ／ フラグ " + FLAG_TOTAL + " 件";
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
updateProgress();
</script>
</body>
</html>
"""


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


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
            img = (
                f'<img src="{cell["img_uri"]}" alt="{_esc(cell["label"])}">'
                if cell["img_uri"] else "（画像なし）"
            )
            cell_html.append(
                f'<div class="cellrow{" flagged" if cell["reasons"] else ""}">'
                f'<div class="label">{_esc(cell["label"])}<br>'
                f'<span class="key">{_esc(cell["field"])}</span></div>'
                f'<div class="imgwrap">{img}</div>'
                f'<div class="vals">'
                f'<div class="ocrval"><b>OCR:</b> {_esc(cell["ocr"])}</div>'
                f'<input class="fix" data-col="{_esc(idx)}" '
                f'data-field="{_esc(cell["field"])}" '
                f'data-ocr="{_esc(cell["ocr"])}" value="{_esc(cell["ocr"])}">'
                f'<div class="badges">{badges}</div>'
                f'</div></div>'
            )
        sections.append(
            f'<section class="col"><h2>列 {_esc(idx)}: '
            f'{_esc(col["uma_mei"])}</h2>{"".join(cell_html)}</section>'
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


def run(
    image_path: Path,
    csv_path: Path,
    out_path: Path,
    page: str = "single",
    header_band: tuple[float, float] = (0.09, 0.15),
    skip_columns: set[int] | None = None,
    flagged_only: bool = False,
) -> dict:
    """HTMLを生成して書き出す。統計（列数・セル数・フラグ数）を返す。"""
    skip_columns = skip_columns or set()

    rows = vcsv.load_ocr_csv(csv_path)
    rows = [r for r in rows
            if str(r.get("column_index", "")) not in {str(s) for s in skip_columns}]
    rules = vcsv.load_rules()
    flags = vcsv.validate_rows(rows, rules)
    flag_index = build_flag_index(flags)

    page_bgr = cv2.imread(str(image_path))
    if page_bgr is None:
        raise FileNotFoundError(f"画像を読み込めませんでした: {image_path}")
    if page in ("right", "left"):
        right, left = segment.split_spread(page_bgr)
        page_bgr = right if page == "right" else left
    columns = segment.segment_page(page_bgr, header_band_frac=header_band)

    layout = build_cell_layout()
    cell_grid = segment.build_row_grid(columns, len(layout))

    data = build_review_data(rows, layout, flag_index, flagged_only=flagged_only)
    attach_images(data, columns, cell_grid, layout)

    header = list(rows[0].keys()) if rows else ["column_index"]
    html_text = render_html(
        data, csv_name=csv_path.name, header=header, rows=rows,
        flag_total=len(flags), flagged_only=flagged_only,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")

    n_cells = sum(len(c["cells"]) for c in data)
    print(f"[review] 列 {len(data)} / セル {n_cells} / フラグ {len(flags)} 件"
          f" -> {out_path}（{out_path.stat().st_size / 1e6:.1f} MB）")
    return {"columns": len(data), "cells": n_cells, "flags": len(flags)}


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
                        help="フラグ付きセルの行だけを含める（軽量レビュー用）")
    args = parser.parse_args()

    band = tuple(float(v) for v in args.header_band.split(","))
    skips = {int(v) for v in args.skip_columns.split(",") if v.strip() != ""}
    run(args.image, args.csv, args.out, page=args.page, header_band=band,
        skip_columns=skips, flagged_only=args.flagged_only)


if __name__ == "__main__":
    main()

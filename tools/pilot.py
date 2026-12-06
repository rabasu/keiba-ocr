"""
pilot.py — 3巻実証（docs/pilot_3vol_design.md）の実行CLI。

  python -m tools.pilot fetch                 # 画像を samples/ に取得（既存はスキップ）
  python -m tools.pilot layout [--write]      # 巻の型（セル高さの並び）を測る → volumes.yaml
  python -m tools.pilot read-b [--vol s07s]   # 読み手B（NDLOCR-Lite）で読む → output/pilot/B/
  python -m tools.pilot read-b --repost       # 読み直さず後処理だけ掛け直す
  python -m tools.pilot read-a [--vol s07s]   # 読み手A（Claude）で読む → output/pilot/A/（要 APIキー）
  python -m tools.pilot read-a --vol s07s --page 122_right --force   # 1ページだけ読み直す
  python -m tools.pilot run                   # 取り込み→対応付け→確定判定→評価・報告
  python -m tools.pilot report                # 報告だけ再表示

読み取り結果はページごとのCSV（列ごとに1行・全巻共通の項目 src.volumes.ALL_FIELDS）。
取り込み以降は SQLite 1ファイル（output/pilot/pilot.sqlite）にまとめる。
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.volumes import ALL_FIELDS, Volume, load_volumes  # noqa: E402

SAMPLES = REPO / "samples"
OUT = REPO / "output" / "pilot"


def page_csv(reader: str, vol: Volume, koma: int, side: str) -> Path:
    return OUT / reader / f"{vol.vid}_{koma:04d}_{side}.csv"


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["column_index"] + ALL_FIELDS
    extra = [k for k in (rows[0].keys() if rows else []) if k not in keys]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys + extra)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys + extra})


def _select(vol_arg: str | None) -> list[Volume]:
    vols = load_volumes()
    return [vols[v] for v in vol_arg.split(",")] if vol_arg else list(vols.values())


def cmd_fetch(args) -> None:
    from tools.fetch_iiif import fetch_koma, output_path
    for vol in _select(args.vol):
        for koma in range(vol.koma[0], vol.koma[1] + 1):
            dest = output_path(SAMPLES, vol.pid, koma)
            if dest.exists():
                continue
            fetch_koma(vol.pid, koma, dest)
            print(f"[fetch] {dest.name}")
            time.sleep(1.0)


def _load_page(vol: Volume, koma: int, side: str):
    import cv2
    from src.segment import split_spread
    img = cv2.imread(str(SAMPLES / vol.image_name(koma)))
    if img is None:
        raise FileNotFoundError(f"{vol.image_name(koma)} が samples/ にありません（pilot fetch）")
    right, left = split_spread(img)
    return right if side == "right" else left


LAYOUT_AGREE_PX = 6        # 型の各セル高さに「揃っている」とみなすページ間の差
LAYOUT_EDGE_AGREE_PX = 20  # 最初（馬名）と最後（倶楽部）のセル: 上枠・下枠の位置が揺れる
                           # （実測 ±15px）。当てはめでも端の罫線は広く探す
LAYOUT_AGREE_FRAC = 0.6    # 揃っているページがこの割合以上なら型として書いてよい


def cmd_layout(args) -> None:
    """巻ごとに全ページのセル高さを測り、ページ間の多数が揃う並びを型として示す。

    測るのは各ページを独立に検出する従来の build_row_grid。壊れたページが混じっても、
    セルごとの中央値と「中央値から±6px以内のページ数」を見れば、型が多数のページの
    合意か分かる。全セルで6割以上のページが揃ったときだけ --write で書き込む。
    """
    import numpy as np
    from src import segment
    from src.volumes import cell_layout
    for vol in _select(args.vol):
        n = len(cell_layout(vol))
        rows = []
        for koma, side in vol.pages():
            try:
                page = _load_page(vol, koma, side)
                cols = segment.segment_page(page, header_band_frac=vol.header_band)
                keep = segment.select_table_columns(cols, n)
                cols = [cols[i] for i in keep]
                g = np.array(segment.build_row_grid(cols, n, header_band_frac=vol.header_band))
            except Exception as e:  # noqa: BLE001 — 測れないページは飛ばして報告
                print(f"  {koma} {side}: 測れない（{type(e).__name__}）")
                continue
            hts = np.diff(np.median(g, axis=0))
            rows.append(hts)
            print(f"  {koma} {side:5s} " + " ".join(f"{x:4.0f}" for x in hts))
        if not rows:
            print(f"[layout] {vol.vid}: 測れたページがありません")
            continue
        arr = np.array(rows)
        med = np.median(arr, axis=0)
        tol = np.full(n, float(LAYOUT_AGREE_PX))
        tol[0] = tol[-1] = LAYOUT_EDGE_AGREE_PX
        agree = (np.abs(arr - med) <= tol).sum(axis=0)
        print(f"  中央値     " + " ".join(f"{x:4.0f}" for x in med))
        print(f"  揃った頁数 " + " ".join(f"{x:4d}" for x in agree) + f"  （/{len(rows)}）")
        ok = bool(np.all(agree >= LAYOUT_AGREE_FRAC * len(rows)))
        heights = [round(float(x)) for x in med]
        print(f"[layout] {vol.vid}: row_heights: {heights}"
              + ("" if ok else "  ※揃っていないセルがある。画像を目視してから決めること"))
        if args.write:
            if not ok:
                print(f"[layout] {vol.vid}: 揃っていないので書き込まない")
                continue
            _write_row_heights(vol.vid, heights)
            print(f"[layout] {vol.vid}: volumes.yaml に書き込んだ")


def _write_row_heights(vid: str, heights: list[int]) -> None:
    """volumes.yaml の該当巻の row_heights 行を置き換える（無ければ layout 行の後に足す）。
    コメントを残すため YAML を書き直さず、行単位で編集する。"""
    from src.volumes import VOLUMES_YAML
    lines = VOLUMES_YAML.read_text(encoding="utf-8").splitlines()
    start = lines.index(f"  {vid}:")
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].strip() and not lines[i].startswith("    ")), len(lines))
    new = f"    row_heights: {heights}"
    for i in range(start, end):
        if lines[i].startswith("    row_heights:"):
            lines[i] = new
            break
    else:
        at = next(i for i in range(start, end) if lines[i].startswith("    layout:"))
        lines.insert(at + 1, new)
    VOLUMES_YAML.write_text("\n".join(lines) + "\n", encoding="utf-8")


ALIGN_MIN_FRAC = 0.6


def alignment_warning(rows: list[dict]) -> str:
    """セルがずれていないかの点検。欄の形がはっきりした3項目（性・登録区分・体高）が
    その欄らしい値になっている列の割合を見る。誤読でも6割を割ることはまず無いが、
    行の区切りが1つずれると全列で外れる（昭和7春の8ページで実際に起きた）。"""
    import re
    if not rows:
        return ""
    checks = {
        "性": lambda r: r.get("sei") in ("牡", "牝", "騸"),
        "登録区分": lambda r: bool(re.search(r"[春秋]", r.get("kubun_touroku", ""))),
        "体高": lambda r: bool(re.match(r"一、", r.get("taikou", ""))) or not r.get("taikou"),
    }
    bad = [name for name, ok in checks.items()
           if sum(ok(r) for r in rows) < ALIGN_MIN_FRAC * len(rows)]
    return f"セルのずれの疑い（{'・'.join(bad)} が欄らしくない）" if bad else ""


def cmd_read_b(args) -> None:
    if args.repost:
        return _repost_b(args)
    from src.reader_ndl import LineDetector, ParseqReader, read_page
    reader = ParseqReader(rec30=args.rec30, squeeze=args.squeeze)
    detector = None if args.no_detect else LineDetector()
    bdir = f"B_{args.tag}" if args.tag else "B"
    for vol in _select(args.vol):
        for koma, side in vol.pages():
            out = page_csv(bdir, vol, koma, side)
            if out.exists() and not args.force:
                continue
            t = time.time()
            rows = read_page(reader, _load_page(vol, koma, side), vol, detector)
            write_rows(out, rows)
            warn = alignment_warning(rows)
            print(f"[B] {out.name}: {len(rows)}列 {time.time() - t:.0f}秒"
                  + (f"  ※{warn}" if warn else ""), flush=True)


def _repost_b(args) -> None:
    """読み直さずに、既存のB出力へ後処理（罫線の「一」落とし等）だけ掛け直す（冪等）。"""
    from src.reader_ndl import clean_row
    for vol in _select(args.vol):
        for koma, side in vol.pages():
            path = page_csv("B", vol, koma, side)
            if not path.exists():
                continue
            with open(path, encoding="utf-8") as f:
                rows = [clean_row(r) for r in csv.DictReader(f)]
            write_rows(path, rows)
            print(f"[B] 後処理 {path.name}")


def cmd_read_a(args) -> None:
    """巻ごとに、未読のページをまとめて1回のバッチで読む（Batch API・半額）。"""
    from src.reader_claude import read_pages_claude
    total = 0.0
    for vol in _select(args.vol):
        only = {x.strip() for x in (args.page or "").split(",") if x.strip()}
        todo = [(k, s) for k, s in vol.pages()
                if (not only or f"{k}_{s}" in only)
                and (args.force or not page_csv("A", vol, k, s).exists())]
        if not todo:
            continue
        print(f"[A] {vol.vid}: {len(todo)}ページをバッチ投入（完了まで数分〜1時間）", flush=True)
        pages = [(f"{k}_{s}", _load_page(vol, k, s)) for k, s in todo]
        rows_by_key, cost = read_pages_claude(pages, vol, model=args.model)
        for (k, s) in todo:
            write_rows(page_csv("A", vol, k, s), rows_by_key[f"{k}_{s}"])
        total += cost
        print(f"[A] {vol.vid}: 完了 推定 ${cost:.2f}", flush=True)
    print(f"[A] 合計 推定 ${total:.2f}")


def cmd_run(args) -> None:
    from src.entity import pipeline as ep
    db = OUT / "pilot.sqlite"
    report = ep.run_all(db, OUT, load_volumes(), REPO / "samples",
                        reader_dirs={"B": args.b} if args.b else None)
    (OUT / "report.md").write_text(report, encoding="utf-8")
    print(report)


def cmd_report(args) -> None:
    print((OUT / "report.md").read_text(encoding="utf-8"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "layout", "read-b", "read-a"):
        sp = sub.add_parser(name)
        sp.add_argument("--vol", help="巻ID（カンマ区切り。既定は全巻）")
        sp.add_argument("--force", action="store_true", help="既存の出力も読み直す")
        if name == "layout":
            sp.add_argument("--write", action="store_true",
                            help="揃っていれば volumes.yaml の row_heights に書き込む")
        if name == "read-b":
            sp.add_argument("--rec30", help="30字モデルの差し替え（追加学習した .onnx）")
            sp.add_argument("--squeeze", action="store_true",
                            help="字間の空白を詰めてから読む（そう学習したモデルと組で使う）")
            sp.add_argument("--tag", help="出力を B_<tag> に書く（公開モデルの B と並べて比べる）")
            sp.add_argument("--no-detect", action="store_true",
                            help="母ノ父母で行検出（DEIM）を併用しない（以前の読み方）")
            sp.add_argument("--repost", action="store_true",
                            help="読み直さず既存の出力に後処理だけ掛け直す")
        if name == "read-a":
            sp.add_argument("--model", default="claude-opus-5-5")
            sp.add_argument("--page", help="読むページを絞る（例: 122_right。カンマ区切り）")
    rp = sub.add_parser("run")
    rp.add_argument("--b", help="読み手Bとして使う出力フォルダ（例: B_ft）。既定は B")
    sub.add_parser("report")
    args = p.parse_args()
    {"fetch": cmd_fetch, "layout": cmd_layout, "read-b": cmd_read_b, "read-a": cmd_read_a,
     "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()

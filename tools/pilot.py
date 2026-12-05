"""
pilot.py — 3巻実証（docs/pilot_3vol_design.md）の実行CLI。

  python -m tools.pilot fetch                 # 画像を samples/ に取得（既存はスキップ）
  python -m tools.pilot read-b [--vol s07s]   # 読み手B（NDLOCR-Lite）で読む → output/pilot/B/
  python -m tools.pilot read-b --repost       # 読み直さず後処理だけ掛け直す
  python -m tools.pilot read-a [--vol s07s]   # 読み手A（Claude）で読む → output/pilot/A/（要 APIキー）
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


def cmd_read_b(args) -> None:
    if args.repost:
        return _repost_b(args)
    from src.reader_ndl import ParseqReader, read_page
    reader = ParseqReader()
    for vol in _select(args.vol):
        for koma, side in vol.pages():
            out = page_csv("B", vol, koma, side)
            if out.exists() and not args.force:
                continue
            t = time.time()
            rows = read_page(reader, _load_page(vol, koma, side), vol)
            write_rows(out, rows)
            print(f"[B] {out.name}: {len(rows)}列 {time.time() - t:.0f}秒", flush=True)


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
        todo = [(k, s) for k, s in vol.pages()
                if args.force or not page_csv("A", vol, k, s).exists()]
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
    report = ep.run_all(db, OUT, load_volumes(), REPO / "samples")
    (OUT / "report.md").write_text(report, encoding="utf-8")
    print(report)


def cmd_report(args) -> None:
    print((OUT / "report.md").read_text(encoding="utf-8"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "read-b", "read-a"):
        sp = sub.add_parser(name)
        sp.add_argument("--vol", help="巻ID（カンマ区切り。既定は全巻）")
        sp.add_argument("--force", action="store_true", help="既存の出力も読み直す")
        if name == "read-b":
            sp.add_argument("--repost", action="store_true",
                            help="読み直さず既存の出力に後処理だけ掛け直す")
        if name == "read-a":
            sp.add_argument("--model", default="claude-opus-5-5")
    sub.add_parser("run")
    sub.add_parser("report")
    args = p.parse_args()
    {"fetch": cmd_fetch, "read-b": cmd_read_b, "read-a": cmd_read_a,
     "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()

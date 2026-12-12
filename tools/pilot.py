"""
pilot.py — 3巻実証（docs/pilot_3vol_design.md）の実行CLI。

  python -m tools.pilot fetch                 # 画像を samples/ に取得（既存はスキップ）
  python -m tools.pilot layout [--write]      # 巻の型（セル高さの並び）を測る → volumes.yaml
  python -m tools.pilot read-b [--vol s07s]   # 読み手B（NDLOCR-Lite）で読む → reads/pilot/B/
  python -m tools.pilot read-b --repost       # 読み直さず後処理だけ掛け直す
  python -m tools.pilot read-a [--vol s07s]   # 読み手A（Claude）で読む → reads/pilot/A/（要 APIキー）
  python -m tools.pilot read-a --vol s07s --page 122_right --force   # 1ページだけ読み直す
  （read-a は2段: 全欄を opus で読み、母ノ父母だけ fable で読み直して置き換える）
  python -m tools.pilot read-a --fubo-only    # 既存の A の母ノ父母だけ今の手順で読み直す
  python -m tools.pilot read-a --fields haha_no_fubo --tag fubo_up3 --upscale 3   # 欄を絞った条件実験
  python -m tools.pilot eval-a --tags fubo_up3       # 条件実験の出力を正解と比べる（基準 A_fubo_base）
  python -m tools.pilot fubo-exp                     # 母ノ父母の条件実験の全条件を同時に投入→比較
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
OUT = REPO / "output" / "pilot"          # 作り直せる中間物・報告（gitignore）
READS = REPO / "reads" / "pilot"         # 読み手の読み（git に入れる）
DATA = REPO / "data"                     # 完成する馬データ（git に入れる）


def reader_path(reader: str) -> Path:
    """読み手の出力フォルダ（reads/pilot。無ければ前の置き場所 output/pilot も見る）。"""
    from src.entity.pipeline import reader_dir
    return reader_dir(REPO, reader)


def page_csv(reader: str, vol: Volume, koma: int, side: str) -> Path:
    return reader_path(reader) / f"{vol.vid}_{koma:04d}_{side}.csv"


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
    """巻を選ぶ。既定は別の所蔵（copy_of のある巻）を除いた全巻。別の所蔵は ID で指定する。"""
    if vol_arg:
        vols = load_volumes(include_copies=True)
        return [vols[v] for v in vol_arg.split(",")]
    return list(load_volumes().values())


def cmd_fetch(args) -> None:
    from tools.fetch_iiif import fetch_koma, output_path
    for vol in _select(args.vol):
        if vol.personal:
            print(f"[fetch] {vol.vid}: 個人送信資料は取得しません（画像は手元で samples/ に置く）")
            continue
        for koma in range(vol.koma[0], vol.koma[1] + 1):
            dest = output_path(SAMPLES, vol.pid, koma)
            if dest.exists():
                continue
            fetch_koma(vol.pid, koma, dest)
            print(f"[fetch] {dest.name}")
            time.sleep(1.0)


def _load_page(vol: Volume, koma: int, side: str):
    import cv2
    from src.segment import split_spread, split_spread_gutter
    img = cv2.imread(str(SAMPLES / vol.image_name(koma)))
    if img is None:
        hint = "手元の画像を置く" if vol.personal else "pilot fetch"
        raise FileNotFoundError(f"{vol.image_name(koma)} が samples/ にありません（{hint}）")
    if vol.crop:
        y0, y1, x0, x1 = vol.crop
        img = img[y0:y1, x0:x1]
    right, left = (split_spread_gutter if vol.split == "gutter" else split_spread)(img)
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
    _write_vol_key(vid, "row_heights", str(heights))


def _write_vol_key(vid: str, key: str, value: str, path: Path | None = None) -> None:
    """volumes.yaml の該当巻の key 行を置き換える（無ければ layout 行の後に足す）。
    コメントを残すため YAML を書き直さず、行単位で編集する。"""
    from src.volumes import VOLUMES_YAML
    path = path or VOLUMES_YAML
    lines = path.read_text(encoding="utf-8").splitlines()
    start = lines.index(f"  {vid}:")
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].strip() and not lines[i].startswith("    ")), len(lines))
    new = f"    {key}: {value}"
    for i in range(start, end):
        if lines[i].startswith(f"    {key}:"):
            lines[i] = new
            break
    else:
        at = next(i for i in range(start, end) if lines[i].startswith("    layout:"))
        lines.insert(at + 1, new)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_import_pdf(args) -> None:
    """個人送信資料のPDFから元の画像を取り出して samples/ に置く（git に入れない）。"""
    from tools import pilot_setup as ps
    pid = args.pid
    if args.vol:
        pid = load_volumes(include_copies=True)[args.vol].pid
    if not pid:
        sys.exit("--vol か --pid を指定してください")
    ps.import_pdf(Path(args.pdf), pid, args.first_koma, args.pages, args.force)


def cmd_new_vol(args) -> None:
    """volumes.yaml に巻の雛形を足す。"""
    from tools import pilot_setup as ps
    a, _, b = args.koma.partition("-")
    hb = tuple(float(x) for x in args.header_band.split(","))
    vid, stub = ps.volume_stub(args.year, args.season, args.pid, (int(a), int(b or a)),
                               args.personal, args.layout, hb, args.vid)
    print(stub)
    if args.write:
        ps.add_volume(stub, vid)
        print(f"[new-vol] volumes.yaml に {vid} を足した。凡例を読んで layout・header_band を確かめること")


def cmd_page_setup(args) -> None:
    """1コマの紙の範囲・綴じ目・列の間隔を測り、確かめるための重ね描き画像を出す。"""
    import json as _json
    from tools import pilot_setup as ps
    vol = load_volumes(include_copies=True)[args.vol]
    crop = tuple(int(x) for x in args.crop.split(",")) if args.crop else None
    kom = [int(k) for k in args.koma.split(",")] if args.koma else [vol.koma[0]]
    results = [ps.page_setup(vol, k, crop) for k in kom]
    for r in results:
        print(_json.dumps(r, ensure_ascii=False))
    scales = [r["glyph_scale"] for r in results if r.get("glyph_scale")]
    g = sorted(scales)[len(scales) // 2] if scales else None
    if args.scale_from and results[0].get("scale_vs_public"):
        ref = load_volumes(include_copies=True)[args.scale_from]
        ratio = results[0]["pitch"] / ps.page_setup(ref, ref.koma[0])["pitch"]
        print(f"[page-setup] {args.scale_from} の型を {ratio:.3f} 倍: "
              f"row_heights: {ps.scaled_row_heights(ref.row_heights, ratio)}")
    print(f"[page-setup] 重ね描き: {', '.join(r['preview'] for r in results)}"
          "（緑＝紙の範囲、青＝綴じ目、赤＝列、橙＝見出し帯）")
    if args.write:
        if vol.personal or crop:
            _write_vol_key(vol.vid, "crop", str(results[0]["crop"]))
        if g is not None:
            _write_vol_key(vol.vid, "glyph_scale", str(g))
        print(f"[page-setup] volumes.yaml の {vol.vid} に crop・glyph_scale を書いた")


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


# 本番の手順: 全欄を args.model（opus）で読み、母ノ父母だけを FUBO_MODEL で読み直して置き換える。
# 母ノ父母はセル全体の2D画像から「折り返しか次の親か」「父と母の並べ方」を判断させる欄で、
# モデルの地力の差が出る（3巻で +10pt。docs/pilot_3vol_design.md「段階4の結果」）。
# 他の欄は1行ずつの字の判読なので opus のまま（費用を抑える）。
FUBO_FIELD = "haha_no_fubo"
FUBO_MODEL = "claude-fable-5-2"


def cmd_read_a(args) -> None:
    """巻ごとに、未読のページをまとめてバッチで読む（Batch API・半額）。

    本番の手順は2段: 全欄を --model で読み、母ノ父母だけ --fubo-model で読み直して置き換える
    （--fubo-model none で1段だけ）。--fubo-only は既存の output/pilot/A の母ノ父母だけを
    --fubo-model で読み直す（以前の手順で読んだページを今の手順にそろえる）。

    --fields を付けると、その欄だけを --model で読み直し、残りの欄は本番の読み手A
    （output/pilot/A）の値をそのまま写して output/pilot/A_<tag>/ に書く（条件を変えた
    読み直しの実験用。tools/pilot.py eval-a で比べ、run --a A_<tag> で段階表まで見られる）。"""
    from src.reader_claude import read_pages_claude
    only = {x.strip() for x in (args.fields or "").split(",") if x.strip()} or None
    if only and not args.tag:
        sys.exit("--fields を使うときは --tag も付けてください（本番の A を上書きしないため）。")
    fubo_model = None if args.fubo_model == "none" else args.fubo_model
    if args.fubo_only and (only or not fubo_model):
        sys.exit("--fubo-only は --fields・--fubo-model none と一緒に使えません。")
    reader = f"A_{args.tag}" if args.tag else "A"
    total = 0.0
    for vol in _select(args.vol):
        pages_only = {x.strip() for x in (args.page or "").split(",") if x.strip()}
        todo = [(k, s) for k, s in vol.pages()
                if (not pages_only or f"{k}_{s}" in pages_only)
                and (args.force or args.fubo_only or not page_csv(reader, vol, k, s).exists())]
        if only or args.fubo_only:
            todo = [(k, s) for k, s in todo if page_csv("A", vol, k, s).exists()]
        if not todo:
            continue
        pages = [(f"{k}_{s}", _load_page(vol, k, s)) for k, s in todo]
        if args.fubo_only:
            rows_by_key = {f"{k}_{s}": _read_csv_rows(page_csv("A", vol, k, s)) for k, s in todo}
        else:
            print(f"[{reader}] {vol.vid}: {len(todo)}ページをバッチ投入（完了まで数分〜1時間）",
                  flush=True)
            rows_by_key, cost = read_pages_claude(
                pages, vol, model=args.model, only_fields=only, effort=args.effort,
                upscale=args.upscale)
            total += cost
            print(f"[{reader}] {vol.vid}: 完了 推定 ${cost:.2f}", flush=True)
        if fubo_model and not only:
            print(f"[{reader}] {vol.vid}: 母ノ父母を {fubo_model} で読み直し（{len(todo)}ページ）",
                  flush=True)
            fubo_by_key, cost = read_pages_claude(
                pages, vol, model=fubo_model, only_fields={FUBO_FIELD})
            total += cost
            for key, rows in rows_by_key.items():
                _replace_fubo(rows, fubo_by_key[key], fubo_model)
            print(f"[{reader}] {vol.vid}: 母ノ父母 完了 推定 ${cost:.2f}", flush=True)
        for (k, s) in todo:
            rows = rows_by_key[f"{k}_{s}"]
            if only:
                rows = _merge_into_base(page_csv("A", vol, k, s), rows)
            write_rows(page_csv(reader, vol, k, s), rows)
    print(f"[{reader}] 合計 推定 ${total:.2f}")
    if args.tag:
        reader_path(reader).mkdir(parents=True, exist_ok=True)
        (reader_path(reader) / "_condition.txt").write_text(
            f"model={args.model} effort={args.effort} upscale={args.upscale or 'default'} "
            f"fields={','.join(sorted(only)) if only else 'all'} cost_usd={total:.4f}\n",
            encoding="utf-8")


def _read_csv_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _replace_fubo(rows: list[dict], fubo_rows: list[dict], model: str) -> None:
    """全欄の読み取り結果の母ノ父母を、読み直した値で置き換える（列番号で突き合わせ）。
    読み直しが失敗した列（error があって値が空。警告だけなら値がある）は元の値を残し、
    error 欄にその旨を書く。前回の読み直しの記録（「母ノ父母」で始まる項目）は書き直す。"""
    by_col = {int(r["column_index"]): r for r in fubo_rows}
    for r in rows:
        kept = [x for x in (r.get("error") or "").split("; ")
                if x and not x.startswith("母ノ父母")]
        f = by_col.get(int(r["column_index"]))
        err = (f or {}).get("error", "")
        if f is None or (err and not f.get(FUBO_FIELD)):
            kept.append(f"母ノ父母の{model}読み直し失敗（元の値のまま）: {err or '列なし'}")
        else:
            r[FUBO_FIELD] = f.get(FUBO_FIELD, "")
            if err:
                kept.append(f"母ノ父母: {err}")
        r["error"] = "; ".join(kept)


# 母ノ父母の条件実験（docs/pilot_3vol_design.md「段階4（母ノ父母）: 読み手Aの条件実験」）
FUBO_EXP = {
    "fubo_base": [],
    "fubo_base2": [],
    "fubo_up3": ["--upscale", "3"],
    "fubo_hi": ["--effort", "high"],
    "fubo_fable": ["--model", "claude-fable-5-2"],
}


def cmd_fubo_exp(args) -> None:
    """母ノ父母の条件実験の全条件を、別々のプロセスで同時に投入して待つ。

    条件ごとに読み手Aの設定（モデル・拡大率）をモジュールの変数で差し替えるので、
    1つのプロセスの中では並べられない。バッチの完了待ちが条件ごとに数分〜1時間かかるので、
    同時に投入して待ち時間を重ねる。ログは output/pilot/logs/<条件>.log。"""
    import subprocess
    names = [x.strip() for x in args.only.split(",")] if args.only else list(FUBO_EXP)
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    procs = {}
    for name in names:
        cmd = [sys.executable, "-m", "tools.pilot", "read-a", "--fields", "haha_no_fubo",
               "--tag", name] + FUBO_EXP[name] + (["--force"] if args.force else [])
        f = open(logs / f"{name}.log", "w", encoding="utf-8")
        procs[name] = (subprocess.Popen(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT), f)
        print(f"[fubo-exp] 投入: {name}（ログ {logs / (name + '.log')}）", flush=True)
    failed = []
    for name, (pr, f) in procs.items():
        code = pr.wait()
        f.close()
        print(f"[fubo-exp] {'完了' if code == 0 else '失敗'}: {name}", flush=True)
        if code:
            failed.append(name)
    if failed:
        sys.exit(f"[fubo-exp] 失敗した条件: {', '.join(failed)}（ログを見てください）")
    others = [n for n in names if n != "fubo_base"]
    if "fubo_base" in names and others and reader_path("A_fubo_base").exists():
        args.tags, args.fields, args.base = ",".join(others), "haha_no_fubo", "A_fubo_base"
        cmd_eval_a(args)


def _merge_into_base(base_path: Path, new_rows: list[dict]) -> list[dict]:
    """本番の読み手Aの行に、読み直した欄だけを上書きする（列番号で突き合わせ）。"""
    with open(base_path, encoding="utf-8-sig") as f:
        base = {int(r["column_index"]): r for r in csv.DictReader(f)}
    out = []
    for r in new_rows:
        b = dict(base.get(int(r["column_index"]), {"column_index": r["column_index"]}))
        b.update({k: v for k, v in r.items() if k != "error"})
        if r.get("error"):
            b["error"] = r["error"]
        out.append(b)
    return out


def cmd_eval_a(args) -> None:
    """読み手Aの条件違いの出力（A_<tag>）を、正解データに対する欄ごとの正解率で比べる。

    比べ方は「同じセルで、基準が誤り・条件が正しい」件数と、その逆の件数（対にした比較）。
    実行ごとのゆらぎ（CLAUDE.md §3.9）があるので、正解率の差だけでなく、この勝ち負けの
    偏りを見る（符号検定の p 値を付ける）。"""
    import math
    import tempfile
    from collections import Counter

    from src.entity import db as dbm
    from src.entity import pipeline as ep
    from src.entity.link import link_rows
    from src.entity.textutil import norm

    vols = load_volumes()
    fields = [x.strip() for x in args.fields.split(",")]
    tags = [x.strip() for x in args.tags.split(",")]
    dirs = [args.base] + [t if t.startswith("A") else f"A_{t}" for t in tags]
    con = dbm.connect(Path(tempfile.mkdtemp()) / "eval.sqlite")
    dbm.reset_derived(con)
    rows = ep.ingest(con, [READS, OUT], vols, SAMPLES, {"A": args.base})
    truth = ep._truth(con, link_rows(rows).horse_of, vols).score

    def read(d):
        vals = {}
        for vol in vols.values():
            for k, s in vol.pages():
                p = page_csv(d, vol, k, s)
                if not p.exists():
                    continue
                with open(p, encoding="utf-8-sig") as f:
                    for r in csv.DictReader(f):
                        rid = f"{vol.vid}:{k}:{s}:{int(r['column_index'])}"
                        for fl in fields:
                            vals[(rid, fl)] = r.get(fl, "") or ""
        return vals

    got = {d: read(d) for d in dirs}
    keys = [k for k in truth if k[1] in fields
            and all(k in got[d] for d in dirs)]
    print(f"比べるセル: {len(keys)}（{', '.join(fields)}。全条件の出力と正解がそろうもの）")
    ok = {d: {k: norm(got[d][k], k[1]) == truth[k] for k in keys} for d in dirs}
    vids = sorted({k[0].split(":")[0] for k in keys})
    head = "| 条件 | " + " | ".join(vids) + " | 計 | 基準より 勝ち/負け | p |"
    print(head)
    print("|" + "---|" * (len(vids) + 4))
    for d in dirs:
        cnt = Counter()
        for k in keys:
            v = k[0].split(":")[0]
            cnt[v, "n"] += 1
            cnt[v, "ok"] += ok[d][k]
        cells = [f"{cnt[v, 'ok'] / cnt[v, 'n']:.1%}" for v in vids]
        tot = sum(ok[d].values()) / len(keys)
        win = sum(ok[d][k] and not ok[dirs[0]][k] for k in keys)
        lose = sum(ok[dirs[0]][k] and not ok[d][k] for k in keys)
        n = win + lose
        pval = (min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(win, lose) + 1)) / 2 ** n)
                if n else 1.0)
        cond = reader_path(d) / "_condition.txt"
        note = cond.read_text(encoding="utf-8").strip() if cond.exists() else ""
        print(f"| {d} | " + " | ".join(cells) + f" | {tot:.1%} | "
              + ("—" if d == dirs[0] else f"{win}/{lose}") + " | "
              + ("—" if d == dirs[0] else f"{pval:.3f}") + " |"
              + (f"  ({note})" if note else ""))


def cmd_run(args) -> None:
    from src.entity import pipeline as ep
    db = OUT / "pilot.sqlite"
    dirs = {k: v for k, v in (("A", args.a), ("B", args.b)) if v}
    report = ep.run_all(db, OUT, load_volumes(), REPO / "samples",
                        reader_dirs=dirs or None, reads=[READS, OUT], data_dir=DATA)
    (OUT / "report.md").write_text(report, encoding="utf-8")
    print(report)


def cmd_report(args) -> None:
    print((OUT / "report.md").read_text(encoding="utf-8"))


def cmd_copy_eval(args) -> None:
    """別の所蔵（個人送信資料など）の読みを、元の巻の正解データで採点し、元の巻の同じ読み手と並べる。

    列数が正解データと合わないページ（凡例の列が混じる等）は外す（両方とも）。"""
    from src.entity.pipeline import PILOT_GT_FIELDS
    from src.entity.textutil import norm
    from src.normalize import unify_names
    vols = load_volumes(include_copies=True)
    vol = vols[args.vol]
    if not vol.copy_of:
        sys.exit(f"{vol.vid} は別の所蔵ではありません（copy_of が無い）")
    orig = vols[vol.copy_of]
    readers = [x.strip() for x in args.readers.split(",") if x.strip()]
    tot: dict = {}
    skipped = []
    only = None
    if args.koma:                          # 別の所蔵の側のコマで絞る（学習に使っていないページだけで測る等）
        a, _, b = args.koma.partition("-")
        only = set(range(int(a), int(b or a) + 1))
    for k, side in vol.pages():
        if only is not None and k not in only:
            continue
        ok_ = vol.orig_koma(k)
        gp = SAMPLES / "pilot" / f"{orig.vid}_{ok_:04d}_{side}_manual.csv"
        if not gp.exists():
            continue
        gt = _read_csv_rows(gp)
        got = {}
        for rd in readers:
            for v, kk in ((vol, k), (orig, ok_)):
                path = page_csv(rd, v, kk, side)
                got[(rd, v.vid)] = _read_csv_rows(path) if path.exists() else None
        if any(r is None or len(r) != len(gt) for r in got.values()):
            skipped.append(f"{ok_}{side}")
            continue
        for i, g in enumerate(gt):
            for f in PILOT_GT_FIELDS:
                gv = norm(unify_names(g[f], f), f)
                for key, rows in got.items():
                    c = tot.setdefault((f, key), [0, 0])
                    c[0] += norm(unify_names(rows[i][f], f), f) == gv
                    c[1] += 1
    print(f"{vol.title} を {orig.title} の正解データで採点（外したページ: {', '.join(skipped) or 'なし'}）")
    cols = [(rd, v) for rd in readers for v in (orig.vid, vol.vid)]
    print("| 項目 | " + " | ".join(f"{rd} {v}" for rd, v in cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    sums = {c: [0, 0] for c in cols}
    for f in PILOT_GT_FIELDS:
        cells = []
        for c in cols:
            a, n = tot.get((f, c), [0, 0])
            sums[c][0] += a
            sums[c][1] += n
            cells.append(f"{a / n:.1%}" if n else "—")
        print(f"| {f} | " + " | ".join(cells) + " |")
    print("| 計 | " + " | ".join(f"{a / n:.1%}（{n}）" if n else "—" for a, n in sums.values()) + " |")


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
            sp.add_argument("--fubo-model", default=FUBO_MODEL,
                            help=f"母ノ父母だけ読み直すモデル（既定 {FUBO_MODEL}。none で読み直さない）")
            sp.add_argument("--fubo-only", action="store_true",
                            help="既存の A の母ノ父母だけを --fubo-model で読み直す")
            sp.add_argument("--fields", help="この欄だけ読み直す（例: haha_no_fubo）。"
                                             "残りは本番の A から写す。--tag と組で使う")
            sp.add_argument("--tag", help="出力を A_<tag> に書く（条件違いの実験用）")
            sp.add_argument("--effort", default="low", choices=["low", "medium", "high"],
                            help="思考の深さ（既定 low＝本番と同じ）")
            sp.add_argument("--upscale", type=int,
                            help="セル画像の拡大率（既定は src/ocr.py の CELL_UPSCALE=2）")
    fx = sub.add_parser("fubo-exp", help="母ノ父母の条件実験の全条件を同時に投入して待つ")
    fx.add_argument("--only", help="一部の条件だけ（例: fubo_up3,fubo_hi）")
    fx.add_argument("--force", action="store_true", help="既存の出力も読み直す")
    ep_ = sub.add_parser("eval-a")
    ep_.add_argument("--tags", required=True, help="比べる条件（例: fubo_base,fubo_up3）")
    ep_.add_argument("--fields", default="haha_no_fubo")
    ep_.add_argument("--base", default="A_fubo_base",
                     help="勝ち負けの基準にする出力フォルダ（既定 A_fubo_base）")
    ce = sub.add_parser("copy-eval", help="別の所蔵の読みを元の巻の正解データで採点する")
    ce.add_argument("--vol", required=True, help="別の所蔵の巻ID（例: s12k）")
    ce.add_argument("--readers", default="A,B_ft9", help="比べる出力フォルダ（カンマ区切り）")
    ce.add_argument("--koma", help="別の所蔵の側のコマで絞る（例: 324-325）")
    ip = sub.add_parser("import-pdf", help="個人送信資料のPDFから元の画像を samples/ に取り出す")
    ip.add_argument("--pdf", required=True)
    ip.add_argument("--vol", help="巻ID（PID をここから取る）")
    ip.add_argument("--pid", help="巻がまだ volumes.yaml に無いときの PID")
    ip.add_argument("--first-koma", type=int, required=True, help="PDF の1ページ目のコマ番号")
    ip.add_argument("--pages", help="PDF のページを絞る（例: 3-7）")
    ip.add_argument("--force", action="store_true")
    nv = sub.add_parser("new-vol", help="volumes.yaml に巻の雛形を足す")
    nv.add_argument("--year", type=int, required=True, help="昭和の年")
    nv.add_argument("--season", required=True, choices=["春", "秋"])
    nv.add_argument("--pid", required=True)
    nv.add_argument("--koma", required=True, help="登録馬名簿のコマ範囲（例: 120-160）")
    nv.add_argument("--personal", action="store_true", help="個人送信資料")
    nv.add_argument("--layout", default="L8", help="欄の並び（凡例を読んで決める）")
    nv.add_argument("--header-band", default="0.14,0.22")
    nv.add_argument("--vid", help="巻ID（既定 s<年2桁><s|a>）")
    nv.add_argument("--write", action="store_true", help="volumes.yaml に足す（無ければ表示だけ）")
    ps_ = sub.add_parser("page-setup", help="紙の範囲・綴じ目・列の間隔を測る（重ね描き画像つき）")
    ps_.add_argument("--vol", required=True)
    ps_.add_argument("--koma", help="測るコマ（カンマ区切り。既定は最初のコマ）")
    ps_.add_argument("--crop", help="紙の範囲を手で与える y0,y1,x0,x1")
    ps_.add_argument("--scale-from", help="同じ欄の並びの巻の型を縮尺で写した row_heights も出す")
    ps_.add_argument("--write", action="store_true", help="crop・glyph_scale を volumes.yaml に書く")
    rp = sub.add_parser("run")
    rp.add_argument("--a", help="読み手Aとして使う出力フォルダ（例: A_fubo_up3）。既定は A")
    rp.add_argument("--b", help="読み手Bとして使う出力フォルダ（例: B_ft）。既定は B")
    sub.add_parser("report")
    args = p.parse_args()
    {"fetch": cmd_fetch, "layout": cmd_layout, "read-b": cmd_read_b, "read-a": cmd_read_a,
     "eval-a": cmd_eval_a, "copy-eval": cmd_copy_eval, "fubo-exp": cmd_fubo_exp, "run": cmd_run,
     "report": cmd_report, "import-pdf": cmd_import_pdf, "new-vol": cmd_new_vol,
     "page-setup": cmd_page_setup}[args.cmd](args)


if __name__ == "__main__":
    main()

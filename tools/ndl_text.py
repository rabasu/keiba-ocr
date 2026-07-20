"""
ndl_text.py

NDL次世代デジタルライブラリーのOCRテキストを「第二の独立した読み」として
使う（CLAUDE.md §3.16。§3.10 Layer 3 で構想していた突き合わせの実装）。

なぜNDLか:
    同一モデルの2回読みは系統誤差（2回とも同じ誤読）を約11セル/ページ
    素通しする（§3.15）。NDLのOCRは完全に独立したエンジンなので誤りの
    相関が低く、実測では「両者が一致したのに誤り」は3ページで2〜3件
    （しかもその大半は正解データ側の疑義）だった。逆に不一致は
    「どちらかが誤読」の強いシグナルになる（検知recall 95〜100%）。

データ源:
    https://lab.ndl.go.jp/dl/api/page/{PID}_{コマ番号}
    が行単位のテキスト+bounding box のJSONを返す（coordjson）。
    座標系は IIIF フル解像度画像（3583x2633）と同一ピクセル空間である
    ことを、見出し帯・セクション区切り罫線の位置一致で確認済み。
    取得結果は samples/ndl/{PID}_{コマ4桁}.json にキャッシュする
    （公共APIへの配慮で1秒ウェイト。fetch_iiif.py と同じ流儀）。

セルへの割り当てと再構成:
    パイプラインと同じ列境界（build_column_bounds。湾曲シフト込み）と
    行グリッド（build_row_grid）に、NDL行の中心座標で割り当てる。
    NDLの行は (a) 同じ行を2回出す重複、(b) 縦1行が複数断片に割れる、
    という2つの癖があるため、bbox重なりでの重複除去と、x範囲の重なりに
    よる「縦の1行」クラスタ化（クラスタ内はy昇順で連結、クラスタ間は
    右→左に「／」区切り）で再構成する。この2処理で正解データとの
    セル一致率が 25〜53% → 65〜71% に上がった（残りの不一致の多くは
    NDL側の判読誤り。体高・母ノ父母の小字はNDLも弱い）。

使い方:
    python -m tools.ndl_text fetch --pages 111-122   # キャッシュ取得
    python -m tools.ndl_text dump --koma 112 --side right  # セル割当を確認

レビューUI（make_review_html）はキャッシュがあるページに対して
「NDL不一致」の注意表示と「NDL一致」の確認済み表示を出す。
キャッシュが無ければ何もしない（ネットワークはリクエスト経路で使わない）。
"""

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

ROOT = Path(__file__).parent.parent
NDL_DIR = ROOT / "samples" / "ndl"
DEFAULT_PID = "1031742"

# 画像ファイル名（fetch_iiif.py の保存名 {PID}_{コマ4桁}.jpg）から
# PID とコマ番号を得る
_IMAGE_NAME_RE = re.compile(r"^(\d+)_(\d{4})$")


def ndl_json_path(koma: int, pid: str = DEFAULT_PID) -> Path:
    return NDL_DIR / f"{pid}_{koma:04d}.json"


def fetch_koma(koma: int, pid: str = DEFAULT_PID, force: bool = False,
               wait_sec: float = 1.0) -> Path:
    """1コマ分のOCR JSONを取得してキャッシュする（既存はスキップ）。"""
    dest = ndl_json_path(koma, pid)
    if dest.exists() and not force:
        return dest
    url = f"https://lab.ndl.go.jp/dl/api/page/{pid}_{koma}"
    with urllib.request.urlopen(url, timeout=30) as r:
        data = r.read()
    json.loads(data)  # 壊れたレスポンスをキャッシュしない
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    time.sleep(wait_sec)
    return dest


def load_lines(koma: int, pid: str = DEFAULT_PID) -> list[dict] | None:
    """キャッシュ済みJSONから行リスト（contenttext + bbox）を返す。
    キャッシュが無ければ None（呼び出し側はNDL連携を静かにスキップする）。"""
    p = ndl_json_path(koma, pid)
    if not p.exists():
        return None
    obj = json.loads(p.read_text(encoding="utf-8"))
    return json.loads(obj.get("coordjson") or "[]")


def parse_image_name(image_path: Path) -> tuple[str, int] | None:
    """samples/1031742_0112.jpg → ("1031742", 112)。形式外は None
    （samples/default.jpg などNDL連携できない画像）。"""
    m = _IMAGE_NAME_RE.match(Path(image_path).stem)
    if m is None:
        return None
    return m.group(1), int(m.group(2))


def cell_text(lines: list[dict]) -> str:
    """1セルに割り当てられたNDL行群を読み順のテキストに再構成する。

    (1) bboxがほぼ重なる行は重複（NDLが同じ行を2回出力する癖）なので除去。
    (2) x範囲の重なりで「縦の1行」にクラスタ化し、クラスタ内はy昇順で連結
        （断片化した縦行の復元。例:「石」「狩」→「石狩」）、クラスタ間は
        右→左（x降順）に「／」で結合（本文の物理行区切りと同じ規約）。
    「※」はNDL側の注記マーカーなので除去する。
    """
    kept: list[dict] = []
    for ln in sorted(lines, key=lambda l: -(l["xmax"] - l["xmin"])
                     * (l["ymax"] - l["ymin"])):
        area = (ln["xmax"] - ln["xmin"]) * (ln["ymax"] - ln["ymin"])
        dup = False
        for k in kept:
            ix = max(0, min(ln["xmax"], k["xmax"]) - max(ln["xmin"], k["xmin"]))
            iy = max(0, min(ln["ymax"], k["ymax"]) - max(ln["ymin"], k["ymin"]))
            if area > 0 and ix * iy / area > 0.55:
                dup = True
                break
        if not dup:
            kept.append(ln)

    clusters: list[list[dict]] = []
    for ln in sorted(kept, key=lambda l: -(l["xmin"] + l["xmax"]) / 2):
        placed = False
        for cl in clusters:
            x0 = min(m["xmin"] for m in cl)
            x1 = max(m["xmax"] for m in cl)
            ov = min(ln["xmax"], x1) - max(ln["xmin"], x0)
            if ov > 0.5 * min(ln["xmax"] - ln["xmin"], x1 - x0):
                cl.append(ln)
                placed = True
                break
        if not placed:
            clusters.append([ln])

    parts = []
    for cl in clusters:
        cl.sort(key=lambda l: l["ymin"])
        parts.append("".join(m["contenttext"].replace("※", "") for m in cl))
    return "／".join(p for p in parts if p)


def _column_center_at(bounds, y: float, page_h: int) -> float:
    """列中心の y 依存位置（crop_column_dewarped と同じ2次フィット）。
    path_offset の無い ColumnBounds（旧来・合成テスト）はシフトなし扱い。"""
    if bounds.path_offset is None:
        return bounds.center_x
    ys = np.array(bounds.path_band_y, dtype=np.float64) * page_h
    offs = np.array(bounds.path_offset, dtype=np.float64)
    coeffs = np.polyfit(ys, offs, min(2, len(offs) - 1))
    return bounds.center_x + float(np.polyval(coeffs, y))


def _split_row_by_cells(ln: dict, g: list[int]) -> list[tuple[int, dict]]:
    """1つのNDL行を、bboxがまたぐセル区間ごとの擬似行に分割する。

    NDLは行単位のbboxしか持たない（文字単位が無い）ため、縦書きの列内で
    **セル境界をまたいで縦連結された行**（実例: 登録区分の「春」と父馬の
    「サラ、」が `内` 欠落で「春サラ、」と1行になる。CLAUDE.md §3.16）は、
    そのままだと中心1点で片方のセルに丸ごと落ち、文字が隣のセルへ流出する。

    対処: 行bbox [ymin, ymax] を各セル区間 [g[j], g[j+1]] との重なりに
    切り、テキストを重なりの高さ比で按分して各セルへ配る（縦書きなので
    contenttext は上→下順とみなす）。またがない行（区間が1つ）は元の行を
    そのまま1要素で返す。丸め按分で文字数0になったセグメントは捨てる
    （境界をわずかに越えただけの行が誤って分割されない安全弁）。

    返り値: [(cell_index, line_dict), ...]。割り当て先が無ければ空。
    """
    ymin, ymax = ln["ymin"], ln["ymax"]
    total = ymax - ymin
    segs = []
    for j in range(len(g) - 1):
        y0 = max(ymin, g[j])
        y1 = min(ymax, g[j + 1])
        if y1 > y0:
            segs.append((j, y0, y1))
    if len(segs) <= 1:
        return [(segs[0][0], ln)] if segs else []
    if total <= 0:
        return [(segs[0][0], ln)]

    text = ln["contenttext"]
    n = len(text)
    out: list[tuple[int, dict]] = []
    pos = 0
    for k, (j, y0, y1) in enumerate(segs):
        if k == len(segs) - 1:
            take = n - pos
        else:
            # このセグメント下端（y1）までに入る累積文字数で切る
            cut = round((y1 - ymin) / total * n)
            take = max(0, cut - pos)
        seg_text = text[pos:pos + take]
        pos += take
        if not seg_text:
            continue
        pl = dict(ln)
        pl["ymin"], pl["ymax"] = y0, y1
        pl["contenttext"] = seg_text
        out.append((j, pl))
    return out


def assign_cells(
    lines: list[dict],
    bounds_list,
    grid: list[list[int]],
    page_offset_x: int,
    page_w: int,
    page_h: int,
    margin_px: int = 8,
) -> dict[tuple[int, int], list[dict]]:
    """NDL行を (列index, セルindex) に割り当てる。

    行の中心座標をページ座標に直し、湾曲シフトを考慮した最近傍の列
    （half_width+margin 以内）を決める。列は縦書き列内の話なのでまたがない
    が、**セル（項目）はまたぐ**ことがあるため、行bboxをセル境界で分割して
    テキストを按分する（_split_row_by_cells）。どこにも入らない行
    （ページ外・欄外・余白のノイズ）は捨てる。
    """
    cells: dict[tuple[int, int], list[dict]] = {}
    for ln in lines:
        lx = (ln["xmin"] + ln["xmax"]) / 2 - page_offset_x
        ly = (ln["ymin"] + ln["ymax"]) / 2
        if lx < 0 or lx >= page_w:
            continue  # 見開きの反対側
        best, best_d = None, float("inf")
        for b in bounds_list:
            d = abs(_column_center_at(b, ly, page_h) - lx)
            if d < best_d:
                best, best_d = b, d
        if best is None or best_d > best.half_width + margin_px:
            continue
        # 列内でページ座標に直した行を、セル境界で分割して割り当てる。
        # 分割の按分はページ座標のyで行うので、ここでは元のyのまま渡す
        # （grid もページ座標）。offset は x にしか効かない。
        for j, pl in _split_row_by_cells(ln, grid[best.index]):
            cells.setdefault((best.index, j), []).append(pl)
    return cells


def page_cell_texts(
    image_path: Path,
    side: str,
    bounds_list,
    grid: list[list[int]],
    page_w: int,
    page_h: int,
    full_w: int,
) -> dict[tuple[str, int], str] | None:
    """1ページ分のNDLセルテキストを (column_index文字列, セルindex) 引きで
    返す。NDLキャッシュが無い画像・命名形式外の画像は None。"""
    parsed = parse_image_name(image_path)
    if parsed is None:
        return None
    pid, koma = parsed
    lines = load_lines(koma, pid)
    if lines is None:
        return None
    offset = full_w // 2 if side == "right" else 0
    cells = assign_cells(lines, bounds_list, grid,
                         page_offset_x=offset, page_w=page_w, page_h=page_h)
    return {(str(ci), cj): cell_text(lns) for (ci, cj), lns in cells.items()}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_pages(spec: str) -> list[int]:
    if "-" in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(spec)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch", help="OCR JSONをキャッシュ取得")
    p_fetch.add_argument("--pid", default=DEFAULT_PID)
    p_fetch.add_argument("--pages", required=True, help="例: 111-122")

    p_dump = sub.add_parser("dump", help="セル割当を確認表示")
    p_dump.add_argument("--pid", default=DEFAULT_PID)
    p_dump.add_argument("--koma", type=int, required=True)
    p_dump.add_argument("--side", choices=["right", "left"], required=True)
    p_dump.add_argument("--header-band", default="0.14,0.22")

    args = parser.parse_args()
    if args.cmd == "fetch":
        for koma in _parse_pages(args.pages):
            dest = fetch_koma(koma, pid=args.pid)
            n = len(load_lines(koma, pid=args.pid) or [])
            print(f"{dest.name}: {n} 行")
        return

    # dump
    import cv2  # 重いので必要なときだけ
    from src import segment
    from src.prompts import build_cell_layout

    image = ROOT / "samples" / f"{args.pid}_{args.koma:04d}.jpg"
    img = cv2.imread(str(image))
    if img is None:
        raise FileNotFoundError(image)
    full_w = img.shape[1]
    mid = full_w // 2
    page = img[:, mid:] if args.side == "right" else img[:, :mid]
    band = tuple(float(x) for x in args.header_band.split(","))
    bounds = segment.build_column_bounds(page, header_band_frac=band)
    columns = [segment.crop_column_dewarped(page, b) for b in bounds]
    layout = build_cell_layout()
    grid = segment.build_row_grid(columns, len(layout), header_band_frac=band)
    texts = page_cell_texts(image, args.side, bounds, grid,
                            page_w=page.shape[1], page_h=page.shape[0],
                            full_w=full_w)
    if texts is None:
        print("NDLキャッシュがありません（fetch を先に実行）")
        return
    for ci in sorted({k[0] for k in texts}, key=int):
        print(f"--- 列 {ci}")
        for cj, cell_def in enumerate(layout):
            v = texts.get((ci, cj), "")
            if v:
                print(f"  {cell_def['keys'][0]:<18} {v}")


if __name__ == "__main__":
    main()

"""
本番で新しい巻を足すときの道具（tools/pilot.py のサブコマンドから呼ぶ）。

- import-pdf: 個人送信資料のPDFから、ページごとに埋め込まれた元の画像（JPEG）をそのまま取り出して
  samples/<PID>_<コマ4桁>.jpg に置く。ページの文字（透かしの利用者情報など）は読まないし出さない。
  画像は git に入れない（samples/*.jpg は gitignore）。
- new-vol: config/volumes.yaml に巻の雛形を足す（凡例を見て決める欄の並び・型は「要確認」）。
- page-setup: 1コマの画像から、紙の範囲（crop）・綴じ目・列の間隔を測り、字の縮尺（glyph_scale）の
  目安と、確かめるための重ね描き画像（output/pilot/setup/）を出す。
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SAMPLES = REPO / "samples"
SETUP_OUT = REPO / "output" / "pilot" / "setup"

# 公開画像の列の間隔（px、5巻で 83〜93、平均 88.5）。画素の面積で決めた閾値はこの大きさで調整した。
# 字の縮尺 glyph_scale ＝ 列の間隔 ÷ これ。±6% に収まる巻は 1.0 のままでよい（公開5巻の範囲）。
REF_COLUMN_PITCH = 88.5
GLYPH_SCALE_TOLERANCE = 0.06


# --- import-pdf ----------------------------------------------------------------

def page_images(pdf_path: Path) -> list[tuple[int, str, bytes, tuple[int, int]]]:
    """PDF のページごとに、いちばん大きい埋め込み画像を (ページ番号1始まり, 拡張子, バイト列, (幅, 高さ))。

    透かしなどがページの文字や小さい画像として重ねてあっても、元の撮影画像はページで最大の画像。
    JPEG（DCTDecode）は再圧縮せずバイト列をそのまま返す。"""
    from pypdf import PdfReader
    reader = PdfReader(str(pdf_path))
    out = []
    for no, page in enumerate(reader.pages, start=1):
        best = None
        for img in page.images:
            im = img.image
            size = im.size if im is not None else (0, 0)
            if best is None or size[0] * size[1] > best[3][0] * best[3][1]:
                ext = Path(img.name).suffix.lower() or ".jpg"
                best = (no, ext, img.data, size)
        if best is not None:
            out.append(best)
    return out


def koma_numbers(n: int, first: int, pages: str | None = None) -> list[int]:
    """PDF の n ページに当てるコマ番号（first から連番）。pages は「3-7」「1,4」のような絞り込み。"""
    nums = list(range(first, first + n))
    if not pages:
        return nums
    keep = set()
    for part in pages.split(","):
        a, _, b = part.strip().partition("-")
        keep.update(range(int(a), int(b or a) + 1))
    return [k for i, k in enumerate(nums, start=1) if i in keep]


def import_pdf(pdf: Path, pid: str, first_koma: int, pages: str | None = None,
               force: bool = False, dest: Path = SAMPLES) -> list[Path]:
    if not re.fullmatch(r"\d+", pid):
        raise ValueError(f"PID は数字です: {pid}")
    imgs = page_images(pdf)
    kept = set(koma_numbers(len(imgs), first_koma, pages))
    written = []
    for (no, ext, data, size), koma in zip(imgs, range(first_koma, first_koma + len(imgs))):
        if koma not in kept:
            continue
        if ext not in (".jpg", ".jpeg"):
            raise ValueError(f"PDF の {no} ページ目の画像が JPEG ではありません（{ext}）。"
                             "取り出し方を相談してください")
        out = dest / f"{pid}_{koma:04d}.jpg"
        if out.exists() and not force:
            print(f"[import-pdf] {out.name} はあるので飛ばす（--force で上書き）")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        written.append(out)
        print(f"[import-pdf] PDF {no}ページ → {out.name}（{size[0]}×{size[1]}）")
    return written


# --- new-vol -------------------------------------------------------------------

def vid_for(year: int, season: str) -> str:
    return f"s{year:02d}{'s' if season == '春' else 'a'}"


def season_order(year: int, season: str) -> int:
    """季の通し番号（6秋=13・7春=14・12春=24 と同じ数え方）。"""
    return 2 * year + (1 if season == "秋" else 0)


def volume_stub(year: int, season: str, pid: str, koma: tuple[int, int], personal: bool,
                layout: str = "L8", header_band: tuple[float, float] = (0.14, 0.22),
                vid: str | None = None) -> tuple[str, str]:
    vid = vid or vid_for(year, season)
    lines = [
        f"  {vid}:",
        f"    title: 競馬成績書 昭和{year}年{season}季" + ("（個人送信）" if personal else ""),
        f'    pid: "{pid}"',
        f"    season_year: {year}",
        f"    season: {season}",
        f"    season_order: {season_order(year, season)}",
        f"    koma: [{koma[0]}, {koma[1]}]",
        f"    header_band: [{header_band[0]}, {header_band[1]}]   # 要確認（page-setup の重ね描きで列が拾えているか）",
        f"    layout: {layout}   # 要確認（凡例を読み、欄の並びが同じ型か確かめる。違えば layouts に足す）",
    ]
    if personal:
        lines += [
            "    personal: true",
            "    split: gutter",
            "    # crop・glyph_scale は page-setup で測る。row_heights は pilot layout で測る",
        ]
    else:
        lines.append("    # row_heights は pilot layout で測る")
    return vid, "\n".join(lines)


def add_volume(stub: str, vid: str, yaml_path: Path | None = None) -> None:
    """volumes.yaml の volumes: の最後（layouts: の前）に足す。同じ ID があれば止める。"""
    from src.volumes import VOLUMES_YAML
    path = yaml_path or VOLUMES_YAML
    text = path.read_text(encoding="utf-8")
    if re.search(rf"^  {re.escape(vid)}:\s*$", text, flags=re.M):
        raise ValueError(f"{vid} はもう volumes.yaml にあります")
    at = text.find("\n# 欄（物理セル）の並び")
    if at < 0:
        at = text.find("\nlayouts:")
    text = text[:at].rstrip("\n") + "\n\n" + stub + "\n" + text[at:]
    path.write_text(text, encoding="utf-8")


# --- page-setup ----------------------------------------------------------------

def paper_box(img) -> tuple[int, int, int, int]:
    """紙の範囲 (y0, y1, x0, x1)。明るい領域のうち最大の塊の外接矩形（字や罫線は塞いでから）。"""
    import cv2
    import numpy as np
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = 1000.0 / max(gray.shape)
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    _, bw = cv2.threshold(cv2.GaussianBlur(small, (5, 5), 0), 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw)
    if n <= 1:
        return 0, gray.shape[0], 0, gray.shape[1]
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    return (int(y / s), int(min(gray.shape[0], (y + h) / s)),
            int(x / s), int(min(gray.shape[1], (x + w) / s)))


def page_setup(vol, koma: int, crop: tuple[int, int, int, int] | None = None,
               out_dir: Path = SETUP_OUT) -> dict:
    """1コマを測る。crop を渡さなければ紙の範囲を推定する。重ね描き画像のパスと測った値を返す。"""
    import cv2
    import numpy as np
    from src import segment
    path = SAMPLES / vol.image_name(koma)
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"{path.name} がありません")
    box = crop or (vol.crop if vol.crop else paper_box(img))
    y0, y1, x0, x1 = box
    paper = img[y0:y1, x0:x1]
    split = segment.split_spread_gutter if vol.split == "gutter" else segment.split_spread
    right, left = split(paper)
    gut = paper.shape[1] - right.shape[1]
    res = {"image": path.name, "size": [img.shape[1], img.shape[0]], "crop": list(box),
           "gutter_x": x0 + gut, "pages": {}}
    vis = img.copy()
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 160, 0), 6)
    cv2.line(vis, (x0 + gut, y0), (x0 + gut, y1), (255, 0, 0), 4)
    pitches = []
    for side, page, ox in (("right", right, x0 + gut), ("left", left, x0)):
        h = page.shape[0]
        hb = vol.header_band
        for f in hb:
            cv2.line(vis, (ox, y0 + int(h * f)), (ox + page.shape[1], y0 + int(h * f)),
                     (0, 200, 255), 2)
        try:
            bounds = segment.build_column_bounds(page, header_band_frac=hb)
        except Exception as e:  # noqa: BLE001 — 測れないページも報告して続ける
            res["pages"][side] = {"error": f"{type(e).__name__}: {e}"}
            continue
        xs = sorted(b.center_x for b in bounds)
        pitch = float(np.median(np.diff(xs))) if len(xs) > 1 else None
        if pitch:
            pitches.append(pitch)
        for b in bounds:
            cx = int(ox + b.center_x)
            cv2.line(vis, (cx, y0), (cx, y1), (0, 0, 255), 2)
        res["pages"][side] = {"columns": len(bounds), "pitch": round(pitch, 1) if pitch else None}
    pitch = float(np.median(pitches)) if pitches else None
    res["pitch"] = round(pitch, 1) if pitch else None
    if pitch:
        g = pitch / REF_COLUMN_PITCH
        res["glyph_scale"] = 1.0 if abs(g - 1) <= GLYPH_SCALE_TOLERANCE else round(g, 3)
        res["scale_vs_public"] = round(g, 3)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{vol.vid}_{koma:04d}.jpg"
    s = 1600.0 / max(vis.shape[:2])
    cv2.imwrite(str(out), cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 80])
    res["preview"] = str(out.relative_to(REPO)) if out.is_relative_to(REPO) else str(out)
    return res


def scaled_row_heights(ref: tuple[float, ...], scale: float) -> list[int]:
    """同じ欄の並びの巻の型を縮尺で写す（罫線が足りず pilot layout で測れない巻の初期値）。"""
    return [round(h * scale) for h in ref]

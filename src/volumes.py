"""
volumes.py

巻（版）ごとの設定（config/volumes.yaml）を読み、ページの列挙・欄の並び・
複合欄の分割を提供する。3巻実証（docs/pilot_3vol_design.md）用。

既存の単巻パイプライン（src/pipeline.py・fields.yaml）はそのまま残す。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

VOLUMES_YAML = Path(__file__).parent.parent / "config" / "volumes.yaml"

# 全巻共通の出力項目（巻にない項目は空）。shori_izen は L7 の「前季まで」小欄、
# honshougaku は L8 の「七春以後 本賞額」欄。
ALL_FIELDS = [
    "uma_mei", "shori_izen", "shori_dosuu", "honshougaku", "shurui", "keiro", "sei", "nenrei",
    "taikou", "sanchi", "tokuchou", "kubun_touroku", "chichi_uma", "haha_uma",
    "haha_no_fubo", "shutsuba_club_mei",
]

# 毛色の閉語彙（長いものから照合する）。validation.yaml の毛色語彙と同じ考え方。
KEIRO_VOCAB = sorted(
    ["鹿", "栗", "青", "黒鹿", "栃栗", "芦", "白", "青鹿", "栗粕", "鹿粕", "粕", "月毛",
     "河原毛", "佐目毛", "黒", "栗毛", "鹿毛"],
    key=len, reverse=True,
)
SEI_VOCAB = ["牡", "牝", "騸"]


@dataclass(frozen=True)
class Volume:
    vid: str
    title: str
    pid: str
    season_year: int
    season: str
    season_order: int
    koma: tuple[int, int]
    header_band: tuple[float, float]
    layout_name: str
    ground_truth: bool = False
    # 巻の型: 表のセル高さの並び（px、上から。欄の数と同じ長さ）。`pilot layout` で
    # 全ページを測り、ページ間で揃っていることを確かめてから書く。
    row_heights: tuple[float, ...] | None = None
    # 同じ版の別の所蔵（個人送信資料など）: copy_of は元の巻の ID、copy_koma はこの所蔵の
    # koma[0]・koma[1] に当たる元の巻のコマ（逆順に並ぶ所蔵もある）。正解データと季は元の巻のもの。
    # 3巻実証の判定・評価（run）には入れない（同じ馬の行が重複する）。
    copy_of: str | None = None
    copy_koma: tuple[int, int] | None = None
    # 画像の写り方: crop は紙の範囲 [y0, y1, x0, x1]（背景・表紙まで写った画像用）、split は
    # 見開きの分け方（center＝幅の中央、gutter＝中央付近の最も暗い縦の帯＝綴じ目）。
    crop: tuple[int, int, int, int] | None = None
    split: str = "center"
    personal: bool = False      # 個人送信資料（IIIF で取れない。画像は git に入れない）
    # 字の大きさ（元の巻＝1）。画素の面積で決めた閾値（1字だけの「ー」の行を拾うインク量）を
    # glyph_scale² 倍する。別の所蔵で字が小さい画像用（12春の個人送信版は 0.857）
    glyph_scale: float = 1.0
    # 判定（run）で使う読み手の出力フォルダ（reads/pilot/<フォルダ>）。本番では巻ごとに読んだときの
    # 読み手Bのモデルが違う（例 B_ft11）。run の --a/--b で巻を名指ししたときはそちらが先。
    reader_dirs: tuple[tuple[str, str], ...] = ()

    def orig_koma(self, koma: int) -> int:
        """この所蔵のコマ → 元の巻のコマ（copy_of が無ければそのまま）。"""
        if not self.copy_koma:
            return koma
        a, b = self.copy_koma
        step = 1 if b >= a else -1
        return a + (koma - self.koma[0]) * step

    def pages(self) -> list[tuple[int, str]]:
        """(コマ, 'right'|'left') を読み順に。"""
        return [(k, s) for k in range(self.koma[0], self.koma[1] + 1)
                for s in ("right", "left")]

    def image_name(self, koma: int) -> str:
        return f"{self.pid}_{koma:04d}.jpg"


def _load() -> dict:
    with open(VOLUMES_YAML, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_volumes(include_copies: bool = False) -> dict[str, Volume]:
    """巻の設定。別の所蔵（copy_of のある巻）は include_copies のときだけ含める。"""
    data = _load()
    out = {}
    for vid, v in data["volumes"].items():
        if v.get("copy_of") and not include_copies:
            continue
        out[vid] = Volume(
            vid=vid, title=v["title"], pid=str(v["pid"]),
            season_year=int(v["season_year"]), season=v["season"],
            season_order=int(v["season_order"]),
            koma=tuple(v["koma"]), header_band=tuple(v["header_band"]),
            layout_name=v["layout"], ground_truth=bool(v.get("ground_truth")),
            row_heights=tuple(float(x) for x in v["row_heights"])
            if v.get("row_heights") else None,
            copy_of=v.get("copy_of"),
            copy_koma=tuple(v["copy_koma"]) if v.get("copy_koma") else None,
            crop=tuple(v["crop"]) if v.get("crop") else None,
            split=v.get("split", "center"),
            personal=bool(v.get("personal")),
            glyph_scale=float(v.get("glyph_scale", 1.0)),
            reader_dirs=tuple((k, str(d)) for k, d in (v.get("readers") or {}).items()),
        )
    return out


NARROW_LINE_MIN_INK = 60.0   # segment.detect_cell_line_bands の min_narrow_ink の既定と同じ
GLYPH_SCALED_SPLIT_KEYS = {"uma_mei", "chichi_uma", "haha_uma"}


def cell_layout(vol: Volume) -> list[dict]:
    """欄の並び。各要素は {keys, max_lines, whole_cell, split, min_ink, residual_min_ink}。

    min_ink は行分割で細い帯（1字だけの「ー」の行）を拾うインク量の下限、residual_min_ink は
    行検出の箱の外に残ったインクを行にする下限。字の大きさ（glyph_scale）に合わせて下げるのは
    「ー」の折り返しがある名前の欄だけ: 他の欄では漢字の画の切れ端（種類「内」の左の縦画、
    インク量は「ー」と同じ）を行にしてしまう。母ノ父母は箱の外の残りだけ下げる（行分割の帯が
    増えると、箱で切るか行分割で切るかの比べ方が変わって別のセルが崩れた。12春の個人送信版で実測）。"""
    cells = _load()["layouts"][vol.layout_name]
    scaled = NARROW_LINE_MIN_INK * vol.glyph_scale ** 2
    return [
        {
            "keys": list(c["keys"]),
            "max_lines": c.get("max_lines"),
            "whole_cell": bool(c.get("whole_cell", False)),
            "split": c.get("split"),
            "min_ink": scaled if set(c["keys"]) <= GLYPH_SCALED_SPLIT_KEYS else NARROW_LINE_MIN_INK,
            "residual_min_ink": scaled,
        }
        for c in cells
    ]


def split_keiro_sei_nenrei(text: str) -> dict[str, str]:
    """「栗牝七」→ {keiro: 栗, sei: 牝, nenrei: 七}。

    位置ではなく字種で切る（毛色＝閉語彙の接頭、性＝牡牝騸の1字、年齢＝漢数字）。
    切れない部分は残りを keiro に残して返す（レビューで見えるように）。
    """
    t = text.replace("／", "").replace(" ", "").replace("　", "")
    out = {"keiro": "", "sei": "", "nenrei": ""}
    # 年齢は末尾の漢数字の連続
    tail = re.search(r"[一二三四五六七八九十〇]+$", t)
    if tail:
        out["nenrei"] = tail.group(0)
        t = t[: tail.start()]
    for i in range(len(t) - 1, -1, -1):
        if t[i] in SEI_VOCAB:
            out["sei"] = t[i]
            rest = t[:i] + t[i + 1:]
            out["keiro"] = rest
            return out
    out["keiro"] = t
    return out


SPLITTERS = {"keiro_sei_nenrei": split_keiro_sei_nenrei}


def expand_cells(layout: list[dict], values: list[str]) -> dict[str, str]:
    """欄ごとの読み取り値（layout と同じ並び）を、項目キー→値 に展開する。"""
    row = {k: "" for k in ALL_FIELDS}
    for cell, val in zip(layout, values):
        if cell["split"]:
            row.update(SPLITTERS[cell["split"]](val))
        else:
            row[cell["keys"][0]] = val
    return row


def segment_volume_page(page_bgr, vol: Volume, info: dict | None = None):
    """1ページを列画像と行グリッドに切る（読み手A・B・確認画面で共通）。

    行は巻の型（row_heights）を当てはめて決める（segment.build_row_grid_pattern）。
    型が当てはまらないページは例外で止まる。戻り値: (列画像のリスト, グリッド)。
    """
    cols, grid, _ = _segment(page_bgr, vol, info)
    return cols, grid


def _segment(page_bgr, vol: Volume, info: dict | None):
    from src import segment
    n = len(cell_layout(vol))
    if not vol.row_heights or len(vol.row_heights) != n:
        raise ValueError(f"{vol.vid}: 型（row_heights、{n}個）が volumes.yaml にありません。"
                         "`python -m tools.pilot layout --vol " + vol.vid + "` で測って書く")
    bounds = segment.build_column_bounds(page_bgr, header_band_frac=vol.header_band)
    cols = [segment.crop_column_dewarped(page_bgr, b) for b in bounds]
    keep = segment.select_table_columns(cols, n)
    cols = [cols[i] for i in keep]
    bounds = [bounds[i] for i in keep]
    grid = segment.build_row_grid_pattern(cols, list(vol.row_heights),
                                          header_band_frac=vol.header_band, info=info)
    return cols, grid, bounds


def volume_page_cells(page_bgr, vol: Volume, info: dict | None = None):
    """segment_volume_page に加えて、列ごとのセル画像を返す: (列画像, グリッド, セル[列][欄])。

    セルは segment.crop_cells と同じ切り方。ただし行数の決まっていない欄（max_lines が1でない）で、
    最後の行が列の窓の左端を越えていれば、そのセルだけ左へ広げる（segment.left_overflow_x）。
    1行の欄（馬名）は広げない: 隣の列の馬名と隙間なく並ぶことがあり、取り込んでしまう。"""
    import os
    from src import segment
    cols, grid, bounds = _segment(page_bgr, vol, info)
    # NDLOCR_OVERFLOW=0 で広げない（効果の測定用）
    on = os.environ.get("NDLOCR_OVERFLOW", "1") != "0"
    extend = [on and c["max_lines"] != 1 for c in cell_layout(vol)]
    cells = [segment.cells_with_left_overflow(page_bgr, b, grid[ci], extend)
             for ci, b in enumerate(bounds)]
    return cols, grid, cells

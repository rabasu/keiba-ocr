"""
tools/ndl_text.py の単体テスト（合成データのみ。ネットワーク・実画像不使用）。

実行方法:
    python -c "import sys; sys.path.insert(0,'.'); from tests import test_ndl_text as t; [getattr(t,n)() or print(n,'OK') for n in dir(t) if n.startswith('test_')]"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.segment import ColumnBounds  # noqa: E402
from tools import ndl_text as nt  # noqa: E402


def _line(text, xmin, ymin, xmax, ymax):
    return {"contenttext": text, "xmin": xmin, "ymin": ymin,
            "xmax": xmax, "ymax": ymax}


# ---------------------------------------------------------------------------
# cell_text: 重複除去とクラスタ化（NDL行の2つの癖への対処）
# ---------------------------------------------------------------------------

def test_cell_text_dedupes_overlapping_duplicates():
    """NDLは同じ行を2回出すことがある（実例: 年齢「五」が2行、母馬
    「セントス」「ピート」が各2回）。bboxがほぼ重なる行は1つに潰す。"""
    lines = [_line("五", 100, 200, 140, 240),
             _line("五", 101, 201, 141, 241)]
    assert nt.cell_text(lines) == "五"


def test_cell_text_joins_vertical_fragments_in_y_order():
    """縦1行が複数断片に割れる（実例: 産地「石狩」が「石」「狩」）。
    x範囲の重なりでクラスタ化し、クラスタ内はy昇順で連結する。"""
    # 右の縦行:「石」(上)「狩」(下)、左の縦行:「篠路村」
    lines = [_line("狩", 100, 260, 138, 300),
             _line("石", 101, 210, 139, 250),
             _line("篠路村", 50, 210, 88, 330)]
    assert nt.cell_text(lines) == "石狩／篠路村"


def test_cell_text_orders_lines_right_to_left():
    lines = [_line("左の行", 40, 100, 80, 300),
             _line("右の行", 120, 100, 160, 300)]
    assert nt.cell_text(lines) == "右の行／左の行"


def test_cell_text_strips_ndl_markers():
    """「※」はNDL側の注記マーカー（実例「※イチカツ」）なので除去する。"""
    assert nt.cell_text([_line("※イチカツ", 0, 0, 40, 200)]) == "イチカツ"


def test_cell_text_empty():
    assert nt.cell_text([]) == ""


# ---------------------------------------------------------------------------
# assign_cells: 列・セルへの割り当て
# ---------------------------------------------------------------------------

def _bounds(index, cx):
    return ColumnBounds(index=index, center_x=cx, half_width=50, drift_px=0.0)


def test_assign_cells_maps_to_column_and_cell():
    bounds = [_bounds(0, 300), _bounds(1, 200)]  # index0=右端
    grid = [[0, 100, 200, 300], [0, 100, 200, 300]]
    lines = [
        _line("A", 290, 50, 310, 90),    # 列0・セル0
        _line("B", 190, 150, 210, 190),  # 列1・セル1
        _line("C", 295, 250, 305, 290),  # 列0・セル2
    ]
    cells = nt.assign_cells(lines, bounds, grid,
                            page_offset_x=0, page_w=400, page_h=300)
    assert [l["contenttext"] for l in cells[(0, 0)]] == ["A"]
    assert [l["contenttext"] for l in cells[(1, 1)]] == ["B"]
    assert [l["contenttext"] for l in cells[(0, 2)]] == ["C"]


def test_assign_cells_skips_far_lines_and_other_page():
    """列から遠い行（欄外ノイズ）と見開きの反対側は捨てる。"""
    bounds = [_bounds(0, 300)]
    grid = [[0, 300]]
    lines = [
        _line("欄外", 100, 50, 120, 90),      # 列中心から遠い（>50+8）
        _line("反対側", -150, 50, -130, 90),  # ページ外（offset適用後に負）
        _line("本文", 295, 50, 305, 90),
    ]
    cells = nt.assign_cells(lines, bounds, grid,
                            page_offset_x=0, page_w=400, page_h=300)
    assert list(cells) == [(0, 0)]
    assert [l["contenttext"] for l in cells[(0, 0)]] == ["本文"]


def test_assign_cells_applies_page_offset():
    """右ページは見開き座標から offset を引いてページ座標に直す。"""
    bounds = [_bounds(0, 300)]
    grid = [[0, 300]]
    lines = [_line("右頁", 2090, 50, 2110, 90)]  # 見開きx=2100 → ページx=300
    cells = nt.assign_cells(lines, bounds, grid,
                            page_offset_x=1800, page_w=400, page_h=300)
    assert [l["contenttext"] for l in cells[(0, 0)]] == ["右頁"]


# ---------------------------------------------------------------------------
# 画像ファイル名の解釈
# ---------------------------------------------------------------------------

def test_parse_image_name():
    assert nt.parse_image_name(Path("samples/1031742_0112.jpg")) == \
        ("1031742", 112)
    assert nt.parse_image_name(Path("samples/default.jpg")) is None

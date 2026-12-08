"""src/reader_ndl.py の、行検出の箱と箱の外に残ったインクを合わせる切り出しのテスト（合成画像）。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import reader_ndl as R  # noqa: E402


def _cell(w=100, h=200):
    return np.full((h, w, 3), 255, np.uint8)


def _line(img, x0, x1, y0=20, y1=180):
    """縦書きの1行（字の画を縦に並べた塊）を描く。"""
    for y in range(y0, y1, 16):
        img[y:y + 10, x0:x1] = 0


def test_residual_finds_lone_bar_beside_boxes():
    img = _cell()
    _line(img, 60, 84)                   # 右の行（箱あり）
    _line(img, 20, 44)                   # 左の行（箱あり）
    img[60:85, 50:54] = 0                # 1字だけの「ー」（箱なし。縦書きの長音は縦の棒）
    boxes = [(58, 18, 86, 182), (18, 18, 46, 182)]
    assert R.residual_spans(img, boxes) == [(50, 54)]
    assert len(R.union_lines(img, boxes)) == 3


def test_residual_ignores_specks_edges_and_rules():
    img = _cell()
    _line(img, 40, 64)
    boxes = [(38, 18, 66, 182)]
    img[100:104, 20:23] = 0              # シミ（インクが少ない）
    img[30:60, 0:6] = 0                  # セル端に接した隣の列のはみ込み
    img[10:190, 85:88] = 0               # 縦罫線（縦に長く途切れない細い帯）
    assert R.residual_spans(img, boxes) == []


def test_union_lines_order_right_to_left():
    img = _cell()
    _line(img, 60, 84)
    _line(img, 5 + 10, 30)               # 箱の漏れた左の行
    img[60:85, 50:54] = 0
    boxes = [(58, 18, 86, 182)]
    lines = R.union_lines(img, boxes)
    widths = [im.shape[1] for im in lines]
    # 右の箱（幅30）→「ー」（幅4＋左右の余白）→ 左の行（幅15＋余白）
    assert widths[0] == 30 and widths[1] == 10 and widths[2] == 21


def test_residual_ignores_scattered_specks():
    """帯全体のインクは多くても、1つ1つが小さい点の集まり（シミ）は行にしない。"""
    img = _cell()
    _line(img, 40, 64)
    boxes = [(38, 18, 66, 182)]
    for y in range(30, 170, 12):        # 3x3 の点を縦に12個（計108画素）
        img[y:y + 3, 75:78] = 0
    assert R.residual_spans(img, boxes) == []

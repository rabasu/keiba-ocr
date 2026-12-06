import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.reader_b_train import _align_columns, _koma_of  # noqa: E402


def test_koma_of_page():
    assert _koma_of(2) == 111 and _koma_of(3) == 111 and _koma_of(12) == 116


def test_align_columns_by_name():
    gt = [{"uma_mei": "イチフク"}, {"uma_mei": "イチコ"}, {"uma_mei": "イチコマ"}]
    # 読み手Bの読みは誤りを含み、正解データには無い列（幻列の除外など）もある
    names = ["一イチフク", "ニシタツプ", "イチコ", "イチコマ}"]
    m = _align_columns(names, gt)
    assert m[0]["uma_mei"] == "イチフク"
    assert m[2]["uma_mei"] == "イチコ"
    assert m[3]["uma_mei"] == "イチコマ"
    assert 1 not in m

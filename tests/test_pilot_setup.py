"""新しい巻を足す道具（tools/pilot_setup.py）。"""

import numpy as np
import pytest

from tools import pilot_setup as ps
from tools.pilot import _write_vol_key


def test_vid_and_season_order_follow_existing_volumes():
    assert ps.vid_for(2, "春") == "s02s" and ps.vid_for(12, "秋") == "s12a"
    assert ps.season_order(6, "秋") == 13 and ps.season_order(7, "春") == 14
    assert ps.season_order(12, "春") == 24


def test_koma_numbers():
    assert ps.koma_numbers(3, 120) == [120, 121, 122]
    assert ps.koma_numbers(5, 10, "2-3,5") == [11, 12, 14]


YAML = """volumes:
  s06a:
    title: x
    layout: L6
    row_heights: [1, 2]

# 欄（物理セル）の並び。
layouts:
  L6: []
"""


def test_add_volume_and_write_key(tmp_path):
    p = tmp_path / "v.yaml"
    p.write_text(YAML, encoding="utf-8")
    vid, stub = ps.volume_stub(2, "春", "123", (10, 40), True, "L6")
    assert vid == "s02s" and "personal: true" in stub and "split: gutter" in stub
    ps.add_volume(stub, vid, p)
    text = p.read_text(encoding="utf-8")
    assert text.index("  s02s:") < text.index("layouts:")
    with pytest.raises(ValueError):
        ps.add_volume(stub, vid, p)
    _write_vol_key("s02s", "glyph_scale", "0.9", p)
    _write_vol_key("s02s", "glyph_scale", "0.85", p)
    import yaml
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert d["volumes"]["s02s"]["glyph_scale"] == 0.85
    assert d["volumes"]["s02s"]["season_order"] == 4
    assert d["volumes"]["s06a"]["row_heights"] == [1, 2]


def test_paper_box_finds_bright_paper_on_dark_background():
    img = np.full((1000, 1500, 3), 40, np.uint8)
    img[100:900, 200:1300] = 230
    img[300:320, 400:1000] = 10        # 字や罫線
    y0, y1, x0, x1 = ps.paper_box(img)
    assert abs(y0 - 100) < 10 and abs(y1 - 900) < 10
    assert abs(x0 - 200) < 10 and abs(x1 - 1300) < 10


def test_scaled_row_heights():
    assert ps.scaled_row_heights((500, 61), 0.857) == [428, 52]

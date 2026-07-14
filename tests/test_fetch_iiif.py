"""fetch_iiif のネットワークを伴わない純粋関数のテスト。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.fetch_iiif import BASE_URL, output_path, parse_pages


def test_parse_pages_single_and_list():
    assert parse_pages("111") == [111]
    assert parse_pages("111,113,112") == [111, 112, 113]


def test_parse_pages_range_and_mix():
    assert parse_pages("111-113") == [111, 112, 113]
    assert parse_pages("111-112,120,111") == [111, 112, 120]  # 重複は畳む


def test_parse_pages_invalid():
    for bad in ("", "113-111", "abc"):
        try:
            parse_pages(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad!r} がエラーにならなかった")


def test_url_and_output_naming():
    # コマ番号は7桁ゼロ詰め（実レスポンスで確認したNDLの形式）
    assert BASE_URL.format(pid="1031742", koma=111) == (
        "https://dl.ndl.go.jp/api/iiif/1031742/R0000111/full/full/0/default.jpg"
    )
    assert output_path(Path("samples"), "1031742", 111).name == "1031742_0111.jpg"

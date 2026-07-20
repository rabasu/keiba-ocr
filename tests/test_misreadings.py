"""
tools/misreadings.py の単体テスト（実観測誤読辞書＋手作り字形表）。

実行方法:
    python -c "import sys; sys.path.insert(0,'.'); from tests import test_misreadings as t; [getattr(t,n)() or print(n,'OK') for n in dir(t) if n.startswith('test_')]"
"""

import csv
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import misreadings as mr  # noqa: E402
from tools import validate_csv as vcsv  # noqa: E402


def _write_csv(path: Path, header, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)


def _make_pair(manual_rows, ocr_rows, header):
    tmp = Path(tempfile.mkdtemp(prefix="misread_"))
    out, sam = tmp / "output", tmp / "samples"
    out.mkdir(); sam.mkdir()
    _write_csv(sam / "page01_right_manual.csv", header, manual_rows)
    _write_csv(out / "page01_right.csv", header, ocr_rows)
    return out, sam


def test_collect_observed_finds_single_substitution():
    """OCR vs manual の同長1字差（洋→祥の誤読）を (OCR字, 正解字) で拾う。
    字形の遠い一致セル（星旗）からはペアが出ない。"""
    header = ["column_index", "chichi_uma", "haha_uma"]
    out, sam = _make_pair([["0", "内洋、洋光", "内洋、星旗"]],
                          [["0", "内洋、祥光", "内洋、星旗"]], header)
    pairs = mr.collect_observed(output_dir=out, samples_dir=sam)
    assert pairs[("祥", "洋")] == 1
    assert sum(pairs.values()) == 1


def test_collect_observed_skips_length_mismatch():
    """挿入・削除（長さ違い）は字形誤読でないので採らない。"""
    header = ["column_index", "chichi_uma"]
    out, sam = _make_pair([["0", "オーノール"]], [["0", "オーノル"]], header)
    assert mr.collect_observed(output_dir=out, samples_dir=sam) == Counter()


def test_build_confusable_pairs_manual_groups_symmetric():
    """手作り字形グループが双方向の対として入る（観測は空で確認）。
    字形が遠い別物の組（星/波）は入らない＝星旗/波旗を分ける根拠。"""
    rules = vcsv.load_rules()
    pairs = mr.build_confusable_pairs(rules, observed=Counter())
    for a, b in [("洋", "祥"), ("濠", "濃"), ("ダ", "グ"), ("ハ", "バ")]:
        assert (a, b) in pairs and (b, a) in pairs
    assert ("星", "波") not in pairs
    assert ("初", "星") not in pairs


def test_build_confusable_pairs_includes_observed_symmetric():
    rules = vcsv.load_rules()
    pairs = mr.build_confusable_pairs(rules, observed=Counter({("A", "B"): 3}))
    assert ("A", "B") in pairs and ("B", "A") in pairs


def test_build_confusable_pairs_respects_min_count():
    """min_count 未満の観測ペアは採らない（1回きりのノイズを除く）。"""
    rules = vcsv.load_rules()
    pairs = mr.build_confusable_pairs(
        rules, observed=Counter({("X", "Y"): 1}), min_count=2)
    assert ("X", "Y") not in pairs

"""
ocr.py のAPI呼び出しを含まない純粋関数のテスト。

_parse_cell_json_response は「行画像の枚数と返された要素数の一致」という
機械検証の要なので、リトライに回すべき異常系を確実に検出できることを確認する。
（transcribe_column_cells 本体はAPI呼び出しを含むため自動テスト対象外。
CLAUDE.md §5 参照）
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import json

from src.ocr import _parse_cell_json_response
from src.prompts import build_cell_system_prompt, load_field_schema

# セル方式の system をキャッシュに載せるための文字数の下限。
# 実測(2026-07-16): 2,861文字 = 2,394 tokens（0.837 tokens/文字）。
# Sonnet 4.6 のキャッシュ最小長 2,048 tokens は約2,448文字に相当するので、
# 1割強の余裕を見て 2,700 とした。
CELL_SYSTEM_MIN_CHARS = 2700


def _full_response(overrides: dict) -> str:
    """全キーを空配列で埋めたレスポンスJSON（必要キー検査を通すため）。"""
    data = {f["key"]: [] for f in load_field_schema()}
    data.update(overrides)
    return json.dumps(data, ensure_ascii=False)


def _counts(overrides: dict) -> dict:
    counts = {f["key"]: 0 for f in load_field_schema()}
    counts.update(overrides)
    return counts


def test_parse_cell_joins_lines_with_slash():
    text = _full_response({"sanchi": ["日高", "静内村"]})
    data, warnings = _parse_cell_json_response(text, _counts({"sanchi": 2}))
    assert data["sanchi"] == "日高／静内村"
    assert warnings == []


def test_parse_cell_rejects_count_mismatch():
    # 2枚の行画像に対し1要素しか返さない（行を勝手に統合した兆候）→ 拒否
    text = _full_response({"sanchi": ["日高静内村"]})
    try:
        _parse_cell_json_response(text, _counts({"sanchi": 2}))
    except ValueError:
        pass
    else:
        raise AssertionError("要素数不一致が検出されなかった")


def test_parse_cell_lenient_keeps_value_with_warning():
    # リトライを使い切った最終試行は、不一致でも「そのまま結合＋警告」で
    # 受理する（列全体を捨てない。実例: 體高1枚に3要素が3回続いた）
    text = _full_response({"taikou": ["一", "五", "三"]})
    data, warnings = _parse_cell_json_response(
        text, _counts({"taikou": 1}), lenient=True)
    assert data["taikou"] == "一／五／三"
    assert len(warnings) == 1 and "taikou" in warnings[0]


def test_parse_cell_lenient_still_rejects_broken_json():
    # lenient はキー不足・JSON壊れまでは救済しない（データにならない）
    try:
        _parse_cell_json_response('{"uma_mei": ["イボル"]}',
                                  _counts({}), lenient=True)
    except ValueError:
        pass
    else:
        raise AssertionError("キー不足が検出されなかった")


def test_parse_cell_drops_empty_elements():
    # 読める文字が無い行（""）は結合時に落とす（末尾の余計な「／」を防ぐ）
    text = _full_response({"haha_uma": ["内洋、ロース", ""]})
    data, _ = _parse_cell_json_response(text, _counts({"haha_uma": 2}))
    assert data["haha_uma"] == "内洋、ロース"


def test_parse_cell_coerces_bare_string():
    # 文字列で返してきた場合は1要素の配列とみなす（空欄セルの "" は空配列）
    text = _full_response({"uma_mei": "イボル", "taikou": ""})
    data, _ = _parse_cell_json_response(text, _counts({"uma_mei": 1, "taikou": 0}))
    assert data["uma_mei"] == "イボル"
    assert data["taikou"] == ""


def test_parse_cell_empty_cell_returns_empty_string():
    text = _full_response({})
    data, _ = _parse_cell_json_response(text, _counts({}))
    assert all(v == "" for v in data.values())


def test_cell_system_prompt_stays_cacheable():
    """
    system が prompt caching の最小長を割っていないことを確認する。

    このテストが落ちても**出力の精度は1ミリも変わらない**。壊れるのは課金
    （キャッシュ不発で入力コストが約1.9倍に戻る）だけで、他に兆候が出ない。
    プロンプトを削って落ちた場合は、削るのをやめるか、count_tokens で実測して
    2,048トークンを超えていることを確かめた上で下限を更新すること。
    根拠と実行時の検査は src/ocr.py の _cached_system を参照。
    """
    n = len(build_cell_system_prompt())
    assert n >= CELL_SYSTEM_MIN_CHARS, (
        f"セル方式の system が {n} 文字まで縮み、prompt caching の最小長"
        f"（2,048トークン ≒ 2,448文字）に近づいています。"
        f"下限 {CELL_SYSTEM_MIN_CHARS} 文字を下回りました。"
    )

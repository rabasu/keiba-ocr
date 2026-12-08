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
from src.prompts import (
    build_cell_layout,
    build_cell_system_prompt,
    build_cell_user_content,
    load_field_schema,
)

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


def test_haha_no_fubo_is_whole_cell():
    """母ノ父母だけが whole_cell（行分割せずセル全体1枚で渡す）。合流問題の
    対策（fields.yaml の whole_cell / CLAUDE.md §3.5）。他項目は行分割のまま。"""
    layout = build_cell_layout()
    whole = [c["keys"][0] for c in layout if c.get("whole_cell")]
    assert whole == ["haha_no_fubo"], whole


def test_whole_cell_field_labeled_and_kept_as_one_element():
    """whole_cell 項目はラベルに「セル全体」を明記し（system の特別扱いと対応）、
    パースは「画像1枚→要素1個（内部に／）」を機械検証 1==1 のまま通す。
    ／の位置・数はこの項目だけモデル任せ（機械保証しない）。"""
    layout = build_cell_layout()
    hnf = next(i for i, c in enumerate(layout) if c.get("whole_cell"))
    # user content: whole_cell セルは 1 画像 + 「（セル全体）」ラベル
    b64 = [["img"] if i == hnf else [] for i in range(len(layout))]
    content = build_cell_user_content(b64, "image/png")
    labels = [b["text"] for b in content if b["type"] == "text"]
    assert any("母ノ父母（セル全体）" in t for t in labels), labels
    n_imgs = sum(1 for b in content if b["type"] == "image")
    assert n_imgs == 1, "whole_cell は行分割せず画像1枚のはず"
    # パース: 1画像=要素1個。物理行の／は文字列内に保持される（要素数不一致に
    # ならない）。空セルは空配列。
    text = _full_response({"haha_no_fubo": ["サラ、ダイヤモンド／ウエデイング／内洋、初音"]})
    data, warnings = _parse_cell_json_response(text, _counts({"haha_no_fubo": 1}))
    assert data["haha_no_fubo"] == "サラ、ダイヤモンド／ウエデイング／内洋、初音"
    assert not warnings


def test_whole_cell_special_section_in_system_prompt():
    """whole_cell の特別扱いの説明が system に載っている（無いとモデルが
    行分割済みと勘違いして／を入れない）。"""
    sp = build_cell_system_prompt()
    assert "欄の読み方（この欄だけ特別）" in sp
    assert "セル全体" in sp


def test_pack_columns_greedy_under_image_limit():
    """列を画像上限内で貪欲にまとめる（複数列リクエストのパッキング）。"""
    from src.ocr import _pack_columns
    counts = {c: 20 for c in ["0", "1", "2", "3", "4", "5"]}
    # 上限90 → 20×4=80 で1グループ、残り2列で1グループ
    assert _pack_columns(list(counts), counts, 90) == \
        [["0", "1", "2", "3"], ["4", "5"]]


def test_pack_columns_oversized_column_alone():
    """1列だけで上限を超える列は分割せず単独グループにする。"""
    from src.ocr import _pack_columns
    counts = {"0": 200, "1": 10}
    assert _pack_columns(["0", "1"], counts, 90) == [["0"], ["1"]]


def test_extract_json_does_not_require_field_keys():
    """複数列応答の外側 {列番号: {...}} は項目キー検証をしない（_extract_json）。
    一方 _parse_json_response（1列用）は項目キーを要求する。"""
    from src.ocr import _extract_json, _parse_json_response
    outer = _extract_json('{"0": {"uma_mei": ["ア"]}, "5": {}}')
    assert set(outer) == {"0", "5"}
    try:
        _parse_json_response('{"0": {"uma_mei": ["ア"]}}')
    except ValueError:
        pass
    else:
        raise AssertionError("1列パースは項目キー不足を弾くべき")


def test_multi_column_system_prompt_and_content():
    """複数列 system は独立性・列番号キー出力を明示し、user content は
    「### 列 N ###」で列を区切る。"""
    from src.prompts import (build_cell_system_prompt,
                             build_multi_column_user_content, build_cell_layout)
    sp = build_cell_system_prompt(multi_column=True)
    assert "複数の列をまとめて渡します" in sp
    assert "持ち込まないでください" in sp  # 独立性の明示
    assert '"0": {' in sp  # 列番号キーの出力フォーマット
    n = len(build_cell_layout())
    mc = build_multi_column_user_content(
        [("0", [[] for _ in range(n)]), ("7", [[] for _ in range(n)])],
        "image/png")
    delims = [b["text"] for b in mc if b["type"] == "text" and b["text"].startswith("### 列")]
    assert delims == ["### 列 0 ###", "### 列 7 ###"]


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


def test_cell_system_prompt_keeps_old_kana():
    """読み手Aは ヱ→エ・ヅ→ツ・ヂ→チ と現代の仮名遣いに直す癖がある（3巻実証で ヱ 0/22・
    ヅ 8/30・ヂ 33/46。docs/pilot_3vol_design.md）。指示文から消えていないことを確認する。"""
    p = build_cell_system_prompt()
    for s in ("ヱ・ヰ・ヅ・ヂ", "スクヱーア", "イヅ", "点が見えれば付け"):
        assert s in p

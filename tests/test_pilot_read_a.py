"""tools/pilot.py read-a の母ノ父母の置き換え（本番の2段の手順）。"""

from tools.pilot import _replace_fubo


def _rows():
    return [{"column_index": "0", "haha_no_fubo": "opus0", "error": ""},
            {"column_index": "1", "haha_no_fubo": "opus1", "error": "warning: 元"},
            {"column_index": "2", "haha_no_fubo": "opus2", "error": ""}]


def test_replace_fubo_takes_reread_value():
    rows = _rows()
    _replace_fubo(rows, [{"column_index": 0, "haha_no_fubo": "fable0", "error": ""},
                         {"column_index": 1, "haha_no_fubo": "fable1", "error": ""},
                         {"column_index": 2, "haha_no_fubo": "", "error": ""}], "m")
    assert [r["haha_no_fubo"] for r in rows] == ["fable0", "fable1", ""]
    assert rows[1]["error"] == "warning: 元"      # 全欄の読みの記録は残す


def test_replace_fubo_keeps_original_on_failure():
    rows = _rows()
    _replace_fubo(rows, [{"column_index": 0, "haha_no_fubo": "", "error": "API error"},
                         {"column_index": 1, "haha_no_fubo": "fable1", "error": "警告"}], "m")
    assert rows[0]["haha_no_fubo"] == "opus0" and "読み直し失敗" in rows[0]["error"]
    assert rows[1]["haha_no_fubo"] == "fable1" and rows[1]["error"] == "warning: 元; 母ノ父母: 警告"
    assert rows[2]["haha_no_fubo"] == "opus2" and "列なし" in rows[2]["error"]


def test_replace_fubo_rewrites_previous_note():
    rows = _rows()
    rows[0]["error"] = "母ノ父母のm読み直し失敗（元の値のまま）: 前回"
    _replace_fubo(rows, [{"column_index": 0, "haha_no_fubo": "fable0", "error": ""}], "m")
    assert rows[0]["error"] == "" and rows[0]["haha_no_fubo"] == "fable0"

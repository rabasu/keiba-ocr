from collections import Counter

from tools import name_dict as nd
from tools import promote_fixed as pf
from tools import validate_csv as vcsv

VOCAB = nd.load_breed_vocab(vcsv.load_rules())


def test_allowed_distance():
    assert pf.allowed_distance("大瀧", "大龍") == 0          # 2字以下は対象外
    assert pf.allowed_distance("アツマ", "アヅマ") == 1
    assert pf.allowed_distance("スプネー", "スプーネー") == 1
    assert pf.allowed_distance("フオーニス", "コオニス") == 1  # 短い方の字数で決める
    assert pf.allowed_distance("ルージゲーア", "ルーヂゲーア") == 2
    assert pf.allowed_distance("ライトアツセンシヨン", "ライトアスセンシヨン") == 2


def _row(printed, corrected, page="page02_right", field="chichi_uma"):
    return {"page_id": page, "column_index": "1", "field": field, "kind": "誤字",
            "printed": printed, "corrected": corrected}


def test_evaluate_guards():
    rows = [_row("サラ、ダルケチー", "サラ、ダルゲチー", p) for p in ("page02_right", "page03_left")]
    rows.append(_row("サラ、ダルケチー", "サラ、ダルゲチー", "s07a_0120_right"))
    names = Counter({"ダルゲチー": 10})
    passed, _ = pf.evaluate(rows, names, VOCAB, {})
    assert [(p["wrong"], p["right"]) for p in passed] == [("ダルケチー", "ダルゲチー")]
    # 件数・巻数が足りない
    passed, rej = pf.evaluate(rows[:2], names, VOCAB, {})
    assert not passed and "件数不足" in rej[0]["reasons"][0]
    # 誤った形が正しい名前として実在する（似た名前の別の馬）
    passed, rej = pf.evaluate(rows, names + Counter({"ダルケチー": 1}), VOCAB, {})
    assert not passed and any("実在" in r for r in rej[0]["reasons"])
    # 近い名前が他にある
    passed, rej = pf.evaluate(rows, names + Counter({"ダルケナー": 1}), VOCAB, {})
    assert not passed and any("近い名前" in r for r in rej[0]["reasons"])
    # 昇格済み
    passed, rej = pf.evaluate(rows, names, VOCAB, {"ダルケチー": "ダルゲチー"})
    assert not passed and "昇格済み" in rej[0]["reasons"]


def test_evaluate_distance_limit():
    rows = [_row("アラ、ナメギー", "アラ、メナギー", p)
            for p in ("page02_right", "page03_left", "s07s_0123_left")]
    passed, rej = pf.evaluate(rows, Counter({"メナギー": 3}), VOCAB, {})
    assert not passed and any("差が大きい" in r for r in rej[0]["reasons"])


def test_common_ordinal_is_stripped():
    assert pf.strip_common_ordinal("第二スプネー", "第二スプーネー") == ("スプネー", "スプーネー")
    assert pf.strip_common_ordinal("第二四イン", "第二十四イン") == ("第二四イン", "第二十四イン")

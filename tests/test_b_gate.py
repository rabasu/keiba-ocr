"""読み手Bのモデル比較（tools/reader_b_train gate）の純粋部分。"""

from tools import reader_b_train as rb


def test_holdout_pages(tmp_path):
    p = tmp_path / "h.yaml"
    p.write_text("pages:\n  - s12s:154-155\n  - s12k:324\n", encoding="utf-8")
    assert rb.holdout_pages(p) == {("s12s", 154), ("s12s", 155), ("s12k", 324)}
    assert rb.holdout_pages(tmp_path / "none.yaml") == set()


def test_default_holdout_is_not_empty():
    assert ("s12s", 154) in rb.holdout_pages()


def test_gate_compare_and_verdict():
    gt = {("p", i, "uma_mei"): "ア" for i in range(5)} | {("p", 0, "sanchi"): "日高"}
    old = {("p", i, "uma_mei"): ("ア" if i < 2 else "イ") for i in range(5)} | {("p", 0, "sanchi"): "日高"}
    new = {("p", i, "uma_mei"): ("ア" if i < 4 else "イ") for i in range(5)} | {("p", 0, "sanchi"): "曰高"}
    res = rb.gate_compare(gt, old, new)
    c = res["fields"]["uma_mei"]
    assert (c["n"], c["old"], c["new"], c["win"], c["lose"]) == (5, 2, 4, 2, 0)
    assert res["total"]["lose"] == 1
    ok, bad = rb.gate_verdict(res)
    assert ok and bad == []
    worse = rb.gate_compare(gt, new, old)
    assert rb.gate_verdict(worse)[0] is False
    assert rb.gate_verdict(rb.gate_compare(gt, old, {**old, ("p", 0, "sanchi"): "x"}),
                           field_margin=1) == (False, ["sanchi"])
    mixed = rb.gate_compare(gt, old, {**new})       # 合計は勝ち、sanchi だけ負け
    assert rb.gate_verdict(mixed, field_margin=1) == (True, ["sanchi"])

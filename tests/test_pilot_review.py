"""本番の確認画面（src/entity/review.py・tools/pilot_review.py）。"""

import datetime
import json
from types import SimpleNamespace

import pytest

from src.entity import carry, review
from src.entity.evaluate import NO_LOOK, Cell
from src.entity.link import RowInfo
from tools import pilot_review as pr
from tools import review_server as rs


def _row(rid, vid, year, order, **vals):
    r = RowInfo(rid, vid, year, order)
    for f, v in vals.items():
        a, b = (v, v) if isinstance(v, str) else v
        r.reads[f] = {"A": a, "B": b}
        r.raws[f] = {"A": a, "B": b}
    return r


T = datetime.datetime(2026, 12, 12, 10, 0, 0)


def test_save_upsert_and_delete(tmp_path):
    p = tmp_path / "d.csv"
    review.save_decision(p, "s06a:111:right:0", "sanchi", "日高／西舍村", "採用", T)
    review.save_decision(p, "s06a:111:right:1", "keiro", "鹿", "保留", T)
    review.save_decision(p, "s06a:111:right:0", "sanchi", "日高／西舎村", "直す", T)
    d = review.load_decisions(p)
    assert len(d) == 2
    assert d[("s06a:111:right:0", "sanchi")]["value"] == "日高／西舎村"
    assert d[("s06a:111:right:1", "keiro")]["value"] == ""       # 保留は値を持たない
    assert review.human_values(d) == {("s06a:111:right:0", "sanchi"): "日高西舎村"}
    assert review.delete_decision(p, "s06a:111:right:0", "sanchi")
    assert not review.delete_decision(p, "s06a:111:right:0", "sanchi")
    assert list(review.load_decisions(p)) == [("s06a:111:right:1", "keiro")]
    with pytest.raises(ValueError):
        review.save_decision(p, "s06a:111:right:0", "sanchi", "x", "消す", T)


def test_human_values_apply_name_unification():
    d = {("v:1:right:0", "chichi_uma"): {"value": "サラ、ゼ、ヴアイキング", "action": "採用"}}
    hv = review.human_values(d)
    assert "、" not in hv[("v:1:right:0", "chichi_uma")].replace("サラ", "", 1)[1:]


def _queue(decisions=None):
    vols = {"v1": SimpleNamespace(title="競馬成績書 一"), "v2": SimpleNamespace(title="競馬成績書 二")}
    base_vals = dict(nenrei="四", sei="牝", haha_uma="雑、春風", chichi_uma="サラ、ガロン")
    r1 = _row("v1:2:left:0", "v1", 6, 1, uma_mei="イワイ", sanchi=("日高", "曰高"), **base_vals)
    r0 = _row("v1:2:right:3", "v1", 6, 1, uma_mei="イロハ", sanchi="函館")
    r2 = _row("v2:5:right:1", "v2", 7, 2, uma_mei=("イワヰ", "イワミ"), sanchi="日高",
              **dict(base_vals, nenrei="五"))
    rows = [r1, r0, r2]
    base = {}
    for r in rows:
        for f in ("uma_mei", "sanchi"):
            a, b = r.raws[f]["A"], r.raws[f]["B"]
            base[(r.row_id, f)] = Cell(r.vid, r.row_id, f, "確定" if a == b else "要確認",
                                       b, a, b, raw=b)
    horse = {r1.row_id: "h1", r0.row_id: "h0", r2.row_id: "h1"}
    order = ["v1", "v2"]
    cells = carry.carry_stages(rows, horse, ["uma_mei", "sanchi"], base, order, NO_LOOK,
                               review.human_values(decisions or {}))
    return review.build_queue(cells, base, {r.row_id: r for r in rows}, vols, order,
                              ["uma_mei", "sanchi"], decisions or {})


def test_build_queue_only_looked_cells_in_page_order():
    q = _queue()
    assert [i["id"] for i in q] == ["v1:2:left:0|sanchi", "v2:5:right:1|uma_mei"]
    first = q[0]
    assert first["candidates"] == [{"label": "案・B", "value": "曰高"},
                                   {"label": "A", "value": "日高"}]
    assert (first["koma"], first["side"], first["col"], first["horse"]) == (2, "left", 0, "イワイ")
    upd = q[1]                     # 既知の馬の更新の確認: 候補に登録値が並ぶ
    assert upd["stage"] == "更新の確認" and upd["known"]
    assert upd["candidates"][-1] == {"label": "登録値", "value": "イワイ"}


def test_build_queue_carries_decision():
    dec = {("v1:2:left:0", "sanchi"): {"row_id": "v1:2:left:0", "field": "sanchi",
                                        "value": "日高", "action": "採用", "at": ""}}
    q = _queue(dec)
    assert q[0]["decision"] == {"value": "日高", "action": "採用"}


def test_pilot_review_save_validation(tmp_path):
    with pytest.raises(ValueError):
        pr.save(tmp_path, {"row_id": "../x", "field": "sanchi", "value": "a", "action": "採用"})
    with pytest.raises(ValueError):
        pr.save(tmp_path, {"row_id": "s06a:111:right:0", "field": "taikou", "value": "a",
                           "action": "採用"})
    with pytest.raises(ValueError):
        pr.save(tmp_path, {"row_id": "s06a:111:right:0", "field": "sanchi", "value": " ",
                           "action": "直す"})
    rec = pr.save(tmp_path, {"row_id": "s06a:111:right:0", "field": "sanchi", "value": "日高",
                             "action": "採用"})
    assert rec["value"] == "日高"
    assert pr.undo(tmp_path, {"row_id": "s06a:111:right:0", "field": "sanchi"})["removed"]


def test_pilot_review_queue_merges_current_decisions(tmp_path):
    q = tmp_path / pr.QUEUE_REL
    q.parent.mkdir(parents=True)
    q.write_text(json.dumps({"meta": {}, "items": [
        {"id": "s06a:111:right:0|sanchi", "row_id": "s06a:111:right:0", "field": "sanchi",
         "decision": None}]}), encoding="utf-8")
    pr.save(tmp_path, {"row_id": "s06a:111:right:0", "field": "sanchi", "value": "",
                       "action": "保留"})
    d = pr.queue(tmp_path)
    assert d["items"][0]["decision"] == {"value": "", "action": "保留"}
    assert "error" in pr.queue(tmp_path / "none")


def test_rebuild_command_uses_saved_reader_dirs():
    cmd = pr.rebuild_command({"reader_dirs": {"B": "B_ft8u,s08a=B_ft9", "X": "y",
                                              "A": "A; rm -rf /"}})
    assert cmd[1:4] == ["-m", "tools.pilot", "run"]
    assert "--b" in cmd and "B_ft8u,s08a=B_ft9" in cmd
    assert "--a" not in cmd and "X" not in " ".join(cmd)


def test_routes():
    tok = "tok"
    assert rs.route("/t/tok/pr", tok) == ("pr", None)
    assert rs.route("/t/tok/pr/queue", tok) == ("pr_queue", None)
    assert rs.route("/t/tok/pr/save", tok) == ("pr_save", None)
    assert rs.route("/t/tok/pr/undo", tok) == ("pr_undo", None)
    assert rs.route("/t/tok/pr/rebuild", tok) == ("pr_rebuild", None)
    assert rs.route("/t/tok/pr/img/s06a%3A111%3Aright%3A0/sanchi?ctx=col", tok) == \
        ("pr_img", "s06a:111:right:0|sanchi")
    assert rs.route("/t/tok/pr/img/s06a:111:right:0/sanchi", tok) == \
        ("pr_img", "s06a:111:right:0|sanchi")
    assert rs.route("/t/tok/pr/img/..%2Fx/sanchi", tok) is None
    assert rs.route("/t/bad/pr", tok) is None


def test_build_queue_skips_cells_with_ground_truth():
    vols = {"v1": SimpleNamespace(title="競馬成績書 一")}
    r = _row("v1:2:left:0", "v1", 6, 1, uma_mei="イワイ", sanchi=("日高", "曰高"))
    base = {(r.row_id, f): Cell("v1", r.row_id, f, "確定" if f == "uma_mei" else "要確認",
                                r.raws[f]["B"], r.raws[f]["A"], r.raws[f]["B"], raw=r.raws[f]["B"])
            for f in ("uma_mei", "sanchi")}
    cells = carry.carry_stages([r], {r.row_id: "h"}, ["uma_mei", "sanchi"], base, ["v1"],
                               NO_LOOK, {})
    args = (cells, base, {r.row_id: r}, vols, ["v1"], ["uma_mei", "sanchi"], {})
    assert len(review.build_queue(*args)) == 1
    assert review.build_queue(*args, skip={(r.row_id, "sanchi")}) == []

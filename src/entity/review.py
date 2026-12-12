"""
本番の確認作業（人が見るセルだけを1枚ずつ出す。tools/pilot_review.py の画面）の材料。

- 確認待ちの一覧（キュー）: 判定（evaluate.row_stages ＋ 既知の馬の規則 carry.carry_stages）で
  人が見るセル（look）だけ。正解データのあるセル（人が原本で確かめ済み）は出さない。巻を季の順、ページ・列・項目の順に並べる。既知の馬の後の巻のセルは、
  前の巻で人が入れた値（登録）で変わるので、巻を終えたら作り直す（`tools.pilot run`、または
  画面の「作り直す」）。
- 人の判断（decisions）: samples/pilot/review/decisions.csv。セルごとに1行（同じセルは上書き）。
  action は 採用（候補のどれかをそのまま）・直す（打ち直した）・保留（後で見る）。採用・直すの値は
  判定に人の値として戻す（human_values）。保留は戻さない（採った値のまま・未確認）。
"""

from __future__ import annotations

import csv
import datetime
from pathlib import Path

from src.entity.textutil import norm
from src.normalize import unify_names

DECISIONS_REL = Path("samples") / "pilot" / "review" / "decisions.csv"
DECISION_COLS = ["row_id", "field", "value", "action", "at"]
ACTIONS = ("採用", "直す", "保留")
LABEL = {"uma_mei": "馬名", "shurui": "種類", "keiro": "毛色", "sei": "性", "nenrei": "年齢",
         "sanchi": "産地", "kubun_touroku": "登録区分", "chichi_uma": "父馬", "haha_uma": "母馬",
         "haha_no_fubo": "母ノ父母"}
REASON = {
    "要確認": "A・B が割れた（初めて出た馬）",
    "台帳": "人が確かめた値の台帳から採った（初めて出た馬）",
    "裏付け": "他の巻の読みが片方を支持（初めて出た馬）",
    "確定": "A・B 一致だが台帳の値と濁点等だけ違う、または登録区分の年が巻より後",
    "更新の確認": "A・B のどちらも登録値と一致しない（変化したか、読み違いか）",
    "見直し候補": "登録値が誤りかもしれない（後の巻の読みと食い違う）",
}


def load_decisions(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {(r["row_id"], r["field"]): r for r in csv.DictReader(f)}


def save_decision(path: Path, row_id: str, field: str, value: str, action: str,
                  now: datetime.datetime | None = None) -> dict:
    """1セルの判断を書く（同じセルは上書き）。"""
    if action not in ACTIONS:
        raise ValueError(f"action が不正です: {action!r}")
    if field not in LABEL or row_id.count(":") != 3:
        raise ValueError(f"セルの指定が不正です: {row_id} {field}")
    d = load_decisions(path)
    rec = {"row_id": row_id, "field": field, "value": value if action != "保留" else "",
           "action": action, "at": (now or datetime.datetime.now()).isoformat(timespec="seconds")}
    d[(row_id, field)] = rec
    _write(path, d)
    return rec


def _write(path: Path, d: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DECISION_COLS)
        w.writeheader()
        w.writerows(sorted(d.values(), key=lambda r: (r["row_id"], r["field"])))
    tmp.replace(path)


def delete_decision(path: Path, row_id: str, field: str) -> bool:
    """1セルの判断を消す（画面の「戻る」）。消したら True。"""
    d = load_decisions(path)
    if d.pop((row_id, field), None) is None:
        return False
    _write(path, d)
    return True


def human_values(decisions: dict) -> dict[tuple[str, str], str]:
    """判定に戻す人の値（比較用の正規化値）。保留は戻さない。"""
    return {k: norm(unify_names(d["value"], k[1]), k[1]) for k, d in decisions.items()
            if d.get("action") in ("採用", "直す")}


def _split_rid(rid: str) -> tuple[str, int, str, int]:
    vid, koma, side, col = rid.split(":")
    return vid, int(koma), side, int(col)


def build_queue(cells: dict, base: dict, rows_by: dict, vols: dict, order: list[str],
                fields: list[str], decisions: dict, skip: set | None = None) -> list[dict]:
    """人が見るセルの一覧。候補は A・B の読み（元の表記）、判定の案、既知の馬なら登録値。
    skip: 出さないセル（正解データのあるセル＝人が原本で確かめ済み）。"""
    out = []
    skip = skip or set()
    for (rid, f), cc in cells.items():
        if not cc.looked or (rid, f) in skip:
            continue
        c = base[(rid, f)]
        r = rows_by[rid]
        raws = r.raws.get(f, {})
        cands = []

        def add(label: str, value: str) -> None:
            if value is None:
                return
            for x in cands:
                if norm(x["value"], f) == norm(value, f):
                    x["label"] += "・" + label
                    return
            cands.append({"label": label, "value": value})
        known = cc.known and cc.stage in ("更新の確認", "見直し候補")
        proposal = c.raw or c.value
        if known and cc.read:
            proposal = cc.read
        add("案", proposal)
        add("A", raws.get("A", ""))
        add("B", raws.get("B", ""))
        if known and cc.reg:
            add("登録値", ("△" if f == "uma_mei" and cc.reg_mark else "") + cc.reg)
        name = cells.get((rid, "uma_mei"))
        vid, koma, side, col = _split_rid(rid)
        d = decisions.get((rid, f))
        out.append({
            "id": f"{rid}|{f}", "row_id": rid, "field": f, "label": LABEL.get(f, f),
            "vid": vid, "title": vols[vid].title, "koma": koma, "side": side, "col": col,
            "stage": cc.stage, "reason": REASON.get(cc.stage, ""), "known": bool(cc.known),
            "horse": (name.value if name is not None else ""),
            "candidates": cands,
            "decision": ({"value": d["value"], "action": d["action"]} if d else None),
        })
    vo = {v: i for i, v in enumerate(order)}
    fo = {f: i for i, f in enumerate(fields)}
    out.sort(key=lambda x: (vo.get(x["vid"], 99), x["koma"], x["side"] != "right", x["col"],
                            fo.get(x["field"], 99)))
    return out

"""
計画の物差し（docs/pilot_3vol_design.md §12・§13）: 行ごとの段階、人が見るセルの範囲ごとの
残る誤り、対応付けの正しさ（H1）、台帳の効きと学習曲線。

段階（行 × 項目ごと。年齢は季ごとに変わるので他巻と照らさない）:
- 確定   : この行の読み手A・Bが一致し、同じ馬の他の巻の一致した読みと矛盾しない。
- 台帳   : 確定でなく、この行の読みのうち人が確かめた値の台帳にあるものがちょうど1種類。
- 裏付け : 上のどれでもなく、この行の A・B が食い違い、他の巻の一致した読みが片方を支持。
- 要確認 : それ以外。仮置きは血統（父馬・母馬・母ノ父母）なら B、他は A。

正解データは評価にだけ使う。台帳は評価する巻を除いた巻の正解データから作る
（その巻を人がまだ確かめていない状態での効きを測るため）。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.entity.ledger import Ledger, add_manual_pages, from_gt
from src.entity.link import RowInfo
from src.entity.textutil import kansuji_to_int

STAGES = ("確定", "台帳", "裏付け", "要確認")
B_FIRST = {"chichi_uma", "haha_uma", "haha_no_fubo"}
NO_CROSS = {"nenrei"}           # 季ごとに変わる（他巻と照らさない）
REPORT_FIELDS = ("uma_mei", "sanchi", "chichi_uma", "haha_uma", "haha_no_fubo")


@dataclass
class Cell:
    vid: str
    row_id: str
    field: str
    stage: str
    value: str          # 比較用の正規化値
    a: str
    b: str
    raw: str = ""       # 採った読みの元の表記（「／」・旧字体を保つ）


def _agreed(r: RowInfo, f: str) -> str | None:
    v = r.reads.get(f, {})
    a, b = v.get("A"), v.get("B")
    return a if a is not None and a == b else None


def row_stages(rows: list[RowInfo], horse_of: dict[str, str], fields: list[str],
               ledger: Ledger | None = None) -> dict[tuple[str, str], Cell]:
    members: dict[str, list[RowInfo]] = defaultdict(list)
    for r in rows:
        members[horse_of[r.row_id]].append(r)
    out: dict[tuple[str, str], Cell] = {}
    for r in rows:
        for f in fields:
            reads = r.reads.get(f, {})
            a, b = reads.get("A") or "", reads.get("B") or ""
            own = _agreed(r, f)
            others = [] if f in NO_CROSS else [
                x for x in (_agreed(o, f) for o in members[horse_of[r.row_id]]
                            if o.row_id != r.row_id) if x is not None]
            raws = r.raws.get(f, {})
            picked = ledger.pick_raw(f, reads, raws) if ledger is not None else None
            raw = None
            if own is not None and all(x == own for x in others):
                stage, val = "確定", own
            elif picked is not None:
                stage, (val, raw) = "台帳", picked
            elif own is None and others and len(set(others)) == 1 and others[0] in reads.values():
                stage, val = "裏付け", others[0]
            else:
                stage, val = "要確認", (b if f in B_FIRST else a)
            if raw is None:
                rd = ("B" if f in B_FIRST else "A") if a == b or val not in (a, b) else \
                    ("A" if val == a else "B")
                raw = raws.get(rd, val)
            out[(r.row_id, f)] = Cell(r.vid, r.row_id, f, stage, val, a, b, raw)
    return out


def stage_table(cells: dict, gt: dict) -> dict[str, Counter]:
    """巻 → Counter（n、段階ごとの件数・誤り、全体の誤り）。正解のあるセルだけ。"""
    t: dict[str, Counter] = defaultdict(Counter)
    for k, c in cells.items():
        g = gt.get(k)
        if g is None:
            continue
        t[c.vid]["n"] += 1
        t[c.vid][c.stage] += 1
        t[c.vid][c.stage + "_err"] += c.value != g
        t[c.vid]["err"] += c.value != g
    return t


# 人が見るセルの範囲（見たセルは正しくなるとみなす）
SCENARIOS = (
    ("なし", lambda c: False),
    ("馬名の印だけ", lambda c: c.stage != "確定" and c.field == "uma_mei"),
    ("馬名・母ノ父母の印", lambda c: c.stage != "確定" and c.field in ("uma_mei", "haha_no_fubo")),
    ("要確認すべて", lambda c: c.stage == "要確認"),
    ("印すべて", lambda c: c.stage != "確定"),
)


def scenario_table(cells: dict, gt: dict, n_rows: int) -> list[tuple[str, float, float, dict]]:
    out = []
    for name, sees in SCENARIOS:
        look = 0
        res: Counter = Counter()
        n: Counter = Counter()
        for k, c in cells.items():
            g = gt.get(k)
            if g is None:
                continue
            n[c.field] += 1
            s = sees(c)
            look += s
            res[c.field] += (c.value != g and not s)
        total = sum(n.values())
        out.append((name, look / n_rows if n_rows else 0.0,
                    sum(res.values()) / total if total else 0.0,
                    {f: (res[f] / n[f] if n[f] else 0.0) for f in REPORT_FIELDS}))
    return out


def link_check(rows: list[RowInfo], horse_of: dict[str, str], gt: dict,
               season_year: dict[str, int]) -> tuple[int, list, list]:
    """正解データで対応付けを確かめる（H1）。
    矛盾: 同じ馬にまとめた組で、生年が違う、または馬名も母も違う。
    見落とし: 別の馬にされたが、馬名・母・生年がすべて一致する行の組。"""
    def birth(rid: str):
        n = kansuji_to_int(gt.get((rid, "nenrei")) or "")
        return None if n is None else season_year[rid.split(":")[0]] - n

    members: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        members[horse_of[r.row_id]].append(r.row_id)
    pairs = [(a, b) for ms in members.values() for i, a in enumerate(ms) for b in ms[i + 1:]]
    bad = [(a, b) for a, b in pairs
           if not (birth(a) == birth(b) and (gt.get((a, "haha_uma")) == gt.get((b, "haha_uma"))
                                             or gt.get((a, "uma_mei")) == gt.get((b, "uma_mei"))))]
    idx: dict[tuple, list[str]] = defaultdict(list)
    for r in rows:
        k = (gt.get((r.row_id, "uma_mei")), gt.get((r.row_id, "haha_uma")), birth(r.row_id))
        if None not in k and k[0]:
            idx[k].append(r.row_id)
    miss = [ids for ids in idx.values() if len({horse_of[i] for i in ids}) > 1]
    return len(pairs), bad, miss


def ledger_for(test_vid: str, gt: dict, vids: list[str], samples: Path | None,
               manual_vid: str | None, train: tuple[str, ...] | None = None,
               gt_raw: dict | None = None) -> Ledger:
    """test_vid を評価するための台帳。train を省くと test_vid 以外のすべての巻。
    manual_vid の巻（単巻パイプラインで人が確かめた巻）が台帳に入るときは、その巻の
    正解データ全ページ（samples/pageXX_side_manual.csv）も足す。"""
    use = set(train) if train is not None else {v for v in vids if v != test_vid}
    led = from_gt(gt, use, gt_raw)
    if samples is not None and manual_vid in use:
        add_manual_pages(led, sorted(samples.glob("page*_manual.csv")), manual_vid + "(全ページ)")
    return led


def evaluate(rows: list[RowInfo], horse_of: dict[str, str], gt: dict, fields: list[str],
             vids: list[str], samples: Path | None = None,
             manual_vid: str | None = None, gt_raw: dict | None = None) -> dict:
    """台帳なし・台帳あり（評価する巻を除く）の段階表と、人が見るセルの表。"""
    plain = row_stages(rows, horse_of, fields)
    with_ledger: dict = {}
    for v in vids:
        led = ledger_for(v, gt, vids, samples, manual_vid, gt_raw=gt_raw)
        cells = row_stages(rows, horse_of, fields, led)
        with_ledger.update({k: c for k, c in cells.items() if c.vid == v})
    n_rows = len({r.row_id for r in rows if any((r.row_id, f) in gt for f in fields)})
    return {
        "plain": plain, "ledger": with_ledger,
        "stages_plain": stage_table(plain, gt), "stages_ledger": stage_table(with_ledger, gt),
        "scen_plain": scenario_table(plain, gt, n_rows),
        "scen_ledger": scenario_table(with_ledger, gt, n_rows),
    }


def learning_curve(rows: list[RowInfo], horse_of: dict[str, str], gt: dict, fields: list[str],
                   test_vid: str, train_sets: list[tuple[str, ...]], vids: list[str],
                   samples: Path | None = None, manual_vid: str | None = None,
                   gt_raw: dict | None = None) -> list:
    """台帳に入れる巻を変えたときの、test_vid の要確認の件数と誤り。"""
    out = []
    for train in train_sets:
        led = ledger_for(test_vid, gt, vids, samples, manual_vid, train, gt_raw)
        cells = {k: c for k, c in row_stages(rows, horse_of, fields, led).items()
                 if c.vid == test_vid}
        t = stage_table(cells, gt)[test_vid]
        out.append((train, led.size(), t["要確認"], t["err"], t["n"]))
    return out


def _p(a: float) -> str:
    return f"{a * 100:.1f}%"


LABEL = {"uma_mei": "馬名", "sanchi": "産地", "chichi_uma": "父馬", "haha_uma": "母馬",
         "haha_no_fubo": "母ノ父母"}


def report_section(rows: list[RowInfo], horse_of: dict[str, str], gt: dict, fields: list[str],
                   vols: dict, samples: Path | None, gt_raw: dict | None = None) -> str:
    """報告（report.md）に載せる §13 の物差し。gt は fields に絞ったもの。"""
    gt = {k: v for k, v in gt.items() if k[1] in fields}
    vids = [v for v in vols if any(k[0].split(":")[0] == v for k in gt)]
    if not vids:
        return ""
    manual = next((v for v in vids if vols[v].ground_truth), None)
    r = evaluate(rows, horse_of, gt, fields, vids, samples, manual, gt_raw)
    out: list[str] = []
    w = out.append
    w("## 計画の物差し（設計書 §13）\n")
    w("行ごとの段階（主要10項目）。台帳＝評価する巻を除いた巻で人が確かめた値"
      f"（{manual} は単巻パイプラインの正解データ全ページも含む）。\n")
    for key, title in (("stages_plain", "台帳なし"), ("stages_ledger", "台帳あり")):
        w(f"{title}:\n")
        w("| 巻 | セル | 確定（誤り） | 台帳（誤り） | 裏付け（誤り） | 要確認（誤り） | 人が見ない場合の誤り |")
        w("|---|---|---|---|---|---|---|")
        for v in vids:
            t = r[key][v]
            n = t["n"]
            cols = " | ".join(f"{_p(t[s] / n)}（{t[s + '_err']}）" for s in STAGES)
            w(f"| {vols[v].title} | {n} | {cols} | {t['err']}（{_p(t['err'] / n)}） |")
        w("")
    w("人が見るセルの範囲ごとの、1行あたりの件数と残る誤り（台帳あり・全巻）:\n")
    w("| 人が見るセル | 件数／行 | 残る誤り | " + " | ".join(LABEL[f] for f in REPORT_FIELDS) + " |")
    w("|---" * (3 + len(REPORT_FIELDS)) + "|")
    for name, look, err, per in r["scen_ledger"]:
        w(f"| {name} | {look:.2f} | {_p(err)} | " + " | ".join(_p(per[f]) for f in REPORT_FIELDS) + " |")
    w("")
    w("台帳に入れる巻を変えたときの要確認（学習曲線）:\n")
    w("| 評価する巻 | 台帳に入れた巻 | 台帳の値の数 | 要確認 | 人が見ない場合の誤り |")
    w("|---|---|---|---|---|")
    for test in vids:
        others = [v for v in vids if v != test]
        sets = [()] + [(o,) for o in others] + ([tuple(others)] if len(others) > 1 else [])
        for train, size, unres, err, n in learning_curve(rows, horse_of, gt, fields, test, sets,
                                                         vids, samples, manual, gt_raw):
            w(f"| {vols[test].title} | {'・'.join(vols[t].title for t in train) or 'なし'} "
              f"| {size} | {unres} | {err}（{_p(err / n)}） |")
    w("")
    n, bad, miss = link_check(rows, horse_of, gt, {v: vols[v].season_year for v in vols})
    w(f"対応付け（H1）を正解データで確かめた結果: 同じ馬にまとめた行の組 {n}、"
      f"矛盾（生年が違う、または馬名も母も違う） {len(bad)}、見落とし {len(miss)}。")
    for a, b in bad[:10]:
        w(f"- 矛盾: {a} {gt.get((a, 'uma_mei'))} ／ {b} {gt.get((b, 'uma_mei'))}")
    w("")
    return "\n".join(out)


def export_translation(rows: list[RowInfo], horse_of: dict[str, str], gt: dict, gt_raw: dict,
                       fields: list[str], vols: dict, samples: Path | None, path: Path) -> None:
    """翻刻の層の出力（行 × 項目ごとの段階と値、両方の読み）。台帳はその巻を除いた巻で
    人が確かめた値から作る。"""
    import csv
    vids = list(vols)
    manual = next((v for v in vids if vols[v].ground_truth), None)
    rows_by = {r.row_id: r for r in rows}
    out = []
    for v in vids:
        led = ledger_for(v, gt, vids, samples, manual, gt_raw=gt_raw)
        cells = row_stages(rows, horse_of, fields, led)
        out += [c for c in cells.values() if c.vid == v]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "field", "stage", "value", "A", "B"])
        for c in sorted(out, key=lambda c: (c.row_id, fields.index(c.field))):
            w.writerow([c.row_id, c.field, c.stage, c.raw,
                        rows_by[c.row_id].raws.get(c.field, {}).get("A", ""),
                        rows_by[c.row_id].raws.get(c.field, {}).get("B", "")])

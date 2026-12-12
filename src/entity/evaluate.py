"""
計画の物差し（docs/pilot_3vol_design.md §12・§13）: 行ごとの段階、人が見るセルの範囲ごとの
残る誤り、対応付けの正しさ（H1）、台帳の効きと学習曲線。

段階（行 × 項目ごと。年齢は季ごとに変わるので他巻と照らさない）:
- 確定   : この行の読み手A・Bが一致し、同じ馬の他の巻の一致した読みと矛盾しない。
           食い違っても、差が濁点・半濁点／長音／ヱ・ヰ 以外なら確定とする
           （巻ごとの印刷の違いがほとんど。crossvol.flag_kind）。
           A・B が一致して他の巻とも矛盾しなくても、値が台帳に無く、台帳の値と濁点・半濁点／長音／
           ヱ・ヰだけが違うなら要確認にする（Ledger.near_fragile。両読み手がそろって濁点を落とす）。
           登録区分の年が巻の年より後（12春の巻に「十三秋」）なら、一致していても要確認。
- 読み手の癖: A・B の差が「B にだけ濁点・ヱ・ヰがある」形だけなら B を採る（crossvol.prefer_b_marks）。
           人は見ない。
- 読み手の癖: 馬名の「△」を A だけが読んだ形（B は落とすか先頭1字違い）なら A を採る（crossvol.prefer_a_name_mark）。
- 他巻で補完: 採った値の [不明] を、同じ馬の他の巻の値で埋めた（crossvol.fill_unknown）。
           人は見ない。評価では推定と同じ扱い（正解の字と合っているかは数える）。
- 台帳   : 確定でなく、この行の読みのうち人が確かめた値の台帳にあるものがちょうど1種類。
- 裏付け : 上のどれでもなく、この行の A・B が食い違い、他の巻の一致した読みが片方を支持。
- 要確認 : それ以外。仮置きは血統（父馬・母馬・母ノ父母）なら B、他は A。

正解データは評価にだけ使う。台帳は評価する巻を除いた巻の正解データから作る
（その巻を人がまだ確かめていない状態での効きを測るため）。

正解データとエラッタ（Truth）: 読み手が読むのは版面の字なので、評価は正解データ（原本
どおりの翻刻）と比べる。台帳と [不明] の補完の元には、エラッタの正しい値を採る（原本の
誤植を台帳に入れない）。エラッタの kind=推定 のセル、および正解データの [不明] を他の巻の
正解データで埋めたセルは、版面で確かめた値ではないので評価から外す。
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.entity.crossvol import (UNKNOWN, breed_token_fix, fill_unknown, flag_kind, name_mark_only,
                                 prefer_a_name_mark,
                                 prefer_b_marks)
from src.entity.ledger import Ledger, add_manual_pages, from_gt
from src.entity.link import RowInfo
from src.entity.textutil import drop_name_marks, kansuji_to_int, norm

STAGES = ("確定", "読み手の癖", "他巻で補完", "台帳", "裏付け", "要確認")
NO_LOOK = ("確定", "読み手の癖", "他巻で補完")     # 人が見ない段階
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


def _mkey(f: str, v: str) -> str:
    """巻をまたいで比べる鍵。馬名は印（△）を外す。"""
    return drop_name_marks(v) if f == "uma_mei" else v


_KUBUN_YEAR = re.compile(r"^[一二三四五六七八九十]+")


def kubun_after_volume(v: str, season_year: int) -> bool:
    """登録区分の年（「十三秋／札抽」の十三）が巻の年より後＝ありえない（両読み手がそろって誤読）。

    季は比べない: 春の巻に同じ年の秋の登録が載る（秋の抽籤馬として先に登録だけされた未出走馬。
    12春 コマ154 イマイギオン・イサム「十二秋／札抽」、ユーザー確認）。"""
    m = _KUBUN_YEAR.match(v or "")
    n = kansuji_to_int(m.group()) if m else None
    return n is not None and n > season_year


def _agreed(r: RowInfo, f: str, breed_fix: bool = True) -> str | None:
    v = r.reads.get(f, {})
    a, b = v.get("A"), v.get("B")
    if a is not None and a == b:
        return a
    if f == "uma_mei" and a and b:
        return name_mark_only(a, b)     # △の有無だけの差は一致とみなし、△の付いた方
    if breed_fix and f in B_FIRST and a and b:   # 種類トークンの語彙外1字違いだけの差は、語彙にある方
        raws = r.raws.get(f, {})
        side = breed_token_fix(raws.get("A") or a, raws.get("B") or b, f)
        if side:
            return v[side]
    return None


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
            # 他の巻の裏付けには、種類トークンの直し（breed_token_fix）で決めた値は使わない
            others = [] if f in NO_CROSS else [
                x for x in (_agreed(o, f, breed_fix=False) for o in members[horse_of[r.row_id]]
                            if o.row_id != r.row_id) if x is not None]
            if own is not None and a != b and f in B_FIRST and any(x != own for x in others):
                # 種類トークンの直しで決めた値が他の巻の一致した値と食い違う＝両方の読みが誤りうる
                # （12春 コマ152 左 列4: A「内洋」B「※洋」、他の4巻は「濠洋」）。人に回す
                own = None
            if own is not None and f == "kubun_touroku" and kubun_after_volume(own, r.season_year):
                # 登録区分は巻をまたいで変わりうる（再登録。複数巻の馬185頭中18頭）ので他巻には寄せない。
                # 巻の年より後の年はありえないので人に回す（12春 コマ154 右 列2: A・B とも「十三秋」）
                own = None
            raws = r.raws.get(f, {})
            picked = ledger.pick_raw(f, reads, raws) if ledger is not None else None
            raw = None
            if own is not None and all(x == own or not flag_kind(own, x) for x in others):
                stage, val = "確定", own
            elif picked is not None:
                stage, (val, raw) = "台帳", picked
            elif own is None and a and b and prefer_b_marks(a, b):
                stage, val = "読み手の癖", b
            elif own is None and f == "uma_mei" and a and b and prefer_a_name_mark(a, b):
                stage, val = "読み手の癖", a
            elif own is None and others and len({_mkey(f, x) for x in others}) == 1 and \
                    any(_mkey(f, x) == _mkey(f, others[0]) for x in reads.values() if x):
                # 他の巻の一致した値が、この行のどちらかの読みと同じ（馬名は印△を外して比べ、
                # この行の読みを採る＝印は印字どおり）
                stage = "裏付け"
                val = next(x for x in (a, b) if x and _mkey(f, x) == _mkey(f, others[0]))
            else:
                stage, val = "要確認", (b if f in B_FIRST else a)
            if raw is None:
                rd = ("B" if f in B_FIRST else "A") if a == b or val not in (a, b) else \
                    ("A" if val == a else "B")
                raw = raws.get(rd, val)
            if stage == "確定" and ledger is not None and f not in NO_CROSS and \
                    ledger.near_fragile(f, val, raw):
                stage = "要確認"
            if UNKNOWN in (raw or "") and f not in NO_CROSS:
                filled = fill_unknown(raw, _fill_sources(r, f, members[horse_of[r.row_id]], ledger))
                if filled is not None:
                    stage, raw, val = "他巻で補完", filled, norm(filled, f)
            out[(r.row_id, f)] = Cell(r.vid, r.row_id, f, stage, val, a, b, raw)
    return out


def _fill_sources(r: RowInfo, f: str, members: list[RowInfo], ledger: Ledger | None) -> list[str]:
    """[不明] の補完の元: 同じ馬の他の行の、人が確かめた値（台帳の巻）か、A・Bが一致した値。"""
    out = []
    for o in members:
        if o.row_id == r.row_id:
            continue
        v = ledger.cells.get((o.row_id, f)) if ledger is not None else None
        agreed = _agreed(o, f) if v is None else None
        if agreed is not None:
            rd = "B" if o.reads.get(f, {}).get("A") != agreed else "A"
            v = o.raws.get(f, {}).get(rd)
        if v:
            out.append(v)
    return out


@dataclass
class Truth:
    """評価に使う正解データ。score は比べる値（原本どおり。推定のセルを除く）、led・led_raw は
    台帳と補完の元（エラッタの正しい値・補完後）。"""
    score: dict
    led: dict
    led_raw: dict
    suitei: list            # [(row_id, 項目, 翻刻, 正しい値)] エラッタ kind=推定
    filled: list            # [(row_id, 項目, 翻刻, 補完後)] 正解データの [不明] を他巻で補完
    errata: dict            # validate_csv.load_errata の形（単巻の正解データ用）


def prepare_truth(gt: dict, gt_raw: dict, horse_of: dict[str, str],
                  errata_cell: dict | None = None, errata: dict | None = None) -> Truth:
    """errata_cell: (row_id, 項目) → エラッタの登録。"""
    errata_cell = errata_cell or {}
    led_raw = dict(gt_raw)
    suitei = []
    for k, e in errata_cell.items():
        if k not in gt_raw:
            continue
        corr = (e.get("corrected") or "").strip()
        if corr:
            led_raw[k] = corr
        if e.get("kind") == "推定":
            suitei.append((k[0], k[1], gt_raw[k], corr))
    members: dict[str, list[str]] = defaultdict(list)
    for rid in {k[0] for k in gt_raw}:
        if rid in horse_of:
            members[horse_of[rid]].append(rid)
    filled = []
    for (rid, f), v in sorted(gt_raw.items()):
        if UNKNOWN not in (led_raw[(rid, f)] or "") or f in NO_CROSS or rid not in horse_of:
            continue
        src = [led_raw[(o, f)] for o in members[horse_of[rid]]
               if o != rid and led_raw.get((o, f))]
        x = fill_unknown(led_raw[(rid, f)], src)
        if x is not None:
            filled.append((rid, f, v, x))
            led_raw[(rid, f)] = x
    drop = {(r, f) for r, f, *_ in suitei + filled}
    led = {k: (norm(v, k[1]) if (k in errata_cell or k in drop) else gt[k])
           for k, v in led_raw.items() if k in gt}
    return Truth({k: v for k, v in gt.items() if k not in drop}, led, led_raw,
                 suitei, filled, errata or {})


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
    ("馬名の印だけ", lambda c: c.stage not in NO_LOOK and c.field == "uma_mei"),
    ("馬名・母ノ父母の印", lambda c: c.stage not in NO_LOOK
     and c.field in ("uma_mei", "haha_no_fubo")),
    ("要確認すべて", lambda c: c.stage == "要確認"),
    ("印すべて", lambda c: c.stage not in NO_LOOK),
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
        if (r.row_id, "uma_mei") in gt:     # 正解データのある行だけ（新しい巻はまだ無い）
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


def ledger_for(test_vid: str, truth: Truth, vids: list[str], samples: Path | None,
               manual_vid: str | None, train: tuple[str, ...] | None = None) -> Ledger:
    """test_vid を評価するための台帳。train を省くと test_vid 以外のすべての巻。
    manual_vid の巻（単巻パイプラインで人が確かめた巻）が台帳に入るときは、その巻の
    正解データ全ページ（samples/pageXX_side_manual.csv）も足す。"""
    use = set(train) if train is not None else {v for v in vids if v != test_vid}
    led = from_gt(truth.led, use, truth.led_raw)
    if samples is not None and manual_vid in use:
        add_manual_pages(led, sorted(samples.glob("page*_manual.csv")), manual_vid + "(全ページ)",
                         truth.errata)
    return led


def evaluate(rows: list[RowInfo], horse_of: dict[str, str], truth: Truth, fields: list[str],
             vids: list[str], samples: Path | None = None,
             manual_vid: str | None = None) -> dict:
    """台帳なし・台帳あり（評価する巻を除く）の段階表と、人が見るセルの表。"""
    gt = truth.score
    plain = row_stages(rows, horse_of, fields)
    with_ledger: dict = {}
    for v in vids:
        led = ledger_for(v, truth, vids, samples, manual_vid)
        cells = row_stages(rows, horse_of, fields, led)
        with_ledger.update({k: c for k, c in cells.items() if c.vid == v})
    n_rows = len({r.row_id for r in rows if any((r.row_id, f) in gt for f in fields)})
    return {
        "plain": plain, "ledger": with_ledger,
        "stages_plain": stage_table(plain, gt), "stages_ledger": stage_table(with_ledger, gt),
        "scen_plain": scenario_table(plain, gt, n_rows),
        "scen_ledger": scenario_table(with_ledger, gt, n_rows),
    }


def learning_curve(rows: list[RowInfo], horse_of: dict[str, str], truth: Truth,
                   fields: list[str], test_vid: str, train_sets: list[tuple[str, ...]],
                   vids: list[str], samples: Path | None = None,
                   manual_vid: str | None = None) -> list:
    """台帳に入れる巻を変えたときの、test_vid の要確認の件数と誤り。"""
    out = []
    for train in train_sets:
        led = ledger_for(test_vid, truth, vids, samples, manual_vid, train)
        cells = {k: c for k, c in row_stages(rows, horse_of, fields, led).items()
                 if c.vid == test_vid}
        t = stage_table(cells, truth.score)[test_vid]
        out.append((train, led.size(), t["要確認"], t["err"], t["n"]))
    return out


def _p(a: float) -> str:
    return f"{a * 100:.1f}%"


LABEL = {"uma_mei": "馬名", "sanchi": "産地", "chichi_uma": "父馬", "haha_uma": "母馬",
         "haha_no_fubo": "母ノ父母"}


def report_section(rows: list[RowInfo], horse_of: dict[str, str], truth: Truth,
                   fields: list[str], vols: dict, samples: Path | None) -> str:
    """報告（report.md）に載せる §13 の物差し。"""
    truth = Truth({k: v for k, v in truth.score.items() if k[1] in fields},
                  truth.led, truth.led_raw, truth.suitei, truth.filled, truth.errata)
    gt = truth.score
    vids = [v for v in vols if any(k[0].split(":")[0] == v for k in gt)]
    if not vids:
        return ""
    manual = next((v for v in vids if vols[v].ground_truth), None)
    r = evaluate(rows, horse_of, truth, fields, vids, samples, manual)
    out: list[str] = []
    w = out.append
    w("## 計画の物差し（設計書 §13）\n")
    w("行ごとの段階（主要10項目）。台帳＝評価する巻を除いた巻で人が確かめた値"
      f"（{manual} は単巻パイプラインの正解データ全ページも含む）。\n")
    for key, title in (("stages_plain", "台帳なし"), ("stages_ledger", "台帳あり")):
        w(f"{title}:\n")
        w("| 巻 | セル | " + " | ".join(f"{st}（誤り）" for st in STAGES) + " | 人が見ない場合の誤り |")
        w("|---" * (3 + len(STAGES)) + "|")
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
        for train, size, unres, err, n in learning_curve(rows, horse_of, truth, fields, test, sets,
                                                         vids, samples, manual):
            w(f"| {vols[test].title} | {'・'.join(vols[t].title for t in train) or 'なし'} "
              f"| {size} | {unres} | {err}（{_p(err / n)}） |")
    w("")
    w(carry_section(rows, horse_of, truth, r["ledger"], vids, vols))
    n, bad, miss = link_check(rows, horse_of, truth.led, {v: vols[v].season_year for v in vols})
    w(f"対応付け（H1）を正解データで確かめた結果: 同じ馬にまとめた行の組 {n}、"
      f"矛盾（生年が違う、または馬名も母も違う） {len(bad)}、見落とし {len(miss)}。")
    for a, b in bad[:10]:
        w(f"- 矛盾: {a} {gt.get((a, 'uma_mei'))} ／ {b} {gt.get((b, 'uma_mei'))}")
    w("")
    fills = sorted(((k, c) for k, c in r["ledger"].items() if c.stage == "他巻で補完"),
                   key=lambda x: x[0])
    w(f"[不明] を他の巻で補完したセル（台帳あり）: {len(fills)}件"
      + (f"、うち正解データと合わない {sum(c.value != gt[k] for k, c in fills if k in gt)}件"
         if fills else "") + "。\n")
    for k, c in fills:
        w(f"- {k[0]} {LABEL.get(k[1], k[1])}: A「{c.a}」B「{c.b}」→「{c.raw}」"
          f"（正解データ: {truth.led_raw.get(k, 'なし')}）")
    if fills:
        w("")
    w(f"正解データのうち評価から外したセル: エラッタの推定 {len(truth.suitei)}件、"
      f"[不明] を他の巻の正解データで補完 {len(truth.filled)}件。\n")
    for rid, f, before, after in truth.filled:
        w(f"- 補完: {rid} {LABEL.get(f, f)}「{before}」→「{after}」")
    if truth.filled:
        w("")
    return "\n".join(out)


def data_truth(truth: Truth) -> dict:
    """データの層の正解: 正解データにエラッタの正しい値を当てたもの（原本の誤植は直した値）。
    人が見たセルに人が入れるのもこの値。評価から外したセル（推定・補完）は除いたまま。"""
    return {k: truth.led.get(k, v) for k, v in truth.score.items()}


def carry_section(rows: list[RowInfo], horse_of: dict[str, str], truth: Truth, base: dict,
                  vids: list[str], vols: dict) -> str:
    """既知の馬は登録し直さない（src/entity/carry.py）の効果。巻を季の順に処理する。"""
    from src.entity import carry
    order = sorted(vids, key=lambda v: vols[v].season_order)
    fields = sorted({k[1] for k in base})
    gt = data_truth(truth)
    cells = carry.carry_stages(rows, horse_of, fields, base, order, NO_LOOK, gt)
    t = carry.carry_table(cells, base, gt, NO_LOOK, horse_of)
    out = ["既知の馬は登録し直さない（設計書「全巻のデータ化の形」）。巻を "
           + " → ".join(vols[v].title for v in order) + " の順に処理し、先の巻で登録した同じ馬の"
           "値を使う。既知の馬で人が見るのは「更新の確認」（馬名・性・登録区分で A・B のどちらも"
           "登録値と一致しない、A だけが △ を読んだ）と「見直し候補」（種類・毛色・血統の種類"
           "トークン）だけ。人が見ないで残る誤りのうち、既知の馬のものを「印字の揺れ」（同じ馬の"
           "他の巻の正解データと同じ値）・「更新の取りこぼし」（馬名・性・登録区分）・「誤り」"
           "（登録値の誤り）に分ける。（ ）内の「変化」は人が見たセルのうち正解データが登録値と"
           "違ったもの、注記の「正」はこの巻の正解データと一致したもの。正解はエラッタの正しい値を当てた"
           "もの（原本の誤植は直した値。今の判定の誤りもこれで数える）。\n",
           "| 巻 | 既知の馬 | 人が見る 今→新 | 内訳（初見／更新の確認（変化）／見直し候補（変化）） "
           "| 見ない誤り 今→新 | 内訳（初見／揺れ／取りこぼし／誤り） | 注記（正） |",
           "|---|---|---|---|---|---|---|"]
    tot = Counter()
    for v in order:
        K = t[v]
        tot.update(K)
        out.append(_carry_row(vols[v].title, K))
    out.append(_carry_row("計", tot))
    out.append("")
    return "\n".join(out)


def _carry_row(title: str, K: Counter) -> str:
    return (f"| {title} | {K['rows_known']}/{K['rows']} | {K['base_look']}→{K['look']} "
            f"| {K['look_初見']}／{K['look_更新の確認']}（{K['更新の確認_real']}）"
            f"／{K['look_見直し候補']}（{K['見直し候補_real']}） "
            f"| {K['base_err']}→{K['err']} "
            f"| {K['err_new']}／{K['err_variant']}／{K['err_update']}／{K['err_wrong']} "
            f"| {K['note']}（{K['note_ok']}） |")


def export_translation(rows: list[RowInfo], horse_of: dict[str, str], truth: Truth,
                       fields: list[str], vols: dict, samples: Path | None, path: Path) -> None:
    """翻刻の層の出力（行 × 項目ごとの段階と値、両方の読み）。台帳はその巻を除いた巻で
    人が確かめた値から作る。"""
    import csv
    vids = list(vols)
    manual = next((v for v in vids if vols[v].ground_truth), None)
    rows_by = {r.row_id: r for r in rows}
    out = []
    for v in vids:
        led = ledger_for(v, truth, vids, samples, manual)
        cells = row_stages(rows, horse_of, fields, led)
        out += [c for c in cells.values() if c.vid == v]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "field", "stage", "value", "A", "B"])
        for c in sorted(out, key=lambda c: (c.row_id, fields.index(c.field))):
            w.writerow([c.row_id, c.field, c.stage, c.raw,
                        rows_by[c.row_id].raws.get(c.field, {}).get("A", ""),
                        rows_by[c.row_id].raws.get(c.field, {}).get("B", "")])


def export_data(rows: list[RowInfo], horse_of: dict[str, str], truth: Truth,
                fields: list[str], vols: dict, samples: Path | None, path: Path,
                queue_meta: dict | None = None, data_dir: Path | None = None) -> None:
    """データの層の出力（設計書「全巻のデータ化の形」）。巻を季の順に処理し、既知の馬は登録値、
    初見の馬は今の段階判定の値。人が見るセルは、評価では正解データを人の値として登録に回す
    （出力の「値」は人が見る前の値）。血統の読みと登録値が名前の単位で違う組は同じフォルダの
    variants.csv に書く（固定置換の候補。python -m tools.promote_fixed --variants）。
    完成する馬データは horse_master.csv（馬1頭1行）・horse_appearances.csv（出現の履歴）・
    horse_variants.csv（表記の記録）で、data_dir（既定は path と同じフォルダ。tools.pilot run では
    git に入れる data/pilot/）に書く。"""
    import csv
    from src.entity import carry
    vids = list(vols)
    manual = next((v for v in vids if vols[v].ground_truth), None)
    base: dict = {}
    for v in vids:
        led = ledger_for(v, truth, vids, samples, manual)
        base.update({k: c for k, c in row_stages(rows, horse_of, fields, led).items()
                     if c.vid == v})
    order = sorted(vids, key=lambda v: vols[v].season_order)
    registry: dict = {}
    cells = carry.carry_stages(rows, horse_of, fields, base, order, NO_LOOK, data_truth(truth),
                               registry)
    rows_by = {r.row_id: r for r in rows}
    if samples is not None:
        _export_review_queue(rows, horse_of, fields, vols, samples, base, order, rows_by,
                             path.with_name("review_queue.json"), queue_meta or {})
    master, appear, notes = carry.horse_records(registry, horse_of, cells)
    name_of = {m["horse_id"]: m["uma_mei"] for m in master}
    for d in notes:
        d["uma_mei"] = name_of.get(d["horse_id"], "")
    for name, recs in (("horse_master.csv", master), ("horse_appearances.csv", appear),
                       ("horse_variants.csv", notes)):
        if not recs:
            continue
        ddir = data_dir or path.parent
        ddir.mkdir(parents=True, exist_ok=True)
        with open(ddir / name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0]))
            w.writeheader()
            w.writerows(recs)
    vpath = path.with_name("variants.csv")
    with open(vpath, "w", encoding="utf-8", newline="") as f:
        cols = ["read", "registered", "field", "stage", "row_id", "vid", "horse", "reg_human"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(carry.variant_pairs(cells))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "field", "horse_id", "known", "stage", "look", "value", "registered",
                    "note", "A", "B"])
        for k, cc in sorted(cells.items(), key=lambda x: (order.index(x[1].vid), x[0][0],
                                                          fields.index(x[0][1]))):
            raws = rows_by[cc.row_id].raws.get(cc.field, {})
            w.writerow([cc.row_id, cc.field, horse_of[cc.row_id], int(cc.known), cc.stage,
                        int(bool(cc.looked)), cc.value, cc.reg, cc.note,
                        raws.get("A", ""), raws.get("B", "")])


def _export_review_queue(rows, horse_of, fields, vols, samples: Path, base: dict, order: list,
                         rows_by: dict, path: Path, meta: dict) -> None:
    """本番の確認作業の一覧（src/entity/review.py）。人の値は正解データではなく、確認画面で人が
    入れた判断（samples/pilot/review/decisions.csv）を使う。"""
    import json
    from src.entity import carry, review
    dec = review.load_decisions(samples.parent / review.DECISIONS_REL)
    cells = carry.carry_stages(rows, horse_of, fields, base, order, NO_LOOK,
                               review.human_values(dec))
    items = review.build_queue(cells, base, rows_by, vols, order, fields, dec)
    path.write_text(json.dumps({"meta": meta, "items": items}, ensure_ascii=False),
                    encoding="utf-8")

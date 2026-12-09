"""
既知の馬は登録済みの値を流用する（実験。docs/pilot_3vol_design.md「全巻のテキスト化に向けた案」）。

巻を季の順に処理し、先の巻で登録された同じ馬の値を、後の巻の判定に使う。

1. 流用に使う紐付け（strict_link）: 今の対応付け（link.py、ゆるい）でまとめられた馬のうち、
   次をすべて満たす先の巻の行があるときだけ「既知の馬」とする。満たさなければ初見の馬。
   - 馬名が一致する（括弧書きの注記は外して比べる）。1字違いは、濁点・半濁点／長音／ヱ・ヰの差
     （読み手の癖）だけ許す。
   - アラブ血量が両方にあれば一致する。
   - 生年が一致する（±1 は許さない。全兄弟は生年と性でしか分けられない）。
   - 性が一致する（先が牡・後が騸だけ変化を許す）。
   - 母馬が一致する（類似度 0.75 以上）。
   - 父馬が矛盾しない（類似度 0.3 以上。父馬は印字の揺れがあるので一致までは求めない）。
2. 既知の馬のセル（年齢・性を除く）:
   - A か B が登録値と一致 → 流用（人は見ない）。
   - 母ノ父母でそれ以外 → 人が見る（印字が潰れて読みにくく、A・B が割れやすい）。
   - 他の項目でそれ以外 → 登録値を流用（人は見ない）。A=B で登録値と違う値が読めたときは、
     差が読み手の癖（濁点・長音・ヱ・ヰ）で説明できなければ「この巻ではこう読める（未確認）」
     の注記にする（翻刻の層の表記。馬の値は登録値）。癖は印を落とす向きにしか出ないので、
     A=B の方が印が多い差（トリニチースクヱーア と スクエーア 等）は印字の違いとして注記する。
   - 馬名に改名・舊名の注記がある行は馬名を流用しない（注記は巻ごとに変わる）。
3. 初見の馬のセルは今の段階判定（evaluate.row_stages）のまま。
4. 登録: 巻を処理し終えたら、人が見たセルは人の値（評価では正解データ）・見なかったセルは採った
   値を登録する。登録値は「人が確かめたか」を持ち、後の巻で人が見た値で上書きする（人が見て
   いない誤読が後の巻へ流れ続けるのを止める）。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from src.entity.crossvol import flag_kind
from src.entity.link import RowInfo
from src.entity.textutil import NAME_MARKS, levenshtein, similarity

NO_CARRY = {"nenrei", "sei"}          # 季ごとに変わる／正当に変わりうる
_MARKS = set("ヱヰー一") | {"\u3099", "\u309a"}


def _n_marks(s: str) -> int:
    import unicodedata
    return sum(c in _MARKS for c in unicodedata.normalize("NFD", s))


def reader_quirk(own: str, reg: str) -> bool:
    """A=B の読み own と登録値 reg の差が、読み手の癖で説明できるか。癖は印を落とす向き
    （濁点・半濁点・ヱ・ヰ・長音が消える）にしか出ないので、own の方が印が少ないときだけ。"""
    return flag_kind(own, reg) and _n_marks(own) < _n_marks(reg)


def _has_name_note(reads: dict[str, str]) -> bool:
    return any(("（" in x or "(" in x or any(m in x for m in NAME_MARKS))
               for x in reads.values() if x)
STRICT = {"haha_no_fubo"}             # 一致しなければ人が見る項目
GROUP = {"haha_no_fubo": "母ノ父母"}  # 報告の分け方（それ以外は「その他」）


def _best(a: set[str], b: set[str]) -> float | None:
    if not a or not b:
        return None
    return max(similarity(x, y) for x in a for y in b)


def strict_link(earlier: RowInfo, later: RowInfo) -> tuple[bool, str]:
    """(流用に使えるか, 使えないときの理由)。earlier は先に処理した巻の行（時間的に後の季でもよい。
    性の 牡→騸 の向きは季の順で判定する）。"""
    n1, n2 = earlier.names(), later.names()
    if not n1 or not n2:
        return False, "馬名なし"
    if not n1 & n2 and not any(levenshtein(x, y) == 1 and flag_kind(x, y)
                               for x in n1 for y in n2):
        return False, "馬名"
    k1, k2 = earlier.ketsuryou(), later.ketsuryou()
    if k1 and k2 and not k1 & k2:
        return False, "血量"
    by1, by2 = earlier.birth_years(), later.birth_years()
    if not by1 or not by2 or not by1 & by2:
        return False, "生年"
    s1, s2 = earlier.values("sei"), later.values("sei")
    if earlier.season_order > later.season_order:     # 処理の順でなく季の順で向きを決める
        s1, s2 = s2, s1
    if not s1 or not s2 or not (s1 & s2 or ("牡" in s1 and "騸" in s2)):
        return False, "性"
    m = _best(earlier.blood("haha_uma"), later.blood("haha_uma"))
    if m is None or m < 0.75:
        return False, "母馬"
    f = _best(earlier.blood("chichi_uma"), later.blood("chichi_uma"))
    if f is not None and f < 0.3:
        return False, "父馬"
    return True, ""


@dataclass
class CarryCell:
    vid: str
    row_id: str
    field: str
    stage: str          # 流用 / 登録と違う / （初見の馬は元の段階）
    value: str
    looked: bool
    known: bool
    note: str = ""      # 注記（この巻では A=B でこう読める・未確認）
    reg: str = ""       # 照らした登録値
    reg_human: bool = False


def carry_stages(rows: list[RowInfo], horse_of: dict[str, str], fields: list[str],
                 base: dict, order: list[str], no_look: tuple[str, ...],
                 human_value: dict) -> dict[tuple[str, str], CarryCell]:
    """base: (row_id, 項目) → evaluate.Cell（今の段階判定）。order: 処理する巻の順。
    human_value: 人が見たセルに人が入れる値（評価では正解データ）。無いセルは採った値。"""
    by_vol: dict[str, list[RowInfo]] = defaultdict(list)
    for r in rows:
        by_vol[r.vid].append(r)
    seen: dict[str, list[RowInfo]] = defaultdict(list)       # 馬 → 処理済みの行
    reg: dict[str, dict[str, tuple[str, bool]]] = defaultdict(dict)
    out: dict[tuple[str, str], CarryCell] = {}
    for v in order:
        done = []
        for r in by_vol.get(v, []):
            h = horse_of[r.row_id]
            known = any(strict_link(e, r)[0] for e in seen[h])
            for f in fields:
                k = (r.row_id, f)
                c = base.get(k)
                if c is None:
                    continue
                looked = c.stage not in no_look
                cc = CarryCell(v, r.row_id, f, c.stage, c.value, looked, known)
                R = reg[h].get(f) if known and f not in NO_CARRY else None
                if R is not None and (_has_name_note(r.reads.get(f, {}))
                                      or _has_name_note({"": R[0]})):
                    R = None        # 改名・舊名・血量の注記は巻ごとに付いたり付かなかったりする
                                    # （馬名にも母馬にも付く。版面から読む）
                if R is not None:
                    rv, rh = R
                    cc.reg, cc.reg_human = rv, rh
                    own = c.a if c.a and c.a == c.b else None
                    if rv in (c.a, c.b):
                        cc.stage, cc.value, cc.looked = "流用", rv, False
                    elif f in STRICT:
                        cc.stage, cc.looked = "登録と違う", True
                    else:
                        cc.stage, cc.value, cc.looked = "流用", rv, False
                        if own is not None and not reader_quirk(own, rv):
                            cc.note = own
                out[k] = cc
                done.append((h, k, cc))
        for h, k, cc in done:
            if cc.field in NO_CARRY:
                continue
            human = cc.looked and k in human_value
            val = human_value[k] if human else cc.value
            old = reg[h].get(cc.field)
            if old is None or (human and not old[1]):
                reg[h][cc.field] = (val, human)
        for r in by_vol.get(v, []):
            seen[horse_of[r.row_id]].append(r)
    return out


def carry_table(cells: dict, base: dict, gt: dict, no_look: tuple[str, ...],
                horse_of: dict[str, str]) -> dict:
    """巻 → 群（母ノ父母／その他）→ Counter。流用で見なくなった誤りは、同じ馬の他の巻の
    正解データと同じ値（＝この巻の印字の揺れ）か、それとも誤り（連鎖・登録値の誤り）かに分ける。"""
    gt_by_horse: dict[tuple[str, str], set[str]] = defaultdict(set)
    for (rid, f), g in gt.items():
        if rid in horse_of:
            gt_by_horse[(horse_of[rid], f)].add(g)
    t: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    rows_known: dict[str, set] = defaultdict(set)
    rows_all: dict[str, set] = defaultdict(set)
    for k, cc in cells.items():
        g = gt.get(k)
        if g is None:
            continue
        rows_all[cc.vid].add(cc.row_id)
        if cc.known:
            rows_known[cc.vid].add(cc.row_id)
        c = base[k]
        K = t[cc.vid][GROUP.get(cc.field, "その他")]
        b_look = c.stage not in no_look
        K["n"] += 1
        K["base_look"] += b_look
        K["base_err"] += (not b_look) and c.value != g
        K["look"] += cc.looked
        if not cc.looked and cc.value != g:
            K["err"] += 1
            others = gt_by_horse[(horse_of[cc.row_id], cc.field)] - {g}
            K["err_variant" if cc.value in others else "err_wrong"] += 1
        if cc.note:
            K["note"] += 1
            K["note_ok"] += cc.note == g
    for v in t:
        t[v]["_rows"] = Counter(all=len(rows_all[v]), known=len(rows_known[v]))
    return t


def link_disagreements(rows: list[RowInfo], pairs: list, order: dict[str, int]) -> list[dict]:
    """ゆるい対応付け（link.py）と流用の紐付け（strict_link）で判定が分かれた組。
    段階5で人が原本で「同じ馬か」を裁定する材料。"""
    by_id = {r.row_id: r for r in rows}
    out = []
    for a, b, score, d, ok, detail in pairs:
        r1, r2 = by_id[a], by_id[b]
        if order[r1.vid] > order[r2.vid]:
            r1, r2 = r2, r1
        s_ok, why = strict_link(r1, r2)
        if bool(ok) == s_ok or (not ok and score < 3.0):
            continue
        sh = (lambda r, f: "・".join(sorted(r.values(f))[:2]))
        out.append({
            "先の行": r1.row_id, "後の行": r2.row_id, "ゆるい": "同じ" if ok else "別",
            "厳しい": "同じ" if s_ok else f"別（{why}）", "得点": round(score, 2),
            "馬名": f"{sh(r1, 'uma_mei')} ／ {sh(r2, 'uma_mei')}",
            "生年": f"{sorted(r1.birth_years())} ／ {sorted(r2.birth_years())}",
            "性": f"{sh(r1, 'sei')} ／ {sh(r2, 'sei')}",
            "母馬": f"{sh(r1, 'haha_uma')} ／ {sh(r2, 'haha_uma')}",
            "父馬": f"{sh(r1, 'chichi_uma')} ／ {sh(r2, 'chichi_uma')}",
        })
    return out


def gap_counter(rows: list[RowInfo], horse_of: dict[str, str], order: dict[str, int]) -> Counter:
    """同じ馬の行の組を、巻の間隔（季の差）ごとに数える。"""
    members: dict[str, list[RowInfo]] = defaultdict(list)
    for r in rows:
        members[horse_of[r.row_id]].append(r)
    c: Counter = Counter()
    for ms in members.values():
        for i, x in enumerate(ms):
            for y in ms[i + 1:]:
                c[abs(order[x.vid] - order[y.vid])] += 1
    return c

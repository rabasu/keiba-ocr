"""
既知の馬は登録し直さない（docs/pilot_3vol_design.md「全巻のデータ化の形」、2026-12-11 ユーザー方針）。

巻を季の順に処理し、先の巻で登録した同じ馬の値を、後の巻の判定に使う。読み取りは全セルで行い、
省くのは人の確認。

1. 既知の馬（strict_link）: 今の対応付け（link.py、ゆるい）でまとめられた馬のうち、
   次をすべて満たす先の巻の行があるとき。満たさなければ初見の馬（今の段階判定のまま）。
   - 馬名が一致する（括弧書きの注記は外して比べる）。1字違いは、濁点・半濁点／長音／ヱ・ヰの差
     （読み手の癖）だけ許す。
   - アラブ血量が両方にあれば一致する。
   - 生年が一致する（±1 は許さない。全兄弟は生年と性でしか分けられない）。
   - 性が一致する（先が牡・後が騸だけ変化を許す）。
   - 母馬が一致する（類似度 0.75 以上）。
   - 父馬が矛盾しない（類似度 0.3 以上。父馬は印字の揺れがあるので一致までは求めない）。
   改名の案内の行（馬名に「改名」。他の欄は空）は既知の馬として扱わない。
2. 既知の馬のセル。値は登録値（年齢は登録した生年から）。人が見るのは次だけ:
   - 更新されうる項目（馬名・性・登録区分）: A・B のどちらも登録値と一致しない（A=B で差が読み手の
     癖だけのものは除く）→「更新の確認」。馬名は △ を外して比べ、△ は季ごとの印として別に扱う:
     A だけが △ を読み、登録時に △ が無かったときも「更新の確認」（12春 イシマキザン）。
   - 種類: 同じ条件で「見直し候補」（実態の変化ではなく初回登録の直しに近い）。
   - 毛色: A=B で登録値と違う（癖で説明できない）→「見直し候補」。
   - 血統（父馬・母馬・母ノ父母）: A=B で登録値と違い、差が種類トークン（濠→雑 など）だけ
     →「見直し候補」。
   - 父馬・母馬: 登録値を人が確かめておらず、A=B で登録値と違う値が読めた →「見直し候補」。
     括弧書き（舊名）の付け外しだけの違いは除く（注記）。
     母ノ父母: 登録値を人が確かめておらず、A・B のどちらも登録値と一致しない →「見直し候補」。
     （初回登録で A=B がそろって誤った値・原本の誤植が後の巻へ流れ続けるのを止める。人が一度
     確かめた登録値には掛けない。ただの表記揺れと人が判断した名前は normalize.fixed_names に書けば
     以後は出ない。候補の一覧は variant_pairs → output/pilot/variants.csv →
     python -m tools.promote_fixed --variants）
   - それ以外の違いと産地は注記（この巻ではこう読める・未確認）にする。
   読み手の癖は印を落とす向きにしか出ないので、A=B の方が印が多い差（スクヱーア と スクエーア 等）は
   癖とみなさない。
3. 登録: 初見の馬は、人が見たセルは人の値（評価では正解データ）・見なかったセルは採った値を登録する
   （後の巻で人が見た値で上書きする）。既知の馬は登録し直さず、人が見たセル（更新の確認・
   見直し候補）だけ人の値で登録を更新する。馬名の △ は季ごとの印なので、最後に出た巻の有無を持つ。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import re

from src.entity.crossvol import flag_kind, name_mark_only
from src.entity.link import RowInfo
from src.entity.textutil import (drop_name_marks, int_to_kansuji, kansuji_to_int, ketsuryou,
                                 levenshtein, similarity, split_name_note)

_MARKS = set("ヱヰー一") | {"\u3099", "\u309a"}


def _n_marks(s: str) -> int:
    import unicodedata
    return sum(c in _MARKS for c in unicodedata.normalize("NFD", s))


def reader_quirk(own: str, reg: str) -> bool:
    """A=B の読み own と登録値 reg の差が、読み手の癖で説明できるか。癖は印を落とす向き
    （濁点・半濁点・ヱ・ヰ・長音が消える）にしか出ないので、own の方が印が少ないときだけ。"""
    return flag_kind(own, reg) and _n_marks(own) < _n_marks(reg)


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


LOOK = ("更新の確認", "見直し候補")    # 既知の馬で人が見る段階
UPDATABLE = {"uma_mei", "sei", "kubun_touroku"}       # 更新されうる項目
REVIEW_R1 = {"shurui"}                                 # 同じ条件で見直し候補
BLOOD = {"chichi_uma", "haha_uma", "haha_no_fubo"}
# 登録値を人が確かめていないとき、A・B のどちらも登録値と一致しなければ見直し候補にする項目
# （初回登録で A=B がそろって誤った値が、後の巻へ流れ続けるのを止める）
RECHECK_UNCONFIRMED = {"haha_no_fubo"}
# 登録値を人が確かめていないとき、A=B で登録値と違う値が読めたら見直し候補にする項目
# （初回登録の原本の誤植・同じ誤読。7春 イナズマ の母馬「大瀧」→後の巻は「大龍」。2026-12-11 ユーザー承認）
RECHECK_AGREED = {"chichi_uma", "haha_uma"}
MARK = "△"


def _r1(a: str, b: str, reg: str) -> bool:
    """A・B のどちらも登録値と一致しない（A=B で差が読み手の癖だけのものは除く）。"""
    return reg not in (a, b) and not (a and a == b and reader_quirk(a, reg))


def _own_diff(a: str, b: str, reg: str) -> str | None:
    """A=B で登録値と違い、差が読み手の癖で説明できない読み。"""
    if a and a == b and a != reg and not reader_quirk(a, reg):
        return a
    return None


_BREED_TOK = None
_PAREN = re.compile(r"[（(].*?[）)]")      # 括弧書き（舊名 など）


def strip_breed(v: str) -> str:
    """血統欄の値から種類トークン（読点の前）を外す。血統名の中の読点は消して統一してあるので、
    読点の直前は種類トークン。"""
    global _BREED_TOK
    if _BREED_TOK is None:
        from src.normalize import _BREED_VOCAB
        alt = "|".join(sorted((re.escape(t) for t in _BREED_VOCAB), key=len, reverse=True))
        _BREED_TOK = re.compile(f"(?:{alt})、")
    return _BREED_TOK.sub("", v)


def blood_names(v: str) -> list[str]:
    """血統欄の比較用の値を名前ごとに分ける（種類トークンと読点を区切りに使う）。"""
    strip_breed("")
    return [n for n in _BREED_TOK.split(v) if n]


def _is_pointer(r: RowInfo) -> bool:
    """改名の案内の行（「（改名 キングホース）」。馬名以外は空欄が正しい）。"""
    return any("改名" in x for x in r.values("uma_mei"))


@dataclass
class CarryCell:
    vid: str
    row_id: str
    field: str
    stage: str          # 登録値 / 更新の確認 / 見直し候補 （初見の馬は元の段階）
    value: str
    looked: bool
    known: bool
    note: str = ""      # 注記（この巻では A=B でこう読める・未確認）
    reg: str = ""       # 照らした登録値
    reg_human: bool = False
    reg_mark: bool = False   # 馬名: 前に出た巻で △ があったか
    read: str = ""           # A=B で読めた、登録値と違う値（癖で説明できないもの）


def _known_cell(cc: CarryCell, c, f: str, R: tuple[str, bool], mark: bool,
                birth: int | None, year: int) -> None:
    """既知の馬のセルの段階と値を決める（cc を書き換える）。"""
    rv, rh = R
    cc.reg, cc.reg_human = rv, rh
    a, b = c.a or "", c.b or ""
    cc.stage, cc.value, cc.looked = "登録値", rv, False
    if f == "nenrei":
        n = year - birth if birth is not None else None
        if n is not None and 1 <= n <= 30:
            cc.value = cc.reg = int_to_kansuji(n)
        else:
            cc.stage, cc.value, cc.looked = c.stage, c.value, None
        return
    if f == "uma_mei":
        cc.reg_mark = mark
        m = name_mark_only(a, b)
        ma, mb = (m, m) if m else (a, b)
        ab, bb = drop_name_marks(ma), drop_name_marks(mb)
        a_only = a.startswith(MARK) and not b.startswith(MARK)
        if _r1(ab, bb, rv) or (a_only and not mark):
            cc.stage, cc.value, cc.looked = "更新の確認", c.value, True
        else:
            cc.value = (MARK if c.value.startswith(MARK) else "") + rv
        return
    if f in UPDATABLE or f in REVIEW_R1:
        if _r1(a, b, rv):
            cc.stage = "更新の確認" if f in UPDATABLE else "見直し候補"
            cc.value, cc.looked = c.value, True
        return
    own = _own_diff(a, b, rv)
    cc.read = own or ""
    if f in RECHECK_UNCONFIRMED and not rh and _r1(a, b, rv):
        cc.stage, cc.value, cc.looked = "見直し候補", c.value, True
        return
    if own is None:
        return
    if f == "keiro" or (f in BLOOD and strip_breed(own) == strip_breed(rv)) or \
            (f in RECHECK_AGREED and not rh and _PAREN.sub("", own) != _PAREN.sub("", rv)):
        cc.stage, cc.looked = "見直し候補", True
        cc.value = own
    else:
        cc.note = own


def carry_stages(rows: list[RowInfo], horse_of: dict[str, str], fields: list[str],
                 base: dict, order: list[str], no_look: tuple[str, ...],
                 human_value: dict, registry: dict | None = None
                 ) -> dict[tuple[str, str], CarryCell]:
    """base: (row_id, 項目) → evaluate.Cell（今の段階判定）。order: 処理する巻の順。
    human_value: 人が見たセルに人が入れる値（評価では正解データ）。無いセルは採った値。
    registry: 渡すと、処理し終えた登録（馬の値）・出現の履歴・表記の記録を入れて返す
    （horse_records の材料）。"""
    by_vol: dict[str, list[RowInfo]] = defaultdict(list)
    for r in rows:
        by_vol[r.vid].append(r)
    seen: dict[str, list[RowInfo]] = defaultdict(list)       # 馬 → 処理済みの行
    reg: dict[str, dict[str, tuple[str, bool]]] = defaultdict(dict)
    mark: dict[str, bool] = {}                                # 馬 → 最後に出た巻の △
    birth: dict[str, tuple[int, bool]] = {}                   # 馬 → (生年, 人が確かめたか)
    src: dict[str, dict[str, str]] = defaultdict(dict)        # 馬 → 項目 → 登録値を作った行
    notes: list[dict] = []                                    # 表記の記録
    rows_val: dict[tuple[str, str], str] = {}                 # (行, 項目) → この巻の値
    out: dict[tuple[str, str], CarryCell] = {}
    for v in order:
        done = []
        for r in by_vol.get(v, []):
            h = horse_of[r.row_id]
            known = not _is_pointer(r) and any(strict_link(e, r)[0] for e in seen[h])
            for f in fields:
                k = (r.row_id, f)
                c = base.get(k)
                if c is None:
                    continue
                looked = c.stage not in no_look
                cc = CarryCell(v, r.row_id, f, c.stage, c.value, looked, known)
                if f == "nenrei":
                    bh = birth.get(h)
                    R = ("", bh[1]) if known and bh is not None else None
                else:
                    R = reg[h].get(f) if known else None
                if R is not None:
                    _known_cell(cc, c, f, R, mark.get(h, False),
                                birth.get(h, (None,))[0], r.season_year)
                    if cc.looked is None:        # 生年が分からない（元の段階のまま）
                        cc.looked = looked
                out[k] = cc
                done.append((h, k, cc, r.season_year))
        for h, k, cc, year in done:
            human = cc.looked and k in human_value
            val = human_value[k] if human else cc.value
            f = cc.field
            rows_val[k] = val
            old = reg[h].get(f)
            if cc.note:
                notes.append({"horse_id": h, "field": f, "row_id": k[0], "value": cc.note,
                              "kind": "この巻の読み（A=B・未確認）", "by": ""})
            if cc.known and cc.stage == "見直し候補" and human and old is not None:
                if _PAREN.sub("", val) != _PAREN.sub("", old[0]):
                    notes.append({"horse_id": h, "field": f, "row_id": src[h].get(f, ""),
                                  "value": old[0], "kind": "後の巻で訂正した値", "by": k[0]})
                elif cc.read:
                    notes.append({"horse_id": h, "field": f, "row_id": k[0], "value": cc.read,
                                  "kind": "この巻の読み（人が確認・登録値のまま）", "by": ""})
            if f == "uma_mei":
                mark[h] = val.startswith(MARK)
                val = drop_name_marks(val)
            if f == "nenrei":
                n = kansuji_to_int(val)
                old_b = birth.get(h)
                if n is not None and (old_b is None or (human and not old_b[1])):
                    birth[h] = (year - n, human)
                continue
            if old is None or (human and (cc.known or not old[1])):
                reg[h][f] = (val, human)
                src[h][f] = k[0]
        for r in by_vol.get(v, []):
            seen[horse_of[r.row_id]].append(r)
    if registry is not None:
        registry.update(reg=reg, mark=mark, birth=birth, src=src, notes=notes, rows=rows_val,
                        order={r.row_id: (order.index(r.vid), r.row_id) for r in rows
                               if r.vid in order})
    return out


HORSE_FIELDS = ("uma_mei", "shurui", "keiro", "sei", "sanchi", "kubun_touroku",
                "chichi_uma", "haha_uma", "haha_no_fubo")
APPEAR_FIELDS = ("uma_mei", "sei", "nenrei", "kubun_touroku")   # 巻ごとに変わりうる値


def name_columns(names: list[str]) -> dict:
    """出現の順に並べた馬名の欄の値から、検索用の列を作る。
    uma_mei: 最新の名前（括弧書きと△を外したもの）。former_names: 旧名（「（舊名ライト）」の注記と、
    前の巻で違っていた名前）。renamed_to: 「（改名 ○○）」の改名先。ketsuryou: 最新のアラブ血量。
    record_type: 改名の案内の列（他の欄は空。改名先の馬への紐付けは未対応）なら「改名の案内」。"""
    bodies, former, renamed, ket = [], [], [], ""
    for v in names:
        body, notes = split_name_note(v or "")
        if body:
            bodies.append(body)
        for n in notes:
            n = n.strip()
            if n.startswith("舊名") or n.startswith("旧名"):
                former.append(n[2:].strip())
            elif n.startswith("改名"):
                renamed.append(n[2:].strip())
            elif ketsuryou([n]):
                ket = n
    latest = bodies[-1] if bodies else ""
    former += [b for b in bodies if b != latest]
    uniq = lambda xs: list(dict.fromkeys(  # noqa: E731
        x for x in xs if x and x != latest and "[不明]" not in x))
    last_is_pointer = bool(names) and "改名" in (names[-1] or "")
    return {"uma_mei": latest, "former_names": "・".join(uniq(former)),
            "renamed_to": "・".join(dict.fromkeys(renamed)), "ketsuryou": ket,
            "record_type": "改名の案内" if last_is_pointer else "馬"}


def horse_records(registry: dict, horse_of: dict[str, str], cells: dict) -> tuple[list, list, list]:
    """完成する馬データ: (馬1頭1行, 出現の履歴, 表記の記録)。馬の値は処理し終えた登録
    （人が見たセルは人の値）。出現の履歴は巻ごとに変わりうる値（馬名の△・括弧書き、性、年齢、
    登録区分）をその巻の値で持つ。表記の記録は、A=B で登録値と違って読めた値（未確認）・人が
    確かめて登録値のままにした読み・後の巻で訂正した前の値（＝その巻の行の値）。"""
    rows_of: dict[str, list[str]] = defaultdict(list)
    for rid, h in horse_of.items():
        if rid in registry["order"]:
            rows_of[h].append(rid)
    for h in rows_of:
        rows_of[h].sort(key=lambda r: registry["order"][r])
    master, appear = [], []
    for h, rids in sorted(rows_of.items(), key=lambda x: registry["order"][x[1][0]]):
        R = registry["reg"].get(h, {})
        rec = {"horse_id": h}
        rec.update(name_columns([registry["rows"].get((rid, "uma_mei"), "") for rid in rids]))
        for f in HORSE_FIELDS:
            if f != "uma_mei":
                rec[f] = R.get(f, ("", False))[0]
        b = registry["birth"].get(h)
        rec["birth_year"] = 1925 + b[0] if b else ""      # 西暦（巻の年は昭和）
        rec["first_row"], rec["last_row"], rec["n_rows"] = rids[0], rids[-1], len(rids)
        rec["confirmed"] = "・".join(f for f in HORSE_FIELDS if R.get(f, ("", False))[1])
        master.append(rec)
        for rid in rids:
            a = {"horse_id": h, "row_id": rid,
                 "known": int(bool(cells.get((rid, "uma_mei")) and cells[(rid, "uma_mei")].known))}
            for f in APPEAR_FIELDS:
                a[f] = registry["rows"].get((rid, f), "")
            a["looked"] = "・".join(f for (r2, f), cc in cells.items() if r2 == rid and cc.looked)
            appear.append(a)
    return master, appear, registry["notes"]


def variant_pairs(cells: dict) -> list[dict]:
    """既知の馬の血統欄で、A=B の読みと登録値が名前の単位で違う組（見直し候補・注記）。
    人が「ただの表記揺れ」と判断した名前を固定置換（normalize.fixed_names）に書く材料。
    括弧書き（舊名）だけの違いは外す。"""
    out = []
    for (rid, f), cc in sorted(cells.items()):
        if not cc.known or f not in BLOOD or not cc.read or not cc.reg:
            continue
        rn, on = blood_names(cc.reg), blood_names(cc.read)
        if len(rn) != len(on):
            continue
        name = cells.get((rid, "uma_mei"))
        for r, o in zip(rn, on):
            if r == o or _PAREN.sub("", r) == _PAREN.sub("", o):
                continue
            out.append({"read": o, "registered": r, "field": f, "stage": cc.stage,
                        "row_id": rid, "vid": cc.vid,
                        "horse": name.value if name is not None else "",
                        "reg_human": int(cc.reg_human)})
    return out


def carry_table(cells: dict, base: dict, gt: dict, no_look: tuple[str, ...],
                horse_of: dict[str, str]) -> dict:
    """巻 → Counter。人が見るセル（今の判定・既知の馬の規則）と、人が見ないで残る誤り。
    既知の馬の見ない誤りは、同じ馬の他の巻の正解データと同じ値（＝この巻の印字の揺れ）、
    更新されうる項目の取りこぼし、それ以外の誤り（登録値の誤り）に分ける。"""
    gt_by_horse: dict[tuple[str, str], set[str]] = defaultdict(set)
    for (rid, f), g in gt.items():
        if rid in horse_of:
            gt_by_horse[(horse_of[rid], f)].add(g)
    t: dict[str, Counter] = defaultdict(Counter)
    rows_known: dict[str, set] = defaultdict(set)
    rows_all: dict[str, set] = defaultdict(set)
    for k, cc in cells.items():
        g = gt.get(k)
        if g is None:
            continue
        rows_all[cc.vid].add(cc.row_id)
        K = t[cc.vid]
        c = base[k]
        b_look = c.stage not in no_look
        K["n"] += 1
        K["base_look"] += b_look
        K["base_err"] += (not b_look) and c.value != g
        K["look"] += bool(cc.looked)
        if cc.known:
            rows_known[cc.vid].add(cc.row_id)
            K["known_n"] += 1
        K["look_" + (cc.stage if cc.known and cc.stage in LOOK else "初見")] += bool(cc.looked)
        if cc.stage in LOOK:
            K[cc.stage + "_real"] += g != cc.reg if cc.field != "uma_mei" else \
                drop_name_marks(g) != cc.reg or (g.startswith(MARK) and not cc.reg_mark)
        if not cc.looked and cc.value != g:
            K["err"] += 1
            if not cc.known:
                K["err_new"] += 1
            elif cc.value in gt_by_horse[(horse_of[cc.row_id], cc.field)] - {g}:
                K["err_variant"] += 1
            elif cc.field in UPDATABLE:
                K["err_update"] += 1
            else:
                K["err_wrong"] += 1
        if cc.note:
            K["note"] += 1
            K["note_ok"] += cc.note == g
    for v in t:
        t[v]["rows"] = len(rows_all[v])
        t[v]["rows_known"] = len(rows_known[v])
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

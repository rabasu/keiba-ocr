"""
人が確かめた値の台帳（docs/pilot_3vol_design.md §13）。

正解データ（人が原本で確かめた翻刻）に出てくる値を、項目の系統ごとに集める。
読み手A・Bが食い違ったセルで、片方の読みだけが台帳にあれば、その読みを採る根拠になる
（同じ画像の2つの読みのどちらを採るかを選ぶだけで、新しい値は作らない。CLAUDE.md §3.4）。

台帳は2段: セル全体の値（比較用の正規化後）と、血統欄を「種類、名前」に分けた名前
（種牡馬＝父馬・母の父、繁殖牝馬＝母馬・母の母。分割は tools.name_dict.split_pedigree、
CLAUDE.md §3.5）。名前単位の判定は、同じ数に分かれた2つの読みを名前ごとに比べ、
すべての名前が台帳にある組み合わせがちょうど1つに決まるときだけ採る（読みの元の文字列を
つなぐだけで、字は作らない）。
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from src.entity.textutil import drop_name_marks, norm

BLOOD = ("chichi_uma", "haha_uma", "haha_no_fubo")

# 項目 → 台帳の系統。同じ系統の値は互いに裏付けになる。
FAMILY = {
    "uma_mei": "name",
    "sanchi": "place",
    "chichi_uma": "sire",
    "haha_uma": "dam",
    "haha_no_fubo": "dam_parents",
}


def _vocab() -> list[str]:
    global _VOCAB
    if _VOCAB is None:
        from tools import name_dict as nd
        _VOCAB = nd.load_breed_vocab()
    return _VOCAB


_VOCAB: list[str] | None = None


def entries(raw: str, field: str) -> list[tuple[str, str, str]]:
    """血統欄の生の値を [(種類, 名前の正規化値, 元の文字列), ...] に分ける。"""
    from tools import name_dict as nd
    if not raw:
        return []
    ents, _, groups = nd.split_pedigree(raw, _vocab(), max_entries=nd.FIELD_MAX_ENTRIES[field],
                                        return_raw=True)
    return [(t or "", norm(n, "uma_mei"), "／".join(g)) for (t, n), g in zip(ents, groups)]


def _key(field: str, value_norm: str) -> str:
    """台帳で比べる鍵。馬名は印（△）を外す（textutil.drop_name_marks）。"""
    return drop_name_marks(value_norm) if field == "uma_mei" else value_norm


def name_family(field: str, i: int) -> str:
    return "sire" if field == "chichi_uma" or (field == "haha_no_fubo" and i == 0) else "mare"


class Ledger:
    def __init__(self) -> None:
        self.values: dict[str, set[str]] = defaultdict(set)
        self.names: dict[str, set[str]] = defaultdict(set)
        self.sources: set[str] = set()
        # (row_id, 項目) → 人が確かめた値（元の表記。[不明] の補完の元に使う）
        self.cells: dict[tuple[str, str], str] = {}

    def add(self, field: str, value_norm: str, raw: str | None = None) -> None:
        fam = FAMILY.get(field)
        if fam and value_norm:
            self.values[fam].add(_key(field, value_norm))
        if field in BLOOD and raw:
            for i, (_, name, _) in enumerate(entries(raw, field)):
                if name:
                    self.names[name_family(field, i)].add(name)

    def __contains__(self, item: tuple[str, str]) -> bool:
        field, value_norm = item
        fam = FAMILY.get(field)
        return bool(fam and value_norm and _key(field, value_norm) in self.values[fam])

    def pick(self, field: str, reads: dict[str, str],
             raws: dict[str, str] | None = None) -> str | None:
        """読みのうち台帳にあるものがちょうど1種類ならその正規化値を返す。血統欄なら名前
        単位でも照らす（pick_entries）。決まらなければ None。"""
        got = self.pick_raw(field, reads, raws)
        return got[0] if got else None

    def pick_raw(self, field: str, reads: dict[str, str],
                 raws: dict[str, str] | None = None) -> tuple[str, str] | None:
        """pick と同じ判定で (正規化値, 元の表記) を返す。"""
        raws = raws or {}
        hits = {v for v in reads.values() if v and (field, v) in self}
        if len({_key(field, v) for v in hits}) == 1:
            # 印（△）の有無だけが違う読みが両方当たったら、印の付いた方（書き起こしは印字どおり）
            v = max(sorted(hits), key=lambda x: len(x) - len(_key(field, x)))
            rd = next(r for r, x in reads.items() if x == v)
            return v, raws.get(rd, v)
        if not hits and field in BLOOD and raws.get("A") and raws.get("B"):
            return self.pick_entries(field, raws["A"], raws["B"])
        return None

    def pick_entries(self, field: str, raw_a: str, raw_b: str) -> tuple[str, str] | None:
        """2つの読みを名前ごとに比べる。各名前について、同じならそれが台帳にあること、
        違うなら片方だけが台帳にあることを求め、選んだ名前の元の文字列をつなぐ。
        種類が食い違う名前は決めない（名前は台帳で決まっても種類は決まらない）。"""
        ea, eb = entries(raw_a, field), entries(raw_b, field)
        if not ea or len(ea) != len(eb):
            return None
        parts = []
        for i, (x, y) in enumerate(zip(ea, eb)):
            known = self.names[name_family(field, i)]
            ix, iy = x[1] in known, y[1] in known
            if x[1] == y[1] and ix:
                pick = x if x[0] else y
            elif x[1] != y[1] and ix != iy:
                pick = x if ix else y
            else:
                return None
            if x[0] and y[0] and norm(x[0], field) != norm(y[0], field):
                return None
            if not pick[2]:
                return None
            parts.append(pick[2])
        raw = "／".join(parts)
        return norm(raw, field), raw

    def near_fragile(self, field: str, value_norm: str, raw: str = "") -> bool:
        """値が台帳に無く、台帳の値（血統欄は名前ごと）と濁点・半濁点／長音／ヱ・ヰだけが違うなら True。
        A・B がそろって濁点を落とすセルを拾う（設計書 §13 段階1の追補）。"""
        from src.entity.crossvol import _loose
        fam = FAMILY.get(field)
        if not fam:
            return False
        idx = self._loose_index()
        key = _key(field, value_norm)
        if key and key not in self.values[fam] and \
                idx.get(("v", fam, _loose(key)), set()) - {key}:
            return True
        if field in BLOOD and raw:
            for i, (_, name, _) in enumerate(entries(raw, field)):
                nf = name_family(field, i)
                if name and name not in self.names[nf] and \
                        idx.get(("n", nf, _loose(name)), set()) - {name}:
                    return True
        return False

    def _loose_index(self) -> dict:
        from src.entity.crossvol import _loose
        key = (sum(len(v) for v in self.values.values()), sum(len(v) for v in self.names.values()))
        if getattr(self, "_idx_key", None) != key:
            idx: dict = defaultdict(set)
            for fam, vals in self.values.items():
                for v in vals:
                    idx[("v", fam, _loose(v))].add(v)
            for fam, vals in self.names.items():
                for v in vals:
                    idx[("n", fam, _loose(v))].add(v)
            self._idx, self._idx_key = idx, key
        return self._idx

    def size(self) -> int:
        return sum(len(v) for v in self.values.values())


def from_gt(gt: dict[tuple[str, str], str], vids: set[str],
            gt_raw: dict[tuple[str, str], str] | None = None) -> Ledger:
    """正解データ（row_id, field → 正規化値。gt_raw は生の値）のうち、指定した巻の行から台帳を作る。"""
    led = Ledger()
    for (rid, f), v in gt.items():
        if rid.split(":")[0] in vids:
            raw = (gt_raw or {}).get((rid, f))
            led.add(f, v, raw)
            if raw:
                led.cells[(rid, f)] = raw
    led.sources |= vids
    return led


def add_manual_pages(led: Ledger, paths: list[Path], label: str,
                     errata: dict | None = None) -> Ledger:
    """単巻パイプラインの正解データ（samples/pageXX_side_manual.csv）を台帳に足す。
    errata（validate_csv.load_errata の形）があれば、正しい値の登録されたセルはそれを採る
    （原本の誤植を台帳に入れない）。"""
    for p in paths:
        pid = p.name.replace("_manual.csv", "")
        with open(p, encoding="utf-8-sig") as f:
            for rec in csv.DictReader(f):
                for fld in FAMILY:
                    raw = rec.get(fld) or ""
                    e = (errata or {}).get((pid, str(rec.get("column_index", "")), fld))
                    if e and (e.get("corrected") or "").strip():
                        raw = e["corrected"].strip()
                    led.add(fld, norm(raw, fld), raw)
    led.sources.add(label)
    return led

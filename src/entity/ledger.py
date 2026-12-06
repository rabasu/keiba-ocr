"""
人が確かめた値の台帳（docs/pilot_3vol_design.md §13）。

正解データ（人が原本で確かめた翻刻）に出てくる値を、項目の系統ごとに集める。
読み手A・Bが食い違ったセルで、片方の読みだけが台帳にあれば、その読みを採る根拠になる
（同じ画像の2つの読みのどちらを採るかを選ぶだけで、新しい値は作らない。CLAUDE.md §3.4）。

いまの台帳はセル全体の値（比較用の正規化後）を単位にする。血統を「種類、名前」の単位に
分けた台帳は計画の段階1で足す（§13）。
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from src.entity.textutil import norm

# 項目 → 台帳の系統。同じ系統の値は互いに裏付けになる。
FAMILY = {
    "uma_mei": "name",
    "sanchi": "place",
    "chichi_uma": "sire",
    "haha_uma": "dam",
    "haha_no_fubo": "dam_parents",
}


class Ledger:
    def __init__(self) -> None:
        self.values: dict[str, set[str]] = defaultdict(set)
        self.sources: set[str] = set()

    def add(self, field: str, value_norm: str) -> None:
        fam = FAMILY.get(field)
        if fam and value_norm:
            self.values[fam].add(value_norm)

    def __contains__(self, item: tuple[str, str]) -> bool:
        field, value_norm = item
        fam = FAMILY.get(field)
        return bool(fam and value_norm and value_norm in self.values[fam])

    def pick(self, field: str, reads: dict[str, str]) -> str | None:
        """読みのうち台帳にあるものがちょうど1種類ならそれを返す。決まらなければ None。"""
        hits = {v for v in reads.values() if v and (field, v) in self}
        return next(iter(hits)) if len(hits) == 1 else None

    def size(self) -> int:
        return sum(len(v) for v in self.values.values())


def from_gt(gt: dict[tuple[str, str], str], vids: set[str]) -> Ledger:
    """正解データ（row_id, field → 正規化値）のうち、指定した巻の行から台帳を作る。"""
    led = Ledger()
    for (rid, f), v in gt.items():
        if rid.split(":")[0] in vids:
            led.add(f, v)
    led.sources |= vids
    return led


def add_manual_pages(led: Ledger, paths: list[Path], label: str) -> Ledger:
    """単巻パイプラインの正解データ（samples/pageXX_side_manual.csv）を台帳に足す。"""
    for p in paths:
        with open(p, encoding="utf-8-sig") as f:
            for rec in csv.DictReader(f):
                for fld in FAMILY:
                    led.add(fld, norm(rec.get(fld) or "", fld))
    led.sources.add(label)
    return led

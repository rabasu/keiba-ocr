"""
対応付け: 巻をまたいで同じ馬の行をまとめる（docs/pilot_3vol_design.md §5）。

各行は読み手ごとの読み（A・B）を持つ。手がかりは「どれかの読みが一致すれば一致」と
みなす（読み違いに強くするため）。名前だけでは決めない（同名異馬がいる。CLAUDE.md
§3.12）: 名前の近さに加えて、生年・性・毛色・母・父・産地のうち複数の裏付けを要求する。
馬名は括弧書きの注記（舊名・改名・アラブ血量）を外して比べる。アラブ血量は両方にあれば裏付けにする
（一致で加点、食い違いで減点。馬ごとに変わらない値）。

割り当ては得点の高い組から貪欲に行い、1頭（馬ID）に同じ巻の行が2つ入らないようにする。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

from src.entity.textutil import (kansuji_to_int, ketsuryou, levenshtein, similarity,
                                 split_name_note)


@dataclass
class RowInfo:
    row_id: str
    vid: str
    season_year: int
    season_order: int
    # field -> {reader: norm}
    reads: dict[str, dict[str, str]] = field(default_factory=dict)
    # field -> {reader: raw}（表示・出力用。比較には使わない）
    raws: dict[str, dict[str, str]] = field(default_factory=dict)

    def values(self, f: str) -> set[str]:
        return {v for v in self.reads.get(f, {}).values() if v}

    def blood(self, f: str) -> set[str]:
        """照合用の血統の値（母馬の「（舊名フリーン）」など括弧書きの注記を外したもの。昭和8秋以降）。"""
        return {n for n in (split_name_note(v)[0] for v in self.values(f)) if n}

    def names(self) -> set[str]:
        """照合用の馬名（括弧書きの注記を外したもの）。"""
        return {n for n in (split_name_note(v)[0] for v in self.values("uma_mei")) if n}

    def ketsuryou(self) -> set[str]:
        """馬名の注記に書かれたアラブ血量（巻をまたいで変わらない）。"""
        return {k for k in (ketsuryou(split_name_note(v)[1]) for v in self.values("uma_mei"))
                if k}

    def birth_years(self) -> set[int]:
        out = set()
        for v in self.values("nenrei"):
            n = kansuji_to_int(v)
            if n is not None and 1 <= n <= 30:
                out.add(self.season_year - n)
        return out


# 受理の基準
MIN_SCORE = 5.0
MIN_EVIDENCE = 2.5   # 名前以外の裏付けの合計


def _best_sim(a: set[str], b: set[str]) -> float | None:
    if not a or not b:
        return None
    return max(similarity(x, y) for x in a for y in b)


def score_pair(r1: RowInfo, r2: RowInfo) -> tuple[float, float, int, dict] | None:
    """(得点, 名前以外の裏付け, 名前の距離, 内訳)。名前が遠ければ None。"""
    n1, n2 = r1.names(), r2.names()
    if not n1 or not n2:
        return None
    d = min(levenshtein(a, b) for a in n1 for b in n2)
    shortest = min(len(x) for x in n1 | n2)
    if d > 2 or (d == 2 and shortest < 5) or d >= shortest:
        return None
    detail = {"name": 3.0 - d}
    ev = 0.0

    by1, by2 = r1.birth_years(), r2.birth_years()
    if by1 and by2:
        if by1 & by2:
            detail["birth"] = 2.0
        elif min(abs(a - b) for a in by1 for b in by2) == 1:
            detail["birth"] = 0.5
        else:
            detail["birth"] = -2.0

    k1, k2 = r1.ketsuryou(), r2.ketsuryou()
    if k1 and k2:
        detail["ketsuryou"] = 1.0 if k1 & k2 else -2.0

    for f, plus, minus in (("sei", 1.0, -1.5), ("keiro", 0.5, -0.5)):
        a, b = r1.values(f), r2.values(f)
        if a and b:
            detail[f] = plus if a & b else minus

    for f, w in (("haha_uma", 2.0), ("chichi_uma", 1.5), ("sanchi", 0.5)):
        s = _best_sim(r1.blood(f), r2.blood(f))
        if s is None:
            continue
        if s >= 0.75:
            detail[f] = w
        elif s >= 0.5:
            detail[f] = w / 2
        elif s < 0.3 and f != "sanchi":
            detail[f] = -1.0

    ev = sum(v for k, v in detail.items() if k != "name")
    return detail["name"] + ev, ev, d, detail


@dataclass
class LinkResult:
    horse_of: dict[str, str]                 # row_id -> horse_id
    pairs: list[tuple[str, str, float, int, bool, dict]]


MAX_NAME_DIST = 2    # score_pair が名前の距離2を超える組を捨てる


def _deletions(s: str, k: int = MAX_NAME_DIST) -> set[str]:
    """s から k 字以内を消した文字列の集合（symmetric delete）。"""
    out, frontier = {s}, {s}
    for _ in range(k):
        frontier = {x[:i] + x[i + 1:] for x in frontier for i in range(len(x))}
        out |= frontier
    return out


def candidate_pairs(rows: list[RowInfo]) -> set[tuple[int, int]]:
    """名前の編集距離が2以内になりうる、別の巻の行の組（rows の添字、小さい方が先）。

    全組を比べると巻×行の2乗になり全巻では回らない。距離 k 以内の2語は、それぞれから k 字以内を
    消すと同じ文字列になる（置換は両側で1字ずつ、挿入・削除は片側で1字）ので、消した文字列の
    索引で引けば取りこぼさない。"""
    index: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        for key in {d for n in r.names() for d in _deletions(n)}:
            index.setdefault(key, []).append(i)
    out = set()
    for ids in index.values():
        for a, b in combinations(ids, 2):
            if rows[a].vid != rows[b].vid:
                out.add((a, b) if a < b else (b, a))
    return out


def link_rows(rows: list[RowInfo]) -> LinkResult:
    by_vol: dict[str, list[RowInfo]] = {}
    for r in rows:
        by_vol.setdefault(r.vid, []).append(r)
    # 比べる順（並べ替えの同点の扱い）を全組比較のときと同じにする: 巻の名前順、巻の中の行順
    vrank = {v: i for i, v in enumerate(sorted(by_vol))}
    pos = {r.row_id: i for v in by_vol for i, r in enumerate(by_vol[v])}

    cands = []
    for a, b in candidate_pairs(rows):
        r1, r2 = rows[a], rows[b]
        if vrank[r1.vid] > vrank[r2.vid]:
            r1, r2 = r2, r1
        s = score_pair(r1, r2)
        if s is not None:
            cands.append((s[0], s[1], s[2], r1, r2, s[3]))
    cands.sort(key=lambda c: (-c[0], c[2], vrank[c[3].vid], vrank[c[4].vid],
                              pos[c[3].row_id], pos[c[4].row_id]))

    # union-find（1頭に同じ巻の行は1つまで）
    parent = {r.row_id: r.row_id for r in rows}
    vols = {r.row_id: {r.vid} for r in rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = []
    for score, ev, d, r1, r2, detail in cands:
        ok = score >= MIN_SCORE and ev >= MIN_EVIDENCE
        if ok:
            a, b = find(r1.row_id), find(r2.row_id)
            if a == b:
                pass
            elif vols[a] & vols[b]:
                ok = False
            else:
                parent[b] = a
                vols[a] |= vols[b]
        pairs.append((r1.row_id, r2.row_id, score, d, ok, detail))

    # 馬IDは最も古い巻の行の row_id を代表にする（安定させるため）
    groups: dict[str, list[RowInfo]] = {}
    for r in rows:
        groups.setdefault(find(r.row_id), []).append(r)
    horse_of = {}
    for members in groups.values():
        head = min(members, key=lambda r: (r.season_order, r.row_id))
        for r in members:
            horse_of[r.row_id] = "H:" + head.row_id
    return LinkResult(horse_of=horse_of, pairs=pairs)

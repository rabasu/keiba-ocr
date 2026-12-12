"""
3巻実証: 読み手ごとの濁点・半濁点・旧仮名（ヱ・ヰ・ヅ・ヂ）の当たり方を正解データで数える
（docs/pilot_3vol_design.md §13「読み手A・Bの濁点・半濁点・ヱ・ヰの癖」）。

  python -m tools.pilot_kana                 # output/pilot/A と B_ft6s
  python -m tools.pilot_kana --a A_prev      # 読み手Aの出力の置き場所を変えて比べる

正解データのうち評価から外すセル（エラッタ kind=推定・[不明] を他巻で補完）は除く。
「／」と空白を除いた正解と読みを、濁点を外した字の並びで揃えてから1字ずつ比べる。
"""

from __future__ import annotations

import argparse
import difflib
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

OLD_KANA = "ヱヰヅヂ"


def _dec(ch: str) -> tuple[str, str]:
    d = unicodedata.normalize("NFD", ch)
    base = unicodedata.normalize("NFC", d.replace("゙", "").replace("゚", ""))
    return base, ("゛" if "゙" in d else "゜" if "゚" in d else "")


def _markable(base: str) -> bool:
    return "゠" <= base <= "ヿ" and (
        base == "ウ" or any(unicodedata.normalize("NFC", base + m) != base + m
                            for m in ("゙", "゚")))


def _prep(s: str) -> list[str]:
    return [c for c in unicodedata.normalize("NFC", s or "") if c not in "／ 　"]


def count(rows, score_keys, gt_raw) -> dict[str, Counter]:
    """読み手 → Counter。キーは (正解の印, 結果) と (旧仮名, 正/誤)。"""
    out: dict[str, Counter] = {}
    by = {r.row_id: r for r in rows}
    for (rid, f), g in gt_raw.items():
        if rid not in by or (rid, f) not in score_keys:
            continue
        G = _prep(g)
        for rd, v in by[rid].raws.get(f, {}).items():
            c = out.setdefault(rd, Counter())
            V = _prep(v)
            for ch in OLD_KANA:
                n = G.count(ch)
                if n:
                    c[(ch, "正" if V.count(ch) >= n else "誤")] += 1
            sm = difflib.SequenceMatcher(None, [_dec(x)[0] for x in G], [_dec(x)[0] for x in V],
                                         autojunk=False)
            for a, b, n in sm.get_matching_blocks():
                for i in range(n):
                    base, gm = _dec(G[a + i])
                    vm = _dec(V[b + i])[1]
                    if not _markable(base):
                        continue
                    t = ("正" if gm == vm else "落とした" if gm and not vm else
                         "付け過ぎ" if vm and not gm else "濁↔半濁")
                    c[({"゛": "濁点", "゜": "半濁点", "": "印なし"}[gm], t)] += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="A", help="読み手Aの出力（output/pilot の下）")
    ap.add_argument("--b", default="B_ft6s", help="読み手Bの出力（output/pilot の下）")
    ap.add_argument("--vol", default="", help="巻を絞る（例: s07s,s07a）")
    args = ap.parse_args()
    from src.entity import db as dbm
    from src.entity import pipeline as pl
    from src.entity.link import link_rows
    from src.volumes import load_volumes
    vols = load_volumes()
    with tempfile.TemporaryDirectory() as td:
        con = dbm.connect(Path(td) / "k.sqlite")
        dbm.reset_derived(con)
        rows = pl.ingest(con, [REPO / "reads" / "pilot", REPO / "output" / "pilot"], vols, REPO / "samples",
                         {"A": args.a, "B": args.b})
        lk = link_rows(rows)
        truth = pl._truth(con, lk.horse_of, vols)
        gt_raw = pl._gt(con, raw=True)
    only = {v for v in args.vol.split(",") if v}
    if only:
        rows = [r for r in rows if r.vid in only]
    res = count(rows, set(truth.score), gt_raw)
    print(f"読み手A={args.a} 読み手B={args.b} 巻={','.join(sorted(only)) or 'すべて'}\n")
    print("| 読み手 | " + " | ".join(f"{ch}（正/全）" for ch in OLD_KANA)
          + " | 濁点を落とす | 濁点→半濁点 | 半濁点→濁点 | 印なしに濁点を付ける |")
    print("|---" * (len(OLD_KANA) + 5) + "|")
    for rd in sorted(res):
        c = res[rd]
        old = " | ".join(f"{c[(ch, '正')]}/{c[(ch, '正')] + c[(ch, '誤')]}" for ch in OLD_KANA)
        print(f"| {rd} | {old} | {c[('濁点', '落とした')]} | {c[('濁点', '濁↔半濁')]} "
              f"| {c[('半濁点', '濁↔半濁')]} | {c[('印なし', '付け過ぎ')]} |")


if __name__ == "__main__":
    main()

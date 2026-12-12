"""
promote_fixed.py — エラッタから固定置換（normalize.fixed_names）へ昇格できる候補を挙げる。

エラッタで同じ直しを繰り返している名前は、fixed_names に書けば読みにも正解データにも
自動で当たり、人が毎回エラッタを付けずに済む。ただし、似た名前の別の馬が実在し、資料が
そちらと書き間違えている例を昇格すると、その別の馬まで書き換わって検知できなくなる。
そこで次の条件をすべて満たすものだけを候補にする（docs/pilot_3vol_design.md）。

1. 同じ直しが繰り返されている: 同じ「印字→正しい値」の名前のエラッタ（kind=誤字）が
   min_cells セル以上・min_volumes 巻以上にある。同じ印字を別の値に直したエラッタがあれば外す。
2. 誤った形が正しい名前として出ていない: エラッタを当てた正解データ（全巻）の血統名にも
   馬名にも、誤った形が無い。
3. 近い名前が他に無い: 誤った形から許す字数以内に、昇格先以外の名前が無い。
4. 差が小さい: 誤った形と正しい形の差（編集距離）が、名前の字数の 1/3 以下かつ 2字以下。
   2字以下の名前は対象外（3〜5字は1字まで、6字以上は2字まで）。昔の馬は似た名前が多く、
   ほぼ同じ名前どうしが別の馬であることがあるため（ユーザー判断 2026-12-09）。

このツールは候補を挙げるだけで、validation.yaml は書き換えない。上の条件は「自動で候補に挙げる」
ための足切りで、昇格するかはユーザーが決める。ユーザーが承認したものは条件を満たさなくても書き足す
（例 賀蹄→賀啼: 2字の名前だが「賀蹄」という馬はいない）。逆に条件を満たしても、誤った形と同じ名前の
馬が実在する・今後出る（条件2は既存の正解データしか見られない）なら承認しない。どの名前の馬が
実在するかを知っているのはユーザーだけ（ユーザー判断 2026-12-10）。

もう一つの入口（--variants）: 既知の馬の血統欄で、後の巻の A=B の読みが登録値と名前の単位で違った組
（output/pilot/variants.csv。tools.pilot run が書く。src/entity/carry.variant_pairs）。巻ごとの表記揺れ
（ライトアスセンシヨン／ライトアツスセンシヨン など）は、見直し候補で人が「ただの揺れ」と判断したら
固定置換に書けば以後は出ない。字数の変わる揺れも多いので、ここでは差の大きさで足切りせず、判断の
材料（正解データでの出現数・近い名前・登録値を人が確かめたか）を並べるだけにする。どちらの表記に
そろえるか・書くかはユーザーが決める（2026-12-11）。

使い方:
    python -m tools.promote_fixed                 # 候補と、外した理由の一覧
    python -m tools.promote_fixed --min-cells 2 --min-volumes 1
    python -m tools.promote_fixed --variants      # 巻ごとの表記揺れ（output/pilot/variants.csv）
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.normalize import FIXED_NAMES  # noqa: E402
from tools import name_dict as nd  # noqa: E402
from tools import validate_csv as vcsv  # noqa: E402

_ORDINAL = re.compile(r"^第[〇一二三四五六七八九十百]+")
_PAREN = re.compile(r"[（(].*?[）)]")


def allowed_distance(name_a: str, name_b: str) -> int:
    """許す差の字数。短い方の名前の字数の 1/3（切り捨て）、上限2。2字以下は0（対象外）。"""
    n = min(len(name_a), len(name_b))
    return min(2, n // 3)


def strip_common_ordinal(a: str, b: str) -> tuple[str, str]:
    """両方に同じ「第◯」が付いていれば外す（fixed_names は「第◯」の後から当たるので、
    「第二スプネー」の直しを「スプネー」の規則として数えられる）。"""
    ma, mb = _ORDINAL.match(a), _ORDINAL.match(b)
    if ma and mb and ma.group(0) == mb.group(0):
        return a[ma.end():], b[mb.end():]
    return a, b


def volume_of(page_id: str) -> str:
    """page_id から巻。単巻パイプライン（pageXX_side）は昭和6秋。"""
    return "s06a" if page_id.startswith("page") else page_id.split("_", 1)[0]


def name_pairs(printed: str, corrected: str, field: str,
               vocab: list[str]) -> list[tuple[str, str]]:
    """エラッタ1件から、名前単位の（誤った形, 正しい形）を取り出す。名前の数が合わないものは捨てる。"""
    mx = nd.FIELD_MAX_ENTRIES.get(field)
    pe, _ = nd.split_pedigree(printed, vocab, max_entries=mx)
    ce, _ = nd.split_pedigree(corrected, vocab, max_entries=mx)
    if len(pe) != len(ce):
        return []
    out = []
    for (_, p), (_, c) in zip(pe, ce):
        p, c = (p or "").replace("／", ""), (c or "").replace("／", "")
        if not p or not c or "[不明]" in p + c:
            continue
        if nd.normalize(p) == nd.normalize(c):      # 字体の揺れだけ（比較で同じとみなす）
            continue
        out.append(strip_common_ordinal(p, c))
    return out


def corpus_names(paths: list[Path], vocab: list[str]) -> Counter:
    """エラッタを当てた正解データの血統名と馬名（括弧書きを除く）。"""
    names, _ = nd.build_dictionary(paths, vocab)
    errata = vcsv.load_errata()
    for path in paths:
        pid = nd._page_id_of(path)
        for row in vcsv.load_ocr_csv(path):
            v = nd._effective_value(row, pid, "uma_mei", errata)
            v = _PAREN.sub("", v).replace("／", "").lstrip("△")
            if v:
                names[v] += 1
    return names


def _near(name: str, names: Counter, limit: int) -> list[str]:
    """name から limit 字以内の名前（第◯を外した形でも比べる）。"""
    out = []
    for n in names:
        base = _ORDINAL.sub("", n)
        for cand in {n, base}:
            if cand and cand != name and abs(len(cand) - len(name)) <= limit \
                    and nd.levenshtein(nd.normalize(cand), nd.normalize(name)) <= limit:
                out.append(n)
                break
    return out


def evaluate(errata_rows: list[dict], names: Counter, vocab: list[str],
             fixed: dict, min_cells: int = 3, min_volumes: int = 2
             ) -> tuple[list[dict], list[dict]]:
    """エラッタの直しを名前単位にまとめ、(候補, 外したもの) を返す。各要素は
    {wrong, right, cells, volumes, distance, allowed, reasons}。"""
    seen: dict[str, dict] = defaultdict(lambda: {"rights": Counter(), "pages": [], "vols": set()})
    for r in errata_rows:
        if (r.get("kind") or "誤字") != "誤字" or r.get("field") not in nd.PEDIGREE_FIELDS:
            continue
        for p, c in name_pairs(r.get("printed", ""), r.get("corrected", ""), r["field"], vocab):
            s = seen[p]
            s["rights"][c] += 1
            s["pages"].append(r.get("page_id", ""))
            s["vols"].add(volume_of(r.get("page_id", "")))
    passed, rejected = [], []
    fixed_keys = {_ORDINAL.sub("", k) for k in fixed}
    for wrong, s in sorted(seen.items()):
        right, _ = s["rights"].most_common(1)[0]
        cells = sum(s["rights"].values())
        dist = nd.levenshtein(nd.normalize(wrong), nd.normalize(right))
        allow = allowed_distance(wrong, right)
        reasons = []
        if wrong in fixed_keys:
            reasons.append("昇格済み")
        if len(s["rights"]) > 1:
            reasons.append("直し先が割れる: " + "・".join(s["rights"]))
        if cells < min_cells or len(s["vols"]) < min_volumes:
            reasons.append(f"件数不足（{cells}セル・{len(s['vols'])}巻）")
        if allow == 0:
            reasons.append("名前が2字以下")
        elif dist > allow:
            reasons.append(f"差が大きい（{dist}字、許すのは{allow}字まで）")
        real = [n for n in names if n == wrong or _ORDINAL.sub("", n) == wrong]
        if real:
            reasons.append("誤った形が正しい名前として実在: " + "・".join(real))
        if allow:
            near = [n for n in _near(wrong, names, allow)
                    if n != right and _ORDINAL.sub("", n) != right and n not in real]
            if near:
                reasons.append("近い名前が他にある: " + "・".join(sorted(near)[:5]))
        item = {"wrong": wrong, "right": right, "cells": cells,
                "volumes": sorted(s["vols"]), "distance": dist, "allowed": allow,
                "reasons": reasons}
        (rejected if reasons else passed).append(item)
    return passed, rejected


def load_variants(path: Path) -> list[dict]:
    import csv
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def variant_candidates(rows: list[dict], names: Counter, fixed: dict) -> list[dict]:
    """variants.csv の組を（読んだ形, 登録の形）ごとにまとめ、判断の材料を付ける。
    [不明] を含む組（登録値の穴。固定置換の対象ではない）は外す。"""
    from src.normalize import fix_fixed_names
    agg: dict[tuple[str, str], dict] = {}
    for r in rows:
        a, b = strip_common_ordinal(r["read"], r["registered"])
        if not a or not b or "[不明]" in a + b:
            continue
        d = agg.setdefault((a, b), {"read": a, "registered": b, "cells": 0, "vols": set(),
                                    "horses": set(), "fields": set(), "reg_human": 0})
        d["cells"] += 1
        d["vols"].add(r.get("vid", ""))
        d["horses"].add(r.get("horse", ""))
        d["fields"].add(r.get("field", ""))
        d["reg_human"] += r.get("reg_human") == "1"
    out = []
    for (a, b), d in sorted(agg.items()):
        def count(n: str) -> int:
            return sum(c for k, c in names.items() if k == n or _ORDINAL.sub("", k) == n)
        notes = []
        if fix_fixed_names(a) != a or fix_fixed_names(b) != b:
            notes.append("固定置換が当たる: " + "・".join(
                f"{x}→{fix_fixed_names(x)}" for x in (a, b) if fix_fixed_names(x) != x))
        lim = allowed_distance(a, b)
        if lim == 0:
            notes.append("2字以下の名前（似た名前が多い）")
        else:
            near = [n for n in _near(a, names, lim) + _near(b, names, lim)
                    if _ORDINAL.sub("", n) not in (a, b) and "〓" not in n]
            if near:
                notes.append("近い名前が他にある: " + "・".join(sorted(set(near))[:5]))
        if d["reg_human"]:
            notes.append(f"登録値を人が確かめ済み（{d['reg_human']}セル。読み手の誤読かもしれない）")
        d.update(dist=nd.levenshtein(nd.normalize(a), nd.normalize(b)),
                 n_read=count(a), n_reg=count(b), notes=notes,
                 vols=sorted(d["vols"]), horses=sorted(d["horses"]), fields=sorted(d["fields"]))
        out.append(d)
    return out


def main_variants(path: Path) -> int:
    vocab = nd.load_breed_vocab(vcsv.load_rules())
    paths = sorted(nd.SAMPLES_DIR.glob("*_manual.csv")) + \
        sorted((nd.SAMPLES_DIR / "pilot").glob("*_manual.csv"))
    names = corpus_names(paths, vocab)
    rows = load_variants(path)
    if not rows:
        print(f"{path} がありません（python -m tools.pilot run を先に）。")
        return 1
    cands = variant_candidates(rows, names, FIXED_NAMES)
    print(f"# 巻ごとの表記揺れ（{path}）\n")
    print("既知の馬の血統欄で、A=B の読みが登録値と名前の単位で違った組。ただの表記揺れと判断したものは、")
    print("そろえる表記を決めて config/validation.yaml の normalize.fixed_names に書き足す")
    print("（左が直す前、右がそろえる表記。出現数は正解データの行数。誤読・誤植・別の名前なら書かない）。\n")
    for d in cands:
        src, dst = (d["read"], d["registered"]) if d["n_reg"] >= d["n_read"] else \
            (d["registered"], d["read"])
        print(f'    "{src}": "{dst}"    # 出現 {d["registered"]} {d["n_reg"]}行・{d["read"]} {d["n_read"]}行'
              f'／差{d["dist"]}字／{"・".join(d["horses"])}（{"・".join(d["vols"])}）')
        for n in d["notes"]:
            print(f"        - {n}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--min-cells", type=int, default=3)
    ap.add_argument("--min-volumes", type=int, default=2)
    ap.add_argument("--variants", nargs="?", const=str(ROOT / "output" / "pilot" / "variants.csv"),
                    help="巻ごとの表記揺れ（既定 output/pilot/variants.csv）から候補を挙げる")
    args = ap.parse_args(argv)
    if args.variants:
        return main_variants(Path(args.variants))
    vocab = nd.load_breed_vocab(vcsv.load_rules())
    paths = sorted(nd.SAMPLES_DIR.glob("*_manual.csv")) + \
        sorted((nd.SAMPLES_DIR / "pilot").glob("*_manual.csv"))
    names = corpus_names(paths, vocab)
    rows = list(vcsv.load_errata().values())
    passed, rejected = evaluate(rows, names, vocab, FIXED_NAMES,
                                args.min_cells, args.min_volumes)
    print(f"# 固定置換への昇格候補（{args.min_cells}セル以上・{args.min_volumes}巻以上）\n")
    if passed:
        print("承認されたら config/validation.yaml の normalize.fixed_names に書き足す:\n")
        for p in passed:
            print(f'    "{p["wrong"]}": "{p["right"]}"    # エラッタ {p["cells"]}セル'
                  f'（{"・".join(p["volumes"])}）')
    else:
        print("候補なし")
    print("\n## 外したもの\n")
    for r in rejected:
        print(f'- {r["wrong"]} → {r["right"]}（{r["cells"]}セル）: {"／".join(r["reasons"])}')
    return 0


if __name__ == "__main__":
    sys.exit(main())

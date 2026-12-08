"""
misreadings.py

**実際に起きた誤読ペアの辞書**（Layer 3 の提案の質を上げる基盤。CLAUDE.md
§3.10/§3.15）。レビュー済みページの「OCR出力 vs manual（正解）」を突き合わせ、
同長1字差の置換 (OCR字 → 正解字) を集める。これが「その置換は誤読として
あり得るか」の実証的な根拠になる。

なぜ必要か（ユーザー指摘 2026-07-19）:
    編集距離だけでは「星旗/波旗」（字形が遠い＝別馬、読み取ったまま残すべき）と
    「インタグリオー/インタダリオー」（字形が近い＝誤読、直すべき）を区別できない。
    実データでは 祥→洋・濃→濠・ダ→グ 等の字形の近い誤読が繰り返し観測される一方、
    波→星 のような置換は起きていない。観測された置換だけを「あり得る誤読」とみなせば、
    別馬を既存馬に化けさせる誤提案を避けられる（precision 優先。§3.15）。

方針:
    - 辞書はオンザフライ構築（ファイル永続化しない。name_dict と同じ流儀）。
      output/*.csv が再OCRで変われば最新の観測を反映する。
    - 手作りの字形類似表（config/validation.yaml の confusable_variants）で
      観測に無い字形近接を補完する（観測が主・手作りは保険。ユーザー方針）。
    - 比較の正規化は validate_csv.normalize_for_match（／・空白・[不明]・? 除去 ＋
      旧字体fold）。[不明] を含むセルは長さがずれて自然に除外される（判読不能の
      箇所を誤読として数えない）。挿入・削除（長さ違い）は字形誤読ではないので
      採らない＝置換（同長1字差）だけを集める。
    - エラッタで kind=推定（版面が潰れて判読不能・他資料から推定）のセルは除く。
      正解データの値は推定で、版面の字を確かめた値ではないので、OCRとの差は
      観測された誤読ではない（例: 濁点・半濁点が潰れたプ／ブ）。
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import validate_csv as vcsv  # noqa: E402

ROOT = Path(__file__).parent.parent
OUTPUT_DIR = ROOT / "output"
SAMPLES_DIR = ROOT / "samples"


def collect_observed(
    rules: dict | None = None,
    output_dir: Path | None = None,
    samples_dir: Path | None = None,
) -> Counter:
    """レビュー済み各ページの OCR vs manual から、同長1字差の置換ペア
    (ocr_char, correct_char) を頻度付きで集める。"""
    rules = rules or vcsv.load_rules()
    output_dir = output_dir or OUTPUT_DIR
    samples_dir = samples_dir or SAMPLES_DIR
    pairs: Counter = Counter()
    suitei = {k for k, e in vcsv.load_errata().items() if e.get("kind") == "推定"}
    for manual_path in sorted(samples_dir.glob("page*_manual.csv")):
        page_id = manual_path.name.replace("_manual.csv", "")
        ocr_path = output_dir / f"{page_id}.csv"
        if not ocr_path.exists():
            continue
        ocr = {str(r.get("column_index", "")): r
               for r in vcsv.load_ocr_csv(ocr_path)}
        for mrow in vcsv.load_ocr_csv(manual_path):
            orow = ocr.get(str(mrow.get("column_index", "")))
            if not orow:
                continue
            for field, mval in mrow.items():
                if field in ("column_index", "error"):
                    continue
                if (page_id, str(mrow.get("column_index", "")), field) in suitei:
                    continue
                o = vcsv.normalize_for_match(orow.get(field, ""), rules)
                m = vcsv.normalize_for_match(mval, rules)
                if not o or not m or len(o) != len(m):
                    continue
                diffs = [(oc, mc) for oc, mc in zip(o, m) if oc != mc]
                if len(diffs) == 1:
                    pairs[diffs[0]] += 1
    return pairs


def load_confusable_groups(rules: dict | None = None) -> list[set]:
    """手作りの字形類似グループ（config/validation.yaml の confusable_variants）。
    グループ内の字は相互に「誤読としてあり得る」とみなす。"""
    rules = rules or vcsv.load_rules()
    return [set(g) for g in (rules.get("confusable_variants") or [])]


def build_confusable_pairs(
    rules: dict | None = None,
    observed: Counter | None = None,
    min_count: int = 1,
) -> set[tuple[str, str]]:
    """「あり得る置換」の対称な (a, b) 集合を作る。

    = 観測誤読ペア（min_count 回以上）∪ 手作り字形グループの全ペア。
    どちらも双方向にする（字形の近さは対称なので、OCR字→正解字 の観測は
    逆向きの誤読の根拠にもなる）。
    """
    rules = rules or vcsv.load_rules()
    observed = observed if observed is not None else collect_observed(rules)
    pairs: set[tuple[str, str]] = set()
    for (a, b), n in observed.items():
        if n >= min_count:
            pairs.add((a, b))
            pairs.add((b, a))
    for group in load_confusable_groups(rules):
        for a in group:
            for b in group:
                if a != b:
                    pairs.add((a, b))
    return pairs


def main():
    rules = vcsv.load_rules()
    observed = collect_observed(rules)
    print(f"=== 実観測誤読ペア（OCR字→正解字）{len(observed)} 種 ===")
    for (oc, mc), n in observed.most_common(40):
        print(f"  {oc} → {mc}   ({n})")
    groups = load_confusable_groups(rules)
    print(f"\n=== 手作り字形グループ {len(groups)} 組 ===")
    for g in groups:
        print("  " + " ".join(sorted(g)))
    pairs = build_confusable_pairs(rules, observed)
    print(f"\n合算した『あり得る置換』{len(pairs)} 対（双方向）")


if __name__ == "__main__":
    main()

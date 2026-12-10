"""
eval_csv.py

OCR出力CSVを人手作成の正解CSVと突き合わせ、項目ごとの完全一致率を出す。

使い方:
    python -m tools.eval_csv <ocr_output.csv> <manual_answer.csv>

正解CSVのフォーマット（samples/page02_right_manual.csv）:
    - ヘッダ行なし
    - 1列目が column_index、以降は fields.yaml の項目順（15項目）
    - 行末に空フィールドが付いていることがある（無視する）

正規化は空白（ASCII・全角）の除去のみ。それ以上の正規化（異体字・長音等）は
「何が誤読されたか」を見えなくするため行わない。
"""

import csv
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.prompts import load_field_schema  # noqa: E402
from src.normalize import KOGAKI_FOLD as _KOGAKI_FOLD  # noqa: E402
from src.normalize import unify_names  # noqa: E402
from tools import validate_csv as vcsv  # noqa: E402

# 優先度の低い項目（参考値として別掲する）
LOW_PRIORITY = {"taikou", "tokuchou"}


# 正解CSV（人手作成）の列順。母ノ父母は父/母に分けて記入されている
# （現行スキーマでは1項目 haha_no_fubo に統合されているため、比較時に連結する）。
MANUAL_COLUMNS = [
    "uma_mei", "shori_dosuu", "shurui", "keiro", "sei", "nenrei",
    "taikou", "sanchi", "tokuchou", "kubun_touroku", "chichi_uma",
    "haha_uma", "haha_no_chichi", "haha_no_haha", "shutsuba_club_mei",
]


# 新旧字体・小書き仮名の表記揺れ（原本は旧字体・並字で組まれており、
# 人手正解データ側も表記が揺れているため、「実質的な読み取り精度」の
# 測定時・NDL2度読みの突き合わせ時（make_review_html の agree 判定）は
# これらを同一視する）。
#
# 旧字体→新字体・小書き→大書きの対応表は config/validation.yaml を
# **唯一の情報源**とする（コード側と二重管理して drift させないため）:
#   - 旧字体 fold_variants: validate_csv と共有（検証層も新字体で照合する）
#   - 小書き kogaki_fold: src/normalize.py（(1)データ更新）と共有（_KOGAKI_FOLD
#     として import）。検証層は小書きを畳まず global の kogaki_kana ルールで
#     「誤り」として拾う（(2)では検知、(3)evalでは同一視）。
# 丸括弧の畳み込みは eval / NDL照合に固有なのでここで足す。
_PAREN_FOLD = {"(": "（", ")": "）"}


def _build_glyph_variants() -> dict:
    old_forms = (vcsv.load_rules().get("normalize") or {}).get("fold_variants") or {}
    return str.maketrans({**old_forms, **_KOGAKI_FOLD, **_PAREN_FOLD})


# str.maketrans の戻り値（ordinal→置換文字列の dict）。.translate() でそのまま使える。
_GLYPH_VARIANTS = _build_glyph_variants()


def normalize(value: str, fold_variants: bool = False) -> str:
    # 「／」は物理行の区切り（OCR出力にのみ存在する付加情報）なので比較から除外
    s = "".join(
        ch for ch in unicodedata.normalize("NFC", value)
        if ch not in (" ", "　", "\t", "／", "/")
    )
    if fold_variants:
        # "?" は低信頼フラグ（値の一部ではない）なので実質精度の測定では除く
        s = s.translate(_GLYPH_VARIANTS).replace("?", "").replace("？", "")
    return s


def load_ocr_csv(path: Path) -> dict[int, dict[str, str]]:
    rows = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows[int(row["column_index"])] = row
    return rows


def load_manual_csv(path: Path, field_keys: list[str]) -> dict[int, dict[str, str]]:
    """
    正解CSVを読む。2形式に対応する:
    - 旧形式（ヘッダなし・15列・母ノ父母が父/母の2列）: 手作業で最初に
      作成された samples/page02_right_manual.csv の形式。
    - 新形式（ヘッダ付き・OCR出力と同スキーマ）: レビューUI
      （tools/make_review_html.py）の「修正版CSVをダウンロード」出力を
      そのまま正解データとして保存できるようにするため。
    """
    with open(path, encoding="utf-8-sig") as f:
        has_header = f.readline().split(",")[0].strip() == "column_index"

    rows = {}
    if has_header:
        with open(path, encoding="utf-8-sig") as f:
            for raw in csv.DictReader(f):
                if not (raw.get("column_index") or "").strip():
                    continue
                rows[int(raw["column_index"])] = {
                    key: raw.get(key, "") or "" for key in field_keys
                }
        return rows

    with open(path, encoding="utf-8-sig") as f:
        for raw in csv.reader(f):
            if not raw or not raw[0].strip():
                continue
            idx = int(raw[0])
            values = raw[1:1 + len(MANUAL_COLUMNS)]
            values += [""] * (len(MANUAL_COLUMNS) - len(values))
            manual = dict(zip(MANUAL_COLUMNS, values))
            row = {}
            for key in field_keys:
                if key == "haha_no_fubo":
                    row[key] = manual["haha_no_chichi"] + manual["haha_no_haha"]
                else:
                    row[key] = manual.get(key, "")
            rows[idx] = row
    return rows


def suitei_cells(page_id: str, errata: dict | None = None) -> set[tuple[str, str]]:
    """samples/errata.csv の kind=推定（版面が潰れて判読不能・他資料から推定。
    CLAUDE.md §3.15）のセルを (column_index文字列, field) の集合で返す。
    これらのセルは「画像に印刷された字を読めたか」の評価が原理的に
    成立しない（版面から読めないものを推定で埋めている）ため、eval の
    対象から外して別枠で数える。"""
    errata = errata if errata is not None else vcsv.load_errata()
    return {(k[1], k[2]) for k, e in errata.items()
            if k[0] == page_id and e.get("kind") == "推定"}


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    ocr_path, manual_path = Path(sys.argv[1]), Path(sys.argv[2])

    # データセット除外欄（体高・特徴など）は eval 対象外（fields.yaml の exclude。
    # OCRが空・manual に値が残るので測ると 0% になるだけ＝評価に意味がない）
    field_keys = [f["key"] for f in load_field_schema() if not f.get("exclude")]
    ocr_rows = load_ocr_csv(ocr_path)
    manual_rows = load_manual_csv(manual_path, field_keys)
    suitei = suitei_cells(vcsv.page_id_from_csv_name(manual_path.name))

    per_field = {
        k: {"strict": 0, "folded": 0, "total": 0} for k in field_keys
    }
    mismatches = []
    n_suitei = 0

    for idx, manual in sorted(manual_rows.items()):
        ocr = ocr_rows.get(idx)
        if ocr is None:
            print(f"! OCR出力に column_index={idx} がありません")
            continue
        for key in field_keys:
            if (str(idx), key) in suitei:
                n_suitei += 1
                continue
            # 名前の表記の統一（血統名の読点・固定的な誤読）は正解データにも読みにも当てて比べる
            # （正解データは統一表記で書く。統一前に出した読みもそろえる）
            raw_expected = unify_names(manual.get(key, ""), key)
            raw_actual = unify_names(ocr.get(key, "") or "", key)
            per_field[key]["total"] += 1
            if normalize(raw_expected) == normalize(raw_actual):
                per_field[key]["strict"] += 1
            if (normalize(raw_expected, fold_variants=True)
                    == normalize(raw_actual, fold_variants=True)):
                per_field[key]["folded"] += 1
            else:
                mismatches.append((
                    idx, key,
                    normalize(raw_expected), normalize(raw_actual),
                ))

    print(f"=== {ocr_path.name} vs {manual_path.name} ===\n")
    print(f"{'項目':<20}{'総数':>5}{'厳密一致':>10}{'字体正規化後':>13}")
    sums = {"strict": [0, 0], "folded": [0, 0]}  # [主要, 全体]
    totals = [0, 0]
    for key in field_keys:
        s = per_field[key]
        strict = s["strict"] / s["total"] * 100 if s["total"] else 0.0
        folded = s["folded"] / s["total"] * 100 if s["total"] else 0.0
        tag = "  (低優先)" if key in LOW_PRIORITY else ""
        print(f"{key:<20}{s['total']:>5}{strict:>9.1f}%{folded:>12.1f}%{tag}")
        totals[1] += s["total"]
        sums["strict"][1] += s["strict"]
        sums["folded"][1] += s["folded"]
        if key not in LOW_PRIORITY:
            totals[0] += s["total"]
            sums["strict"][0] += s["strict"]
            sums["folded"][0] += s["folded"]

    print(f"\n主要指標（taikou / tokuchou を除く）: "
          f"厳密 {sums['strict'][0]}/{totals[0]} = {sums['strict'][0] / totals[0] * 100:.1f}% / "
          f"字体正規化後 {sums['folded'][0]}/{totals[0]} = {sums['folded'][0] / totals[0] * 100:.1f}%")
    print(f"全項目: 厳密 {sums['strict'][1] / totals[1] * 100:.1f}% / "
          f"字体正規化後 {sums['folded'][1] / totals[1] * 100:.1f}%")
    if n_suitei:
        print(f"推定判読セル（errata.csv kind=推定。版面が判読不能のため"
              f"評価対象外）: {n_suitei} セル")

    if mismatches:
        print(f"\n=== 不一致（字体正規化後も残るもの: {len(mismatches)}件） ===")
        for idx, key, expected, actual in mismatches:
            print(f"col {idx:>2} {key:<18} 正解: {expected}")
            print(f"{'':>21} OCR : {actual}")


if __name__ == "__main__":
    main()

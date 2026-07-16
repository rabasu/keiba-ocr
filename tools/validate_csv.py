"""
validate_csv.py

OCR出力CSVを config/validation.yaml の宣言的ルールと突き合わせ、
疑わしいセルにフラグを立てる。

使い方:
    python -m tools.validate_csv <ocr_output.csv> [--out flagged.csv]

設計方針（CLAUDE.md §3.4 の精神）:
    - **フラグを立てるだけで、値の自動修正は絶対にしない。**
      開発中、「この値はそれらしくない」という内容ベースの判断で実際には
      正しかった値を書き換えてしまう失敗があった。戦前の馬名・地名には
      一見不自然な語が正当に使われるため、機械にできるのは「書式・語彙から
      外れている」と指摘するところまで。直すかどうかは原本を確認できる
      人間が決める。
    - ルール本体（閉語彙・書式・その根拠）はコードではなく
      config/validation.yaml に宣言的に蓄積する。正当な値が誤って
      フラグされたら、YAMLの語彙・パターン側を直す。

出力:
    - コンソール: フィールド別フラグ件数サマリ + フラグ一覧
    - --out flagged.csv: フラグ済みセルのCSV
      （column_index, field, value, reasons。reasons は ";" 区切り。
      後工程の人手レビューUIの入力になる想定）
    - 終了コード: フラグ0件なら0、1件以上なら1（CI等での回帰検知用）
"""

import argparse
import csv
import re
import sys
import unicodedata
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

VALIDATION_YAML = Path(__file__).parent.parent / "config" / "validation.yaml"

# 初期のOCR出力CSV（output/page02_right_cells.csv 等）が使っていた旧キー名
# → 現行キー（config/fields.yaml）への読み替え。既存の出力を再生成せずに
# 検証できるようにするための後方互換。
KEY_ALIASES = {"shori_kaisuu": "shori_dosuu", "kegairo": "keiro"}

# OCR出力CSVに含まれるが、値の検証対象ではない列
NON_FIELD_COLUMNS = {"column_index", "error"}

# allow_empty: false の項目が空欄（または [不明] 等の規約トークンのみ）
# だったときの理由文
EMPTY_REASON = "必須項目が空欄（または規約トークンのみ）"


def load_rules(path: Path | None = None) -> dict:
    with open(path or VALIDATION_YAML, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _strip_for_match(value: str, rules: dict) -> str:
    """付加情報（／・空白）と規約トークン（[不明]・?）の除去。foldはしない。"""
    norm_cfg = rules.get("normalize") or {}
    s = unicodedata.normalize("NFC", value or "")
    for token in norm_cfg.get("strip_tokens") or []:
        s = s.replace(token, "")
    for ch in norm_cfg.get("strip_chars") or []:
        s = s.replace(ch, "")
    return s


def _fold_variants(s: str, rules: dict) -> str:
    """旧字体→新字体の fold（閉語彙は新字体で書かれているため）。"""
    for old, new in ((rules.get("normalize") or {}).get("fold_variants") or {}).items():
        s = s.replace(old, new)
    return s


def normalize_for_match(value: str, rules: dict) -> str:
    """
    照合用の正規化。値そのものは書き換えない（フラグには生の値を残す）。

    - 「／」（物理行の区切り）と空白は付加情報なので除去
    - "[不明]"・"?" はOCRの規約トークンで値の一部ではないので除去
      （global ルールが別途フラグする。書式照合で二重にフラグしないため）
    - 旧字体→新字体の fold（閉語彙は新字体で書かれているため）
    """
    return _fold_variants(_strip_for_match(value, rules), rules)


def _check_breed_prefixes(value: str, frule: dict, rules: dict) -> list[str]:
    """
    血統3欄（父馬・母馬・母ノ父母）の「種類トークン」
    （各記載の最初の「、」より前の血統区分）を閉語彙と照合する。

    正解データ2ページとの突き合わせで、血統欄の誤読は名前ではなく
    種類トークンに集中する（濠洋→漢洋・澄祥・濱祥、米サラ→来サラ）
    ことが確定したため、トークンだけを狙い撃ちで検査する。

    ここは normalize_for_match と違い「／」で分割してから調べる。
    ／を先に消すと隣のセグメントと繋がって接頭辞が壊れるため
    （例: "…クリス／来サラ、…" → "クリス来サラ"）。

    過剰検出を避けるための除外（根拠は validation.yaml のコメント参照）:
    - 「、」を含まないセグメントは折り返しの断片（例:「タグリオー」）
      なので照合しない。
    - 純カタカナの接頭辞は免除。輸入馬は名前自体に読点を含むことがあり
      （例:「ピーター／ゼ、ハーミツト」の「ゼ」）、種類トークンと
      機械的に区別できない。
    """
    reasons: list[str] = []
    vocab = frule["breed_prefix_vocab"]
    raw = unicodedata.normalize("NFC", value or "")
    for seg in raw.split("／"):
        seg = _strip_for_match(seg, rules)
        if "、" not in seg:
            continue
        prefix = seg.split("、", 1)[0]
        if re.fullmatch(r"[ァ-ヾ]*", prefix):
            continue
        # 照合はfold後（語彙は新字体）、フラグ表示は原文の字体のまま
        # （レビュー担当が原本と突き合わせやすいように）
        if _fold_variants(prefix, rules) not in vocab:
            reason = f'{frule["breed_prefix_reason"]}: {prefix}'
            if reason not in reasons:
                reasons.append(reason)
    return reasons


def check_global(value: str, rules: dict, key: str | None = None) -> list[str]:
    """全フィールド共通ルール。正規化前の生の値に対して判定する。

    （"[不明]" や "?" は正規化で消えてしまうため、ここは生の値を見る
    必要がある。）

    key を渡すと、そのフィールドを exempt_fields に挙げているルールを
    飛ばす（例: 特徴欄の烙印記号「左臀S烙印」はラテン文字だが原本に実在。
    validation.yaml の latin_moji 参照）。key=None なら全ルールを適用する。
    """
    reasons = []
    raw = unicodedata.normalize("NFC", value or "")
    for rule in rules.get("global") or []:
        if key is not None and key in (rule.get("exempt_fields") or []):
            continue
        if "contains" in rule:
            if rule["contains"] in raw:
                reasons.append(rule["reason"])
        elif "pattern" in rule:
            if re.search(rule["pattern"], raw):
                reasons.append(rule["reason"])
    return reasons


def _is_pure_kana(norm: str) -> bool:
    """種類の記載がない純カナ名（輸入馬など。正当に存在する）かどうか。"""
    return re.fullmatch(r"[ァ-ヾ]*", norm) is not None


def is_cross_reference_row(row: dict | None, rules: dict) -> bool:
    """
    「（改名 キングホース）」の列＝改名後の馬の列を指すだけの相互参照
    エントリかどうか。この列は馬名以外すべて空欄が原本どおりなので、
    必須項目の空欄フラグを立てない（validation.yaml の
    cross_reference_rows 参照）。
    """
    cfg = rules.get("cross_reference_rows") or {}
    pattern = cfg.get("uma_mei_pattern")
    if not row or not pattern:
        return False
    return re.search(pattern, row.get("uma_mei") or "") is not None


def check_field(key: str, value: str, rules: dict,
                row: dict | None = None) -> list[str]:
    """フィールド別ルール + 馬名系フィールドの文字クラス検査。

    row を渡すと行単位の文脈（相互参照の列かどうか）を見る。
    """
    reasons = []
    norm = normalize_for_match(value, rules)

    frule = (rules.get("fields") or {}).get(key)
    if frule:
        if not norm:
            if (not frule.get("allow_empty", True)
                    and not is_cross_reference_row(row, rules)):
                reasons.append(EMPTY_REASON)
        else:
            if "vocab" in frule and norm not in frule["vocab"]:
                reasons.append(frule["reason"])
            if "pattern" in frule and not re.search(frule["pattern"], norm):
                reasons.append(frule["reason"])
            # flag_pattern は pattern と逆で「一致したら」フラグ。
            # 「書式としては正当だが読み間違いが起きやすい形」を必ず
            # 人手レビューに回すための規則（正当な値も意図的に拾う）。
            if "flag_pattern" in frule and re.search(frule["flag_pattern"], norm):
                reasons.append(frule["flag_reason"])
            if frule.get("require_touten") and "、" not in norm:
                # 輸入馬など種類の記載がない純カナ名は正当に存在するため免除
                # （根拠は validation.yaml のコメント参照）
                if not (frule.get("exempt_pure_kana") and _is_pure_kana(norm)):
                    reasons.append(frule["reason"])
            if "min_touten" in frule and norm.count("、") < frule["min_touten"]:
                # 父母の両方が種類の記載がない純カナ名なら読点は0個が正当
                # （正解データ page06_right col10「ヤツパ／ジーレーカー」）
                if not (frule.get("exempt_pure_kana") and _is_pure_kana(norm)):
                    reasons.append(frule["reason"])
            if "breed_prefix_vocab" in frule:
                reasons.extend(_check_breed_prefixes(value, frule, rules))

    name_cfg = rules.get("name_fields") or {}
    if key in (name_cfg.get("keys") or []) and norm:
        if not re.search(name_cfg["pattern"], norm):
            reasons.append(name_cfg["reason"])

    return reasons


def validate_rows(rows: list[dict], rules: dict) -> list[dict]:
    """
    行のリスト（{"column_index": ..., <field>: 値, ...}）を検証し、
    フラグ（column_index / field / value / reasons）のリストを返す。

    値は一切書き換えない。1セルに複数の理由が付くことがある
    （例: [不明] と 全角数字 の両方を含む）。
    """
    flags = []
    for row in rows:
        idx = row.get("column_index", "")
        for key, value in row.items():
            if key in NON_FIELD_COLUMNS:
                continue
            value = value or ""
            reasons = (check_global(value, rules, key)
                       + check_field(key, value, rules, row=row))
            if reasons:
                flags.append({
                    "column_index": idx,
                    "field": key,
                    "value": value,
                    "reasons": reasons,
                })
    return flags


def load_ocr_csv(path: Path) -> list[dict]:
    """OCR出力CSVを読む。旧キー名（shori_kaisuu 等）は現行キーに読み替える。"""
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for raw in csv.DictReader(f):
            row = {}
            for k, v in raw.items():
                if k is None:  # ヘッダより列が多い行の余り（無視）
                    continue
                row[KEY_ALIASES.get(k, k)] = v or ""
            rows.append(row)
    return rows


def write_flagged_csv(path: Path, flags: list[dict]) -> None:
    # レビュー担当がExcelで直接開ける想定なので BOM 付き UTF-8 で書く
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["column_index", "field", "value", "reasons"])
        for fl in flags:
            writer.writerow([
                fl["column_index"], fl["field"], fl["value"],
                ";".join(fl["reasons"]),
            ])


def main():
    parser = argparse.ArgumentParser(
        description="OCR出力CSVを validation.yaml のルールで検証（フラグのみ・修正なし）")
    parser.add_argument("csv_path", help="検証するOCR出力CSV")
    parser.add_argument("--out", help="フラグ済みセルを書き出すCSVパス")
    parser.add_argument("--rules", help="ルールYAML（既定: config/validation.yaml）")
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    rules = load_rules(Path(args.rules) if args.rules else None)
    rows = load_ocr_csv(csv_path)
    flags = validate_rows(rows, rules)

    # 検査対象フィールドの並び（CSVヘッダの出現順を保持）
    field_order = []
    for row in rows:
        for k in row:
            if k not in NON_FIELD_COLUMNS and k not in field_order:
                field_order.append(k)
    counts = {k: 0 for k in field_order}
    for fl in flags:
        counts[fl["field"]] = counts.get(fl["field"], 0) + 1

    n_cells = len(rows) * len(field_order)
    print(f"=== 検証: {csv_path.name}"
          f"（{len(rows)}列 × {len(field_order)}項目 = {n_cells}セル）===\n")
    print("フィールド別フラグ件数:")
    for k in field_order:
        print(f"  {k:<20}{counts[k]:>4}")
    print(f"  {'-' * 24}")
    print(f"  {'合計':<19}{len(flags):>4} セル")

    if flags:
        print("\n=== フラグ一覧（値は原文のまま。修正は人手レビューで） ===")
        for fl in flags:
            print(f"col {str(fl['column_index']):>3} "
                  f"{fl['field']:<16} {fl['value']}")
            for r in fl["reasons"]:
                print(f"{'':>8}→ {r}")
    else:
        print("\nフラグなし。")

    if args.out:
        write_flagged_csv(Path(args.out), flags)
        print(f"\nフラグ済みセルを書き出しました: {args.out}")

    sys.exit(1 if flags else 0)


if __name__ == "__main__":
    main()

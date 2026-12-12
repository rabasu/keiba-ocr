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

from src.prompts import excluded_field_keys  # noqa: E402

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
    """validation.yaml を読む。血統欄の種類トークンの語彙は品種名の合成規則で広げる
    （src/normalize.expand_breed_vocab）。"""
    from src.normalize import expand_breed_vocab
    with open(path or VALIDATION_YAML, encoding="utf-8") as f:
        return expand_breed_vocab(yaml.safe_load(f))


# ---------------------------------------------------------------------------
# エラッタ台帳（確認済みの原本側誤字・推定判読。CLAUDE.md §3.15）
#
# ユーザーが原本・他巻を突き合わせて確定した「翻刻値と真の値のずれ」を、
# 翻刻（manual CSV）の外に別レイヤーで持つ正誤表。kind で2種を区別する:
#
# - kind=誤字: 版面の字は読めるが、原資料の印字自体が誤り。翻刻は原本忠実に
#   printed（版面どおりの値）を保持し、corrected に正しい値を記録する
#   （実例: page10「小春／小呼」、他巻より正しくは「六春／小呼」）。
# - kind=推定: 版面が潰れて人間にも判読できず、他資料（他巻・辞書・NDL等）
#   から推定した（推定判読）。翻刻には推定値を採り（最終データ・辞書の
#   品質のため）、corrected にその推定値、evidence に特定の根拠を記録する。
#   字形照合すら不可能で "[不明]" のまま保留する場合も、corrected に
#   他資料での表記を登録しておけばエクスポート時に補完できる。
#
# 検証層は登録セル（page_id + column_index + field）の値が台帳と整合する
# ときだけフラグを免除する（_errata_exempts）。evalは kind=推定 のセルを
# 「画像を読めたか」の評価対象から外して別枠で数える（tools/eval_csv.py）。
# 登録はレビューUIのセルごとの「エラッタ」欄から行い、review_server が
# このファイルへ upsert する。最終出力（検索・分析用エクスポート）を作る
# 際に corrected を機械適用する想定（§3.11 のエンティティ解決層の
# 最初の実装例）。
# ---------------------------------------------------------------------------

ERRATA_CSV = Path(__file__).parent.parent / "samples" / "errata.csv"
ERRATA_COLUMNS = ["page_id", "column_index", "field", "kind",
                  "printed", "corrected", "evidence", "date"]
ERRATA_KINDS = ("誤字", "推定")


def load_errata(path: Path | None = None) -> dict[tuple[str, str, str], dict]:
    """errata.csv を (page_id, column_index, field) 引きの辞書で返す。
    ファイルが無ければ空（エラッタ未登録の運用でも動く）。
    kind 列の無い旧形式は kind=誤字 として読む（後方互換）。"""
    path = path or ERRATA_CSV
    entries: dict[tuple[str, str, str], dict] = {}
    if not path.exists():
        return entries
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = dict(row)
            row["kind"] = (row.get("kind") or "").strip() or "誤字"
            key = (row.get("page_id", ""), str(row.get("column_index", "")),
                   row.get("field", ""))
            entries[key] = row
    return entries


def _errata_exempts(value: str, ent: dict, rules: dict) -> bool:
    """エラッタ登録セルのフラグ免除判定。

    - kind=誤字: 翻刻値が printed（版面どおりの値）と一致するときだけ免除。
      corrected と一致しても免除しない（翻刻は原本忠実が原則。corrected が
      manual に混入していたら、それ自体レビューで直すべき状態）。
    - kind=推定: corrected（採用した推定値）または printed（登録時点の
      翻刻状態。"[不明]" のまま保留した場合を含む）との一致で免除。
    """
    norm = normalize_for_match(value, rules)
    if norm == normalize_for_match(ent.get("printed", ""), rules):
        return True
    if ent.get("kind") == "推定" and norm == normalize_for_match(
            ent.get("corrected", ""), rules):
        return True
    return False


def page_id_from_csv_name(name: str) -> str:
    """CSVファイル名からエラッタ照合用の page_id を導く。
    page04_right.csv / page04_right_cells3.csv / page04_right_manual.csv →
    いずれも page04_right（実行世代・manual サフィックスを落とす）。"""
    stem = Path(name).stem
    return re.sub(r"(_manual|_cells\d*)$", "", stem)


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


def _matches_breed_grammar(value: str, cfg: dict) -> bool:
    """種類名の合成規則に適合するか。文法 `雑` | `[国名]?[品種名][接尾]?`（接尾は cfg["suffixes"]、既定は雑）。

    value は正規化済み（旧字体 雜→雑・fold・「／」除去済み）を想定。
    国名は cfg["origins"]（実績のある1字の国名/内国産のみ）、品種名は cfg["bases"]。
    例: サラ→① / 内サラ→② / サラ雑→③ / 内アノ→②（アノ∈品種名）/ 内呼→不適合（フラグ）。
    ユーザー方針 2026-07-27（validation.yaml の shurui コメント参照）。
    """
    if not value:
        return False
    if value == "雑":
        return True
    origins = set(cfg.get("origins") or [])
    bases = set(cfg.get("bases") or [])
    suffixes = set(cfg.get("suffixes") or ["雑"])
    # 末尾の接尾（雑・系）を任意で剥がす（品種名+雑・品種名+系）
    core = value[:-1] if (value[-1] in suffixes and len(value) > 1) else value
    # 先頭の国名（1字）を任意で剥がす（国名+品種名）
    if core and core[0] in origins:
        core = core[1:]
    return core in bases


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
            # 種類名の合成規則（閉語彙の代替。品種名×国名。§ shurui コメント）
            if ("breed_grammar" in frule
                    and not _matches_breed_grammar(norm, frule["breed_grammar"])):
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
        # 血統欄はひらがな名が正当に存在する（validation.yaml の
        # hiragana_ok_keys のコメント参照）ため、許容パターンを切り替える
        if key in (name_cfg.get("hiragana_ok_keys") or []):
            pattern = name_cfg.get("pattern_hiragana_ok") or name_cfg["pattern"]
        else:
            pattern = name_cfg["pattern"]
        if not re.search(pattern, norm):
            reasons.append(name_cfg["reason"])

    return reasons


def validate_rows(rows: list[dict], rules: dict,
                  page_id: str | None = None,
                  errata: dict | None = None) -> list[dict]:
    """
    行のリスト（{"column_index": ..., <field>: 値, ...}）を検証し、
    フラグ（column_index / field / value / reasons）のリストを返す。

    値は一切書き換えない。1セルに複数の理由が付くことがある
    （例: [不明] と 全角数字 の両方を含む）。

    page_id を渡すと samples/errata.csv（確認済みの原本側誤字・推定判読。
    ERRATA_CSV のコメント参照）を参照し、登録セルのうち**値が台帳と整合する
    もの**（判定は _errata_exempts）だけ検証を丸ごと免除する。値が整合しなければ
    OCR誤読の疑いなので通常どおりフラグする。errata を明示的に渡せばファイルは
    読まない（テスト用）。
    """
    if page_id is not None and errata is None:
        errata = load_errata()
    errata = errata or {}
    # データセット除外欄（体高・特徴など）は検証しない（fields.yaml の exclude。
    # OCR出力は空・manual には値が残るが、どちらもフラグしない＝レビュー対象外）
    excluded = excluded_field_keys()
    flags = []
    for row in rows:
        idx = row.get("column_index", "")
        for key, value in row.items():
            if key in NON_FIELD_COLUMNS or key in excluded:
                continue
            value = value or ""
            if page_id is not None:
                ent = errata.get((page_id, str(idx), key))
                if ent is not None and _errata_exempts(value, ent, rules):
                    continue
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
    flags = validate_rows(rows, rules,
                          page_id=page_id_from_csv_name(csv_path.name))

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

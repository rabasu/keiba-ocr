"""
normalize.py

**翻刻データ自体を書き換える (1) 正規化**（CLAUDE.md の正規化3段のうち (1)）。
OCR時に混入するのが明らかで、正解データに残すべきでない誤りだけを機械的に
潰す。意味的な補正（馬名の妥当性判断など）は一切しない（§3.4）。

現状の対象:
- **小書き（捨て仮名）カナ → 大書き**（`fold_kogaki`）。原本の版面に小書きは
  存在せず（§3.12、ユーザーが原本確認済み）、大書きと1:1で対応し、モデルが
  現代仮名遣いへ"正して"混入させる100%の誤り。旧字体（残すのが原本忠実）とは
  逆に、大書きに直すのが原本忠実。Claude出力（pipeline）と NDL の両方に適用する。

情報源は config/validation.yaml の `normalize.kogaki_fold` ただ一つ
（(3) eval/2度読み比較の tools/eval_csv.py もここから読む＝二重管理しない）。

なぜ src/ に置くか: (1) は OCR パイプライン（src/pipeline.py）の出力後処理で
使う。tools 側（eval_csv・ndl_text）は src を import できる（依存方向は
tools → src）。config を読むのは build_cell_layout（fields.yaml）等の前例に従う。
"""

import re
from pathlib import Path

import yaml

_VALIDATION_YAML = Path(__file__).resolve().parent.parent / "config" / "validation.yaml"


def _load_config() -> dict:
    with open(_VALIDATION_YAML, encoding="utf-8") as f:
        return yaml.safe_load(f)


_CFG = _load_config()

# 小書き→大書きの対応表（config/validation.yaml が唯一の情報源）。
KOGAKI_FOLD = (_CFG.get("normalize") or {}).get("kogaki_fold") or {}
_KOGAKI_TABLE = str.maketrans(KOGAKI_FOLD)


def fold_kogaki(value: str) -> str:
    """小書きカナを大書きに直す（(1) データ更新正規化）。

    値が空・None でも安全に空文字を返す。翻刻に混入した小書きを機械的に
    潰すだけで、他の文字には一切触れない。
    """
    return (value or "").translate(_KOGAKI_TABLE)


# ---------------------------------------------------------------------------
# NDL 2度読み専用の機械変換（(1) を NDL 側に適用。CLAUDE.md §3.16 / §3.17）
# ---------------------------------------------------------------------------

_NDL = _CFG.get("ndl_normalize") or {}
_NDL_VBAR = set(_NDL.get("vertical_bar") or [])
_NDL_HBAR = set(_NDL.get("horizontal_bar") or [])
_NDL_HOMOGLYPH = str.maketrans(_NDL.get("kana_homoglyph") or {})
# フィールド名 → 文字クラス（kana / taikou / kansuji）
_NDL_FIELD_CLASS = {
    field: cls
    for cls, fields in (_NDL.get("field_class") or {}).items()
    for field in fields
}


def normalize_ndl(value: str, field: str) -> str:
    """NDL の読みを、Claude と比較する前に機械変換する（NDL固有の明白な誤読
    だけを潰す。config/validation.yaml の ndl_normalize が唯一の情報源）。

    - 馬名系(kana): 縦棒系 → 長音「ー」
    - 体高(taikou): 縦棒系 → 空欄（除去）、横棒系/カナホモグリフ → 漢数字
    - 勝利度数(kansuji): 横棒系/カナホモグリフ → 漢数字
    - それ以外のフィールド: 変換しない（縦棒等が来ても従来どおり不一致フラグ）

    ここに定義した変換以外の英数字・記号混入は原因が一意でないため触らない
    （ユーザー方針）。Claude の値は参照しないので §3.16 の独立性は保たれる。
    """
    s = value or ""
    if not s:
        return s
    cls = _NDL_FIELD_CLASS.get(field)
    if cls is None:
        return s
    if cls == "kana":
        return "".join("ー" if ch in _NDL_VBAR else ch for ch in s)
    if cls == "taikou":
        s = "".join(ch for ch in s if ch not in _NDL_VBAR)  # 縦棒→空欄
        s = "".join("一" if ch in _NDL_HBAR else ch for ch in s)
        return s.translate(_NDL_HOMOGLYPH)
    if cls == "kansuji":
        s = "".join("一" if ch in _NDL_HBAR else ch for ch in s)
        return s.translate(_NDL_HOMOGLYPH)
    return s


# ---------------------------------------------------------------------------
# 明白な誤読の閉語彙スナップ（(1) データ更新正規化。CLAUDE.md §3.17 の追補）
# ---------------------------------------------------------------------------
# 血統3欄（父馬・母馬・母ノ父母）の「種類トークン」（各記載の最初の「、」より
# 前の血統区分）は閉語彙（validation.yaml の breed_prefix_vocab）。語彙外の
# トークンが、手作りの字形類似表（confusable_variants）の字形1字置換で語彙
# メンバー「ちょうど1つ」に到達するなら、それはほぼ確実にその語への誤読なので
# 機械的に置換する（例: 内祥→内洋）。到達先が0個（＝到達不能）または2個以上
# （＝曖昧）なら触らない＝従来どおり検証層がフラグしてレビューに回す。
#
# なぜ (1)（翻刻データ自体の書き換え）にしてよいか（ユーザー判断 2026-07-20）:
#   閉語彙 × 字形類似 × 一意到達 の3条件が揃うと誤修正のリスクがほぼ無い。
#   小書きfold（100%誤り）ほどではないが「明白な誤読」として同じ (1) で扱う。
# 使う字形表は confusable_variants（YAMLの手作り表）**のみ**。観測誤読
# （tools/misreadings）は再OCRのたびに変動し (1) の決定性・再現性を壊すため
# 使わない（src が tools を import しない依存方向の制約とも整合）。
# 適用先: Claude 出力（pipeline）と NDL（比較前）と遡及（normalize_data）。
# 各エンジンの値だけを見て閉語彙へ寄せる＝§3.16 の独立性（相手の値を参照
# しない）は保たれる。

# 血統の種類トークンを持つ欄（chichi_uma と同一の breed_prefix_vocab を共有）。
_BREED_FIELDS = frozenset({"chichi_uma", "haha_uma", "haha_no_fubo"})
_BREED_VOCAB = frozenset(
    (((_CFG.get("fields") or {}).get("chichi_uma") or {}).get("breed_prefix_vocab"))
    or []
)
# 旧字体→新字体 fold（語彙は新字体で書かれている）。normalize_ndl 同様、
# validation.yaml の fold_variants が唯一の情報源。
_FOLD_TABLE = str.maketrans((_CFG.get("normalize") or {}).get("fold_variants") or {})


def _build_confusable_map() -> dict:
    """字 → 「誤読としてあり得る字」の集合（自分自身を含む双方向）。"""
    table: dict[str, set] = {}
    for group in _CFG.get("confusable_variants") or []:
        members = set(group)
        for ch in group:
            table.setdefault(ch, set()).update(members)
    return table


_CONFUSABLE = _build_confusable_map()


def _snap_prefix_token(prefix: str) -> str | None:
    """語彙外の種類トークン prefix が、字形類似（confusable_variants）の
    同長1字置換で語彙メンバー**ちょうど1つ**に到達するならそれを返す。
    空・既に語彙内・到達不能・曖昧（複数到達）なら None（＝置換しない）。"""
    folded = prefix.translate(_FOLD_TABLE)
    if not folded or folded in _BREED_VOCAB:
        return None
    hits = set()
    for cand in _BREED_VOCAB:
        if len(cand) != len(folded):
            continue
        diff = 0
        for a, b in zip(folded, cand):
            if a == b:
                continue
            diff += 1
            if b not in _CONFUSABLE.get(a, ()):  # 字形類似でない置換は不可
                break
        else:
            if diff:  # 全相違位置が字形類似 かつ 1字以上異なる
                hits.add(cand)
    return next(iter(hits)) if len(hits) == 1 else None


def snap_breed_prefix(value: str, field: str) -> str:
    """血統3欄の語彙外の種類トークンを、字形類似で一意に到達する閉語彙
    メンバーへ機械置換する（(1) データ更新正規化。到達不能・曖昧は不変）。

    血統欄以外・「、」を含まない値は素通し。物理行区切り「／」ごとに、
    最初の「、」より前（種類トークン）だけを対象にする（名前部は触らない）。
    """
    if field not in _BREED_FIELDS:
        return value or ""
    s = value or ""
    if "、" not in s:
        return s
    out = []
    for seg in s.split("／"):
        if "、" in seg:
            prefix, rest = seg.split("、", 1)
            snapped = _snap_prefix_token(prefix)
            if snapped is not None:
                seg = f"{snapped}、{rest}"
        out.append(seg)
    return "／".join(out)


# 固定的な誤読の名前単位の置換（config/validation.yaml の normalize.fixed_names）。
FIXED_NAMES = (_CFG.get("normalize") or {}).get("fixed_names") or {}


def _fixed_name_patterns() -> list[tuple[re.Pattern, str]]:
    out = []
    for src, dst in FIXED_NAMES.items():
        if len(src) != len(dst):
            raise ValueError(f"fixed_names は字数の同じ置換だけ: {src} → {dst}")
        out.append((re.compile("／?".join(map(re.escape, src))), dst))
    return out


_FIXED_PATTERNS = _fixed_name_patterns()


def fix_fixed_names(value: str) -> str:
    """読み手が決まって読み違える名前を、統一を決めた表記へ直す（例 トリニチースクエーア →
    トリニチースクヱーア）。名前の途中の折り返し「／」は位置を保つ。"""
    s = value or ""
    for pat, dst in _FIXED_PATTERNS:
        def repl(m, dst=dst):
            chars = iter(dst)
            return "".join(c if c == "／" else next(chars) for c in m.group(0))
        s = pat.sub(repl, s)
    return s


def normalize_cell(value: str, field: str) -> str:
    """(1) データ更新正規化をまとめて適用する。

    - 小書きカナ→大書き（`fold_kogaki`。全欄・原本に無い字種で100%誤り）
    - 固定的な誤読の名前単位の置換（`fix_fixed_names`。ユーザーが統一を決めた名前だけ）
    - 種類トークンの閉語彙スナップ（`snap_breed_prefix`。血統3欄のみ）
    パイプライン出力・NDL照合・遡及（normalize_data）で共通に使う唯一の入口。
    """
    return snap_breed_prefix(fix_fixed_names(fold_kogaki(value)), field)

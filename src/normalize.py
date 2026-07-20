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

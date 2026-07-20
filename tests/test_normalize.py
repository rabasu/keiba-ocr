"""
src/normalize.py の単体テスト（(1) データ更新正規化）。

実行方法:
    python -c "import sys; sys.path.insert(0,'.'); from tests import test_normalize as t; [getattr(t,n)() or print(n,'OK') for n in dir(t) if n.startswith('test_')]"
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import normalize  # noqa: E402
from tools import validate_csv as vcsv  # noqa: E402


def test_fold_kogaki_converts_small_kana():
    assert normalize.fold_kogaki("ロッテ") == "ロツテ"       # ッ→ツ
    assert normalize.fold_kogaki("チェーン") == "チエーン"    # ェ→エ
    assert normalize.fold_kogaki("キャップ") == "キヤツプ"    # ャ→ヤ, ッ→ツ


def test_fold_kogaki_leaves_normal_text():
    """小書きの無い値・漢字・漢数字はそのまま。"""
    assert normalize.fold_kogaki("ラシカツター") == "ラシカツター"
    assert normalize.fold_kogaki("内サラ、初花") == "内サラ、初花"
    assert normalize.fold_kogaki("一、五三") == "一、五三"


def test_fold_kogaki_all_small_forms():
    assert normalize.fold_kogaki("ァィゥェォッャュョヮヵヶ") == \
        "アイウエオツヤユヨワカケ"


def test_fold_kogaki_empty_and_none():
    assert normalize.fold_kogaki("") == ""
    assert normalize.fold_kogaki(None) == ""


def test_normalize_ndl_kana_vertical_bar_to_choon():
    """馬名系(kana)の縦棒系は長音「ー」に（実例 page27_left col11 パIナム）。"""
    assert normalize.normalize_ndl("パIナム", "uma_mei") == "パーナム"
    assert normalize.normalize_ndl("パ1ナム", "chichi_uma") == "パーナム"


def test_normalize_ndl_kana_keeps_existing_choon_and_horizontal():
    """kana系は縦棒だけ変換。既存の長音や横棒には触れない（横棒は漢数字系のみ）。"""
    assert normalize.normalize_ndl("パーナム", "uma_mei") == "パーナム"
    assert normalize.normalize_ndl("パ-ナム", "haha_uma") == "パ-ナム"


def test_normalize_ndl_taikou_vertical_bar_to_empty():
    """体高の縦棒は空欄扱い（実例 page27_left col7 Claude空欄/NDL「1」、
    page28_right col5 は ASCII「|」）。ASCII/全角/罫線の縦棒を全て潰す。"""
    assert normalize.normalize_ndl("1", "taikou") == ""
    assert normalize.normalize_ndl("|", "taikou") == ""      # U+007C
    assert normalize.normalize_ndl("｜", "taikou") == ""      # U+FF5C
    assert normalize.normalize_ndl("│", "taikou") == ""      # U+2502


def test_normalize_ndl_kana_ascii_pipe_to_choon():
    """馬名系でも ASCII「|」を長音に直す（page28_right の漏れの再発防止）。"""
    assert normalize.normalize_ndl("パ|ナム", "uma_mei") == "パーナム"


def test_normalize_ndl_taikou_horizontal_to_kansuji():
    """体高の横棒系は漢数字「一」に。"""
    assert normalize.normalize_ndl("ー、五三", "taikou") == "一、五三"


def test_normalize_ndl_kansuji_homoglyph():
    """勝利度数のカナ「ニ」→漢数字「二」（実例 page27_left col11）。"""
    assert normalize.normalize_ndl("ニ", "shori_dosuu") == "二"
    assert normalize.normalize_ndl("障ニ", "shori_dosuu") == "障二"


def test_normalize_ndl_leaves_other_fields_untouched():
    """文字クラス外のフィールドは変換しない（従来どおり不一致フラグに任せる）。"""
    assert normalize.normalize_ndl("1", "sanchi") == "1"
    assert normalize.normalize_ndl("ニ", "keiro") == "ニ"
    assert normalize.normalize_ndl("", "uma_mei") == ""


def test_kogaki_fold_covers_kogaki_kana_pattern():
    """変換表の集合が global kogaki_kana の検知集合を完全にカバーすること
    （変換漏れ＝フラグが残る、を防ぐ。表とパターンは validation.yaml で一元管理）。
    ㇰ-ㇿ（アイヌ語小書き）も含め全て変換表に載っていること。"""
    rules = vcsv.load_rules()
    pat = next(r["pattern"] for r in rules["global"] if r["id"] == "kogaki_kana")
    small = "ァィゥェォッャュョヮヵヶㇰㇱㇲㇳㇴㇵㇶㇷㇸㇹㇺㇻㇼㇽㇾㇿ"
    for ch in small:
        assert re.match(pat, ch), f"{ch} が kogaki_kana pattern で検知されない"
        assert ch in normalize.KOGAKI_FOLD, f"{ch} が kogaki_fold に無い"
        # 変換後の大書きは pattern に掛からない（＝フラグが消える）
        assert not re.match(pat, normalize.fold_kogaki(ch))

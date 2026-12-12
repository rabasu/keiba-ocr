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


def test_snap_breed_prefix_unique_confusable_target():
    """語彙外の種類トークンが字形類似で一意に語彙メンバーへ到達するなら置換
    （実例 内祥→内洋。祥↔洋 が confusable_variants にある）。名前部は不変。"""
    assert normalize.snap_breed_prefix("内祥、浦風", "haha_uma") == "内洋、浦風"
    # ／区切りの各記載を独立に処理し、名前は触らない
    assert normalize.snap_breed_prefix(
        "内洋、浦風／内祥、秋菊", "haha_no_fubo") == "内洋、浦風／内洋、秋菊"


def test_snap_breed_prefix_leaves_valid_and_ambiguous():
    """語彙内トークンは不変。曖昧（複数到達）・到達不能は不変。"""
    # サラ は語彙内 → 触らない
    assert normalize.snap_breed_prefix("サラ、ガロン", "chichi_uma") == "サラ、ガロン"
    # 廿つ は字形類似でどの語彙にも到達しない → 不変（要望1で別途抑制）
    assert normalize.snap_breed_prefix("廿つ、ガロン", "chichi_uma") == "廿つ、ガロン"


def test_snap_breed_prefix_only_breed_fields():
    """血統3欄以外は素通し（種類トークンを持たないため）。"""
    assert normalize.snap_breed_prefix("内祥、浦風", "sanchi") == "内祥、浦風"
    assert normalize.snap_breed_prefix("", "chichi_uma") == ""
    assert normalize.snap_breed_prefix(None, "haha_uma") == ""


def test_snap_prefix_target_must_be_unique():
    """到達先がちょうど1つの語彙メンバーのときだけ置換する（内部関数の契約）。
    内祥 は 内洋 のみに到達（内 は字形類似グループに無いので固定）。"""
    assert normalize._snap_prefix_token("内祥") == "内洋"
    assert normalize._snap_prefix_token("サラ") is None    # 既に語彙内
    assert normalize._snap_prefix_token("廿つ") is None    # 到達不能


def test_normalize_cell_combines_fold_and_snap():
    """normalize_cell は小書きfold と血統スナップを両方適用する。"""
    # 小書き（全欄）
    assert normalize.normalize_cell("ロッテ", "uma_mei") == "ロツテ"
    # 血統欄はスナップも
    assert normalize.normalize_cell("内祥、浦風", "haha_uma") == "内洋、浦風"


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


def test_fix_fixed_names_keeps_line_breaks():
    from src.normalize import fix_fixed_names, normalize_cell
    assert fix_fixed_names("サラ、トリニチー／スクエーア") == "サラ、トリニチー／スクヱーア"
    assert (fix_fixed_names("サラ、トリニチース／クエーア／内洋、藤花")
            == "サラ、トリニチース／クヱーア／内洋、藤花")
    assert fix_fixed_names("サラ、トリニチースクヱーア") == "サラ、トリニチースクヱーア"
    # 字の欠けた読み（別の誤り）には当てない
    assert fix_fixed_names("サラ、トリニチスク／エーア") == "サラ、トリニチスク／エーア"
    assert normalize_cell("サラ、トリニチー／スクエーア", "chichi_uma") == "サラ、トリニチー／スクヱーア"


def test_drop_name_middots():
    from src.normalize import drop_name_middots as d
    assert d("サラ、ゼ、ヴアイ／キング", "chichi_uma") == "サラ、ゼヴアイ／キング"
    assert d("ピーター／ゼ、ハーミツト", "chichi_uma") == "ピーター／ゼハーミツト"          # 種類の省かれた名前
    assert d("サラ、ダイヤモン／ド、ウエツ／デイング", "chichi_uma") == "サラ、ダイヤモン／ドウエツ／デイング"
    assert d("サラ、ビリー、ゼ、／ヴエルガー", "chichi_uma") == "サラ、ビリーゼ／ヴエルガー"
    assert (d("サラ、セオ、ボール／ド／サラ、リンダ", "haha_no_fubo")
            == "サラ、セオボール／ド／サラ、リンダ")
    # 種類の区切りは残す（品種の一覧外の「ノニ」・読み違えた種類「ナラ」・漢字の種類「濃洋」）
    assert d("ノニ、ノーニウス／三八ノ四", "chichi_uma") == "ノニ、ノーニウス／三八ノ四"
    assert d("ナラ、ガロン／内サラ、第六ウエツ／トセール", "haha_no_fubo") == "ナラ、ガロン／内サラ、第六ウエツ／トセール"
    assert d("サラ、トリニチー／スクヱーア／濃洋、ベツセ", "haha_no_fubo") == "サラ、トリニチー／スクヱーア／濃洋、ベツセ"
    # 馬名は対象外
    assert d("イ、ワイキキー", "uma_mei") == "イ、ワイキキー"


def test_fixed_names_only_at_name_head():
    from src.normalize import fix_fixed_names as f
    assert f("内洋、チエリー") == "内洋、チヱリー"
    assert f("内洋、アアストチ／エリー") == "内洋、アアストチ／エリー"      # 名前の途中
    assert f("内洋、チエリーブロツサム") == "内洋、チエリーブロツサム"      # 後ろにカナが続く別名
    assert f("内サラ、第八ーブラマンテー") == "内サラ、第八一ブラマンテー"
    assert f("サラ、カシユパルテレツク第一") == "サラ、カシユバルテレツク第一"
    # 字数が変わる置換でも折り返しの位置を保つ
    assert f("内サラ、第二スプネ／ー／内洋、パンシー") == "内サラ、第二スプーネ／ー／内洋、パンシー"
    assert f("サラ、セントフオス／チノ／濠洋、富士川") == "サラ、セントフヲス／チノ／濠洋、富士川"


def test_breed_vocab_is_generated_from_grammar():
    from src.normalize import _BREED_VOCAB, snap_breed_prefix
    from src.entity.crossvol import breed_token_fix
    for t in ("濠アラ", "佛サラ", "内ノニ", "サラ雑", "雑", "濠", "サラ系", "アラ系"):
        assert t in _BREED_VOCAB
    for t in ("ナラ", "※洋", "豫洋", "内ア", "系", "臺サラ"):
        assert t not in _BREED_VOCAB
    # 品種としてあり得るトークンは直さない
    assert snap_breed_prefix("濠アラ、オーバーヤ", "haha_no_fubo") == "濠アラ、オーバーヤ"
    assert breed_token_fix("濠アラ、オーバーヤ", "洪アラ、オーバーヤ", "haha_no_fubo") is None

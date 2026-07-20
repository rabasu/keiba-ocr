"""
tools/repair.py の単体テスト（機能3: フラグ解消リペア提案）。

照合の材料（閉語彙・書式）は実運用と同じ config/validation.yaml を使い
（test_name_dict と同じ流儀）、生成器の各パターンと「出す候補は必ず検証層を
通る（フラグを消す）」不変条件・重複除外を検証する。

実行方法:
    python -c "import sys; sys.path.insert(0,'.'); from tests import test_repair as t; [getattr(t,n)() or print(n,'OK') for n in dir(t) if n.startswith('test_')]"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import validate_csv as vcsv  # noqa: E402
from tools import repair as rpr  # noqa: E402
from tools import name_dict as nd  # noqa: E402
from tools import misreadings as mr  # noqa: E402

RULES = vcsv.load_rules()
VOCAB = nd.load_breed_vocab(RULES)
CONF = mr.build_confusable_pairs(RULES)


def _flags(field, value):
    return (vcsv.check_global(value, RULES, field)
            + vcsv.check_field(field, value, RULES))


def _repairs(field, value, **kw):
    return rpr.propose_repairs(field, value, RULES, reasons=_flags(field, value),
                               vocab=VOCAB, **kw)


# --- 長音復元 ---

def test_choon_restore_tail():
    """行末の欠落長音（カナ直後の「1」）を「ー」に復元する。"""
    reps = _repairs("uma_mei", "キングスタ1")
    assert any(r["value"] == "キングスター" and r["kind"] == "長音復元"
               for r in reps)


def test_choon_restore_midword():
    """語中の縦棒「|」も長音に復元する。"""
    reps = _repairs("uma_mei", "ロ|ヤル")
    assert any(r["value"] == "ローヤル" for r in reps)


def test_choon_does_not_touch_non_kana_context():
    """漢数字「一」は誤読候補に含めない（年齢・血統名の一と衝突するため）。"""
    # 「一」は _CHOON_LOOKALIKE に無いので、そもそも長音置換の対象にならない
    assert "一" not in rpr._CHOON_LOOKALIKE


# --- 読点・トークン補完（血統3欄） ---

def test_token_touten_exact():
    """トークン一致・読点欠落（雑初花 → 雑、初花）。"""
    reps = _repairs("haha_uma", "雑初花")
    assert any(r["value"] == "雑、初花" and r["kind"] == "読点補完"
               for r in reps)


def test_token_touten_prefix_completion():
    """共通接頭辞でトークンを完成させ読点を挿入
    （内アクロンウエール → 内アア、クロンウエール）。"""
    reps = _repairs("haha_no_fubo", "内アクロンウエール")
    assert "内アア、クロンウエール" in [r["value"] for r in reps]


def test_token_touten_not_for_non_pedigree():
    """血統3欄以外（産地など）ではトークン補完しない。"""
    reps = rpr.propose_repairs("sanchi", "雑初花", RULES,
                               reasons=["dummy"], vocab=VOCAB)
    assert all(r["kind"] != "読点補完" for r in reps)


# --- 體高値域補正（flag_pattern 系も対象） ---

def test_taikou_five_three_swap():
    """五↔三の誤読（一、三五 → 一、五五）。"""
    reps = _repairs("taikou", "一、三五")
    assert [r["value"] for r in reps] == ["一、五五"]


def test_taikou_extra_touten():
    """余分な読点（一、三五、三七 → 一、五五）を値域内へ寄せる。"""
    reps = _repairs("taikou", "一、三五、三七")
    assert any(r["value"] == "一、五五" for r in reps)


def test_no_repair_for_valid_taikou():
    """正当な値（フラグなし）には何も出さない。"""
    assert _repairs("taikou", "一、五三") == []


# --- 不変条件・重複除外 ---

def test_no_repair_when_reasons_empty():
    """reasons=[] を渡すと（フラグの無いセル）早期に空を返す。"""
    assert rpr.propose_repairs("uma_mei", "キングスタ1", RULES,
                               reasons=[], vocab=VOCAB) == []


def test_ndl_value_excluded():
    """候補がNDL値そのまま（機能1で一撃）なら出さない（重複回避）。"""
    assert _repairs("uma_mei", "キングスタ1", ndl_value="キングスター") == []


def test_exclude_values_suppresses_duplicate():
    """機能2の辞書候補適用結果と同じ候補は抑制する（二重表示回避）。"""
    reps = _repairs("haha_uma", "雑初花",
                    exclude_values=frozenset({"雑、初花"}))
    assert all(r["value"] != "雑、初花" for r in reps)


def test_accepted_candidates_all_pass_validation():
    """本丸: 出すリペア候補は必ず検証層を通る（そのセルのフラグを消す）。"""
    for field, value in [("uma_mei", "キングスタ1"), ("haha_uma", "雑初花"),
                         ("haha_no_fubo", "内アクロンウエール"),
                         ("taikou", "一、三五"), ("taikou", "一、三五、三七")]:
        reps = _repairs(field, value)
        assert reps, f"{field} {value} で候補が出るはず"
        for r in reps:
            assert _flags(field, r["value"]) == [], \
                f"候補 {r['value']} がまだフラグされる"


def test_snap_breed_prefix_oldstyle_and_confusable():
    """NDLの品種トークンを旧字体fold＋字形類似で閉語彙へ寄せる。"""
    # 內祥 → 旧字体fold(內→内)＋字形類似(祥→洋) → 内洋
    assert rpr._snap_breed_prefix("內祥", VOCAB, RULES, CONF) == "内洋"
    # 旧字体foldだけで語彙一致（雜→雑）
    assert rpr._snap_breed_prefix("雜", VOCAB, RULES, CONF) == "雑"
    # 字形の裏付けが無い置換は寄せない
    assert rpr._snap_breed_prefix("內星", VOCAB, RULES, CONF) is None
    # conf_pairs=None なら字形置換はしない（fold一致のみ）
    assert rpr._snap_breed_prefix("內祥", VOCAB, RULES, None) is None


def test_ndl_breed_merge_recovers_pedigree():
    """NDL部分マージ: NDLの読みを土台に品種だけ閉語彙＋字形で復元し、
    名前(NDL)を採ってフラグを解消する（実例 page27_left col9）。"""
    field = "haha_no_fubo"
    claude = "内洋、[不明]浦[不明]／内洋、秋[不明]"
    ndl = "內祥、浦風／內祥、秋菊"
    reasons = _flags(field, claude)
    reps = rpr.propose_repairs(field, claude, RULES, reasons=reasons,
                               ndl_value=ndl, vocab=VOCAB, conf_pairs=CONF)
    vals = [r["value"] for r in reps]
    assert "内洋、浦風／内洋、秋菊" in vals
    assert any(r["kind"] == "NDL品種マージ" for r in reps)


def test_ndl_breed_merge_only_pedigree():
    """血統3欄以外ではNDL品種マージを行わない。"""
    reps = rpr.propose_repairs("sanchi", "[不明]", RULES, reasons=["dummy"],
                               ndl_value="內祥、浦風", vocab=VOCAB, conf_pairs=CONF)
    assert all(r["kind"] != "NDL品種マージ" for r in reps)


def test_corpus_backing_flagged():
    """コーパス辞書で名前が裏付けられた候補は corpus=True になる。"""
    names, tokens = nd.build_dictionary(vocab=VOCAB)
    reps = rpr.propose_repairs("haha_uma", "雑初花", RULES,
                               reasons=_flags("haha_uma", "雑初花"),
                               names=names, tokens=tokens, vocab=VOCAB)
    assert any(r["corpus"] for r in reps)  # 「初花」は正解データにある

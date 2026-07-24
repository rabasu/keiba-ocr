"""
tools/validate_csv.py の単体テスト。

pytest なしでも実行できる関数スタイル（tests/test_segment.py と同じ流儀）:
    python -c "import sys; sys.path.insert(0,'.'); from tests import test_validate as t; [getattr(t,n)() or print(n,'OK') for n in dir(t) if n.startswith('test_')]"

各テストの値は output/page02_right_cells.csv・page03_left_cells.csv の
実データ（既知の誤読を含む）と samples/page02_right_manual.csv（人手正解）
から取っている。「正解データ側の値を誤ってフラグしない（過剰検出しない）」
ことが最重要の検証項目なので、正解データ全件に対する回帰テストを含む。
"""

import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import validate_csv as v  # noqa: E402

RULES = v.load_rules()


def _reasons(field: str, value: str) -> list[str]:
    """1セルだけの行を validate_rows で検証して理由リストを返すヘルパ。
    exclude=True の欄（体高・特徴等）は validate_rows がスキップするので
    理由は空になる（除外欄のルール単体を試したいときは _field_reasons を使う）。"""
    flags = v.validate_rows([{"column_index": 0, field: value}], RULES)
    reasons = []
    for fl in flags:
        reasons.extend(fl["reasons"])
    return reasons


def _field_reasons(field: str, value: str, row: dict | None = None) -> list[str]:
    """フィールドのルール（check_global + check_field）を直接呼ぶ。exclude=True の
    欄はデータセットから除外され validate_rows では検証されないが、ルール自体は
    validation.yaml に残す（将来 exclude を外せば復活）。その休眠ルールの単体検証用。"""
    return v.check_global(value, RULES, field) + v.check_field(field, value, RULES, row=row)


# ---------------------------------------------------------------------------
# 正規化（照合用コピーの整形。値そのものは書き換えない）
# ---------------------------------------------------------------------------

def test_normalize_strips_layout_marks():
    # 「／」は物理行の区切り（付加情報）なので照合前に除去
    assert v.normalize_for_match("六春／札呼", RULES) == "六春札呼"
    # 正解データに含まれる空白も除去
    assert v.normalize_for_match("ピーター ゼ、ハーミツト", RULES) == "ピーターゼ、ハーミツト"


def test_normalize_strips_convention_tokens():
    # "?"（低信頼）と "[不明]"（判読不能）はOCRの規約トークンで値ではない
    assert v.normalize_for_match("牡?", RULES) == "牡"
    assert v.normalize_for_match("初[不明][不明]棚", RULES) == "初棚"


def test_normalize_folds_old_glyphs():
    # 旧字体は新字体にfoldして閉語彙（新字体）と照合できるようにする
    assert v.normalize_for_match("サラ／雜", RULES) == "サラ雑"


# ---------------------------------------------------------------------------
# グローバルルール（全フィールド共通）
# ---------------------------------------------------------------------------

def test_global_flags_latin_and_digits():
    # 実データの誤読: 「第十一ルｌ」の全角ラテン ｌ、「日１」の全角数字 １
    assert any("字種" in r for r in _reasons("haha_no_fubo", "内サラ、第十一ルｌ／チゲーア"))
    assert any("字種" in r for r in _reasons("haha_no_fubo", "サラ、キキ日１／雜、風林"))
    # 半角の数字・ラテン文字も同様
    assert any("字種" in r for r in _reasons("sanchi", "日高3村"))
    # 正常なカタカナ・漢字は引っかからない
    assert _reasons("uma_mei", "イボル") == []


def test_global_flags_unreadable_token():
    assert any("判読不能" in r for r in _reasons("sanchi", "日高／[不明]村"))


def test_global_flags_low_confidence():
    # "牡?" は低信頼としてフラグされるが、性の書式違反にはならない
    # （? は照合前に除去されるため。二重フラグの回避）
    reasons = _reasons("sei", "牡?")
    assert any("低信頼" in r for r in reasons)
    assert len(reasons) == 1


# ---------------------------------------------------------------------------
# フィールド別ルール
# ---------------------------------------------------------------------------

def test_keiro_vocab():
    assert _reasons("keiro", "鹿") == []
    assert _reasons("keiro", "黒鹿") == []
    # 「鹿児島→鹿見島」型の誤読が毛色欄に出た場合の保険
    assert _reasons("keiro", "鹿見島") != []
    assert _reasons("keiro", "") != []  # 毛色は必須


def test_sei():
    assert _reasons("sei", "牡") == []
    assert _reasons("sei", "牝") == []
    assert _reasons("sei", "騸") == []
    assert _reasons("sei", "化") != []
    assert _reasons("sei", "") != []


def test_nenrei():
    assert _reasons("nenrei", "四") == []
    assert _reasons("nenrei", "一〇") == []
    assert _reasons("nenrei", "十歳") != []


# taikou / shori_dosuu / kubun_touroku は exclude=True でデータセットから除外
# （2026-07-20。fields.yaml のヘッダ）。validate_rows では検証されないが、
# validation.yaml のルールは休眠状態で残すので、ルール単体を _field_reasons で確認する。
def test_taikou_rule_when_enabled():
    assert _field_reasons("taikou", "一、五三") == []
    assert _field_reasons("taikou", "") == []  # 原本が「―」なら空欄で正当
    # 実データの誤読: 余分な読点の混入（page03 col8 / col10）
    assert _field_reasons("taikou", "一、三五、三七") != []
    assert _field_reasons("taikou", "一、三五、七") != []
    assert _field_reasons("taikou", "一五三") != []


def test_shori_dosuu_rule_when_enabled():
    assert _field_reasons("shori_dosuu", "") == []  # 未出走
    assert _field_reasons("shori_dosuu", "三") == []
    # 「平地／障障害」型。一・二・三が連続しなければフラグなし
    assert _field_reasons("shori_dosuu", "二／障一五") == []
    assert _field_reasons("shori_dosuu", "一／障五") == []
    # 一・二・三の連続は「区切り不確実」（書式としては正当でも要レビュー）
    assert _field_reasons("shori_dosuu", "一一／障二一") != []
    assert _field_reasons("shori_dosuu", "一三 障一五") != []
    # 「一」と「―」の混同（既知の弱点）はここで引っかかる
    assert _field_reasons("shori_dosuu", "―") != []


def test_kubun_touroku_rule_when_enabled():
    assert _field_reasons("kubun_touroku", "三春／函抽") == []
    assert _field_reasons("kubun_touroku", "十五秋／京呼") == []
    # 過剰な行分割（page02 col5）も／除去で正しく照合される
    assert _field_reasons("kubun_touroku", "六／春／札／呼") == []
    # 実データの誤読: 幽（page03 col12）。廐（page03 col8）は正しい可能性も
    # あるが「未知トークン」としてフラグだけする
    assert _field_reasons("kubun_touroku", "六秋／幽呼") != []
    assert _field_reasons("kubun_touroku", "六秋／廐抽") != []


def test_excluded_fields_skipped_by_validate_rows():
    """exclude=True の欄は validate_rows で一切フラグしない（値が不正でも）。
    データセットから除外＝レビュー対象外にする方針（fields.yaml ヘッダ）。"""
    row = {"column_index": "0",
           "taikou": "一五三",          # 本来は書式違反
           "shori_dosuu": "一一障二一",  # 本来は区切り不確実
           "tokuchou": "星3",            # 本来は算用数字で字種違反
           "shutsuba_club_mei": "年齢超過"}
    # ※登録区分(kubun_touroku)は 2026-07-23 に除外解除しOCR対象へ戻したため、
    #   ここでは除外欄の例に使わない（通常どおり検証される）。
    assert v.validate_rows([row], RULES) == []


def test_errata_exempts_confirmed_source_typo_cell():
    """確認済みの原本側誤字（samples/errata.csv）は、登録セル
    （page_id + column_index + field）かつ翻刻値が printed と一致する
    場合だけフラグを免除する（§3.11）。※元の実例 page10 kubun_touroku は
    exclude で検証対象外になったため、免除機構の検証には非除外の種類欄を使う。"""
    errata = {("page10_right", "0", "shurui"):
              {"printed": "ミラ", "corrected": "サラ"}}
    row = {"column_index": "0", "shurui": "ミラ"}  # 語彙外＝通常フラグ
    # 登録セル + 値一致 → 免除
    assert v.validate_rows([row], RULES, page_id="page10_right",
                           errata=errata) == []
    # page_id が違えば免除しない（同じ値でも別ページなら語彙外）
    assert v.validate_rows([row], RULES, page_id="page11_left",
                           errata=errata) != []
    # 値が printed と違えば免除しない（OCR誤読の疑い）
    row2 = {"column_index": "0", "shurui": "ミナ"}
    assert v.validate_rows([row2], RULES, page_id="page10_right",
                           errata=errata) != []
    # page_id を渡さない従来呼び出しは免除なし
    assert v.validate_rows([row], RULES) != []


def test_errata_file_covers_page10():
    """実ファイル samples/errata.csv に page10 の「小春／小呼」が登録されて
    いて、load_errata → validate_rows の実経路で免除されること。"""
    errata = v.load_errata()
    assert ("page10_right", "0", "kubun_touroku") in errata
    row = {"column_index": "0", "kubun_touroku": "小春／小呼"}
    assert v.validate_rows([row], RULES, page_id="page10_right") == []


def test_errata_kind_suitei_exempts_adopted_conjecture():
    """kind=推定（版面が潰れて判読不能・他資料から推定。§3.15）は、
    翻刻に採った推定値（corrected）との一致でも免除されること。
    kind=誤字 では corrected 一致は免除されないこと（翻刻は原本忠実が
    原則で、corrected の混入はレビューで直すべき状態）。"""
    # ※元の実例は kubun_touroku だが exclude で検証対象外になったため、免除機構の
    # 検証には非除外の種類欄（閉語彙）を使う。
    row = {"column_index": "2", "shurui": "サラ"}
    ent = {"printed": "ミラ", "corrected": "サラ"}
    # kind=推定: corrected と一致 → 免除
    errata = {("page12_right", "2", "shurui"): {**ent, "kind": "推定"}}
    assert v.validate_rows([row], RULES, page_id="page12_right",
                           errata=errata) == []
    # kind=推定: printed（"[不明]" のまま保留）とも一致で免除
    row_f = {"column_index": "2", "shurui": "[不明]"}
    errata_f = {("page12_right", "2", "shurui"):
                {"printed": "[不明]", "corrected": "サラ", "kind": "推定"}}
    assert v.validate_rows([row_f], RULES, page_id="page12_right",
                           errata=errata_f) == []
    # kind=誤字: corrected と一致しても免除しない…が、正当な語彙は
    # そもそもフラグが立たないため、語彙外の値で確認する
    row_bad = {"column_index": "2", "shurui": "ミナ"}
    errata_g = {("page12_right", "2", "shurui"):
                {"printed": "ミラ", "corrected": "ミナ", "kind": "誤字"}}
    assert v.validate_rows([row_bad], RULES, page_id="page12_right",
                           errata=errata_g) != []


def test_eval_suitei_cells_helper():
    """eval_csv.suitei_cells が kind=推定 のセルだけを返すこと
    （kind=誤字 は eval の通常対象のまま）。"""
    from tools import eval_csv as ev
    errata = {
        ("page12_right", "4", "haha_no_fubo"):
            {"kind": "推定", "corrected": "サラ、X"},
        ("page12_right", "0", "kubun_touroku"):
            {"kind": "誤字", "corrected": "六春／小呼"},
        ("page13_left", "1", "taikou"): {"kind": "推定", "corrected": "一、五五"},
    }
    assert ev.suitei_cells("page12_right", errata) == {("4", "haha_no_fubo")}
    assert ev.suitei_cells("page13_left", errata) == {("1", "taikou")}
    assert ev.suitei_cells("page14_right", errata) == set()


def test_page_id_from_csv_name():
    assert v.page_id_from_csv_name("page04_right.csv") == "page04_right"
    assert v.page_id_from_csv_name("page04_right_cells3.csv") == "page04_right"
    assert v.page_id_from_csv_name("page10_right_manual.csv") == "page10_right"


def test_pedigree_fields_allow_hiragana():
    """血統3欄はひらがな名を許容する（page20_right col12 の正解
    「サラ雜、は」をユーザーが原本で確認、2026-07-17。ひらがな2字の
    名前も複数例が既知）。馬名欄は従来どおりフラグする。"""
    assert _reasons("haha_no_fubo", "内洋、第十二ラピ／アス／サラ雜、は") == []
    assert _reasons("chichi_uma", "サラ、はな") == []
    # 登録馬名にひらがなは現れない（test_name_fields_reject_hiragana と対）
    assert _reasons("uma_mei", "いちばん") != []


def test_shurui_vocab():
    assert _reasons("shurui", "内洋") == []
    assert _reasons("shurui", "内／サラ") == []   # ／は照合前に除去
    assert _reasons("shurui", "サラ／雜") == []   # 旧字体 雜 → 雑 にfold
    assert _reasons("shurui", "アア／雑") == []
    assert _reasons("shurui", "米サラ") == []
    assert _reasons("shurui", "洋内") != []
    # 「来サラ」は初期OCRの誤読（正しくは米サラ）を語彙に取り込んで
    # しまっていたもの。正解データ2ページに存在しないため語彙から削除した
    # （経緯は validation.yaml の shurui コメント参照）
    assert _reasons("shurui", "来サラ") != []


def test_chichi_haha_require_touten():
    assert _reasons("chichi_uma", "サラ、イボア") == []
    # 読点なし + 漢字あり → 「種類、名前」の読点落ちの疑い
    assert _reasons("haha_uma", "内洋香取") != []
    # 純カナ名は種類なしで正当に存在する（正解データ col9
    # 「アンフオーチユネート」）ので免除 — 過剰検出しないこと
    # （原本どおりの大書き。小書きの「アンフォー／チュネート」と書くと
    # kogaki_kana でフラグされるのが正しい挙動）
    assert _reasons("haha_uma", "アンフオー／チユネート") == []
    assert _reasons("chichi_uma", "") == []  # 空欄は許容


def test_haha_no_fubo():
    assert _reasons("haha_no_fubo", "") == []  # 両方無記載はありうる
    assert _reasons("haha_no_fubo", "サラ、ダルゲチー／内洋、函館") == []
    # 種類なしの名前（正解データ col2「キキヨー」）があるため読点1個は許容
    assert _reasons("haha_no_fubo", "キキヨー／雑、風林") == []
    # 読点0個 = 名前が1つも取れていない疑い
    assert _reasons("haha_no_fubo", "ダルゲチー函館") != []


def test_breed_prefix_vocab_flags_known_misreads():
    """
    血統3欄の種類トークン（「、」前の血統区分）が語彙外ならフラグ。
    正解データ2ページとの突き合わせで確定した誤読（正解→OCR）:
    濠洋→漢洋・澄祥・濱祥、米サラ→来サラ。
    """
    # page03 col9: 濠洋→漢洋
    r = _reasons("haha_no_fubo", "内サラ、第二十一イ／ンタグリオー／漢洋、サラシンチ")
    assert any("漢洋" in x for x in r), r
    # page03 col6: 濠洋→澄祥
    assert any("澄祥" in x for x in _reasons("haha_no_fubo", "内トロ、藍疾／澄祥、英駒"))
    # page03 col12（旧OCRでは page02 col3 も）: 濠洋→濱祥
    # （濱→浜 のfold後も語彙外。フラグ表示は原文の字体のまま）
    assert any("濱祥" in x for x in _reasons("haha_no_fubo", "サラ、セントフオス／濱祥、富士川"))
    # page03 col0 / col13: 米サラ→来サラ
    assert any("来サラ" in x for x in _reasons("haha_no_fubo", "来サラ、クリスナ／雑、不詳"))
    # chichi_uma / haha_uma にも同じルールが効くこと
    assert any("漢洋" in x for x in _reasons("chichi_uma", "漢洋、サラシンチ"))
    assert any("漢洋" in x for x in _reasons("haha_uma", "漢洋、サラシンチ"))


def test_breed_prefix_vocab_no_overdetection():
    """正当な値をフラグしないこと（正解データの実例で確認）。"""
    # 純カナ接頭辞は免除: 輸入馬名は名前自体に読点を含む
    # （正解 page02 col9「ピーター／ゼ、ハーミツト」の「ゼ」）
    assert _reasons("chichi_uma", "ピーター／ゼ、ハーミツト") == []
    # 「濠」単独は正当（正解 page03 col1「…第三アルビ／オン／濠、ツル」。
    # 「、」を含まない折り返し断片「オン」は照合されないこと）
    assert _reasons("haha_no_fubo", "内アア、第三アルビ／オン／濠、ツル") == []
    # 折り返しの断片（「、」なしセグメント）はスキップ
    assert _reasons("haha_no_fubo", "内サラ、第八インタ／グリオー／内洋、チヤーチス") == []
    # 旧字体の接頭辞はfoldしてから照合（雜→雑）
    assert _reasons("haha_no_fubo", "内サラ、第十一ルー／ヂゲーア／雜、ワカバ") == []
    # 正当な語彙: 米サラ
    assert _reasons("haha_no_fubo", "米サラ、クリスナ／雑、不詳") == []


def test_name_fields_reject_hiragana():
    assert _reasons("uma_mei", "いちばん") != []
    assert _reasons("uma_mei", "イチバン") == []
    # 漢字・読点・長音は許容（小書きカナは kogaki_kana が別途フラグする）
    assert _reasons("haha_no_fubo", "ギド、ギドラン四〇／トロ雑、第二初花") == []


def test_global_flags_kogaki_kana():
    """小書き（捨て仮名）カタカナは原本に存在しない字種なのでフラグする
    （ユーザーが原本で確認、2026-07-16）。モデルが現代の仮名遣いへ
    "正して"しまう自動補正で、画像の誤読ではない。"""
    # 実例: 原本「ゼヴアイキング」→ OCR「ゼヴァイキング」
    assert any("小書き" in r for r in _reasons("chichi_uma", "サラ、ゼ、ヴァイキング"))
    # 大書きの原本どおりの表記はフラグしない
    assert _reasons("chichi_uma", "サラ、ゼ、ヴアイキング") == []
    # 促音・拗音とも（OCR出力での混入頻度上位）
    assert any("小書き" in r for r in _reasons("uma_mei", "ラシカッター"))
    assert any("小書き" in r for r in _reasons("haha_uma", "内洋、チャーチス"))
    # 馬名以外の欄（産地）でも同様。特徴は exclude だが休眠ルールでも拾える
    assert any("小書き" in r for r in _reasons("sanchi", "サッポロ"))
    assert any("小書き" in r for r in _field_reasons("tokuchou", "星、珠目正、ショック"))
    # 二重報告しないこと: 小書きは name_fields の「許容外の文字」では拾わない
    assert len(_reasons("uma_mei", "ラシカッター")) == 1


def test_content_plausibility_is_not_flagged():
    # CLAUDE.md §3.4: 地名がそのまま馬名に使われる（例: 内洋、鹿児島）。
    # 「馬名らしくない」という内容面の判断でフラグしないこと。
    assert _reasons("haha_no_fubo", "内洋、鹿児島／内洋、シリー") == []


# ---------------------------------------------------------------------------
# CSV読み込み（旧キー名の読み替え）
# ---------------------------------------------------------------------------

def test_load_ocr_csv_maps_legacy_keys():
    # 既存のOCR出力CSVは旧キー（shori_kaisuu / kegairo）のままなので、
    # 読み込み時に現行キーへ読み替えられること
    content = "column_index,uma_mei,shori_kaisuu,kegairo,error\n1,イボル,三,鹿,\n"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "legacy.csv"
        p.write_text(content, encoding="utf-8")
        rows = v.load_ocr_csv(p)
    assert rows[0]["shori_dosuu"] == "三"
    assert rows[0]["keiro"] == "鹿"
    assert "shori_kaisuu" not in rows[0]
    assert "kegairo" not in rows[0]


# ---------------------------------------------------------------------------
# 過剰検出の回帰テスト: 人手正解データ全件でフラグが0件であること
#
# 正解データはすべてレビューUIエクスポートの新形式（ヘッダ付き・
# 現行スキーマ）に統一された（page02 も 2026-07-14 に置き換え済み）ため、
# load_ocr_csv でそのまま読める。
# ---------------------------------------------------------------------------

def _non_review_flags(flags: list[dict]) -> list[dict]:
    """「誤りの疑い」のフラグだけを残す。

    flag_pattern 系のルール（勝利度数の「一・二・三の連続」等）は
    正当な値でも意図的にレビューへ回す「区切り不確実」マーカーなので、
    正解データに立っても過剰検出ではない。ここでは除外して数える。
    """
    return [
        fl for fl in flags
        if any("区切り不確実" not in r for r in fl["reasons"])
    ]


def test_all_manual_pages_yield_no_flags():
    """
    人手正解データ（=すべて正しい値）全ページに対して「誤りの疑い」
    フラグが1件も立たないこと。正当な値がルールに引っかかるように
    なったら、ルール側（validation.yaml）を緩めるのが正しい対処
    （値を疑うのではなく）。正解データが増えるたび自動で対象になる。
    ※「区切り不確実」（flag_pattern）は正当な値も意図的に拾う設計なので
    対象外（実際、page02 col9 の正解「一三障一五」は拾われる）。
    """
    paths = sorted(
        (Path(__file__).parent.parent / "samples").glob("*_manual.csv")
    )
    assert len(paths) >= 4, paths  # page02/03/04/05 分は必ずあるはず
    for path in paths:
        rows = v.load_ocr_csv(path)
        assert rows, path
        # page_id を渡すことで samples/errata.csv（確認済みの原本側誤字）が
        # セル単位で免除される（例: page10 の「小春／小呼」）
        flags = _non_review_flags(v.validate_rows(
            rows, RULES, page_id=v.page_id_from_csv_name(path.name)))
        assert flags == [], (path.name, flags)


def test_shori_dosuu_stroke_ambiguity_is_flagged():
    """一・二・三が連続する勝利度数は（正当でも）区切り不確実として
    フラグされること。実例: 正解「二障三」をOCRが「一一障二一」と
    区切り直す系統誤差（書式は正当なので pattern では検出できない）。"""
    # shori_dosuu は exclude なので validate_rows は使わずルール単体（_field_reasons）で確認
    assert any("区切り不確実" in r for r in _field_reasons("shori_dosuu", "一一／障二一"))
    assert any("区切り不確実" in r for r in _field_reasons("shori_dosuu", "一三／障一五"))
    assert not any("区切り不確実" in r for r in _field_reasons("shori_dosuu", "一／障五"))


# ---------------------------------------------------------------------------
# Wave 1 のレビューで原本から判明した実態（2026-07-15、ユーザーが原本で確認）
# ---------------------------------------------------------------------------

def test_breed_prefixes_from_wave1_ground_truth():
    """Wave 1 の正解データに実在する種類トークンをフラグしないこと。
    いずれもユーザーが原本で確認済み（CLAUDE.md の「正解データが正 →
    ルールを緩める」の方針。validation.yaml の該当コメントに根拠あり）。"""
    for field, value in [
        ("haha_no_fubo", "内ギド、ハンマー／内洋、第一初町"),   # page06 col4
        ("haha_uma", "アラ雑、泉明"),                          # page06 col8
        ("haha_no_fubo", "洪サラ、カシユバル／濠洋、青葉"),     # page07 col3
        ("haha_no_fubo", "濠サラ、ハアリー／内アア、アルバーチ"),  # page08 col3
        ("haha_no_fubo", "サラ、Iグリームル／オロ雑、ハチヤード"),  # page09 col14
    ]:
        reasons = [r for r in _reasons(field, value) if "種類トークン" in r]
        assert reasons == [], (value, reasons)


def test_tokuchou_allows_branding_latin_but_not_digits():
    """特徴欄の烙印記号（ラテン文字1字）は原本に実在するので許容し、
    算用数字は従来どおりフラグすること（page08_right col7/col13）。"""
    # tokuchou は exclude だが休眠ルールを _field_reasons で確認
    assert _field_reasons("tokuchou", "星、珠目稍上、左後／一白、左臀S烙印") == []
    # 数字は特徴欄でも誤読（免除しない）
    assert any("字種" in r for r in _field_reasons("tokuchou", "星、珠目上3"))
    # 他欄のラテン文字は従来どおり誤読として検出する
    assert any("字種" in r for r in _reasons("haha_no_fubo", "内サラ、第十一ルｌ／チゲーア"))
    assert any("字種" in r for r in _reasons("uma_mei", "イボアS"))


def test_kaimei_cross_reference_row_may_be_empty():
    """「（改名 X）」の列は改名後のXの列への案内で、馬名以外は原本でも
    空欄（page09_left col11）。必須項目の空欄をフラグしないこと。"""
    row = {"column_index": "11", "uma_mei": "インターホース／（改名　キングホース）",
           "shurui": "", "keiro": "", "sei": "", "nenrei": "", "kubun_touroku": ""}
    flags = v.validate_rows([row], RULES)
    assert flags == [], flags


def test_kyuumei_row_is_not_exempt_from_empty_checks():
    """「（舊名 X）」は改名後の馬**本体**の列なので全項目が埋まるはず。
    相互参照（改名）と方向が逆で、空欄はフラグされること。"""
    row = {"column_index": "2", "uma_mei": "イスズ／（舊名ライト）",
           "shurui": "", "keiro": "", "sei": "", "nenrei": "", "kubun_touroku": ""}
    flags = v.validate_rows([row], RULES)
    empty = [fl["field"] for fl in flags if any("空欄" in r for r in fl["reasons"])]
    # 登録区分(kubun_touroku)は 2026-07-23 に除外解除したので空欄フラグの対象に戻った
    assert set(empty) == {"shurui", "keiro", "sei", "nenrei", "kubun_touroku"}, flags


def test_uma_mei_allows_rename_note_parentheses():
    """改名注記の丸括弧は許容する（原本の表記）。ひらがなは従来どおり検出。"""
    assert _reasons("uma_mei", "イスズ／（舊名ライト）") == []
    assert any("許容外" in r for r in _reasons("uma_mei", "イスズのすけ"))


def test_haha_no_fubo_pure_kana_pair_needs_no_touten():
    """父母の双方が種類の記載のない純カナ名なら読点0個が正当
    （正解データ page06_right col10「ヤツパ／ジーレーカー」）。"""
    assert _reasons("haha_no_fubo", "ヤツパ／ジーレーカー") == []
    # 種類付きなのに読点が無い（＝読点の脱落）は従来どおり検出する
    assert any("読点" in r for r in _reasons("haha_no_fubo", "サラ雑桜／内洋東洋"))

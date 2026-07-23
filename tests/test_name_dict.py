"""
tools/name_dict.py の単体テスト（既存テストと同じ関数スタイル）。

実行方法:
    python -c "import sys; sys.path.insert(0,'.'); from tests import test_name_dict as t; [getattr(t,n)() or print(n,'OK') for n in dir(t) if n.startswith('test_')]"

分割・照合ロジックは合成データで、辞書構築と audit は実際の正解データ
（samples/*_manual.csv）で検証する。テストに使う値はすべて正解データ・
OCR出力の実例から取っている。
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import name_dict as nd  # noqa: E402
from tools import misreadings as mr  # noqa: E402

VOCAB = nd.load_breed_vocab()


# ---------------------------------------------------------------------------
# レーベンシュタイン距離（ワイルドカード付き）
# ---------------------------------------------------------------------------

def test_levenshtein_basic():
    assert nd.levenshtein("", "") == 0
    assert nd.levenshtein("サラ", "サラ") == 0
    assert nd.levenshtein("漢洋", "濠洋") == 1     # 置換
    assert nd.levenshtein("オーノル", "オーノール") == 1  # 挿入
    assert nd.levenshtein("来サラ", "サラ") == 1   # 削除
    assert nd.levenshtein("アイウ", "エオカ") == 3


def test_levenshtein_wildcard():
    # 〓（[不明]の置き換え）はどの文字とも置換コスト0
    assert nd.levenshtein("函〓", "函館") == 0
    # [不明]1つが複数文字に相当する場合は挿入コストだけ残る
    assert nd.levenshtein("函〓〓", "函館") == 1
    assert nd.levenshtein("初〓〓棚", "初柳") == 2


# ---------------------------------------------------------------------------
# 正規化
# ---------------------------------------------------------------------------

def test_normalize():
    # [不明]→〓、／・空白・?の除去
    assert nd.normalize("初[不明][不明]棚") == "初〓〓棚"
    assert nd.normalize("トリニチー／スクエーア") == "トリニチースクエーア"
    assert nd.normalize("牡?") == "牡"
    # 旧字体・小書き仮名の同一視（eval_csv と同じ表。ラシカッター＝ラシカツター）
    assert nd.normalize("雜") == "雑"
    assert nd.normalize("ラシカッター") == "ラシカツター"


# ---------------------------------------------------------------------------
# 血統欄のエントリ分割
# ---------------------------------------------------------------------------

def test_split_two_entries():
    entries, unknowns = nd.split_pedigree("サラ、ダルゲチー／内洋、函館", VOCAB)
    assert entries == [("サラ", "ダルゲチー"), ("内洋", "函館")]
    assert unknowns == []


def test_split_wrapped_entry():
    # 折り返しで名前が「／」をまたぐ（中間片のサフィックスからトークンを復元）
    entries, _ = nd.split_pedigree(
        "内サラ、第二四イン／タグリオー／内洋、第二白藤", VOCAB)
    assert entries == [("内サラ", "第二四インタグリオー"), ("内洋", "第二白藤")]


def test_split_leading_nameless_entry():
    # トークンなしの先頭名前（純カナのみ許可。実例: キキヨー）
    entries, unknowns = nd.split_pedigree("キキヨー／雑、風林", VOCAB)
    assert entries == [(None, "キキヨー"), ("雑", "風林")]
    assert unknowns == []


def test_split_single_pure_kana_name():
    # 「、」なし = 全体が名前（実例: アンフオーチユネート）。父馬（1エントリ）は
    # 折り返しなので融合が正しい
    entries, _ = nd.split_pedigree(
        "アンフオー／チユネート", VOCAB, max_entries=1)
    assert entries == [(None, "アンフオーチユネート")]


def test_split_breedless_both_parents_rescue():
    # 母の父母で父母とも種類なしの純カナ名。種類で開始行を見つけられないが、
    # 「父母の間には必ず改行がある」ので行数=2なら改行を親境界に割る（§3.5）
    entries, _ = nd.split_pedigree(
        "ヤツパ／ジーレーカー", VOCAB, max_entries=2)
    assert entries == [(None, "ヤツパ"), (None, "ジーレーカー")]
    # 片方だけ種類あり（母の母が純カナ）も同様に2頭に割れる
    entries2, _ = nd.split_pedigree(
        "濠サラ、ハアリー／ベシー", VOCAB, max_entries=2)
    assert entries2 == [("濠サラ", "ハアリー"), (None, "ベシー")]
    # 父馬（1エントリ）は同じ入力でも融合（折り返し）＝2頭に割らない
    entries3, _ = nd.split_pedigree(
        "ヤツパ／ジーレーカー", VOCAB, max_entries=1)
    assert entries3 == [(None, "ヤツパジーレーカー")]


def test_split_fusho():
    # 「不詳」は／除去で前の名前と融合するため独立エントリに切り離す
    # （実例: page04 col6「内サラ、ロングトム／不詳」）
    entries, _ = nd.split_pedigree("内サラ、ロングトム／不詳", VOCAB)
    assert entries == [("内サラ", "ロングトム"), (None, "不詳")]
    # トークン付きの不詳はそのまま（実例: page05 col8「濠洋、不詳」）
    entries, _ = nd.split_pedigree("濠洋、不詳／濠洋、不詳", VOCAB)
    assert entries == [("濠洋", "不詳"), ("濠洋", "不詳")]


def test_split_unknown_prefix_not_misparsed():
    # 「来サラ」（米サラの誤読）を「来 + サラ」に誤分割しないこと。
    # 先頭片のサフィックス分割は残りが純カナのときだけ許す設計。
    entries, unknowns = nd.split_pedigree("来サラ、クリスナ／雑、不詳", VOCAB)
    assert ("prefix", "来サラ") in unknowns
    assert ("雑", "不詳") in entries
    assert all(tok != "サラ" or name != "クリスナ雑" for tok, name in entries)


def test_split_misread_breed_unknown_token():
    # 語彙外の種類（漢洋=濠洋の誤読）でも、「／」改行＋行頭の「、」でエントリ開始が
    # 分かるので母の母を綺麗に切り出し、誤読種類だけを prefix として suggest に回す
    # （名前「第二十一インタグリオー」に融合させない＝／ベース分割の利点）
    entries, unknowns = nd.split_pedigree(
        "内サラ、第二十一イ／ンタグリオー／漢洋、サラシンチ", VOCAB, max_entries=2)
    assert entries == [("内サラ", "第二十一インタグリオー"), (None, "サラシンチ")]
    assert ("prefix", "漢洋") in unknowns


def test_split_interpunct_name_single_entry():
    # 名前内の中黒読点（当時の読点は「・」の役割も兼ねる。§3.12）。
    # 父馬は1エントリなので、種類のあとの「、」は名前を割らない。
    entries, unknowns = nd.split_pedigree(
        "サラ、ゼ、ヴアイキング", VOCAB, max_entries=1)
    assert entries == [("サラ", "ゼ、ヴアイキング")]
    assert unknowns == []
    # 単一物理行なら max_entries なしでも壊れない（最初の「、」でだけ種類を切るため）
    frag, _ = nd.split_pedigree("サラ、ゼ、ヴアイキング", VOCAB)
    assert frag == [("サラ", "ゼ、ヴアイキング")]


def test_split_interpunct_name_second_entry():
    # 母ノ父母（2エントリ）で、母の母が中黒読点を含む名前でも割らない
    entries, _ = nd.split_pedigree(
        "内サラ、ダルゲチー／内洋、ゼ、ヴアイキング", VOCAB, max_entries=2)
    assert entries == [("内サラ", "ダルゲチー"), ("内洋", "ゼ、ヴアイキング")]


def test_split_interpunct_name_first_entry():
    # 母の父（先頭エントリ）が中黒読点名でも、後ろの実トークン境界を先読みして
    # 名前を割らない（順序非依存。上限到達だけに頼らない）
    entries, _ = nd.split_pedigree(
        "内洋、ゼ、ヴアイキング／内洋、ダルゲチー", VOCAB, max_entries=2)
    assert entries == [("内洋", "ゼ、ヴアイキング"), ("内洋", "ダルゲチー")]
    # 両エントリとも中黒読点名でも割らない
    entries2, _ = nd.split_pedigree(
        "内洋、ゼ、ア／内洋、ゼ、ヴアイキング", VOCAB, max_entries=2)
    assert entries2 == [("内洋", "ゼ、ア"), ("内洋", "ゼ、ヴアイキング")]


def test_split_old_glyph_token():
    # 旧字体トークンは正規化で新字体に揃ってから分割（雜→雑）
    entries, _ = nd.split_pedigree("サラ雜、タワカ", VOCAB)
    assert entries == [("サラ雑", "タワカ")]


# ---------------------------------------------------------------------------
# 辞書構築（実際の正解データ4ページ・53頭）
# ---------------------------------------------------------------------------

def test_build_dictionary_from_samples():
    names, tokens = nd.build_dictionary()
    # 頻出名: ダルゲチー（page02×2 + page04×1）・イボア（4回以上）
    assert names["ダルゲチー"] >= 3
    assert names["イボア"] >= 3
    assert names["函館"] >= 2
    # トークンなしの純カナ名も名前として収集される
    assert "アンフオーチユネート" in names
    # トークン頻度（「濠」単独も正当なトークン）
    assert tokens["内洋"] > 0
    assert tokens["濠"] > 0
    assert tokens["米サラ"] > 0
    # 誤読トークンが辞書に混入していないこと（正解データ由来なので当然だが回帰用）
    assert "来サラ" not in tokens
    assert "漢洋" not in tokens


# ---------------------------------------------------------------------------
# 照合・提案
# ---------------------------------------------------------------------------

def _suggest_one(field: str, value: str):
    # 本番と同じく、名前は種牡馬辞書＋実観測誤読/字形フィルタで照合する
    sires = nd.build_sire_dictionary()
    _names, tokens = nd.build_dictionary()
    conf = mr.build_confusable_pairs()
    rows = [{"column_index": "0", field: value}]
    return nd.find_suggestions(rows, sires, tokens, VOCAB, conf_pairs=conf)


def test_suggest_exact_match_is_silent():
    # 完全一致（正解データにある値そのもの）は提案なし
    assert _suggest_one("haha_no_fubo", "サラ、ダルゲチー／内洋、函館") == []


def test_suggest_token_raisara():
    # 来サラ → 米サラ（距離1）が候補に含まれること
    suggs = _suggest_one("haha_no_fubo", "来サラ、クリスナ／雑、不詳")
    token_suggs = [s for s in suggs if s["kind"] == "token"]
    assert len(token_suggs) == 1
    assert token_suggs[0]["ocr_text"] == "来サラ"
    assert "米サラ" in token_suggs[0]["suggestion"].split("|")
    assert token_suggs[0]["distance"] == 1


def test_suggest_token_kanyou_fused():
    # 融合片の末尾 漢洋 → 濠洋（距離1）。内洋 も距離1なので両方提示される
    suggs = _suggest_one(
        "haha_no_fubo", "内サラ、第二十一イ／ンタグリオー／漢洋、サラシンチ")
    token_suggs = [s for s in suggs if s["kind"] == "token"]
    assert len(token_suggs) == 1
    assert token_suggs[0]["ocr_text"] == "漢洋"
    assert "濠洋" in token_suggs[0]["suggestion"].split("|")


def test_suggest_wildcard_name_recovery_sire_side():
    # 母の父（種牡馬・先頭エントリ）の [不明] は復元候補を出す
    # （〓は置換コスト0 + 閾値に個数分上乗せ。長さ違いは字形フィルタ免除）
    suggs = _suggest_one("haha_no_fubo", "内サラ、ダルゲチ[不明][不明]／内洋、函館")
    name_suggs = [s for s in suggs if s["kind"] == "name"]
    assert any("ダルゲチー" in s["suggestion"].split("|") for s in name_suggs)


def test_suggest_mare_side_not_offered():
    # 母の母（繁殖牝馬・2番目以降のエントリ）は名寄せしない（種牡馬に絞る方針）
    suggs = _suggest_one("haha_no_fubo", "サラ、ダルゲチー／内洋、函[不明][不明]")
    assert [s for s in suggs if s["kind"] == "name"] == []


def test_suggest_haha_uma_field_not_offered():
    # 母馬（繁殖牝馬）フィールドは名寄せの対象外
    suggs = _suggest_one("haha_uma", "内洋、函[不明][不明]")
    assert [s for s in suggs if s["kind"] == "name"] == []


def test_match_name_plausibility_filter():
    """距離1でも字形が遠い置換（波→星）は提案せず、conf_pairs にあれば提案する。
    conf_pairs=None なら従来どおりフィルタ無効（星旗/波旗の分離＝ユーザー方針）。"""
    names = Counter({"星旗": 5})
    conf = {("洋", "祥"), ("祥", "洋")}          # 波↔星 を含まない
    assert nd._match_name("波旗", names, conf) is None
    conf2 = conf | {("波", "星"), ("星", "波")}
    r = nd._match_name("波旗", names, conf2)
    assert r and "星旗" in r["suggestion"].split("|")
    assert nd._match_name("波旗", names, None) is not None  # フィルタ無効


def test_match_name_indict_higher_freq_neighbor():
    """完全一致でも、字形が近い距離1の別エントリが明確に高頻度なら提案する
    （誤読がコーパスに混入したケース。実例: ボートランドベー→ポートランドベー）。
    - 高頻度側（ポ）を引いたとき、低頻度の近傍（ボ）は提案しない（頻度が上でない）。
    - 同頻度・字形が遠い置換は提案しない。"""
    conf = {("ボ", "ポ"), ("ポ", "ボ")}
    names = Counter({"ポートランドベー": 9, "ボートランドベー": 4})
    r = nd._match_name("ボートランドベー", names, conf)
    assert r and r["suggestion"].split("|") == ["ポートランドベー"]
    assert r["distance"] == 1
    # 高頻度の正しい方には、低頻度の誤読近傍を提案しない
    assert nd._match_name("ポートランドベー", names, conf) is None
    # 同頻度なら「より確からしい」が決まらないので提案しない
    eq = Counter({"ポートランドベー": 4, "ボートランドベー": 4})
    assert nd._match_name("ボートランドベー", eq, conf) is None
    # 字形が遠い置換（conf_pairs に無い）は完全一致のとき提案しない
    far = Counter({"ホートランドベー": 9, "ボートランドベー": 4})
    assert nd._match_name("ボートランドベー", far, {("ボ", "ポ")}) is None


def test_suggest_no_wildcard_only_match():
    # 全部 [不明] の名前は何にでも合ってしまうので提案しない
    assert _suggest_one("haha_uma", "内洋、[不明][不明]") == []


def test_suggest_wildcard_token_needs_evidence():
    # 実文字2字以上の根拠があるトークン復元は提案する（トロ〓→トロ雑）が、
    # ワイルドカードだらけのサフィックス（〓〓 は全2字トークンと距離0）は
    # 根拠不足として提案しない（実例: page03 col5
    # 「ハク、アーキテクト／トロ[不明]、[不明]花」正解は「トロ雑、櫻花」）
    suggs = _suggest_one("haha_no_fubo", "ハク、アーキテクト／トロ[不明]、[不明]花")
    token_suggs = [s for s in suggs if s["kind"] == "token"]
    assert len(token_suggs) == 1
    assert token_suggs[0]["ocr_text"] == "トロ〓"
    assert token_suggs[0]["suggestion"] == "トロ雑"


def test_suggest_resolved_fused_piece_not_double_reported():
    # 融合片（…インタグリオー漢洋）はトークン提案＋残り部分の照合で
    # 処理されるので、融合片全体を名前として二重報告しない
    suggs = _suggest_one(
        "haha_no_fubo", "内サラ、第二十一イ／ンタグリオー／漢洋、サラシンチ")
    assert all("漢洋" not in s["ocr_text"] or s["kind"] == "token"
               for s in suggs)


# ---------------------------------------------------------------------------
# audit（辞書内部の相互照合）
# ---------------------------------------------------------------------------

def test_audit_detects_variant_pair():
    # 正解データ側の表記揺れ検出の代表例: ダルグチー/ダルゲチー
    # （page02 の初版正解データに実在した。現データでは統一済みのため
    #   合成の Counter で仕様を固定する）
    pairs = nd.audit_pairs(Counter({"ダルグチー": 1, "ダルゲチー": 2}))
    assert (1, "ダルグチー", "ダルゲチー") in pairs


def test_audit_short_names_excluded():
    # 漢字1〜2字の別馬名（距離1でも別馬が普通）はノイズになるので出さない
    assert nd.audit_pairs(Counter({"富勇": 1, "富巌": 1})) == []


def test_audit_real_data_finds_ohnoru():
    # 現在の正解データに実在する揺れ: オーノル（col1）/オーノール（col10）
    # おそらく同一馬（どちらも母ノ父母が「サラ、ダルゲチー／内洋、函館」）
    names, _ = nd.build_dictionary()
    pairs = nd.audit_pairs(names)
    assert any({a, b} == {"オーノル", "オーノール"} for _, a, b in pairs)

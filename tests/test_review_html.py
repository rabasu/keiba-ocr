"""
tools/make_review_html.py の単体テスト。

実画像・実CSVを使わず、純粋関数（データ組み立て・HTML描画・画像
オーバーレイ）を合成データで検証する（tests/test_segment.py と同じ流儀）。
実行方法:
    python -c "import sys; sys.path.insert(0,'.'); from tests import test_review_html as t; [getattr(t,n)() or print(n,'OK') for n in dir(t) if n.startswith('test_')]"
"""

import base64
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools import make_review_html as m  # noqa: E402
from src.prompts import build_cell_layout  # noqa: E402


# ---------------------------------------------------------------------------
# テスト用の小さなデータ
# ---------------------------------------------------------------------------

def _fake_row(idx="1", **overrides):
    """現行スキーマの1行分（全項目入り）。"""
    layout = build_cell_layout()
    row = {"column_index": idx, "error": ""}
    for c in layout:
        row[c["keys"][0]] = ""
    row.update({"uma_mei": "イボル", "keiro": "鹿", "sei": "牡"})
    row.update(overrides)
    return row


# ---------------------------------------------------------------------------
# 画像まわり
# ---------------------------------------------------------------------------

def test_draw_line_spans_draws_on_copy():
    """
    crop_cells が返すセルは列画像のビューなので、オーバーレイは必ず
    コピーに描かれること（元画像を汚すと後続セルの切り出しが壊れる）。
    """
    cell = np.full((60, 100, 3), 255, dtype=np.uint8)
    out = m.draw_line_spans(cell, [(40, 70), (10, 35)])
    assert out is not cell
    assert (cell == 255).all()          # 元画像は白いまま
    assert (out != 255).any()           # コピーには枠が描かれている
    assert out.shape == cell.shape


def test_draw_line_spans_empty_spans():
    """空欄セル（行なし）でも落ちず、無地のコピーが返ること。"""
    cell = np.full((40, 80, 3), 255, dtype=np.uint8)
    out = m.draw_line_spans(cell, [])
    assert (out == 255).all()


def test_img_to_data_uri_is_png():
    img = np.full((10, 10, 3), 128, dtype=np.uint8)
    uri = m.img_to_data_uri(img)
    assert uri.startswith("data:image/png;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"  # PNGマジックナンバー


def test_render_cell_image_upscales():
    """ocr._upscale と同じ規則（幅30px未満は3倍、以上は2倍）で拡大されること。"""
    import cv2
    wide = np.full((50, 100, 3), 255, dtype=np.uint8)
    narrow = np.full((50, 20, 3), 255, dtype=np.uint8)
    wide_png = base64.b64decode(m.render_cell_image(wide, []).split(",", 1)[1])
    narrow_png = base64.b64decode(m.render_cell_image(narrow, []).split(",", 1)[1])
    wide_img = cv2.imdecode(np.frombuffer(wide_png, np.uint8), cv2.IMREAD_COLOR)
    narrow_img = cv2.imdecode(np.frombuffer(narrow_png, np.uint8), cv2.IMREAD_COLOR)
    assert wide_img.shape[1] == 200    # 100 * 2
    assert narrow_img.shape[1] == 60   # 20 * 3


# ---------------------------------------------------------------------------
# レビュー用データの組み立て
# ---------------------------------------------------------------------------

def test_build_review_data_covers_included_fields():
    layout = build_cell_layout()
    data = m.build_review_data([_fake_row()], layout, {})
    assert len(data) == 1
    col = data[0]
    assert col["column_index"] == "1"
    assert col["uma_mei"] == "イボル"
    # exclude=True の欄（体高・特徴等）はレビューに出さない。cell_pos は
    # crop_cells の添字（元の layout 位置）と一致する。
    included = [(j, c) for j, c in enumerate(layout) if not c.get("exclude")]
    assert len(col["cells"]) == len(included)
    assert [c["cell_pos"] for c in col["cells"]] == [j for j, _ in included]
    assert [c["field"] for c in col["cells"]] == [c["keys"][0] for _, c in included]
    # max_lines ヒント（行分割の再現に必要）が引き継がれている
    by_field = {c["field"]: c for c in col["cells"]}
    assert by_field["uma_mei"]["max_lines"] == 1
    assert by_field["keiro"]["ocr"] == "鹿"
    # 除外欄はセルが無い
    assert "taikou" not in by_field and "tokuchou" not in by_field


def test_build_review_data_attaches_flags():
    layout = build_cell_layout()
    flag_index = {("1", "sei"): ["低信頼（? 付き）"]}
    data = m.build_review_data([_fake_row(sei="牡?")], layout, flag_index)
    by_field = {c["field"]: c for c in data[0]["cells"]}
    assert by_field["sei"]["reasons"] == ["低信頼（? 付き）"]
    assert by_field["keiro"]["reasons"] == []


def test_build_review_data_flagged_only():
    """--flagged-only: フラグ付きセルだけ残り、フラグなしの列は落ちること。"""
    layout = build_cell_layout()
    flag_index = {("1", "sei"): ["低信頼（? 付き）"]}
    rows = [_fake_row("1", sei="牡?"), _fake_row("2")]
    data = m.build_review_data(rows, layout, flag_index, flagged_only=True)
    assert len(data) == 1
    assert data[0]["column_index"] == "1"
    assert [c["field"] for c in data[0]["cells"]] == ["sei"]


def test_build_review_data_attaches_errata():
    """エラッタ（確認済みの原本側誤字。CLAUDE.md §3.15）の登録セルは
    corrected/evidence がプリフィル用に載り、flagged_only でも残ること。"""
    layout = build_cell_layout()
    # ※エラッタは全欄共通の機構。元の実例 kubun_touroku は exclude で
    # レビュー非表示になったので、非除外の産地欄で検証する。
    errata_index = {("1", "sanchi"):
                    {"printed": "鹿見島", "corrected": "鹿児島",
                     "evidence": "他巻と突合"}}
    rows = [_fake_row("1", sanchi="鹿見島"), _fake_row("2")]
    data = m.build_review_data(rows, layout, {}, errata_index=errata_index)
    by_field = {c["field"]: c for c in data[0]["cells"]}
    assert by_field["sanchi"]["errata"] == {
        "corrected": "鹿児島", "evidence": "他巻と突合", "kind": "誤字"}
    assert by_field["keiro"]["errata"] is None
    # flagged_only でもエラッタ登録セルは残る（列2はフラグ等なしで落ちる）
    data2 = m.build_review_data(rows, layout, {}, flagged_only=True,
                                errata_index=errata_index)
    assert len(data2) == 1
    assert [c["field"] for c in data2[0]["cells"]] == ["sanchi"]


def test_render_html_emits_errata_inputs():
    """各セルにエラッタ入力欄（errata-fix / errata-ev）が出て、登録済み
    セルはプリフィル＋open、保存ペイロードに errata_csv が含まれること。"""
    layout = build_cell_layout()
    errata_index = {("1", "sanchi"):
                    {"printed": "鹿見島", "corrected": "鹿児島",
                     "evidence": "他巻と突合"}}
    row = _fake_row("1", sanchi="鹿見島")
    data = m.build_review_data([row], layout, {}, errata_index=errata_index)
    for col in data:
        for c in col["cells"]:
            c["img_uri"] = ""
    html_text = m.render_html(data, "p.csv", list(row.keys()), [row], 0)
    assert 'class="errata-fix"' in html_text
    assert 'class="errata-ev"' in html_text
    assert 'class="errata-kind"' in html_text      # 推定判読チェック
    assert 'value="鹿児島"' in html_text            # サーバ登録のプリフィル
    assert "・登録済み" in html_text                 # 誤字（判読不能チェックなし）
    assert "buildErrataCsv" in html_text
    assert "errata_csv" in html_text               # 保存ペイロードに含まれる
    assert "__errata_c__" in html_text             # localStorage キー
    assert "__errata_k__" in html_text             # kind の localStorage キー


def test_render_html_errata_suitei_prefill():
    """kind=推定 の登録セルはチェックが入った状態でプリフィルされること。"""
    layout = build_cell_layout()
    errata_index = {("1", "haha_no_fubo"):
                    {"printed": "[不明]", "corrected": "サラ、フロリースカツプ",
                     "evidence": "他巻", "kind": "推定"}}
    row = _fake_row("1")
    data = m.build_review_data([row], layout, {}, errata_index=errata_index)
    for col in data:
        for c in col["cells"]:
            c["img_uri"] = ""
    html_text = m.render_html(data, "p.csv", list(row.keys()), [row], 0)
    assert "・登録済み（判読不能あり）" in html_text
    assert 'class="errata-kind" data-col="1" data-field="haha_no_fubo" checked' \
        in html_text


def test_build_review_data_attaches_ndl_and_flagged_only_keeps_disagree():
    """NDLの2度読み（§3.16）: 不一致セルは flagged_only でも残り、
    一致セルは落ちる。ndl_index=None（NDL非対応ページ）ではセルの ndl も
    None になる。"""
    layout = build_cell_layout()
    ndl_index = {("1", "uma_mei"): {"text": "イボア", "agree": False},
                 ("1", "keiro"): {"text": "鹿", "agree": True}}
    rows = [_fake_row("1")]
    data = m.build_review_data(rows, layout, {}, ndl_index=ndl_index)
    by_field = {c["field"]: c for c in data[0]["cells"]}
    assert by_field["uma_mei"]["ndl"] == {"text": "イボア", "agree": False}
    assert by_field["keiro"]["ndl"]["agree"] is True
    data2 = m.build_review_data(rows, layout, {}, flagged_only=True,
                                ndl_index=ndl_index)
    assert [c["field"] for c in data2[0]["cells"]] == ["uma_mei"]
    # NDL非対応ページ
    data3 = m.build_review_data(rows, layout, {}, ndl_index=None)
    assert {c["field"]: c for c in data3[0]["cells"]}["uma_mei"]["ndl"] is None


def test_render_html_emits_ndl_badges():
    """不一致セルには紫バッジ、一致セルには緑マークが出ること。NDLの読みは
    本文に併記せず（機能1の切替ボタンで確認できるため。2026-07-19）、
    NDL値は fill ボタンの data-val で参照できる。"""
    layout = build_cell_layout()
    ndl_index = {("1", "uma_mei"): {"text": "イボア", "agree": False},
                 ("1", "keiro"): {"text": "鹿", "agree": True}}
    row = _fake_row("1")
    data = m.build_review_data([row], layout, {}, ndl_index=ndl_index)
    for col in data:
        for c in col["cells"]:
            c["img_uri"] = ""
    html_text = m.render_html(data, "p.csv", list(row.keys()), [row], 0)
    assert 'class="ndlbadge"' in html_text
    assert "NDLの読み" not in html_text           # 本文併記は廃止
    assert 'class="ndlhint"' not in html_text
    assert 'data-val="イボア"' in html_text        # NDL値は切替ボタンで確認
    assert 'class="ndlok"' in html_text
    assert 'class="cellrow ndl-dis"' in html_text


def test_apply_autofix_overlay_mutates_rows_and_indexes():
    """replay 自動修正 overlay が rows を補正値に書き換え、autofix_index を返す。
    tier は support で決まる（≥3=silent・==2=review）。"""
    from tools import name_dict as nd
    from collections import Counter
    vocab = nd.load_breed_vocab()
    ledger = {"ロイチユール": Counter({"ロイヂユール": 4}),
              "ラピア": Counter({"ラピアス": 2})}
    corpus = {"ロイヂユール", "ラピアス"}
    rows = [_fake_row("1", chichi_uma="サラ、ロイチユール"),
            _fake_row("2", chichi_uma="サラ、第二ラピア")]
    idx = m.apply_autofix_overlay(rows, vocab, ledger, corpus)
    # rows は補正後の値になる（保存＝埋め込み ROWS 経由で manual に載る）
    assert rows[0]["chichi_uma"] == "サラ、ロイヂユール"
    assert rows[1]["chichi_uma"] == "サラ、第二ラピアス"
    assert idx[("1", "chichi_uma")]["tier"] == "silent"   # support4
    assert idx[("2", "chichi_uma")]["tier"] == "review"   # support2
    assert idx[("1", "chichi_uma")]["original"] == "サラ、ロイチユール"


def test_build_review_data_autofix_review_surfaces_silent_hidden():
    """flagged_only で要確認(review=support2)自動修正は残り、暗黙(silent=support≥3)は
    他の理由が無ければ落ちる（値は既に補正済みなので保存には載る）。"""
    layout = build_cell_layout()
    rows = [_fake_row("1", chichi_uma="サラ、ロイヂユール"),
            _fake_row("2", haha_uma="サラ、ラピアス")]
    autofix_index = {
        ("1", "chichi_uma"): {"original": "サラ、ロイチユール",
                              "corrections": [{"from": "ロイチユール",
                                               "to": "ロイヂユール", "support": 4,
                                               "tier": "silent"}],
                              "tier": "silent"},
        ("2", "haha_uma"): {"original": "サラ、ラピア",
                            "corrections": [{"from": "ラピア", "to": "ラピアス",
                                             "support": 2, "tier": "review"}],
                            "tier": "review"},
    }
    data = m.build_review_data(rows, layout, {}, flagged_only=True,
                               autofix_index=autofix_index)
    kept = {c["column_index"]: [x["field"] for x in c["cells"]] for c in data}
    assert "2" in kept and "haha_uma" in kept["2"]   # 要確認は残る
    assert "1" not in kept                            # 暗黙のみは落ちる


def test_render_html_emits_autofix_badge_and_undo():
    """自動修正セルにバッジ（要確認=review クラス）と『元に戻す』ボタンが出る。"""
    layout = build_cell_layout()
    row = _fake_row("1", chichi_uma="サラ、ラピアス")
    autofix_index = {
        ("1", "chichi_uma"): {"original": "サラ、ラピア",
                              "corrections": [{"from": "ラピア", "to": "ラピアス",
                                               "support": 2, "tier": "review"}],
                              "tier": "review"},
    }
    data = m.build_review_data([row], layout, {}, autofix_index=autofix_index)
    for col in data:
        for c in col["cells"]:
            c["img_uri"] = ""
    html_text = m.render_html(data, "p.csv", list(row.keys()), [row], 0)
    assert 'class="afbadge review"' in html_text
    assert "自動修正・要確認" in html_text
    assert 'class="fill afundo"' in html_text
    assert 'data-val="サラ、ラピア"' in html_text    # 元値に戻す
    assert 'class="cellrow autofix-review"' in html_text
    # 「OCR:」行は生の original を表示する（透明性）
    assert "サラ、ラピア" in html_text


def test_render_html_emits_next_unreviewed_button():
    """未確認セルへ順にジャンプするボタンとそのJSが出ること。"""
    layout = build_cell_layout()
    flag_index = {("1", "sei"): ["低信頼（? 付き）"]}
    row = _fake_row("1", sei="牡?")
    data = m.build_review_data([row], layout, flag_index)
    for c in data[0]["cells"]:
        c["img_uri"] = ""
    html_text = m.render_html(data, "p.csv", list(row.keys()), [row], 0)
    assert 'id="next-unreviewed"' in html_text
    assert "次の未確認" in html_text
    assert "function attentionRows()" in html_text
    assert "jump-focus" in html_text


def test_is_boustrophedon_scramble():
    """牛耕式スクランブル（NDLが改行を失い同じ字を並べ替えた）を検知する。
    実例 page28_right の登録区分・産地。"""
    # 実例4件（Claude正 / NDL牛耕）: 文字集合一致・順序違い → 検知
    assert m._is_boustrophedon_scramble("四秋／宮呼", "宮四秋呼")
    assert m._is_boustrophedon_scramble("十勝／大津村", "大十津村勝")
    assert m._is_boustrophedon_scramble("岩手縣／盛岡市", "盛岩手岡縣市")
    assert m._is_boustrophedon_scramble("五春／東呼", "東五春呼")
    # NDLが改行(／)を検知していれば独立した読み＝抑制しない
    assert not m._is_boustrophedon_scramble("四秋／宮呼", "四秋／宮呼")
    assert not m._is_boustrophedon_scramble("四秋／宮呼", "宮呼／四秋")
    # Claudeに改行が無ければ対象外
    assert not m._is_boustrophedon_scramble("四秋宮呼", "宮四秋呼")
    # 文字集合が違う（＝別の誤読）→ 検知しない（従来どおりフラグ）
    assert not m._is_boustrophedon_scramble("四秋／宮呼", "宮四秋号")
    # NDLが／を落としただけで順序は同じ（正規化後に一致）→ 通常の agree で処理。
    # ここは c==n ガードで False（スクランブル扱いにしない）
    assert not m._is_boustrophedon_scramble("五春／東呼", "五春東呼")


def test_is_ndl_breed_only_misread():
    """相違が「NDL側の語彙外の種類トークン」だけなら抑制、それ以外は不一致。
    実例 page30_right col3（Claude正・NDLの品種が誤読）。"""
    rules = m.vcsv.load_rules()
    vocab = {m.eval_normalize(t, fold_variants=True)
             for t in rules["fields"]["chichi_uma"]["breed_prefix_vocab"]}
    f = m._is_ndl_breed_only_misread
    # 父馬: サラ（語彙内） vs 廿つ（語彙外）・名前一致 → 抑制
    assert f("サラ、ガロン", "廿つ、ガロン", vocab)
    # 母ノ父母: 片方の記載だけ NDL の種類が語彙外・名前一致 → 抑制
    assert f("サラ、ラシカツター／サラ、サイレニス",
             "サラ、ラシカツター／すっゝ、サイレニス", vocab)
    # 名前が食い違う → 本物の不一致（抑制しない）
    assert not f("サラ、ガロン", "廿つ、ガロシ", vocab)
    # NDL も別の語彙内品種（サラ vs 内サラ）→ 本物の不一致
    assert not f("サラ、ガロン", "内サラ、ガロン", vocab)
    # Claude 側が語彙外（＝要望2のスナップ対象 or 要レビュー）→ 抑制しない
    assert not f("廿つ、ガロン", "サラ、ガロン", vocab)
    # ／の数（構造）が違う → 抑制しない
    assert not f("サラ、ガロン", "サラ、ガロン／サラ、サイレニス", vocab)
    # 種類トークンが両方一致（完全一致）→ そもそも agree 側で処理（False）
    assert not f("サラ、ガロン", "サラ、ガロン", vocab)


def test_build_flag_index():
    flags = [{"column_index": 3, "field": "taikou",
              "value": "一、三五、三七", "reasons": ["體高は「一、五三」型のはず"]}]
    idx = m.build_flag_index(flags)
    # column_index は int でも str キーに正規化される（CSV読みは str のため）
    assert idx[("3", "taikou")] == ["體高は「一、五三」型のはず"]


# ---------------------------------------------------------------------------
# Layer 3（血統名辞書）の提案の解決・統合
# ---------------------------------------------------------------------------

def test_resolve_raw_span_plain_suffix():
    """種別トークンの2字サフィックス（漢洋）が生値上の実部分文字列に解決される。"""
    raw = "内サラ、インタグリオー漢洋"
    assert m.resolve_raw_span(raw, "漢洋") == "漢洋"


def test_resolve_raw_span_ignores_slash():
    """
    「／」（物理行区切り）をまたいで折り返した名前でも、正規化該当部分
    （／を除いた形）が生値上の該当範囲（／込み）に解決されること。
    """
    raw = "第三アルビ／濠、ツル"
    # 正規化後 "第三アルビ" は、生値では折り返しの "／" を含まない先頭部分
    assert m.resolve_raw_span(raw, "第三アルビ") == "第三アルビ"


def test_resolve_raw_span_unknown_wildcard():
    """"[不明]" は 〓 として照合され、解決範囲に "[不明]" リテラルが入る
    （候補で置換すれば判読不能字の復元になる）。"""
    raw = "函[不明]"
    # 〓は name_dict の WILDCARD。target は正規化済み（"[不明]"→〓）で来る
    assert m.resolve_raw_span(raw, "函" + m.nd.WILDCARD) == "函[不明]"


def test_resolve_raw_span_not_found():
    assert m.resolve_raw_span("鹿毛", "存在しない") is None


def test_build_suggestion_index_resolves_raw_ocr():
    rows = [{"column_index": "1", "haha_no_fubo": "内サラ、インタグリオー漢洋"}]
    suggestions = [{
        "column_index": "1", "field": "haha_no_fubo", "kind": "token",
        "ocr_text": "漢洋", "suggestion": "濠洋|澄祥",
        "distance": 1, "dict_freq": 31,
    }]
    idx = m.build_suggestion_index(suggestions, rows)
    entry = idx[("1", "haha_no_fubo")]
    assert len(entry) == 1
    assert entry[0]["raw_ocr"] == "漢洋"
    assert entry[0]["candidates"] == ["濠洋", "澄祥"]


def test_build_review_data_attaches_suggestions():
    layout = build_cell_layout()
    row = _fake_row(haha_no_fubo="内サラ、インタグリオー漢洋")
    suggest_index = {("1", "haha_no_fubo"): [{
        "kind": "token", "ocr_text": "漢洋", "raw_ocr": "漢洋",
        "candidates": ["濠洋"], "distance": 1, "dict_freq": 31,
    }]}
    data = m.build_review_data([row], layout, {}, suggest_index=suggest_index)
    by_field = {c["field"]: c for c in data[0]["cells"]}
    assert by_field["haha_no_fubo"]["suggestions"][0]["candidates"] == ["濠洋"]
    assert by_field["keiro"]["suggestions"] == []


def test_build_review_data_flagged_only_drops_suggestion_only_cells():
    """--flagged-only では辞書提案「だけ」のセルは選別レビューに出さないこと
    （ユーザー方針 2026-07-19: 何万頭の馬名で距離1提案が必ず出るため、それを
    フラグ扱いしない。Claude と NDL の2度読みで十分なrecall。§6）。"""
    layout = build_cell_layout()
    row = _fake_row(haha_no_fubo="内サラ、インタグリオー漢洋")
    suggest_index = {("1", "haha_no_fubo"): [{
        "kind": "token", "ocr_text": "漢洋", "raw_ocr": "漢洋",
        "candidates": ["濠洋"], "distance": 1, "dict_freq": 31,
    }]}
    data = m.build_review_data([row], layout, {}, flagged_only=True,
                               suggest_index=suggest_index)
    assert data == []  # フラグ・NDL不一致・エラッタが無ければ提案があっても落ちる


def test_build_review_data_flagged_only_keeps_suggestion_on_flagged_cell():
    """フラグ（や NDL不一致）で残ったセルには、辞書提案が併記されること。"""
    layout = build_cell_layout()
    flag_index = {("1", "haha_no_fubo"): ["「種類、名前」の読点がない"]}
    row = _fake_row(haha_no_fubo="内サラ、インタグリオー漢洋")
    suggest_index = {("1", "haha_no_fubo"): [{
        "kind": "token", "ocr_text": "漢洋", "raw_ocr": "漢洋",
        "candidates": ["濠洋"], "distance": 1, "dict_freq": 31,
    }]}
    data = m.build_review_data([row], layout, flag_index, flagged_only=True,
                               suggest_index=suggest_index)
    by_field = {c["field"]: c for c in data[0]["cells"]}
    assert [c["field"] for c in data[0]["cells"]] == ["haha_no_fubo"]
    assert by_field["haha_no_fubo"]["suggestions"][0]["candidates"] == ["濠洋"]


def test_render_html_emits_apply_buttons():
    """提案があるセルに、候補ごとの適用ボタン（data-from/data-to）が出ること。"""
    layout = build_cell_layout()
    row = _fake_row(haha_no_fubo="内サラ、インタグリオー漢洋")
    suggest_index = {("1", "haha_no_fubo"): [{
        "kind": "token", "ocr_text": "漢洋", "raw_ocr": "漢洋",
        "candidates": ["濠洋", "澄祥"], "distance": 1, "dict_freq": 31,
    }]}
    data = m.build_review_data([row], layout, {}, suggest_index=suggest_index)
    for c in data[0]["cells"]:
        c["img_uri"] = "data:image/png;base64,AAAA"
    html_text = m.render_html(data, "p.csv", list(row.keys()), [row], 0)
    assert html_text.count('class="apply"') == 2       # 候補2つ分のボタン
    assert 'data-from="漢洋" data-to="濠洋"' in html_text
    assert 'cellrow suggested' in html_text             # フラグ無し提案セルの強調


def test_render_html_suggestion_hint_only_when_unresolved():
    """raw_ocr が解決できなかった提案は適用不可のヒント表示になること。"""
    layout = build_cell_layout()
    row = _fake_row(haha_no_fubo="内サラ")
    suggest_index = {("1", "haha_no_fubo"): [{
        "kind": "name", "ocr_text": "解決不能", "raw_ocr": None,
        "candidates": ["候補名"], "distance": 1, "dict_freq": 5,
    }]}
    data = m.build_review_data([row], layout, {}, suggest_index=suggest_index)
    for c in data[0]["cells"]:
        c["img_uri"] = "data:image/png;base64,AAAA"
    html_text = m.render_html(data, "p.csv", list(row.keys()), [row], 0)
    assert 'class="apply"' not in html_text
    assert 'cand-noapply' in html_text


# ---------------------------------------------------------------------------
# HTML描画
# ---------------------------------------------------------------------------

def _render_small():
    layout = build_cell_layout()
    row = _fake_row(uma_mei="イボル", haha_uma='内洋、"オー<ノル')
    flag_index = {("1", "sei"): ["低信頼（? 付き）"]}
    data = m.build_review_data([row], layout, flag_index)
    for c in data[0]["cells"]:
        c["img_uri"] = "data:image/png;base64,AAAA"
    header = list(row.keys())
    return m.render_html(data, csv_name="page.csv", header=header,
                         rows=[row], flag_total=1), row, layout


def test_render_html_structure():
    html_text, row, layout = _render_small()
    # 列数×項目数ぶんの入力欄（exclude=True の欄はレビューに出さない）
    n_included = sum(1 for c in layout if not c.get("exclude"))
    assert html_text.count('<input class="fix"') == n_included
    # フラグ付きセルは強調され、理由バッジが出る
    assert html_text.count('cellrow flagged') == 1
    assert "低信頼（? 付き）" in html_text
    # localStorage キーの元になるCSV名・再構成用ヘッダがJSに埋まっている
    assert '"page.csv"' in html_text
    assert '"column_index"' in html_text
    # 進捗・3ボタンのUI
    assert "修正版CSVをダウンロード" in html_text
    assert "差分CSVをダウンロード" in html_text
    assert "修正をリセット" in html_text


def test_render_html_escapes_values():
    """値に含まれる引用符・山括弧で属性やJSONが壊れないこと。"""
    html_text, row, _ = _render_small()
    # 属性値としてはエスケープされている
    assert 'value="内洋、&quot;オー&lt;ノル"' in html_text
    # 埋め込みJSONの "<" は < にエスケープ（</script> 破壊の防止）
    assert '内洋、\\"オー\\u003cノル' in html_text
    assert "オー<ノル" not in html_text


def test_render_html_flagged_only_title():
    layout = build_cell_layout()
    data = m.build_review_data([_fake_row()], layout, {})
    for c in data[0]["cells"]:
        c["img_uri"] = "data:image/png;base64,AAAA"
    html_text = m.render_html(data, "p.csv", ["column_index"], [],
                              flag_total=0, flagged_only=True)
    assert "（フラグのみ）" in html_text


def test_render_html_mobile_support():
    """スマホ対応: viewport メタ・狭幅用レスポンシブCSS・サーバ保存ボタン
    （http/https で開いたときだけJSが表示する。file: では非表示のまま）。"""
    html_text, _row, _layout = _render_small()
    assert '<meta name="viewport" content="width=device-width' in html_text
    assert "@media (max-width: 700px)" in html_text
    assert 'id="save-server"' in html_text
    assert "サーバに保存" in html_text
    # 保存先はレビューURLの /review/ → /save/ 置換で導く（review_server の
    # ルーティング規約と対）
    assert 'location.pathname.replace("/review/", "/save/")' in html_text


def test_build_html_returns_string_and_stats():
    """
    build_html が（ファイルに書かず）HTML文字列と統計dictを返すこと。
    review_server がリクエスト時に呼ぶ入口なので、合成画像＋一時CSVで
    通しで検証する（列検出用の見出しグリフ＋行グリッド用の水平罫線を持つ
    合成ページ。tests/test_segment.py の合成画像の流儀）。
    """
    import csv
    import tempfile

    import cv2

    from tests.test_segment import make_synthetic_page

    layout = build_cell_layout()
    img = make_synthetic_page(n_cols=6, pitch=94, height=1200)
    # 行グリッド検出用に、全列共通の水平罫線（セル数+1本）を引く。
    # 実際の表と同じく、最上段の1本は見出し帯（既定 0.09〜0.15 → y
    # 108〜180）より上に置く（build_row_grid の整合検証のアンカー）
    ys = np.concatenate([[90], np.linspace(200, 1150, len(layout))]).astype(int)
    for y in ys:
        cv2.rectangle(img, (0, int(y)), (img.shape[1], int(y) + 2),
                      (0, 0, 0), -1)

    tmp = Path(tempfile.mkdtemp(prefix="review_html_test_"))
    image_path = tmp / "page.png"
    cv2.imwrite(str(image_path), img)

    row = _fake_row("0")
    csv_path = tmp / "page99_right.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    # suggest=False: 辞書構築（実リポジトリの samples/ 依存）をテストから外す
    html_text, stats = m.build_html(image_path, csv_path, suggest=False)
    assert isinstance(html_text, str)
    assert '<meta name="viewport"' in html_text
    assert 'data:image/png;base64,' in html_text  # セル画像が埋まっている
    assert stats["columns"] == 1
    # exclude=True の欄はレビューに出さないので cells は非除外欄の数
    assert stats["cells"] == sum(1 for c in layout if not c.get("exclude"))
    assert stats["suggestions"] == 0


# ---------------------------------------------------------------------------
# 幻列の除外（CLAUDE.md §4-9）
# ---------------------------------------------------------------------------

def test_render_html_emits_exclude_checkbox():
    """各列の見出しに、除外チェックボックス（data-col 付き）が出ること。"""
    layout = build_cell_layout()
    rows = [_fake_row("1", uma_mei="イスズ"), _fake_row("2", uma_mei="イスズ")]
    data = m.build_review_data(rows, layout, {})
    for col in data:
        for c in col["cells"]:
            c["img_uri"] = "data:image/png;base64,AAAA"
    html_text = m.render_html(data, "p.csv", list(rows[0].keys()), rows, 0)
    # 列ごとに1つ。data-col でどの列かをJSが引ける
    assert html_text.count('class="exclude"') == 2
    assert 'class="exclude" data-col="1"' in html_text
    assert 'class="exclude" data-col="2"' in html_text
    assert "幻列として除外" in html_text
    # 見出しの取り消し線を除外チェックのラベルに掛けないための span
    assert '<span class="coltitle">列 1: イスズ</span>' in html_text


def test_render_html_exclude_uses_prefixed_key():
    """
    除外フラグのキーが PREFIX 配下（keyOf 経由）にあること。
    「修正をリセット」は PREFIX 配下のキーだけを消すので、ここを外すと
    除外状態がリセットで消えずに残ってしまう。
    """
    html_text, _row, _layout = _render_small()
    assert 'const EXCL_FIELD = "__excluded__";' in html_text
    # 生のキー組み立てではなく keyOf を通している＝ PREFIX が必ず付く
    assert 'localStorage.getItem(keyOf(col, EXCL_FIELD))' in html_text
    assert 'const k = keyOf(cb.dataset.col, EXCL_FIELD);' in html_text
    # 実フィールドと衝突しない名前であること（CSVの項目名に無い）
    assert "__excluded__" not in build_cell_layout()[0]["keys"]


def test_render_html_corrected_csv_skips_excluded():
    """
    本丸: buildCorrectedCsv が除外列の行を出力しないこと。
    保存される samples/pageXX_side_manual.csv は最終データ・evalの正解・
    Layer 3 辞書の供給源を兼ねるため、幻列の行が混ざると全部汚染される。
    """
    html_text, _row, _layout = _render_small()
    corrected = html_text.split("function buildCorrectedCsv()")[1] \
                         .split("function buildDiffCsv()")[0]
    assert "if (isExcluded(row.column_index)) continue;" in corrected


def test_render_html_diff_csv_records_exclusion():
    """
    差分CSVに除外が記録され、既存の4列形式が壊れていないこと。
    幻列のセル値は同じ馬の2度目の読みなので、誤読パターンとしては採らない
    （除外の事実だけを1行残す）。
    """
    html_text, _row, _layout = _render_small()
    diff = html_text.split("function buildDiffCsv()")[1] \
                    .split("document.getElementById(\"dl-corrected\")")[0]
    assert 'lines = ["column_index,field,ocr_value,corrected_value"]' in diff
    assert "if (isExcluded(row.column_index)) {" in diff
    assert '[row.column_index, EXCL_FIELD, row.uma_mei || "", "(除外)"]' in diff


def test_render_html_progress_counts_excluded():
    """進捗表示に除外列数が出ること（0列のときは出さない）。"""
    html_text, _row, _layout = _render_small()
    assert "function countExcluded()" in html_text
    assert '(nx ? " ／ 除外 " + nx + " 列" : "")' in html_text


def test_render_html_exclude_has_styles_and_handler():
    """除外列のグレーアウトCSSと、状態を復元・保存するJSがあること。"""
    html_text, _row, _layout = _render_small()
    # 視覚的な無効化（セル行だけを止め、取り消せるようチェックボックスは残す）
    assert "section.col.excluded" in html_text
    assert "section.col.excluded .cellrow { opacity: .35; pointer-events: none; }" \
        in html_text
    # スマホ（狭幅）で押しやすい大きさ
    mobile = html_text.split("@media (max-width: 700px)")[1].split("</style>")[0]
    assert "h2 .excl input { width: 20px; height: 20px; }" in mobile
    # リロード後も状態が戻る／変更が保存される
    assert "cb.checked = isExcluded(cb.dataset.col);" in html_text
    assert 'sec.classList.toggle("excluded", cb.checked)' in html_text


def test_manual_base_name():
    """修正版CSVのダウンロード名が正解データの命名規約
    "pageXX_right_manual.csv" になるよう、世代サフィックスを落とすこと。"""
    assert m.manual_base_name("page02_right_cells2.csv") == "page02_right"
    assert m.manual_base_name("page02_right_cells.csv") == "page02_right"
    assert m.manual_base_name("page04_right.csv") == "page04_right"
    assert m.manual_base_name("page05_left.csv") == "page05_left"


# ---------------------------------------------------------------------------
# 機能2: コーパス提案の適用に折り返し（／）を反映（reinsert_breaks）
# ---------------------------------------------------------------------------

def test_reinsert_breaks_basic():
    """「インタ／ダリオ」に「インタグリオー」を適用すると折り返しが保たれる
    （辞書の名前は「／」を除いて保持されるため素の候補では折り返しが消える）。"""
    assert m.reinsert_breaks("インタ／ダリオ", "インタグリオー") == "インタ／グリオー"


def test_reinsert_breaks_no_slash():
    """「／」の無い生値ではそのまま（既存の種別トークン置換に影響しない）。"""
    assert m.reinsert_breaks("漢洋", "濠洋") == "濠洋"


def test_reinsert_breaks_multiple():
    """複数の「／」も各正規化位置で候補に再挿入される。"""
    assert m.reinsert_breaks("ア／イ／ウ", "アイウ") == "ア／イ／ウ"


def test_reinsert_breaks_out_of_range_offset_dropped():
    """候補が短く「／」位置が範囲外なら、空セグメントを作らないよう落とす。"""
    assert m.reinsert_breaks("アルビ／オン", "アル") == "アル"


def test_reinsert_breaks_wildcard_counts_one():
    """"[不明]" は正規化1文字ぶんとして「／」位置を数える。"""
    assert m.reinsert_breaks("イ[不明]／オン", "イロハオン") == "イロ／ハオン"


def test_render_suggestion_reinserts_break():
    """提案ボタンの data-to（＝入力欄に入る値）に折り返しが入ること。"""
    sg = {"kind": "name", "ocr_text": "インタダリオ",
          "raw_ocr": "インタ／ダリオ", "candidates": ["インタグリオー"],
          "distance": 2, "dict_freq": 3}
    h = m._render_suggestion(sg)
    assert 'data-from="インタ／ダリオ"' in h
    assert 'data-to="インタ／グリオー"' in h
    assert ">インタ／グリオー</button>" in h   # ボタン表示も適用後の値


# ---------------------------------------------------------------------------
# 機能1: 入力欄の値を Claude OCR / NDL OCR で切り替えるボタン
# ---------------------------------------------------------------------------

def test_render_html_emits_fill_buttons():
    """NDLの読みがあり Claude と異なるセルに、Claude/NDL の値差し替えボタンが
    出ること（NDL値と、戻すための Claude値の両方）。"""
    layout = build_cell_layout()
    ndl_index = {("1", "uma_mei"): {"text": "イボア", "agree": False}}
    row = _fake_row("1", uma_mei="イボル")
    data = m.build_review_data([row], layout, {}, ndl_index=ndl_index)
    for c in data[0]["cells"]:
        c["img_uri"] = ""
    html_text = m.render_html(data, "p.csv", list(row.keys()), [row], 0)
    assert 'class="fill"' in html_text
    assert 'data-val="イボア"' in html_text      # NDL値
    assert 'data-val="イボル"' in html_text      # Claude値（戻す用）
    assert "NDL: イボア" in html_text
    assert 'button.fill' in html_text            # クリックで入力欄へ入れるJS


def test_render_html_no_fill_when_ndl_agrees():
    """NDLが一致（agree）するセルには値差し替えボタンを出さないこと。"""
    layout = build_cell_layout()
    ndl_index = {("1", "keiro"): {"text": "鹿", "agree": True}}
    row = _fake_row("1", keiro="鹿")
    data = m.build_review_data([row], layout, {}, ndl_index=ndl_index)
    for c in data[0]["cells"]:
        c["img_uri"] = ""
    html_text = m.render_html(data, "p.csv", list(row.keys()), [row], 0)
    assert 'class="fill"' not in html_text


def test_render_html_emits_sei_vocab_chips():
    """性（sei）のフラグセルに 牡/牝/騸 の閉語彙チップが出ること（§3.6）。"""
    layout = build_cell_layout()
    flag_index = {("1", "sei"): ["性は 牡／牝／騸 のいずれかのはず"]}
    row = _fake_row("1", sei="牝?")
    data = m.build_review_data([row], layout, flag_index)
    for c in data[0]["cells"]:
        c["img_uri"] = ""
    html_text = m.render_html(data, "p.csv", list(row.keys()), [row], 0)
    assert 'class="fills vocab"' in html_text
    assert 'class="fill" data-val="牡">牡</button>' in html_text
    assert 'data-val="騸"' in html_text


def test_render_html_no_sei_chips_without_flag():
    """フラグの無い性セルには閉語彙チップを出さないこと（選別レビューでは
    そもそも表示されないが、全項目表示でも出さない）。"""
    layout = build_cell_layout()
    row = _fake_row("1", sei="牡")
    data = m.build_review_data([row], layout, {})
    for c in data[0]["cells"]:
        c["img_uri"] = ""
    html_text = m.render_html(data, "p.csv", list(row.keys()), [row], 0)
    assert 'class="fills vocab"' not in html_text


# ---------------------------------------------------------------------------
# セル単位の「確認済み」（選別レビューの進捗管理）・表示モードトグル
# ---------------------------------------------------------------------------

def test_render_html_emits_reviewed_checkbox_on_attention_cells():
    """注目セル（フラグ等）にだけ確認済みチェックが出て、進捗JSが載ること。"""
    layout = build_cell_layout()
    flag_index = {("1", "sei"): ["低信頼（? 付き）"]}
    row = _fake_row("1", sei="牡?")
    data = m.build_review_data([row], layout, flag_index)
    for c in data[0]["cells"]:
        c["img_uri"] = ""
    html_text = m.render_html(data, "p.csv", list(row.keys()), [row], 0)
    # フラグ付きの sei セル1つだけに出る（他セルはフラグ無しで出ない）
    assert html_text.count('class="reviewed-cb"') == 1
    assert "確認済み" in html_text
    assert "__reviewed__::" in html_text     # localStorage キー（PREFIX 配下）
    assert "function countReviewed()" in html_text


def test_render_html_reviewed_not_in_csv_builders():
    """確認済みはレビューのメタ情報で、修正版CSV・差分CSVには出さないこと。"""
    html_text, _row, _layout = _render_small()
    # buildCorrectedCsv / buildDiffCsv は HEADER のフィールドだけを回すので
    # __reviewed__ を出さない。念のため CSV 構築部に混入していないこと。
    corrected = html_text.split("function buildCorrectedCsv()")[1] \
                         .split("function buildDiffCsv()")[0]
    assert "__reviewed__" not in corrected


def test_render_html_emits_mode_toggle():
    """全項目 ⇔ フラグのみ の表示モードトグルリンクが出ること。"""
    html_text, _row, _layout = _render_small()
    assert 'id="mode-toggle"' in html_text
    assert "全項目表示" in html_text
    assert "フラグのみ表示" in html_text
    assert 'searchParams.get("all")' in html_text


# ---------------------------------------------------------------------------
# 機能3: フラグ解消リペアの「推奨」チップ
# ---------------------------------------------------------------------------

def test_suggestion_applied_values():
    """機能2の辞書候補を適用した結果集合（機能3の重複除外に使う）。"""
    sgs = [{"raw_ocr": "漢洋", "candidates": ["濠洋", "内洋"]}]
    assert m._suggestion_applied_values("内サラ、Ａ漢洋", sgs) == {
        "内サラ、Ａ濠洋", "内サラ、Ａ内洋"}


def test_build_review_data_attaches_repairs():
    """repair_index の候補が cell に載り、フラグの無いセルは空になること。"""
    layout = build_cell_layout()
    repair_index = {("1", "haha_uma"): [
        {"value": "雑、初花", "kind": "読点補完", "corpus": True, "distance": 1}]}
    row = _fake_row("1", haha_uma="雑初花")
    data = m.build_review_data([row], layout, {}, repair_index=repair_index)
    by_field = {c["field"]: c for c in data[0]["cells"]}
    assert by_field["haha_uma"]["repairs"][0]["value"] == "雑、初花"
    assert by_field["keiro"]["repairs"] == []


def test_render_html_emits_recommend_chip():
    """推奨チップ（fill recommend）が値全体差し替えボタンとして出ること。"""
    layout = build_cell_layout()
    flag_index = {("1", "haha_uma"): ["「種類、名前」の読点がない"]}
    repair_index = {("1", "haha_uma"): [
        {"value": "雑、初花", "kind": "読点補完", "corpus": True, "distance": 1}]}
    row = _fake_row("1", haha_uma="雑初花")
    data = m.build_review_data([row], layout, flag_index,
                               repair_index=repair_index)
    for c in data[0]["cells"]:
        c["img_uri"] = ""
    html_text = m.render_html(data, "p.csv", list(row.keys()), [row], 0)
    assert 'class="fill recommend"' in html_text
    assert 'data-val="雑、初花"' in html_text
    assert "推奨" in html_text
    assert "読点補完・辞書一致: 雑、初花" in html_text     # corpus裏付けの併記


def test_build_repair_index_only_flagged_cells():
    """build_repair_index はフラグセルにのみリペアを積むこと（実 rules）。"""
    layout = build_cell_layout()
    rules = m.vcsv.load_rules()
    vocab = m.nd.load_breed_vocab(rules)
    rows = [_fake_row("1", haha_uma="雑初花"),
            _fake_row("2", haha_uma="内サラ、初菊")]
    flags = m.vcsv.validate_rows(rows, rules)
    flag_index = m.build_flag_index(flags)
    idx = m.build_repair_index(rows, layout, flag_index, rules, vocab)
    assert idx[("1", "haha_uma")][0]["value"] == "雑、初花"
    # col2 の haha_uma は正当（読点あり・閉語彙）なのでリペア対象外
    assert ("2", "haha_uma") not in idx

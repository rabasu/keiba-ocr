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

def test_build_review_data_covers_all_fields():
    layout = build_cell_layout()
    data = m.build_review_data([_fake_row()], layout, {})
    assert len(data) == 1
    col = data[0]
    assert col["column_index"] == "1"
    assert col["uma_mei"] == "イボル"
    # 全項目ぶんのセルがあり、cell_pos は crop_cells の添字と一致する
    assert len(col["cells"]) == len(layout)
    assert [c["cell_pos"] for c in col["cells"]] == list(range(len(layout)))
    assert [c["field"] for c in col["cells"]] == [c["keys"][0] for c in layout]
    # max_lines ヒント（行分割の再現に必要）が引き継がれている
    by_field = {c["field"]: c for c in col["cells"]}
    assert by_field["uma_mei"]["max_lines"] == 1
    assert by_field["keiro"]["ocr"] == "鹿"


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


def test_build_flag_index():
    flags = [{"column_index": 3, "field": "taikou",
              "value": "一、三五、三七", "reasons": ["體高は「一、五三」型のはず"]}]
    idx = m.build_flag_index(flags)
    # column_index は int でも str キーに正規化される（CSV読みは str のため）
    assert idx[("3", "taikou")] == ["體高は「一、五三」型のはず"]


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
    # 列数×項目数ぶんの入力欄
    assert html_text.count('<input class="fix"') == len(layout)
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


def test_manual_base_name():
    """修正版CSVのダウンロード名が正解データの命名規約
    "pageXX_right_manual.csv" になるよう、世代サフィックスを落とすこと。"""
    assert m.manual_base_name("page02_right_cells2.csv") == "page02_right"
    assert m.manual_base_name("page02_right_cells.csv") == "page02_right"
    assert m.manual_base_name("page04_right.csv") == "page04_right"
    assert m.manual_base_name("page05_left.csv") == "page05_left"

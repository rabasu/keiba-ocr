"""3巻実証の照合層（src/entity・src/volumes）のテスト。合成データのみ（画像・API不要）。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src import segment
from src.entity.link import RowInfo, link_rows
from src.entity.resolve import Vote, decide, resolve_all
from src.entity.textutil import int_to_kansuji, kansuji_to_int, norm
from src.volumes import cell_layout, expand_cells, load_volumes, split_keiro_sei_nenrei


def test_kansuji_roundtrip():
    for n in (1, 5, 9, 10, 11, 12, 20, 23):
        assert kansuji_to_int(int_to_kansuji(n)) == n
    assert kansuji_to_int("七") == 7
    assert kansuji_to_int("十二") == 12
    assert kansuji_to_int("一二") is None   # 区切りが不確実なものは数にしない
    assert kansuji_to_int("") is None


def test_split_keiro_sei_nenrei():
    assert split_keiro_sei_nenrei("栗牝七") == {"keiro": "栗", "sei": "牝", "nenrei": "七"}
    assert split_keiro_sei_nenrei("黒鹿／牡十二") == {"keiro": "黒鹿", "sei": "牡", "nenrei": "十二"}
    # 性が読めないときは残りを毛色側に残す（レビューで見える）
    assert split_keiro_sei_nenrei("鹿北五") == {"keiro": "鹿北", "sei": "", "nenrei": "五"}


def test_volume_layouts():
    vols = load_volumes()
    assert len(cell_layout(vols["s06a"])) == 14
    lay7 = cell_layout(vols["s07s"])
    assert len(lay7) == 13
    vals = [""] * 13
    vals[0], vals[4] = "イワフヂ", "栗牝七"
    row = expand_cells(lay7, vals)
    assert row["uma_mei"] == "イワフヂ" and row["sei"] == "牝" and row["nenrei"] == "七"


def test_norm_for_comparison():
    assert norm("日高／靜内村", "sanchi") == norm("日高静内村", "sanchi")
    assert norm("※イワイ", "uma_mei") == "イワイ"
    assert norm("ラシカッター", "uma_mei") == norm("ラシカツター", "uma_mei")


def _row(rid, vid, year, order, **vals):
    r = RowInfo(rid, vid, year, order)
    for f, v in vals.items():
        readings = v if isinstance(v, dict) else {"B": v}
        r.reads[f] = {k: norm(x, f) for k, x in readings.items()}
        r.raws[f] = dict(readings)
    return r


def test_link_requires_more_than_name():
    # 同名でも生年・母が違えば別の馬（同名異馬。CLAUDE.md §3.12）
    a = _row("v6:1", "v6", 6, 13, uma_mei="イワイ", nenrei="五", sei="牡", haha_uma="内洋、初音")
    b = _row("v7:1", "v7", 7, 14, uma_mei="イワイ", nenrei="三", sei="牝", haha_uma="サラ、マリ")
    c = _row("v7:2", "v7", 7, 14, uma_mei="イワヰ", nenrei="六", sei="牡", haha_uma="内洋、初音")
    lk = link_rows([a, b, c])
    assert lk.horse_of["v6:1"] == lk.horse_of["v7:2"]      # 1字違い＋生年・性・母が一致
    assert lk.horse_of["v6:1"] != lk.horse_of["v7:1"]


def test_link_one_row_per_volume():
    a = _row("v6:1", "v6", 6, 13, uma_mei="イワイ", nenrei="五", haha_uma="内洋、初音")
    b1 = _row("v7:1", "v7", 7, 14, uma_mei="イワイ", nenrei="六", haha_uma="内洋、初音")
    b2 = _row("v7:2", "v7", 7, 14, uma_mei="イワイ", nenrei="六", haha_uma="内洋、初音")
    lk = link_rows([a, b1, b2])
    assert len({lk.horse_of[x] for x in ("v6:1", "v7:1", "v7:2")}) == 2


def _votes(pairs):
    return [Vote(norm(v, "uma_mei"), rid, rd, v, norm(v, "uma_mei")) for rid, rd, v in pairs]


def test_decide_statuses():
    d = decide(_votes([("r1", "A", "イワイ"), ("r2", "B", "イワイ")]), "uma_mei")
    assert d.status == "confirmed"
    d = decide(_votes([("r1", "A", "イワイ"), ("r1", "B", "イワイ")]), "uma_mei")
    assert d.status == "single"
    d = decide(_votes([("r1", "A", "イワイ")]), "uma_mei")
    assert d.status == "unresolved"
    # 癖への備え: 対立値が2票あれば多数でも確定しない
    d = decide(_votes([("r1", "A", "イワイ"), ("r2", "A", "イワイ"), ("r3", "A", "イワイ"),
                       ("r1", "B", "イウイ"), ("r2", "B", "イウイ")]), "uma_mei")
    assert d.status == "unresolved"


def test_decide_closed_vocab():
    v = [Vote("鹿北", "r1", "A", "鹿北", "鹿北"), Vote("鹿北", "r2", "B", "鹿北", "鹿北")]
    assert decide(v, "keiro").status == "unresolved"


def test_taikou_is_per_season():
    # 体高は成長で変わるので、巻をまたいで多数決しない（行ごとに決める）
    common = dict(uma_mei="イワイ", haha_uma="内洋、初音", chichi_uma="サラ、イボア",
                  sei="牡", keiro="鹿", nenrei="五")
    a = _row("v6:1", "v6", 6, 13, taikou={"A": "一、五六", "B": "一、五六"}, **common)
    b = _row("v7:1", "v7", 7, 14, taikou={"A": "一、五八", "B": "一、五八"},
             **{**common, "nenrei": "六"})
    c = _row("v8:1", "v8", 7, 15, taikou={"A": "一、五八", "B": "一、五八"},
             **{**common, "nenrei": "六"})
    rows = [a, b, c]
    lk = link_rows(rows)
    res = resolve_all(rows, lk.horse_of, {"A", "B"})
    assert res.row[("v6:1", "taikou")].value == "一、五六"
    assert res.row[("v6:1", "taikou")].status == "single"
    assert res.row[("v7:1", "taikou")].value == "一、五八"


def test_row_disagreeing_with_horse_keeps_its_own_reading():
    # イワヲの登録区分: 6秋は「六秋札呼」（誤植の疑い）、7春・7秋は「七秋札抽」。
    # 馬の値は多数決で「七秋札抽」。6秋の行は上書きせず、その行の読みのまま確認に回す。
    common = dict(uma_mei="イワヲ", haha_uma="内洋、初音", chichi_uma="サラ、イボア",
                  sei="牡", keiro="鹿")
    a = _row("v6:1", "v6", 6, 13, nenrei="二", kubun_touroku="六秋札呼", **common)
    b = _row("v7:1", "v7", 7, 14, nenrei="三", kubun_touroku="七秋札抽", **common)
    c = _row("v8:1", "v8", 7, 15, nenrei="三", kubun_touroku="七秋札抽", **common)
    rows = [a, b, c]
    lk = link_rows(rows)
    assert len(set(lk.horse_of.values())) == 1
    res = resolve_all(rows, lk.horse_of, {"B"})
    hid = lk.horse_of["v6:1"]
    assert res.horse[(hid, "kubun_touroku")].value == "七秋札抽"
    assert res.horse[(hid, "kubun_touroku")].status == "confirmed"
    d6 = res.row[("v6:1", "kubun_touroku")]
    assert d6.value == "六秋札呼" and d6.status == "unresolved"
    assert d6.detail.startswith("巻の間で食い違い")
    assert res.row[("v7:1", "kubun_touroku")].value == "七秋札抽"
    # 行の読みの1つが馬の値と一致するなら、その行も馬の値でよい（片方の読み手の誤読）
    a2 = _row("v6:1", "v6", 6, 13, nenrei="二",
              kubun_touroku={"A": "七秋札抽", "B": "六秋札呼"}, **common)
    res2 = resolve_all([a2, b, c], lk.horse_of, {"A", "B"})
    assert res2.row[("v6:1", "kubun_touroku")].value == "七秋札抽"
    assert res2.row[("v6:1", "kubun_touroku")].status != "unresolved"


def test_age_resolved_via_birth_year():
    # 年齢の誤読（六→八）があっても、他の手がかりが揃えば同じ馬にまとまり、
    # 年齢は生年の多数から引き直される
    common = dict(uma_mei="イワイ", haha_uma="内洋、初音", chichi_uma="サラ、イボア",
                  sei="牡", keiro="鹿")
    a = _row("v6:1", "v6", 6, 13, nenrei="五", **common)
    b = _row("v7:1", "v7", 7, 14, nenrei="六", **common)
    c = _row("v8:1", "v8", 7, 15, nenrei="八", **common)  # 誤読
    rows = [a, b, c]
    lk = link_rows(rows)
    assert len(set(lk.horse_of.values())) == 1
    res = resolve_all(rows, lk.horse_of, {"B"})
    assert res.row[("v6:1", "nenrei")].value == "五"
    assert res.row[("v8:1", "nenrei")].value == "六"    # 生年から引き直す
    assert res.row[("v8:1", "nenrei")].status == "confirmed"


def _synthetic_columns(n_cols, n_rules, extra_cols=0, h=1200, w=90):
    """罫線を持つ列 n_cols 本＋罫線の無い余白列 extra_cols 本（末尾）。"""
    ys = np.linspace(100, h - 100, n_rules).astype(int)
    cols = []
    for _ in range(n_cols):
        img = np.full((h, w, 3), 255, np.uint8)
        for y in ys:
            img[y - 1:y + 2, :] = 0
        cols.append(img)
    for _ in range(extra_cols):
        img = np.full((h, w, 3), 255, np.uint8)
        img[300:340, 20:70] = 0     # 大きな見出し文字のような塊
        cols.append(img)
    return cols


def test_select_table_columns_drops_margin_columns():
    cols = _synthetic_columns(6, 14, extra_cols=2)
    keep = segment.select_table_columns(cols, n_cells=13)
    assert keep == list(range(6))


def test_lattice_extends_to_wrapped_edge_column():
    # 端の列が折り返しで格子から +11px ずれていても落とさない（画像の内側なら）
    pitch = 85.0
    cands = [100 + pitch * i for i in range(12)] + [100 + pitch * 12 + 11]
    out = segment._lattice_centers(cands, img_width=1800)
    assert len(out) == 13
    # 画像の端際（ノイズの出る位置）なら延長しない
    cands2 = [30.0] + [100 + pitch * i for i in range(1, 13)]
    out2 = segment._lattice_centers(cands2, img_width=1800)
    assert len(out2) == 12


def test_reader_b_dash_cleanup():
    from src.reader_ndl import clean_dashes as c
    # 名前: 行頭の罫線「一」を落とす。末尾の「一」は本物として残す（追加学習したモデルは
    # 末尾に罫線の「一」を読まない。ギドラン四一・第二世ピルートノ一・鵯一）
    assert c("サラ、フリーボー／一ン", "chichi_uma") == "サラ、フリーボー／ン"
    assert c("サラ、パーナムビ／一ユコー一", "chichi_uma") == "サラ、パーナムビ／ユコー一"
    assert c("ギド、ギドラン四一／ノ三", "haha_no_fubo") == "ギド、ギドラン四一／ノ三"
    assert c("内サラ、第二世ピ／ルートノ一", "haha_uma") == "内サラ、第二世ピ／ルートノ一"
    assert c("内サラ、第二十一／インタグリオー", "chichi_uma") == "内サラ、第二十一／インタグリオー"
    assert c("内アア、第八一ブ／ラマンテー", "chichi_uma") == "内アア、第八一ブ／ラマンテー"
    assert c("サラ、ダルゲチー／トロ雑、一三八一", "haha_no_fubo") == "サラ、ダルゲチー／トロ雑、一三八一"
    # 年齢: 位取りの「一〇」は残す
    assert c("八一", "nenrei") == "八" and c("一五一", "nenrei") == "五"
    assert c("一〇", "nenrei") == "一〇"
    # 特徴: 脚の白「一白」は行の境目で割れていても1つ残す
    assert c("流星、珠目上、左一／一二白一", "tokuchou") == "流星、珠目上、左／二白"
    assert c("星、鼻白、左後一／一白一", "tokuchou") == "星、鼻白、左後一／白"
    assert c("一流星、珠目上", "tokuchou") == "流星、珠目上"
    assert c("星、珠目正、右前一後三白", "tokuchou") == "星、珠目正、右前後三白"
    # 体高・勝利度数・登録区分の「一」は本物
    assert c("一、六一", "taikou") == "一、六一"
    assert c("一春／日呼", "kubun_touroku") == "一春／日呼"
    for v, f in [("流星、珠目上、左一／一二白一", "tokuchou"), ("八一", "nenrei")]:
        assert c(c(v, f), f) == c(v, f)     # 冪等（--repost を何度掛けてもよい）


def test_age_positional_ten():
    assert kansuji_to_int("一〇") == 10
    assert int_to_kansuji(10) == "一〇"
    assert split_keiro_sei_nenrei("鹿牡一〇")["nenrei"] == "一〇"


def _pattern_columns(heights, top=150, n_cols=8, h=2545, w=90, faint=(), extra=(),
                     tilt=1.0):
    """型どおりの罫線を引いた合成列。faint の罫線は引かない（薄くて検出できない線）、
    extra は型に無い偽の線（飾り罫・下端際の影）。列ごとに tilt px ずつ下がる（湾曲）。"""
    q = np.concatenate([[0], np.cumsum(heights)]) + top
    cols = []
    for c in range(n_cols):
        img = np.full((h, w, 3), 255, np.uint8)
        for j, y in enumerate(q):
            if j in faint:
                continue
            y = int(y + c * tilt)
            img[y - 1:y + 2, :] = 0
        for y in extra:
            img[int(y) - 1:int(y) + 2, :] = 0
        cols.append(img)
    return cols, q


def test_pattern_grid_ignores_spurious_and_fills_faint():
    heights = [498, 62, 60, 62, 118, 61, 118, 248, 62, 230, 230, 192, 330]
    # 昭和7春の壊れ方: 下端際の偽線（下端から30px）と飾り罫（上端）、薄い罫線2本
    cols, q = _pattern_columns(heights, faint=(4, 9), extra=(32, 2515))
    info = {}
    grid = segment.build_row_grid_pattern(cols, heights, header_band_frac=(0.14, 0.22),
                                          info=info)
    for c, g in enumerate(grid):
        assert len(g) == len(heights) + 1
        assert max(abs(a - (b + c)) for a, b in zip(g, q)) <= 3
    assert info["missing"] == [4, 9]


def test_pattern_grid_stops_when_template_does_not_fit():
    heights = [498, 62, 60, 62, 118, 61, 118, 248, 62, 230, 230, 192, 330]
    other = [520, 65, 65, 65, 54, 54, 66, 125, 263, 95, 244, 245, 203]   # 別の巻の表
    cols, _ = _pattern_columns(other)
    try:
        segment.build_row_grid_pattern(cols, heights, header_band_frac=(0.14, 0.22))
    except ValueError as e:
        assert "当てはまりません" in str(e)
    else:
        raise AssertionError("型が合わないのに止まらなかった")


def test_volumes_have_row_heights():
    for vol in load_volumes().values():
        assert vol.row_heights and len(vol.row_heights) == len(cell_layout(vol))


def test_tie_placeholder_prefers_b_for_pedigree_and_a_otherwise():
    """A・Bが1票ずつで決まらないとき、仮置きは血統名なら B、それ以外は A（印は付いたまま）。"""
    from src.entity.resolve import Vote, decide
    votes = [Vote("x", "r1", "A", "x", "x"), Vote("y", "r1", "B", "y", "y")]
    d = decide(votes, "haha_no_fubo")
    assert d.status == "unresolved" and d.norm == "y"
    d = decide(list(reversed(votes)), "uma_mei")
    assert d.status == "unresolved" and d.norm == "x"


def test_line_detector_assigns_boxes_to_cells_right_to_left():
    """行検出の箱を、横に並べた帯から各セル（右→左の列順）に戻す。二重の箱は落とす。"""
    import numpy as np
    from src.reader_ndl import LineDetector, detected_lines

    cells = [np.full((100, 50, 3), 255, np.uint8) for _ in range(3)]   # 列0=右端
    # 帯は [列2 | 列1 | 列0]（右の列が右）。列0の箱は x=100..150 の範囲に来る
    fake = [
        {"class_name": "line_main", "box": [130, 10, 140, 90], "confidence": 0.9},  # 列0・右の行
        {"class_name": "line_main", "box": [110, 20, 120, 80], "confidence": 0.8},  # 列0・左の行
        {"class_name": "line_main", "box": [111, 21, 121, 81], "confidence": 0.5},  # 二重の箱
        {"class_name": "line_main", "box": [10, 5, 20, 95], "confidence": 0.7},     # 列2
        {"class_name": "block_table", "box": [0, 0, 150, 100], "confidence": 0.9},  # 行でない
        {"class_name": "line_main", "box": [96, 5, 108, 95], "confidence": 0.9},    # 列0と列1の境目
    ]
    det = LineDetector.__new__(LineDetector)
    det.det = type("D", (), {"detect": lambda self, img: fake})()
    boxes = det.cell_boxes(cells)
    assert boxes[0] == [(30, 10, 40, 90), (10, 20, 20, 80)]
    assert boxes[1] == []
    assert boxes[2] == [(10, 5, 20, 95)]
    lines = detected_lines(cells[0], boxes[0])
    assert [ln.shape[:2] for ln in lines] == [(84, 12), (64, 12)]


def test_pilot_gt_uses_only_reviewed_fields(tmp_path):
    """6秋以外の巻の正解データは、人が確かめた10項目だけを正解として取り込む
    （CSV の他の欄は読み手Aの下書きのまま）。"""
    from src.entity import db as dbm
    from src.entity.pipeline import ingest
    from src.volumes import Volume
    vol = Volume("s07s", "t", "1", 1932, "春", 1, (121, 121), (0.1, 0.2), "x")
    out = tmp_path / "out"
    (out / "A").mkdir(parents=True)
    (tmp_path / "samples" / "pilot").mkdir(parents=True)
    head = "column_index,uma_mei,tokuchou\n"
    (out / "A" / "s07s_0121_right.csv").write_text(head + "0,イロハ,星\n", encoding="utf-8")
    (tmp_path / "samples" / "pilot" / "s07s_0121_right_manual.csv").write_text(
        head + "0,イロハ,星\n", encoding="utf-8")
    con = dbm.connect(tmp_path / "t.sqlite")
    ingest(con, out, {"s07s": vol}, tmp_path / "samples")
    got = {r["field"] for r in con.execute("SELECT field FROM observations WHERE reader='GT'")}
    assert got == {"uma_mei"}


def test_row_stages_ledger_picks_the_reading_humans_confirmed():
    from src.entity import evaluate as ev
    from src.entity.ledger import Ledger

    def row(rid, vid, a, b):
        r = RowInfo(rid, vid, 1932, 1)
        r.reads["sanchi"] = {"A": a, "B": b}
        return r
    r1 = row("v1:1:right:0", "v1", "鹿児島始良村", "鹿児島姶良村")   # 食い違い
    r2 = row("v1:1:right:1", "v1", "日高静内村", "日高静内村")       # 一致
    r3 = row("v1:1:right:2", "v1", "十勝芽室村", "十勝茅室村")       # どちらも台帳に無い
    horse_of = {r.row_id: r.row_id for r in (r1, r2, r3)}
    led = Ledger()
    led.add("sanchi", "鹿児島姶良村")
    led.add("chichi_uma", "鹿児島始良村")     # 系統が違う値は効かない
    cells = ev.row_stages([r1, r2, r3], horse_of, ["sanchi"], led)
    assert (cells[(r1.row_id, "sanchi")].stage, cells[(r1.row_id, "sanchi")].value) == ("台帳", "鹿児島姶良村")
    assert cells[(r2.row_id, "sanchi")].stage == "確定"
    assert (cells[(r3.row_id, "sanchi")].stage, cells[(r3.row_id, "sanchi")].value) == ("要確認", "十勝芽室村")
    # 両方の読みが台帳にあるときは決めない
    led.add("sanchi", "鹿児島始良村")
    assert ev.row_stages([r1], {r1.row_id: "h"}, ["sanchi"], led)[(r1.row_id, "sanchi")].stage == "要確認"


def test_row_stages_cross_volume_and_age():
    from src.entity import evaluate as ev
    a = RowInfo("v1:1:right:0", "v1", 1931, 2)
    b = RowInfo("v2:1:right:0", "v2", 1932, 1)
    a.reads = {"uma_mei": {"A": "イブ", "B": "イヅ"}, "nenrei": {"A": "三", "B": "三"}}
    b.reads = {"uma_mei": {"A": "イヅ", "B": "イヅ"}, "nenrei": {"A": "四", "B": "四"}}
    cells = ev.row_stages([a, b], {a.row_id: "h", b.row_id: "h"}, ["uma_mei", "nenrei"])
    assert (cells[(a.row_id, "uma_mei")].stage, cells[(a.row_id, "uma_mei")].value) == ("裏付け", "イヅ")
    assert cells[(a.row_id, "nenrei")].stage == "確定"     # 年齢は他巻と照らさない
    gt = {(a.row_id, "uma_mei"): "イヅ", (b.row_id, "uma_mei"): "イヅ"}
    t = ev.stage_table(cells, gt)
    assert t["v1"]["裏付け"] == 1 and t["v1"]["err"] == 0


def test_ledger_picks_blood_cell_by_entry_names():
    from src.entity.ledger import Ledger
    led = Ledger()
    led.add("chichi_uma", norm("サラ、ガロン", "chichi_uma"), "サラ、ガロン")       # 種牡馬
    led.add("haha_uma", norm("内洋、第二綾波", "haha_uma"), "内洋、第二綾波")       # 繁殖牝馬
    a = "サラ、ガロン／内洋、第二綾波"
    b = "サラ、ガロン／内洋、第二駿波"
    reads = {"A": norm(a, "haha_no_fubo"), "B": norm(b, "haha_no_fubo")}
    got = led.pick_raw("haha_no_fubo", reads, {"A": a, "B": b})
    assert got == (norm(a, "haha_no_fubo"), a)
    # 名前が台帳に無い組み合わせは決めない
    c = "サラ、ガロソ／内洋、第二駿波"
    assert led.pick_raw("haha_no_fubo", {"A": norm(c, "haha_no_fubo"), "B": reads["B"]},
                        {"A": c, "B": b}) is None
    # 種類が食い違えば、名前が台帳にあっても決めない
    d = "米サラ、ガロン／内洋、第二綾波"
    assert led.pick_raw("haha_no_fubo", {"A": norm(d, "haha_no_fubo"), "B": reads["B"]},
                        {"A": d, "B": b}) is None


def test_flag_kind_keeps_only_dakuten_long_vowel_and_we():
    from src.entity.crossvol import flag_kind
    assert flag_kind("イツ", "イヅ")                 # 濁点
    assert flag_kind("プルダイン", "ブルダイン")     # 半濁点・濁点
    assert flag_kind("キングスタ", "キングスター")   # 長音
    assert flag_kind("スクヱーア", "スクエーア")     # ヱ・ヰ
    assert not flag_kind("大瀧", "大龍")             # 別の字（巻ごとの印刷の違い）
    assert not flag_kind("本庄村", "本城村")
    assert not flag_kind("イヅ", "イヅ")


def test_row_stages_conflict_flag_only_for_fragile_marks():
    from src.entity import evaluate as ev
    a = RowInfo("v1:1:right:0", "v1", 1931, 2)
    b = RowInfo("v2:1:right:0", "v2", 1932, 1)
    a.reads = {"uma_mei": {"A": "イツ", "B": "イツ"}, "sanchi": {"A": "本庄村", "B": "本庄村"}}
    b.reads = {"uma_mei": {"A": "イヅ", "B": "イヅ"}, "sanchi": {"A": "本城村", "B": "本城村"}}
    cells = ev.row_stages([a, b], {a.row_id: "h", b.row_id: "h"}, ["uma_mei", "sanchi"])
    assert cells[(a.row_id, "uma_mei")].stage == "要確認"   # 濁点の差は A=B でも印を残す
    assert cells[(a.row_id, "sanchi")].stage == "確定"      # 別の字は巻ごとの印刷の違い


def test_fill_unknown_conditions():
    from src.entity.crossvol import fill_unknown
    # [不明] の箇所だけを埋める（「／」の位置は target のまま、旧字体は無視して照合）
    assert fill_unknown("濠洋、[不明]／濠洋、フアーストキ／ングメーア",
                        ["濠洋、ブルダイン／濠洋、フアーストキングメーア"]) == \
        "濠洋、ブルダイン／濠洋、フアーストキ／ングメーア"
    assert fill_unknown("サラ雜、[不明]花", ["サラ雑、櫻花"]) == "サラ雜、櫻花"
    # [不明] の外が1字でも違えば補わない（長音・種類を持ち込まない）
    assert fill_unknown("イチフ[不明]", ["イチフジー"]) == "イチフジー"
    assert fill_unknown("イチフ[不明]ー", ["イチフジ"]) is None
    assert fill_unknown("内洋、[不明]", ["サラ、ガロン"]) is None
    # まるごと [不明] は補わない
    assert fill_unknown("[不明]", ["イヅ"]) is None
    assert fill_unknown("[不明]／[不明]", ["イヅ"]) is None
    # 元が複数なら埋め方が一致すること・元に [不明] があれば補わない
    assert fill_unknown("イ[不明]ル", ["イクル", "イクル"]) == "イクル"
    assert fill_unknown("イ[不明]ル", ["イクル", "イボル"]) is None
    assert fill_unknown("イ[不明]ル", ["イ[不明]ル"]) is None
    # 埋め方が一通りに決まらなければ補わない
    assert fill_unknown("イ[不明]ア[不明]", ["イアアアア"]) is None


def test_row_stages_fills_unknown_from_other_volume():
    from src.entity import evaluate as ev
    from src.entity.ledger import Ledger
    a = RowInfo("v1:1:right:0", "v1", 1931, 2)
    b = RowInfo("v2:1:right:0", "v2", 1932, 1)
    a.reads = {"uma_mei": {"A": "イチフ[不明]", "B": "イチフ[不明]"}}
    a.raws = {"uma_mei": {"A": "イチフ[不明]", "B": "イチフ[不明]"}}
    b.reads = {"uma_mei": {"A": "イチフヂ", "B": "イチフジ"}}
    b.raws = {"uma_mei": {"A": "イチフヂ", "B": "イチフジ"}}
    ho = {a.row_id: "h", b.row_id: "h"}
    # 元が無い（b は A・B が食い違い、台帳にも無い）なら補わない
    assert ev.row_stages([a, b], ho, ["uma_mei"])[(a.row_id, "uma_mei")].stage != "他巻で補完"
    led = Ledger()
    led.cells[(b.row_id, "uma_mei")] = "イチフジ"     # 人が確かめた値
    c = ev.row_stages([a, b], ho, ["uma_mei"], led)[(a.row_id, "uma_mei")]
    assert (c.stage, c.raw) == ("他巻で補完", "イチフジ")


def test_prepare_truth_uses_errata_and_drops_estimates():
    from src.entity import evaluate as ev
    r1, r2 = "v1:1:right:0", "v2:1:right:0"
    gt_raw = {(r1, "haha_uma"): "濠洋、プルダイン", (r2, "haha_uma"): "濠洋、ブルダイン",
              (r1, "uma_mei"): "イチフ[不明]", (r2, "uma_mei"): "イチフジ"}
    gt = {k: norm(v, k[1]) for k, v in gt_raw.items()}
    errata = {(r1, "haha_uma"): {"kind": "推定", "corrected": ""}}
    t = ev.prepare_truth(gt, gt_raw, {r1: "h", r2: "h"}, errata)
    assert (r1, "haha_uma") not in t.score and (r1, "uma_mei") not in t.score
    assert (r2, "uma_mei") in t.score
    assert t.led_raw[(r1, "uma_mei")] == "イチフジ"
    assert [x[:2] for x in t.filled] == [(r1, "uma_mei")]
    errata = {(r1, "haha_uma"): {"kind": "誤字", "corrected": "濠洋、ブルダイン"}}
    t = ev.prepare_truth(gt, gt_raw, {r1: "h", r2: "h"}, errata)
    assert t.score[(r1, "haha_uma")] == gt[(r1, "haha_uma")]       # 評価は原本どおりの値
    assert t.led_raw[(r1, "haha_uma")] == "濠洋、ブルダイン"        # 台帳は正しい値


def test_prefer_b_marks():
    from src.entity.crossvol import prefer_b_marks
    assert prefer_b_marks("イツ", "イヅ")                         # A が濁点を落とした
    assert prefer_b_marks("スクエーア", "スクヱーア")
    assert prefer_b_marks("トリキ", "トリヰ")
    assert prefer_b_marks("イチチク", "イチヂク")
    assert not prefer_b_marks("イダテン", "イタテン")           # A にだけ濁点（どちらとも言えない）
    assert not prefer_b_marks("パーナム", "バーナム")           # 半濁点と濁点の取り違え
    assert not prefer_b_marks("イツ", "イヅミ")                 # 長さが違う
    assert not prefer_b_marks("イツカ", "イヅキ")               # 1つでも他の差があれば選ばない
    assert prefer_b_marks("イツカ", "イヅカ")


def test_row_stages_reader_quirk_and_ledger_fragile_flag():
    from src.entity import evaluate as ev
    from src.entity.ledger import Ledger
    a = RowInfo("v1:1:right:0", "v1", 1931, 2)
    a.reads = {"uma_mei": {"A": "イツ", "B": "イヅ"}}
    a.raws = {"uma_mei": {"A": "イツ", "B": "イヅ"}}
    c = ev.row_stages([a], {a.row_id: "h"}, ["uma_mei"])[(a.row_id, "uma_mei")]
    assert (c.stage, c.raw) == ("読み手の癖", "イヅ")
    # A・B がそろって濁点を落としても、台帳の値と濁点だけ違えば要確認
    b = RowInfo("v2:1:right:0", "v2", 1932, 1)
    b.reads = {"uma_mei": {"A": "イマツ", "B": "イマツ"}}
    led = Ledger()
    led.add("uma_mei", "イマヅ")
    assert ev.row_stages([b], {b.row_id: "h"}, ["uma_mei"], led)[(b.row_id, "uma_mei")].stage == "要確認"
    led.add("uma_mei", "イマツ")      # 台帳にあれば印は付けない
    assert ev.row_stages([b], {b.row_id: "h"}, ["uma_mei"], led)[(b.row_id, "uma_mei")].stage == "確定"


def test_copy_volume_maps_koma_and_is_left_out_by_default():
    from src.volumes import load_volumes
    assert "s12k" not in load_volumes()            # 3巻実証の判定・評価には入れない
    k = load_volumes(include_copies=True)["s12k"]
    assert k.copy_of == "s12s" and k.personal
    assert k.orig_koma(324) == 155 and k.orig_koma(328) == 151   # 逆順に並ぶ所蔵
    assert load_volumes()["s12s"].orig_koma(151) == 151


def test_split_spread_gutter_finds_dark_band():
    import numpy as np
    from src.segment import split_spread_gutter
    img = np.full((100, 200, 3), 230, np.uint8)
    img[:, 108:112] = 40                          # 綴じ目（中央から右へずれている）
    right, left = split_spread_gutter(img)
    assert left.shape[1] in range(108, 112) and right.shape[1] + left.shape[1] == 200


def test_glyph_scale_lowers_narrow_line_ink_only_for_name_fields():
    """字が小さい所蔵（glyph_scale<1）では、名前の欄の「ー」の行を拾う閾値と箱の外の残りの閾値だけ下げる。"""
    from src.volumes import NARROW_LINE_MIN_INK, cell_layout, load_volumes
    vols = load_volumes(include_copies=True)
    by_key = {c["keys"][0]: c for c in cell_layout(vols["s12k"]) if len(c["keys"]) == 1}
    assert by_key["haha_uma"]["min_ink"] < NARROW_LINE_MIN_INK
    assert by_key["shurui"]["min_ink"] == NARROW_LINE_MIN_INK
    assert by_key["haha_no_fubo"]["min_ink"] == NARROW_LINE_MIN_INK
    assert by_key["haha_no_fubo"]["residual_min_ink"] < NARROW_LINE_MIN_INK
    for c in cell_layout(vols["s12s"]):      # 元の巻は変わらない
        assert c["min_ink"] == c["residual_min_ink"] == NARROW_LINE_MIN_INK


def _bar_cell(xs, w=200, h=120):
    """白地に縦の棒（行のかわり）を描いたセル。xs は (x0, x1, y0, y1) の並び。"""
    import numpy as np
    img = np.full((h, w, 3), 255, np.uint8)
    for x0, x1, y0, y1 in xs:
        img[y0:y1, x0:x1] = 0
    return img


def test_left_overflow_extends_own_last_line():
    """自分の行が窓の左端（x=edge）をまたいで続くときだけ広げる。"""
    from src.segment import left_overflow_x
    edge, pitch = 40, 90.0
    # 自分の行が4本、最後の行（左端）が窓の端をまたいでいる。左隣の列の字は 25px 先
    cell = _bar_cell([(130, 150, 15, 105), (105, 127, 15, 105), (80, 102, 15, 105),
                      (30, 52, 15, 105), (55, 77, 15, 105), (0, 5, 15, 105)])
    assert left_overflow_x(cell, edge, pitch) == 28
    # 窓の端にかかっているのは左隣の列の字（自分の字まで広い空白）: 広げない
    cell = _bar_cell([(130, 150, 15, 105), (105, 127, 15, 105), (25, 45, 15, 105),
                      (0, 20, 15, 105)])
    assert left_overflow_x(cell, edge, pitch) == edge
    # 名前の折り返しの1字（「ン」）: 自分の字まで7px、左隣の字まで9px → 自分の行
    cell = _bar_cell([(52, 150, 15, 105), (30, 45, 40, 60), (0, 21, 15, 105)])
    assert left_overflow_x(cell, edge, pitch) == 28
    # 窓の端の塊が左隣の字と隙間なくつながっていて遠くまで続く: 広げない
    cell = _bar_cell([(80, 150, 15, 105), (5, 75, 15, 105)])
    assert left_overflow_x(cell, edge, pitch) == edge


def test_reader_dir_prefers_reads_and_falls_back_to_output(tmp_path):
    from src.entity.pipeline import reader_dir
    assert reader_dir(tmp_path, "B_x") == tmp_path / "reads" / "pilot" / "B_x"   # 新しく書く先
    (tmp_path / "output" / "pilot" / "B_x").mkdir(parents=True)
    assert reader_dir(tmp_path, "B_x") == tmp_path / "output" / "pilot" / "B_x"  # 前の置き場所
    (tmp_path / "reads" / "pilot" / "B_x").mkdir(parents=True)
    assert reader_dir(tmp_path, "B_x") == tmp_path / "reads" / "pilot" / "B_x"


def test_candidate_pairs_match_brute_force():
    import random
    from src.entity.link import RowInfo, candidate_pairs, levenshtein
    random.seed(1)
    kana = "アイウエオカキクケコサシスセソ"
    rows = []
    for i in range(120):
        n = "".join(random.choice(kana) for _ in range(random.randint(2, 6)))
        r = RowInfo(f"v{i % 3}:1:right:{i}", f"v{i % 3}", 6, i % 3)
        r.reads = {"uma_mei": {"A": n}}
        rows.append(r)
    got = candidate_pairs(rows)
    want = {(a, b) for a in range(len(rows)) for b in range(a + 1, len(rows))
            if rows[a].vid != rows[b].vid
            and levenshtein(rows[a].reads["uma_mei"]["A"], rows[b].reads["uma_mei"]["A"]) <= 2}
    assert want <= got


def test_volume_readers_choose_folder(tmp_path):
    import dataclasses
    from src.entity import db as dbm
    from src.entity.pipeline import ingest
    from src.volumes import load_volumes
    vol = dataclasses.replace(load_volumes()["s07s"], koma=(121, 121),
                              reader_dirs=(("B", "B_new"),))
    out = tmp_path / "reads"
    for d in ("B", "B_new", "B_named"):
        (out / d).mkdir(parents=True)
        (out / d / "s07s_0121_right.csv").write_text(
            f"column_index,uma_mei\n0,{d}\n", encoding="utf-8")
    con = dbm.connect(tmp_path / "x.sqlite")
    dbm.reset_derived(con)
    rows = ingest(con, out, {"s07s": vol}, tmp_path / "samples")
    assert rows[0].raws["uma_mei"]["B"] == "B_new"          # 巻の readers
    con = dbm.connect(tmp_path / "y.sqlite")
    dbm.reset_derived(con)
    rows = ingest(con, out, {"s07s": vol}, tmp_path / "samples", {"B": "B,s07s=B_named"})
    assert rows[0].raws["uma_mei"]["B"] == "B_named"        # --b での名指しが先

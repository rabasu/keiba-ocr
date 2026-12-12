"""
segment.py の単体テスト。

実データ（スキャン画像）を使わず、既知のピッチで矩形（文字の代わり）を
描いた合成画像を使ってピッチ検出・列切り出しのロジックを検証する。
"""

import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import segment  # noqa: E402


def make_synthetic_page(n_cols: int = 8, pitch: int = 94, height: int = 1200,
                         glyph_width: int = 30, drift: int = 0) -> np.ndarray:
    """
    見出し行に相当する部分に、既知のピッチで矩形（文字の代わり）を描いた
    合成ページ画像を作る。drift > 0 の場合、下に行くほど左にずれる
    （ページ湾曲の簡易シミュレーション）。
    """
    width = int(pitch * n_cols + 100)
    img = np.full((height, width, 3), 255, dtype=np.uint8)

    header_y0, header_y1 = int(height * 0.10), int(height * 0.14)

    for i in range(n_cols):
        cx = 60 + i * pitch
        x0, x1 = int(cx - glyph_width / 2), int(cx + glyph_width / 2)
        cv2.rectangle(img, (x0, header_y0), (x1, header_y1), (0, 0, 0), -1)

        # measure_center_path() の測定帯（segment.PATH_BANDS）にインクを
        # 置く。湾曲は非線形（下ほど加速）なので、上=0 / 中=drift の1/3 /
        # 下=drift の左ずれを与える。
        shifts = (0, drift // 3, drift)
        for (y0f, y1f), s in zip(segment.PATH_BANDS, shifts):
            cv2.rectangle(img, (x0 - s, int(height * y0f)),
                          (x1 - s, int(height * y1f)), (0, 0, 0), -1)

    return img


def test_find_glyph_centers_matches_known_pitch():
    pitch = 94
    n_cols = 8
    img = make_synthetic_page(n_cols=n_cols, pitch=pitch)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = segment.binarize(gray)
    h = binary.shape[0]
    header_band = binary[int(h * 0.10):int(h * 0.14), :]

    centers = segment.find_glyph_centers(header_band)
    assert len(centers) == n_cols

    estimated_pitch = segment.estimate_pitch(centers)
    assert abs(estimated_pitch - pitch) < 2.0


def test_build_column_bounds_count():
    img = make_synthetic_page(n_cols=6, pitch=94)
    bounds = segment.build_column_bounds(img)
    assert len(bounds) == 6


def test_crop_column_dewarped_handles_drift():
    drift = 15
    img = make_synthetic_page(n_cols=6, pitch=94, drift=drift)
    bounds = segment.build_column_bounds(img)

    # ドリフトを与えた合成画像なので、少なくとも1列は drift_px が
    # 有意に検出されているはず（符号・大きさの厳密一致は求めない）
    assert any(abs(b.drift_px) > 3 for b in bounds)

    cropped = segment.crop_column_dewarped(img, bounds[0])
    assert cropped.shape[0] == img.shape[0]
    assert cropped.shape[1] == int(bounds[0].half_width * 2)

    # 非線形（2次リマップ）補正後、各測定帯の本文が枠の中心に来ていること
    # （線形の台形補正では下帯が合わない。実データで下部セルの文字が
    # 枠外に切れた問題の回帰テスト）
    g = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    b = segment.binarize(g)
    h, w = b.shape
    for y0f, y1f in segment.PATH_BANDS:
        strip = b[int(h * y0f):int(h * y1f), :]
        dens = strip.sum(axis=0) / 255.0
        if dens.sum() < 100:
            continue
        xs = np.arange(len(dens))
        centroid = (xs * dens).sum() / dens.sum()
        assert abs(centroid - w / 2) < 4, (y0f, centroid, w / 2)


def test_crop_column_dewarped_linear_fallback():
    """path_offset の無い ColumnBounds は従来の台形補正で動くこと。"""
    img = make_synthetic_page(n_cols=6, pitch=94)
    b = segment.ColumnBounds(index=0, center_x=60.0, half_width=53.0,
                             drift_px=10.0)
    cropped = segment.crop_column_dewarped(img, b)
    assert cropped.shape == (img.shape[0], 106, 3)


def test_smooth_drifts_corrects_outlier():
    """
    実データ検証で見つかった不具合の回帰テスト:
    内容が薄い列で重心が不安定になり、明らかな外れ値（トレンドから
    大きく外れた値）が出ることがある。滑らかなトレンドからの外れ値は
    トレンド値で置き換えられるべき。
    """
    # なめらかに増加するはずのdriftの列に、1つだけ大きな外れ値を混ぜる
    raw = [6.0, 14.6, 19.1, 2.0, 33.8, 21.0, 14.9, 13.7, 7.4, -49.4, 22.0, 1.6]
    smoothed = segment._smooth_drifts(raw)

    # 外れ値だった箇所が、近傍の値と近い範囲に収まっていること
    assert abs(smoothed[9] - raw[8]) < 20
    assert abs(smoothed[9] - raw[9]) > 20  # 元の値からは大きく変わっている


def test_smooth_drifts_fills_none():
    """測定不能(None)だった列も、トレンドから補完されること。"""
    raw = [10.0, 12.0, None, 16.0, 18.0]
    smoothed = segment._smooth_drifts(raw)
    assert smoothed[2] is not None
    assert 12.0 < smoothed[2] < 16.0


def make_synthetic_column(rule_ys: list[int], height: int = 1200,
                           width: int = 100, thickness: int = 3) -> np.ndarray:
    """指定位置に水平罫線を引き、セル内に文字の代わりの小矩形を置いた列画像。"""
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    for y in rule_ys:
        cv2.rectangle(img, (0, y), (width, y + thickness), (0, 0, 0), -1)
    # 文字ノイズ: 各セル中央に小さい矩形（罫線と誤検出されないこと）
    for y0, y1 in zip(rule_ys[:-1], rule_ys[1:]):
        cy = (y0 + y1) // 2
        cv2.rectangle(img, (35, cy - 12), (65, cy + 12), (0, 0, 0), -1)
    return img


def test_find_row_rules_synthetic():
    rule_ys = [100, 300, 500, 700, 1100]
    img = make_synthetic_column(rule_ys)
    found = segment.find_row_rules(img)
    assert len(found) == len(rule_ys)
    for expected, actual in zip(rule_ys, found):
        assert abs(actual - expected) <= 3


def test_build_row_grid_fills_missing_and_drops_extra():
    """
    罫線が1本欠けた列・ノイズで1本多い列があっても、
    他の列とのロバストフィットでグリッドが復元されること。
    """
    rule_ys = [100, 300, 500, 700, 1100]
    n_cells = len(rule_ys) - 1

    cols = []
    for i in range(6):
        shifted = [y + i for y in rule_ys]  # 列ごとに1pxずつ線形シフト
        if i == 2:
            shifted = shifted[:3] + shifted[4:]  # 1本欠け
        img = make_synthetic_column(shifted)
        if i == 4:
            # セル中央にノイズの太い水平線（過剰検出のシミュレーション）
            cv2.rectangle(img, (0, 900), (100, 903), (0, 0, 0), -1)
        cols.append(img)

    grid = segment.build_row_grid(cols, n_cells)
    assert len(grid) == 6
    for i, rules in enumerate(grid):
        assert len(rules) == n_cells + 1
        for expected, actual in zip(rule_ys, rules):
            assert abs(actual - (expected + i)) <= 5, (i, rules)


def test_crop_cells():
    rule_ys = [100, 300, 500]
    img = make_synthetic_column(rule_ys)
    cells = segment.crop_cells(img, rule_ys)
    assert len(cells) == 2
    # padの分だけ罫線を含んで広めに切れている
    assert cells[0].shape[0] >= 200
    assert cells[1].shape[0] >= 200


def make_synthetic_cell(line_xs: list[tuple[int, int]], height: int = 150,
                         width: int = 104, with_rules: bool = True) -> np.ndarray:
    """
    縦書きの行を指定x範囲に描いたセル画像。
    ベタ塗りの大きな矩形は適応的二値化で輪郭しかインク化されないため、
    実際の文字に近い「小さいグリフの縦積み」で行を表現する。
    """
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    if with_rules:
        # セル上下の水平罫線と左右の縦罫線（実際のセル切り出しを模す）
        cv2.rectangle(img, (0, 0), (width, 3), (0, 0, 0), -1)
        cv2.rectangle(img, (0, height - 4), (width, height), (0, 0, 0), -1)
        cv2.rectangle(img, (0, 0), (2, height), (0, 0, 0), -1)
        cv2.rectangle(img, (width - 3, 0), (width, height), (0, 0, 0), -1)
    for x0, x1 in line_xs:
        for y in range(20, height - 20 - 10, 18):
            cv2.rectangle(img, (x0, y), (x1, y + 10), (0, 0, 0), -1)
    return img


def test_split_cell_lines_order_right_to_left():
    """2行のセルが右→左の順で切り出されること。罫線は行と誤認しないこと。

    行間ギャップは実データ同様に狭く（数px）する。大きく離れた帯は
    「隣列のはみ込み」とみなして除去される仕様のため。
    """
    # 右の行(x=40-70)は幅30、左の行(x=15-35)は幅20にして順序を判別できるようにする
    cell = make_synthetic_cell([(15, 35), (40, 70)])
    lines = segment.split_cell_lines(cell)
    assert len(lines) == 2
    right_line, left_line = lines
    # 右の行（幅30+pad）が先、左の行（幅20+pad）が後
    assert right_line.shape[1] > left_line.shape[1]


def test_split_cell_lines_drops_far_neighbor_band():
    """本文から大きく離れた帯（隣列の写り込み）は除去されること。"""
    cell = make_synthetic_cell([(10, 40), (75, 95)], width=104)
    lines = segment.split_cell_lines(cell)
    assert len(lines) == 1  # インク量の多い幅30の帯だけが残る


def test_split_cell_lines_single_and_empty():
    single = make_synthetic_cell([(35, 70)])
    assert len(segment.split_cell_lines(single)) == 1
    empty = make_synthetic_cell([])
    assert segment.split_cell_lines(empty) == []


def test_split_cell_lines_rescues_hanging_narrow_line():
    """ぶら下げの「ー」（幅3〜7pxの縦画）は、本文行があるセルでは
    独立した行として救済されること。実例: 「内洋、キングスター」の ー が
    min_width で捨てられ「キングスタ」と機械的に欠落していた。"""
    cell = make_synthetic_cell([(40, 70)])
    cv2.rectangle(cell, (24, 60), (27, 90), (0, 0, 0), -1)  # 幅4の縦画（ー）
    lines = segment.split_cell_lines(cell)
    assert len(lines) == 2  # 本文行 + ー
    assert lines[0].shape[1] > lines[1].shape[1]  # 読み順: 右の本文が先


def test_split_cell_lines_lone_narrow_stroke_stays_empty():
    """細い縦画しかないセル（體高の「―」=記載なし）は空のままであること。
    救済してしまうと「一」と誤読されるリスクだけがある。"""
    cell = make_synthetic_cell([])
    cv2.rectangle(cell, (50, 60), (53, 90), (0, 0, 0), -1)
    assert segment.split_cell_lines(cell) == []


def test_split_cell_lines_drops_edge_clipped_fragment():
    """セル端で切られた隣列のはみ込み片（端に接する狭い帯）は除去されること。

    空欄セルには本文が無いため、グループ選別（インク量最大のグループを
    残す方式）でははみ込みを落とせない。はみ込みだけのセルが空と判定
    されないと、OCRが "[不明]" や創作値を返す温床になる
    （実データ 右ページ col2 出馬倶楽部欄で確認）。
    """
    # 空欄セル + 右端に接する幅16の断片（縦罫線フィルタに掛からない幅）→ 空
    bleed_only = make_synthetic_cell([(88, 104)], width=104)
    assert segment.split_cell_lines(bleed_only) == []
    # 端に接していない本文行（幅30）は残る
    genuine = make_synthetic_cell([(35, 65)], width=104)
    assert len(segment.split_cell_lines(genuine)) == 1


# ---------------------------------------------------------------------------
# 罫線テンプレートの検証・修復（薄い最上段罫線。実例: koma114左 page09_left）
# ---------------------------------------------------------------------------

def _draw_faint_rule(img: np.ndarray, y: int, coverage: float = 0.25,
                     thickness: int = 3) -> None:
    """破線状の薄い水平罫線（行方向インク率 = coverage）を描く。"""
    w = img.shape[1]
    dash = max(2, int(20 * coverage))
    for x in range(0, w, 20):
        cv2.rectangle(img, (x, y), (min(x + dash, w), y + thickness),
                      (0, 0, 0), -1)


def _make_faint_top_page(n_cols: int = 6, spurious_in: int = 3):
    """
    最上段罫線が全列で薄く（通常閾値では検出不能）、一部の列に偽線が
    あるページ。偽線のある列が「本数一致」でテンプレート候補になり、
    1行ずれたグリッドを作る事故（page09_left）を再現する。
    戻り値: (列画像リスト, 本物の罫線y, n_cells, header_band_frac)
    """
    rule_ys = [100, 400, 500, 600, 700, 1100]
    cols = []
    for i in range(n_cols):
        img = make_synthetic_column([y + i for y in rule_ys[1:]])
        _draw_faint_rule(img, rule_ys[0] + i)
        if i < spurious_in:
            cv2.rectangle(img, (0, 1130 + i), (100, 1133 + i), (0, 0, 0), -1)
        cols.append(img)
    # 見出し帯 = 最上段罫線(100)と2本目(400)の間（1200px中の0.15〜0.25）
    return cols, rule_ys, len(rule_ys) - 1, (0.15, 0.25)


def test_build_row_grid_repairs_faint_top_rule():
    cols, rule_ys, n_cells, band = _make_faint_top_page()
    grid = segment.build_row_grid(cols, n_cells, header_band_frac=band)
    for i, rules in enumerate(grid):
        assert len(rules) == n_cells + 1
        # 最上段が救済され、偽線(1130)が落ちていること
        for expected, actual in zip(rule_ys, rules):
            assert abs(actual - (expected + i)) <= 6, (i, rules)


def test_build_row_grid_raises_when_top_rule_unrecoverable():
    """最上段罫線が痕跡すら無い場合は、ずれたグリッドを黙って返さず失敗する。"""
    cols, _, n_cells, band = _make_faint_top_page()
    for img in cols:
        img[:250] = 255  # 上部帯を完全に消す（救済も不可能にする）
    try:
        segment.build_row_grid(cols, n_cells, header_band_frac=band)
    except ValueError:
        pass
    else:
        raise AssertionError("ValueError が送出されるべき")


def test_build_row_grid_header_band_fast_path_unchanged():
    """通常ページでは header_band_frac を渡しても結果が従来と同一。"""
    rule_ys = [100, 300, 500, 700, 1100]
    n_cells = len(rule_ys) - 1
    cols = [make_synthetic_column([y + i for y in rule_ys]) for i in range(6)]
    without = segment.build_row_grid(cols, n_cells)
    with_band = segment.build_row_grid(cols, n_cells,
                                       header_band_frac=(0.125, 0.2))
    assert without == with_band


def test_find_glyph_centers_merges_wrapped_name_lines():
    """長い馬名は列内で2行に折り返される（実例 koma115右「イーストチエーン」）。
    改名・舊名の注記も同じく2行目として現れる。これらを別の列として
    数えると (a) 同じ馬を2度OCRする幻列になり、(b) 中心間隔の median で
    測る pitch が引き下げられて全列の切り出しが痩せる。
    実測（koma115右）: 列内の行間 2〜5px に対し列間 45〜64px。
    """
    band = np.zeros((60, 400), np.uint8)
    # 列1: 1行の馬名（中心 60）
    band[10:50, 45:75] = 255
    # 列2: 2行に折り返した馬名（30-60 と 63-93、隙間3px）→ 1列（中心 61.5+92）
    band[10:50, 137:167] = 255
    band[10:50, 170:200] = 255
    # 列3: 1行（中心 245）
    band[10:50, 230:260] = 255
    centers = segment.find_glyph_centers(band)
    assert len(centers) == 3, centers
    # 折り返した列の中心は2行全体の中点
    assert abs(centers[1] - 168.5) < 1.0, centers
    # 併合しなければ4列に割れ、pitch が狂うことの回帰確認
    unmerged = segment.find_glyph_centers(band, merge_gap_px=0)
    assert len(unmerged) == 4, unmerged
    assert segment.estimate_pitch(centers) > segment.estimate_pitch(unmerged)


def test_find_glyph_centers_keeps_separate_columns_apart():
    """列間の隙間（実測45px以上）は併合しないこと。"""
    band = np.zeros((60, 400), np.uint8)
    band[10:50, 45:75] = 255
    band[10:50, 120:150] = 255   # 隙間45px
    centers = segment.find_glyph_centers(band)
    assert len(centers) == 2, centers


def test_voting_columns_drops_margin_column():
    """罫線が異常に多い列（ページ端の余白・綴じ影）は投票から外すこと。

    経緯（page22_right）: 最左の余白列が35本の偽線を出し、その偽線が
    本物のクラスタ間の隙間を埋めて連鎖併合を起こした（15本あるべき
    クラスタが13本に潰れ、行グリッドの構築が例外で停止した）。
    多数決はクラスタの「個数」が変わる形の汚染には効かないので、
    投票前に落とす必要がある。
    """
    normal = [100, 200, 300, 400, 500]
    noisy = list(range(100, 520, 10))        # 42本 = expected(5) の2倍超
    raw = [normal, normal, normal, noisy]
    voting = segment._voting_columns(raw, expected=5)
    assert len(voting) == 3, voting
    assert noisy not in voting

    # 偽線を含めるとクラスタが連鎖併合で潰れることの確認（回帰の根拠）
    polluted = segment._cluster_rules(raw)
    clean = segment._cluster_rules(voting)
    assert len(clean) == 5, clean
    assert len(polluted) < 5, polluted


def test_voting_columns_keeps_all_when_every_column_is_noisy():
    """全列が閾値超なら判断材料が無いので、元の全列を返すこと。"""
    noisy = list(range(100, 520, 10))
    raw = [noisy, noisy, noisy]
    assert segment._voting_columns(raw, expected=5) == raw


def test_lattice_centers_drops_off_lattice_noise():
    """列は等ピッチの格子に乗る。格子から外れた候補（ページ端の綴じ影・
    外側余白のインク）は列ではないので落とすこと。

    実例（2026-07-16）: page20_right の x=9 と x=1572.5、page22_right の
    x=8、page18_right の x=15.5（左端の太い黒帯＝綴じ影。幅27pxで通常列と
    同じ太さがあり、幅では判別できなかった）。これらを列として切り出すと
    罫線を数十本出し、偽線が本物の罫線クラスタの隙間を埋める連鎖併合で
    行グリッドが壊れる（バッチ停止／グリッド1行ずれ）。
    """
    # 実測に合わせた値（page22_right: 最初の列 109.5・ピッチ 93.4 なので
    # 格子は 16.1 を予測するが、綴じ影は 8.0 にある＝8.1px 外れる）
    pitch = 93.4
    real = [109.5 + pitch * i for i in range(10)]
    cands = sorted([8.0] + real + [real[-1] + 250.0])
    out = segment._lattice_centers(cands)
    assert len(out) == 10, out
    for a, b in zip(out, real):
        assert abs(a - b) < 1.5, (out, real)


def test_lattice_centers_recovers_faint_column():
    """かすれて検出できなかった列を格子から復元すること。

    実例: page25_left の x=575（※印付きの馬名が見出し帯で 13px + 15px に
    割れ、どちらも min_region_width 未満で消えた）。格子の間隔が 186px
    （=93×2）になることで欠落が分かる。
    """
    pitch = 93.0
    real = [100.0 + pitch * i for i in range(8)]
    missing = real[3]
    cands = [c for c in real if c != missing]
    out = segment._lattice_centers(cands)
    assert len(out) == 8, out
    assert any(abs(c - missing) < 1.5 for c in out), (out, missing)


def test_lattice_centers_passes_through_when_no_lattice():
    """候補が少なすぎる場合は素通しすること（合成テスト等の小さな入力）。"""
    assert segment._lattice_centers([10.0, 100.0]) == [10.0, 100.0]


def test_unwrap_half_pitch_fixes_widespread_aliasing_only():
    """下の帯で半ピッチずれた空白を拾った列が多ければ戻し、少数なら触らない（ならしに任せる）。"""
    from src.segment import _unwrap_half_pitch
    pitch = 84.0
    # 昭和7春 koma122右の型: 上 0 / 中 -23 / 下は本当は約 -45 だが +36・-3 に割れた
    paths = [[0, -23, 36], [0, -22, 35], [-2, -26, -7], [-5, -27, -5], [-4, -27, -44], [-2, -25, -45]]
    out = _unwrap_half_pitch(paths, pitch)
    assert all(abs(p[2] - (-46)) <= pitch / 4 for p in out), out
    assert [p[:2] for p in out] == [p[:2] for p in paths]          # 上・中の帯は触らない
    # 少数（3分の1未満）の外れは触らない
    paths2 = [[8, 4, 22], [3, 9, 22], [-3, 13, 19], [3, 12, 24], [5, 15, 25], [1, 13, -16], [2, 14, 18]]
    assert _unwrap_half_pitch(paths2, 92.5) == [list(p) for p in paths2]


def test_split_cell_lines_drops_partial_height_rule():
    """セルの一部の高さにだけ写り込んだ縦罫線は、本文より長くても行にしないこと。
    実例: 7春 koma121右 列0 の馬名セル。下半分だけの罫線が小さな「イロハ」より
    インクが多く、本文として選ばれて馬名が空欄になっていた。"""
    cell = np.full((300, 100, 3), 255, np.uint8)
    for y in (200, 230, 260):                                  # 小さな字3つ
        cv2.rectangle(cell, (40, y), (55, y + 12), (0, 0, 0), -1)
    cv2.rectangle(cell, (90, 140), (92, 292), (0, 0, 0), -1)   # 下半分だけの縦罫線
    lines = segment.split_cell_lines(cell)
    assert len(lines) == 1 and lines[0].shape[1] > 15
    # ぶら下げの「ー」（1字分の縦画）は罫線とみなさない
    cell2 = make_synthetic_cell([(40, 70)])
    cv2.rectangle(cell2, (24, 60), (27, 100), (0, 0, 0), -1)
    assert len(segment.split_cell_lines(cell2)) == 2

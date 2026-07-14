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

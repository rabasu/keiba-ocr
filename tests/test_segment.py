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
    # measure_drift() のデフォルト帯 (top_band=0.20-0.28, bottom_band=0.90-0.97)
    # に合わせて、実際にインクを置く場所を揃える。
    top_y0, top_y1 = int(height * 0.20), int(height * 0.28)
    bottom_y0, bottom_y1 = int(height * 0.90), int(height * 0.97)

    for i in range(n_cols):
        cx = 60 + i * pitch
        x0, x1 = int(cx - glyph_width / 2), int(cx + glyph_width / 2)
        cv2.rectangle(img, (x0, header_y0), (x1, header_y1), (0, 0, 0), -1)

        # 上部（drift適用前の位置）
        cv2.rectangle(img, (x0, top_y0), (x1, top_y1), (0, 0, 0), -1)
        # 下部（drift分だけ左にずらした位置＝ページ湾曲のシミュレーション）
        bx0, bx1 = x0 - drift, x1 - drift
        cv2.rectangle(img, (bx0, bottom_y0), (bx1, bottom_y1), (0, 0, 0), -1)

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

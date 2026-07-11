"""
segment.py

見開き画像から、縦書き名簿の「列」を機械的に検出して切り出すモジュール。

背景・設計方針（詳細はリポジトリ README を参照）:
  - この資料は列幅が印刷レイアウト上ほぼ固定（等間隔）なので、列の境界は
    見出し行（カナ1文字ずつのタイトル部分）のインク領域の間隔から検出できる。
  - 一方で「行」（項目ごとの高さ）は内容量に応じて可変（改行の有無で変わる）
    なので、行の自動分割はこのモジュールの対象外。行の割り振りは OCR 側
    （Claude API 呼び出し）で、項目の並び順を教えた上で意味的に行わせる。
  - 分厚い本を非破壊でスキャンしているため、ページ端に近い列ほどページの
    湾曲による傾き（左右へのドリフト）が大きくなる。固定の矩形ではなく、
    上端と下端で少しずれた台形（透視変換）で切り出すことで対応する。
"""

from dataclasses import dataclass
import numpy as np
import cv2


@dataclass
class ColumnBounds:
    """1列分の切り出しパラメータ"""
    index: int          # 0 = 右端（最初の列）
    center_x: float      # 列の中心x座標（画像全体に対する座標）
    half_width: float
    drift_px: float      # 上端 - 下端 の中心xのずれ（正=上が右にずれている）


def binarize(gray: np.ndarray, block_size: int = 25, c: int = 10) -> np.ndarray:
    """適応的二値化。白背景・黒文字を前提に、文字=255になるよう反転する。"""
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block_size, c,
    )


def find_glyph_centers(
    header_band: np.ndarray, min_gap_ink: float = 3.0, min_region_width: int = 15
) -> list[float]:
    """
    見出し行の帯（2値化済み）から、文字が存在する領域の中心x座標のリストを返す。
    各列の見出し（カナ1文字）は独立した「インクの塊」として現れるので、
    列方向に投影してインクの連続領域を検出すればよい。

    min_region_width: これより狭い領域はノイズ（シミ・濁点・かすれ等）として
    除外する。実データで検証したところ、デフォルト値(5px)ではシミなどの
    小さなノイズを余分な列として誤検出することが確認されたため、
    実際のカナ1文字の幅（おおよそ25〜35px）より明確に小さいこの値に調整した。
    """
    col_density = header_band.sum(axis=0) / 255.0
    is_ink = col_density > min_gap_ink
    regions = []
    in_region = False
    start = 0
    for i, v in enumerate(is_ink):
        if v and not in_region:
            start = i
            in_region = True
        elif not v and in_region:
            if i - start >= min_region_width:
                regions.append((start + i) / 2)
            in_region = False
    if in_region and len(is_ink) - start >= min_region_width:
        regions.append((start + len(is_ink)) / 2)
    return regions


def estimate_pitch(centers: list[float]) -> float:
    """列中心のリストから均等ピッチを推定する（等差数列の平均公差）。"""
    diffs = np.diff(centers)
    return float(np.median(diffs))


def measure_drift(binary_img: np.ndarray, x0: int, x1: int,
                   top_band=(0.20, 0.28), bottom_band=(0.90, 0.97),
                   min_ink: float = 300.0) -> float | None:
    """
    指定した列の範囲(x0, x1)について、ページ上部と下部でのインク重心の
    x方向のずれ（ドリフト量）を測定する。正の値=上部が右にずれている。

    min_ink: 帯の合計インク量がこれを下回る場合は None を返す。
    内容が薄い列（短い記載・空欄）では、重心がわずかなノイズや隣列との
    境界際のインクに引っ張られて不安定になることが実データで確認された
    ため、そのようなケースは「測定不能」として扱い、呼び出し側で
    近傍列のトレンドから補完する。
    """
    h = binary_img.shape[0]

    def centroid_x(y0f, y1f):
        strip = binary_img[int(h * y0f):int(h * y1f), x0:x1]
        density = strip.sum(axis=0) / 255.0
        if density.sum() < min_ink:
            return None
        xs = np.arange(len(density))
        return (xs * density).sum() / density.sum()

    top_c = centroid_x(*top_band)
    bot_c = centroid_x(*bottom_band)
    if top_c is None or bot_c is None:
        return None
    return top_c - bot_c


def _smooth_drifts(raw_drifts: list[float | None], max_residual: float = 15.0) -> list[float]:
    """
    列番号に対して drift はページの湾曲に由来し滑らかに変化するはず、という
    前提で、1次多項式（線形トレンド）にロバストフィットし、
    (a) 測定不能(None)だった列、(b) トレンドから大きく外れた列
    を、フィット値で置き換える。
    """
    idx = np.arange(len(raw_drifts))
    known = [(i, d) for i, d in enumerate(raw_drifts) if d is not None]
    if len(known) < 2:
        return [d if d is not None else 0.0 for d in raw_drifts]

    xs = np.array([k[0] for k in known])
    ys = np.array([k[1] for k in known])

    # 外れ値を1回だけ除去してから再フィット（簡易的なsigma-clipping）
    coeffs = np.polyfit(xs, ys, 1)
    fitted = np.polyval(coeffs, xs)
    residuals = np.abs(ys - fitted)
    inliers = residuals <= max_residual
    if inliers.sum() >= 2:
        coeffs = np.polyfit(xs[inliers], ys[inliers], 1)

    trend = np.polyval(coeffs, idx)

    result = []
    for i, d in enumerate(raw_drifts):
        if d is None or abs(d - trend[i]) > max_residual:
            result.append(float(trend[i]))
        else:
            result.append(float(d))
    return result


def build_column_bounds(page_bgr: np.ndarray,
                         header_band_frac=(0.09, 0.15),
                         margin_px: int = 6) -> list[ColumnBounds]:
    """
    ページ画像（見開きの片側、BGR）から列の境界情報を推定する。

    Returns:
        右端を index=0 とした ColumnBounds のリスト。
    """
    gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    binary = binarize(gray)
    h, w = binary.shape

    header_band = binary[int(h * header_band_frac[0]):int(h * header_band_frac[1]), :]
    centers = find_glyph_centers(header_band)
    if len(centers) < 2:
        raise ValueError(
            "見出し行から列を検出できませんでした。"
            "header_band_frac の範囲や画像の解像度を確認してください。"
        )

    pitch = estimate_pitch(centers)
    half_width = pitch / 2 + margin_px

    raw_drifts = []
    for cx in centers:
        x0, x1 = int(cx - half_width), int(cx + half_width)
        raw_drifts.append(measure_drift(binary, x0, x1))

    smoothed_drifts = _smooth_drifts(raw_drifts)

    bounds = []
    for i, (cx, drift) in enumerate(zip(centers, smoothed_drifts)):
        bounds.append(ColumnBounds(index=i, center_x=cx, half_width=half_width, drift_px=drift))
    return bounds


def crop_column_dewarped(page_bgr: np.ndarray, bounds: ColumnBounds) -> np.ndarray:
    """
    傾き（ページ湾曲によるドリフト）を補正しつつ、1列分を長方形として切り出す。
    上端・下端で中心位置が異なる台形領域を透視変換で長方形に伸ばす。
    """
    h, w = page_bgr.shape[:2]
    cx, half_w, drift = bounds.center_x, bounds.half_width, bounds.drift_px

    top_cx = cx + drift / 2
    bot_cx = cx - drift / 2

    src = np.float32([
        [top_cx - half_w, 0], [top_cx + half_w, 0],
        [bot_cx + half_w, h], [bot_cx - half_w, h],
    ])
    out_w = int(half_w * 2)
    out_h = h
    dst = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])

    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(page_bgr, m, (out_w, out_h))


def segment_page(page_bgr: np.ndarray) -> list[np.ndarray]:
    """ページ画像から、右端を先頭とした列画像のリストを返す。"""
    bounds = build_column_bounds(page_bgr)
    return [crop_column_dewarped(page_bgr, b) for b in bounds]

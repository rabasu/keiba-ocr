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

    # 資料は右から左に読むため、右端の列を index=0 にする
    # （ピッチ推定は昇順のまま行う必要があるため、この位置で反転する）
    centers = centers[::-1]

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


def find_row_rules(
    column_bgr: np.ndarray, min_frac: float = 0.55, merge_gap: int = 6
) -> list[int]:
    """
    dewarp済みの列画像1枚から、水平罫線のy座標リスト（昇順）を返す。

    高解像度画像（IIIF取得、高さ2600px級）では表の水平罫線が
    「行方向のインク率が高い行」として安定して検出できる。
    ※低解像度のNDL PDF画像では罫線がJPEG圧縮で消えており、この方法は
      使えない（CLAUDE.md §3.1の経緯）。入力ソースに注意。

    min_frac: 列幅に対するインク率の閾値。文字行は縦書きのため
    行方向インク率が低く（~0.3以下）、罫線（ほぼ全幅）と明確に分離できる。
    """
    gray = cv2.cvtColor(column_bgr, cv2.COLOR_BGR2GRAY)
    binary = binarize(gray)
    h = binary.shape[0]
    row_frac = binary.mean(axis=1) / 255.0
    is_rule = row_frac > min_frac

    rules = []
    y = 0
    while y < h:
        if is_rule[y]:
            y0 = y
            while y < h and is_rule[y]:
                y += 1
            rules.append((y0 + y) // 2)
        else:
            y += 1

    merged: list[int] = []
    for r in rules:
        if merged and r - merged[-1] <= merge_gap:
            merged[-1] = (merged[-1] + r) // 2
        else:
            merged.append(r)
    return merged


def build_row_grid(
    column_images: list[np.ndarray], n_cells: int
) -> list[list[int]]:
    """
    ページ内の全列画像から、列ごとの確定罫線位置（n_cells+1 本）を返す。

    罫線位置はページ湾曲・傾きにより列インデックスに対してほぼ線形に
    シフトする（実測 ~1.2px/列）ため、drift と同じ考え方で:
      1. 「ちょうど期待本数が検出された列」の中央値をテンプレートとする
      2. 各列の検出値をテンプレートに最近傍割当する（対応がなければ欠測）
      3. 罫線ごとに列インデックスに対する線形トレンドへロバストフィットし
         （_smooth_drifts を流用）、欠測・外れ値をフィット値で補完する
    凡例列など罫線パターンが異なる列も、外れ値としてフィット値で補完される。
    """
    expected = n_cells + 1
    raw = [find_row_rules(img) for img in column_images]

    exact = [r for r in raw if len(r) == expected]
    if not exact:
        counts = [len(r) for r in raw]
        raise ValueError(
            f"期待本数({expected})の罫線が検出できた列がありません。"
            f"検出本数: {counts}。find_row_rules のパラメータか"
            "セル数（fields.yaml）を確認してください。"
        )
    template = np.median(np.array(exact), axis=0)

    # 割当の許容ずれ: 最小セル高の4割（隣の罫線に誤割当しない範囲）
    tol = float(np.min(np.diff(template))) * 0.4

    # 罫線ごとに列インデックス方向の系列を作り、ロバストフィットで補完
    per_line: list[list[float | None]] = []
    for j in range(expected):
        series: list[float | None] = []
        for rules in raw:
            candidates = [r for r in rules if abs(r - template[j]) <= tol]
            series.append(
                float(min(candidates, key=lambda r: abs(r - template[j])))
                if candidates else None
            )
        per_line.append(_smooth_drifts(series))

    grid = []
    for i in range(len(column_images)):
        h = column_images[i].shape[0]
        positions = sorted(int(round(per_line[j][i])) for j in range(expected))
        grid.append([min(max(p, 0), h - 1) for p in positions])
    return grid


def crop_cells(
    column_bgr: np.ndarray, rules: list[int], pad: int = 3
) -> list[np.ndarray]:
    """
    罫線位置リスト（n+1本）から n 個のセル画像を切り出す。
    罫線に接した文字画が欠けないよう、罫線自体を含めて少しだけ広めに切る
    （罫線は細く、OCR側で無視できることを確認済み）。
    """
    h = column_bgr.shape[0]
    cells = []
    for y0, y1 in zip(rules[:-1], rules[1:]):
        cells.append(column_bgr[max(0, y0 - pad):min(h, y1 + pad + 1)])
    return cells


def split_cell_lines(
    cell_bgr: np.ndarray,
    min_ink: float = 2.0,
    min_width: int = 8,
    merge_gap: int = 2,
    pad: int = 3,
    rule_margin: int = 8,
    max_line_width: int = 40,
    group_gap: int = 15,
    max_lines: int | None = None,
) -> list[np.ndarray]:
    """
    セル画像内の縦書きの「行」（縦のテキストライン）を検出し、
    **右から左の順**（=読み順）で切り出して返す。空セルなら空リスト。

    セル方式の実測で、複数行セルの読み順（右→左）をプロンプトで指示しても
    守られない・横書きとして読んで行間で文字が混ざる、という誤りが支配的
    だったため、行の分離と順序も機械側で確定させる。

    実装: 列方向インク射影の連続領域を行とみなす。実データ由来の対策:
    - セル上下端の水平罫線（crop_cells が罫線込みで切るため必ず端にある）は
      全x位置にインクを乗せてしまうため、上下 rule_margin 行を除外する。
    - この資料は詰め組版で行間ギャップが2〜3pxしかないため merge_gap は
      小さくする（大きくすると隣の行と結合してしまう）。
    - ページ湾曲の残差で、セルによっては縦罫線や隣の列の文字が右端に
      写り込む。罫線はほぼ全高インクの細い帯として除去し、隣列の文字は
      「本文グループから group_gap 以上離れた帯」として除去する
      （行間ギャップは最大でも数pxなので、大きな空白を挟んだ帯は本文では
      ない）。
    - 行同士が接触して1つの帯になることがあるため、max_line_width を
      超える帯は密度の谷で再帰的に分割する（1行の幅は実測で24〜33px）。
    - 漢字1文字の欄（性・毛色等）では偏と旁の間の縦隙間が行間ギャップと
      区別できない（例:「牝」が牛と匕に割れる）。行数の上限が既知の欄は
      max_lines で指定し、max_lines=1 の欄は分割せず本文全体を1行として
      返す。
    """
    gray = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY)
    binary = binarize(gray)
    h, w = binary.shape

    # セル上下端の水平罫線を射影から除外する
    if h > rule_margin * 3:
        text_rows = binary[rule_margin:h - rule_margin, :]
    else:
        text_rows = binary
    if text_rows.size == 0:
        return []
    interior_h = text_rows.shape[0]

    col_density = text_rows.sum(axis=0) / 255.0
    is_ink = col_density > min_ink

    regions: list[tuple[int, int]] = []
    x = 0
    while x < w:
        if is_ink[x]:
            x0 = x
            while x < w and is_ink[x]:
                x += 1
            regions.append((x0, x))
        else:
            x += 1

    # 濁点・かすれ等で分断された行をマージ
    merged: list[list[int]] = []
    for x0, x1 in regions:
        if merged and x0 - merged[-1][1] <= merge_gap:
            merged[-1][1] = x1
        else:
            merged.append([x0, x1])

    # 縦罫線（ほぼ全高がインクの細い帯）を除去
    bands = []
    for x0, x1 in merged:
        peak = float(col_density[x0:x1].max())
        if x1 - x0 <= 12 and peak > 0.75 * interior_h:
            continue
        bands.append((x0, x1))

    bands = [(x0, x1) for x0, x1 in bands if x1 - x0 >= min_width]
    if not bands:
        return []

    # 大きな空白を挟んだ帯グループに分け、インク量最大のグループ＝本文とする
    groups: list[list[tuple[int, int]]] = [[bands[0]]]
    for prev, cur in zip(bands, bands[1:]):
        if cur[0] - prev[1] > group_gap:
            groups.append([cur])
        else:
            groups[-1].append(cur)
    bands = max(
        groups, key=lambda g: sum(col_density[x0:x1].sum() for x0, x1 in g)
    )

    # 1行と分かっている欄は分割せず、本文全体のバウンディングボックスを返す
    if max_lines == 1:
        return [cell_bgr[:, max(0, bands[0][0] - pad):min(w, bands[-1][1] + pad)]]

    # 接触した行（幅が広すぎる帯）を密度の谷で分割
    def split_wide(x0: int, x1: int) -> list[tuple[int, int]]:
        if x1 - x0 <= max_line_width:
            return [(x0, x1)]
        lo = x0 + int((x1 - x0) * 0.3)
        hi = x0 + int((x1 - x0) * 0.7)
        valley = lo + int(np.argmin(col_density[lo:hi]))
        return split_wide(x0, valley) + split_wide(valley + 1, x1)

    lines: list[tuple[int, int]] = []
    for x0, x1 in bands:
        lines.extend(split_wide(x0, x1))

    # 右から左の順（読み順）
    lines.sort(key=lambda r: -r[0])
    return [
        cell_bgr[:, max(0, x0 - pad):min(w, x1 + pad)] for x0, x1 in lines
    ]


def split_spread(spread_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    見開き画像を (右ページ, 左ページ) に分割する。

    IIIF等で取得した画像は見開き全体が1枚になっていることが多い。
    綴じ目はほぼ中央にあるため単純に幅の中央で分割する。綴じ目の暗い帯や
    本の小口は適応的二値化では大きなインク領域にならないため、列検出には
    実害がないことを実データで確認済み。
    """
    w = spread_bgr.shape[1]
    return spread_bgr[:, w // 2:], spread_bgr[:, :w // 2]


def segment_page(
    page_bgr: np.ndarray,
    header_band_frac: tuple[float, float] = (0.09, 0.15),
) -> list[np.ndarray]:
    """ページ画像から、右端を先頭とした列画像のリストを返す。"""
    bounds = build_column_bounds(page_bgr, header_band_frac=header_band_frac)
    return [crop_column_dewarped(page_bgr, b) for b in bounds]

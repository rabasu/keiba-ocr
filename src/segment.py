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
    # ページ湾曲は非線形（下に向かってズレが加速する）なので、
    # 上・中・下3帯で測った「center_x からの本文中心のずれ」を保持し、
    # 切り出し時に2次曲線で行ごとに補正する（crop_column_dewarped）。
    # None のときは従来の線形（台形）補正にフォールバックする。
    path_band_y: tuple[float, ...] | None = None   # 各帯の中心y（高さ比）
    path_offset: tuple[float, ...] | None = None   # 各帯のずれ(px)


def binarize(gray: np.ndarray, block_size: int = 25, c: int = 10) -> np.ndarray:
    """適応的二値化。白背景・黒文字を前提に、文字=255になるよう反転する。"""
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block_size, c,
    )


# 見出し帯のインクの塊どうしの隙間を「列内の行間」と「列間」に分ける閾値。
# 実測（koma115右・page10_right）: 列内の行間 2/3/5px に対し、列間は
# 45〜64px。分離は極めて明瞭で、20px はその谷のほぼ中央にある。
# 「行間2〜3pxの詰め組版」はセル内の行分割（§3.1）と同じ資料の性質。
COLUMN_LINE_GAP_PX = 20

# 綴じ（ノド）側の影が、たまたま列の格子位置に乗って偽の最内列として検出される
# ことがある（実測 koma125 左: 画像幅1791 に対し中心 x=1765 の「列」。実体は綴じの
# 影で、25〜31本の偽罫線を出して行グリッドの合意を壊す。§3.13 の綴じ際偽列と同型）。
# 端の列で、切り出し窓が画像端をこの px 数より大きくはみ出すものは本文列ではない
# とみなして落とす。コマ111〜125 の全ページで本物の列のはみ出しは 0px、綴じ影だけ
# 27.8px と明確に分離することを確認済み（内側の列は原理的にクリップされないので
# 端の列にのみ適用する）。
EDGE_CLIP_DROP_PX = 15


def _lattice_centers(centers_asc: list[float], tol: float = 6.0,
                     img_width: int | None = None) -> list[float]:
    """
    列中心の候補を**等ピッチの格子**にロバストに当てはめ、格子から列中心を
    生成して返す（昇順）。候補が3つ未満・格子が当たらない場合は候補をそのまま返す。

    なぜ候補をそのまま使わないか（2026-07-16）:
    見出し帯のインクの塊は「列」と1対1ではない。
      - **列でないものが混じる**: ページ端の綴じ影・外側余白のインクが
        幅16pxの塊として現れる（実例 page20_right の x=9 と x=1572.5、
        page22_right の x=8）。これらは列として切り出されると罫線を数十本出し、
        偽線が本物の罫線クラスタの隙間を埋めて**連鎖併合**を起こす。実害:
          - page22_right: クラスタが15→13本に潰れ、行グリッド構築が例外で停止
          - page20_right: 14本に潰れ、救済が y=0 に偽線を足して**グリッド全体が
            1行ずれ**、全項目が隣のセルの値になった（フラグ107件。§3.1 の
            page09_left と同型の事故）
      - **実列が落ちる**: かすれた馬名は帯の中で2片に割れ、どちらも
        min_region_width 未満で消える（実例 page25_left の x=575。※印付きの
        馬名が 13px + 15px に割れていた）。
    幅の閾値では両者を分けられない（ノイズ16px > 実列の片割れ13px）。
    一方、**列は等ピッチ（実測 92〜94px）の格子に乗る**という制約は強く、
    ノイズは格子から 8〜24px 外れる。格子から生成すれば、ノイズは落ち、
    かすれた列は復元され、中心も規格化される（本物の中心の格子からのずれは
    ±2px 程度で、切り出し窓の余裕 ±6px に収まる）。

    tol: 格子からのずれの許容（px）。これを超える候補は外れ値として
         フィットから除外し、格子の生成範囲（k の最小〜最大）にも算入しない。
    """
    if len(centers_asc) < 4:
        return centers_asc
    c = np.array(centers_asc, dtype=float)
    diffs = np.diff(c)
    if len(diffs) == 0 or np.median(diffs) <= 0:
        return centers_asc
    pitch = float(np.median(diffs))
    k = np.round((c - c[0]) / pitch)
    if len(set(k.tolist())) != len(k):   # 候補が近すぎて同じ格子点に落ちる
        return centers_asc

    def fit(mask):
        A = np.vstack([k[mask], np.ones(mask.sum())]).T
        coef, *_ = np.linalg.lstsq(A, c[mask], rcond=None)
        return coef

    inl = np.ones(len(c), dtype=bool)
    coef = fit(inl)
    for _ in range(2):   # 外れ値を落として再フィット
        resid = c - (coef[0] * k + coef[1])
        new_inl = np.abs(resid) <= tol
        if new_inl.sum() < max(3, len(c) * 0.6):
            break
        if (new_inl == inl).all():
            break
        inl = new_inl
        coef = fit(inl)
    resid = c - (coef[0] * k + coef[1])
    inl = np.abs(resid) <= tol
    if inl.sum() < max(3, len(c) * 0.6):
        return centers_asc
    k_lo, k_hi = int(k[inl].min()), int(k[inl].max())
    # 端の延長: 格子の外側の隣の格子点に、少し緩い許容で候補があれば列として採る。
    # 2行に折り返した長い馬名は2行目の分だけ塊の中点がずれ、tol を超えて外れ値に
    # なる。内側の列は格子の生成範囲に入るので復元されるが、端の列だと範囲外として
    # 丸ごと落ちる（実例 昭和7春 1036107 koma124右「※イヴニングプレス」: 格子から
    # +11px で落ち、14列が13列になった）。ノイズは格子から pitch の半分近く外れる
    # （上の docstring）ので、pitch*0.2 までなら区別できる。
    # ただしページ端のノイズも格子から十数px外れた位置に出る（実例 6秋 koma126右の
    # x=30、格子から -16px）。ノイズは画像の端際にしか出ないので、延長は
    # **画像端から pitch*0.6 以上内側の候補**に限る（実例のイヴニングプレスは
    # 画像の内側 x=1288）。img_width が無ければ延長しない。
    ext_tol = max(tol, coef[0] * 0.2)
    inner = ([coef[0] * 0.6 <= x <= img_width - coef[0] * 0.6 for x in c]
             if img_width is not None else [False] * len(c))

    def _ext(target: int) -> bool:
        return any(int(kk) == target and abs(r) <= ext_tol and ok
                   for kk, r, ok in zip(k, resid, inner))
    while _ext(k_hi + 1):
        k_hi += 1
    while _ext(k_lo - 1):
        k_lo -= 1
    ks = np.arange(k_lo, k_hi + 1)
    return [float(coef[0] * x + coef[1]) for x in ks]


def find_glyph_centers(
    header_band: np.ndarray, min_gap_ink: float = 3.0, min_region_width: int = 15,
    merge_gap_px: int = COLUMN_LINE_GAP_PX, use_lattice: bool = True,
) -> list[float]:
    """
    見出し行の帯（2値化済み）から、各列の中心x座標のリストを返す。

    各列の見出し（馬名）は縦書きなので、この帯を横切ると「インクの塊」
    として現れる。ただし**塊1つ＝1列ではない**: 長い馬名は列内で2行に
    折り返され（実例 koma115右「イーストチエーン」が「イースト」＋
    「チエーン」の2行）、改名・舊名の注記（「（改名 キングホース）」）も
    同じく2行目として現れる（§3.12）。折り返しは母ノ父母の欄で既知の
    現象（§3.5）で、見出し帯でも同様に起きる。

    そこで塊どうしの隙間が merge_gap_px 未満のものは**同じ列の行**として
    併合し、併合後の塊全体の中点を列の中心とする（1行の列は塊が1つなので
    従来どおりその中点）。併合しないと:
      - 折り返した列が2列として検出され、列幅より狭い間隔（実測32px）で
        重なった2枚を別々にOCRする（＝同じ馬が2度取れる「幻列」。§4-9）
      - 中心間隔の median で測る pitch が引き下げられ（実測 92 → 79.75）、
        `half_width` が全列で過小になって**全列の左右が見切れる**
        （実例: 母の母「フロリースカツプ」の折り返し「ツプ」が枠外）

    min_region_width: これより狭い塊はノイズ（シミ・濁点・かすれ）として
    除外する。実データで検証したところ、デフォルト値(5px)ではシミなどの
    小さなノイズを余分な列として誤検出することが確認されたため、
    実際のカナ1文字の幅（おおよそ25〜35px）より明確に小さいこの値に調整した。
    **この閾値だけでは列でないものを排除しきれない**（ページ端の綴じ影は
    幅16pxで通過し、逆にかすれて2片に割れた実列の片方も13pxで落ちる）。
    列かどうかの最終判定は `_lattice_centers`（等ピッチの格子への当てはめ）で
    行う。
    """
    col_density = header_band.sum(axis=0) / 255.0
    is_ink = col_density > min_gap_ink
    spans: list[tuple[int, int]] = []
    in_region = False
    start = 0
    for i, v in enumerate(is_ink):
        if v and not in_region:
            start = i
            in_region = True
        elif not v and in_region:
            if i - start >= min_region_width:
                spans.append((start, i))
            in_region = False
    if in_region and len(is_ink) - start >= min_region_width:
        spans.append((start, len(is_ink)))

    # 隙間が merge_gap_px 未満の塊は同じ列の行なので束ねる（ノイズ除去後に
    # 行うこと。ノイズを含めて束ねると列の中心がずれる）
    centers: list[float] = []
    if not spans:
        return centers
    grp_start, grp_end = spans[0]
    for s, e in spans[1:]:
        if s - grp_end < merge_gap_px:
            grp_end = e
        else:
            centers.append((grp_start + grp_end) / 2)
            grp_start, grp_end = s, e
    centers.append((grp_start + grp_end) / 2)
    # 「列でないもの」を落とし、かすれて消えた列を復元する（_lattice_centers）
    return (_lattice_centers(centers, img_width=header_band.shape[1])
            if use_lattice else centers)


def estimate_pitch(centers: list[float]) -> float:
    """列中心のリストから均等ピッチを推定する（等差数列の平均公差）。"""
    diffs = np.diff(centers)
    return float(np.median(diffs))


# 湾曲測定に使う縦帯（高さ比）。下端の帯を 0.9 より下に置かないこと:
# 表の本文は高さ ~0.88 で終わり、それより下の帯は水平罫線やノイズの
# 重心（≒帯の中央）を拾って湾曲を大きく過小評価する（実測でこの
# 過小評価が原因の、下部セルの文字が枠外に切れる問題が起きた）。
PATH_BANDS = ((0.18, 0.30), (0.45, 0.60), (0.72, 0.88))


def measure_center_path(
    binary_img: np.ndarray, x0: int, x1: int,
    bands=PATH_BANDS, min_ink: float = 300.0,
) -> list[float | None]:
    """
    指定した列範囲(x0, x1)の本文インク重心xを、複数の縦帯で測る。
    帯のインク量が min_ink 未満なら None（測定不能。呼び出し側で
    列間トレンドから補完する）。

    **湾曲の測定には使わないこと**（`measure_gap_paths` を使う）。
    インク重心は「インクがある場所」であって「列の中心」ではなく、
    ずれた窓で測ると隣列のインクが入り自列の端が落ちるため、重心が
    窓の中心へ引き戻される。結果、ドリフトが大きいほど過小に出る
    自己抑制バイアスがある（実測 2026-07-16、koma115右: 真値 -22.4 に
    対し測定 -10.7 = 半分。湾曲の弱い koma111/112 では -14→-11 と
    誤差が小さいため、この欠陥は長く露見しなかった）。
    残しているのは行内の細かい位置合わせ等、窓が正しいと分かっている
    用途のため。
    """
    h = binary_img.shape[0]
    result: list[float | None] = []
    for y0f, y1f in bands:
        strip = binary_img[int(h * y0f):int(h * y1f), x0:x1]
        density = strip.sum(axis=0) / 255.0
        if density.sum() < min_ink:
            result.append(None)
            continue
        xs = np.arange(len(density))
        result.append(float((xs * density).sum() / density.sum()) + x0)
    return result


def _find_gap(prof: np.ndarray, mid: float, search: float, max_run: float,
              white: float = 0.06) -> float | None:
    """
    期待位置 mid の近くにある「空白の連続run」を探し、その中心を返す。
    見つからない／広すぎる場合は None（測定不能）。

    探索窓 [mid-search, mid+search] は run を**見つける**ためだけに使い、
    run の端は窓の外まで辿って決める。窓の中で最小値の平坦部を取る素朴な
    実装では、隙間が窓より広いとき窓全体が白くなり、その中心＝mid＝
    「ずれ0」を常に返してしまう（合成画像のテストで露見。実データでも
    空欄セルの並びで起こりうる）。

    max_run: これより広い run は、空欄セルが隣の隙間と繋がったもの等で
    中心に意味がないため測定不能とする（呼び出し側が列間トレンドで補完）。
    """
    n = len(prof)
    lo = max(0, int(mid - search))
    hi = min(n, int(mid + search))
    if hi - lo < 3:
        return None
    # 窓の中の白い run をすべて拾い、**最も広い**ものを列の隙間とする。
    # 「mid に最も近い run」ではないことが重要: セル内の行間も白い run に
    # なり（詰め組版で 2〜5px、§3.1）、ぶら下げ小字の外側にある本物の
    # 隙間より mid に近いことがある（実例 koma115右 ロイヤルカップ:
    # 行間 492-496 の 5px を選んでしまい、本物の隙間 442-452 の 11px を
    # 逃した）。列の隙間は行間より明確に広い。
    # run の端は窓の外まで辿る（隙間が窓より広いときに窓の中心＝mid＝
    # 「ずれ0」を返してしまうのを避けるため）。
    runs: list[tuple[int, int]] = []
    x = lo
    while x < hi:
        if prof[x] <= white:
            s = x
            while s - 1 >= 0 and prof[s - 1] <= white:
                s -= 1
            e = x
            while e + 1 < n and prof[e + 1] <= white:
                e += 1
            runs.append((s, e))
            x = e + 1
        else:
            x += 1
    runs = [(s, e) for s, e in runs if (e - s + 1) <= max_run]
    if not runs:
        return None
    # 最も広い run。同幅なら mid に近い方。
    s, e = max(runs, key=lambda r: (r[1] - r[0], -abs((r[0] + r[1]) / 2 - mid)))
    return (s + e) / 2.0


def measure_gap_paths(
    binary_img: np.ndarray, centers_asc: list[float], pitch: float,
    bands=PATH_BANDS, search: float = 30.0,
) -> list[list[float | None]]:
    """
    各縦帯で、列と列の**隙間（空白）**の位置を測り、列ごとの水平ずれ
    （見出しから求めた中心 centers_asc に対するオフセット）を返す。

    Returns: centers_asc と同じ並びの、列ごと [帯0, 帯1, ...] のオフセット。
             測定できなかった帯は None（呼び出し側が列間トレンドで補完）。

    **なぜ重心ではなく隙間か**（2026-07-16 全面改訂）:
    インクの位置を測る推定量は本質的に内容依存で、列の中心を返さない
    （セルの中身が列幅を均等に埋めないため。`measure_center_path` の
    docstring 参照）。一方、切り出しに本当に必要なのは列の「中心」では
    なく「隣の列を含まず自列のインクを全部含む窓」で、それを決めるのは
    列間の空白＝隙間である。隙間は「インクが無い」ことで定義されるので、
    セルの中身の濃淡・行数に左右されない。

    独立検証（koma115右）: 資料に実在するセクション区切りの縦罫線
    （x=540）から引いた格子では、ロイヤルカップ列の中心は 493.75。
    本方式の測定値は 492.5 で 1.25px 一致する。

    罫線（インク率が本文の 0.45 に対し 0.8 と突出）は隙間探索の邪魔に
    なるので、探索窓の外側に来るよう「期待位置 ± search」に限定して探す。
    """
    h = binary_img.shape[0]
    n = len(centers_asc)
    out: list[list[float | None]] = [[] for _ in range(n)]
    for y0f, y1f in bands:
        band = binary_img[int(h * y0f):int(h * y1f), :]
        if band.shape[0] < 1:
            for i in range(n):
                out[i].append(None)
            continue
        prof = band.sum(axis=0) / 255.0 / band.shape[0]
        # 隙間 j は列 j と列 j+1 の間。期待位置からのずれを測る。
        gap_offsets: list[float | None] = []
        for j in range(n - 1):
            mid = (centers_asc[j] + centers_asc[j + 1]) / 2
            g = _find_gap(prof, mid, search, max_run=pitch * 0.8)
            gap_offsets.append(None if g is None else g - mid)
        # 列 i のずれ = 両隣の隙間のずれの平均（端は片側だけ）
        for i in range(n):
            neigh = []
            if i - 1 >= 0 and gap_offsets[i - 1] is not None:
                neigh.append(gap_offsets[i - 1])
            if i < len(gap_offsets) and gap_offsets[i] is not None:
                neigh.append(gap_offsets[i])
            out[i].append(float(np.mean(neigh)) if neigh else None)
    return out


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


def _unwrap_half_pitch(paths: list[list[float | None]], pitch: float) -> list[list[float | None]]:
    """
    下の帯の測定値のうち、列の間隔の半分（pitch/2）ずれた空白を拾ったものを戻す。

    隙間の測定（measure_gap_paths）は「最も広い白いrun」を列の隙間とみなす。欄の中の行と
    行の間の空白がそれより広いと、半ピッチ隣の空白を拾い、ずれが ±pitch/2 跳ぶ（実例:
    昭和7春 koma122右。母ノ父母の2行が接して組まれた下の帯で +36 / -3 / -44 と3群に
    割れ、列間のならし（_smooth_drifts）がそれを斜めの傾きとして全列に広げ、下半分の窓が
    列と列の間に落ちた）。
    基準は、上の2帯から直線で外挿した値の**全列の中央値**（ページ全体の湾曲の傾向）。
    列ごとの外挿は中ほどの帯の揺れをそのまま拡大するので使わない（7秋 koma121右で
    本物の値を動かしてしまった）。基準から pitch/4 以内の値は触らず、それより遠い値は
    半ピッチの整数倍だけ動かして pitch/4 以内に入るときだけ動かす。帯0・帯1は触らない。
    外れた列が3分の1未満の帯は触らない（少数の外れはならしが外れ値として除く。ここで
    動かすと、もっともらしい値になって除かれなくなる。6秋 koma125左で確認）。
    """
    out = [list(p) for p in paths]
    half = pitch / 2
    n_bands = max((len(p) for p in out), default=0)
    for j in range(2, n_bands):
        ext = [p[j - 1] * 2 - p[j - 2] for p in out
               if p[j - 1] is not None and p[j - 2] is not None]
        if not ext:
            continue
        ref = float(np.median(ext))
        vals = [p[j] for p in out if p[j] is not None]
        far = sum(abs(v - ref) > pitch / 4 for v in vals)
        if far * 3 < len(vals):
            continue          # 外れが少数なら、列間のならし（_smooth_drifts）の外れ値処理に任せる
        for p in out:
            v = p[j]
            if v is None or abs(v - ref) <= pitch / 4:
                continue
            cand = min((v + m * half for m in (-2, -1, 1, 2)), key=lambda c: abs(c - ref))
            if abs(cand - ref) <= pitch / 4:
                p[j] = cand
    return out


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

    # 綴じ側の影の偽列（EDGE_CLIP_DROP_PX 参照）を端から落とす。格子に乗るため
    # _lattice_centers では除けない。窓が画像端を大きくはみ出す端の列のみが対象で、
    # 内側の列はクリップされないので本物の列は落ちない。pitch は格子上の偽列を
    # 除いても median は不変なので再計算不要。
    def _edge_clip(cx: float) -> float:
        return max(half_width - cx, (cx + half_width) - (w - 1))
    while len(centers) > 2 and _edge_clip(centers[0]) > EDGE_CLIP_DROP_PX:
        centers = centers[1:]
    while len(centers) > 2 and _edge_clip(centers[-1]) > EDGE_CLIP_DROP_PX:
        centers = centers[:-1]

    # 資料は右から左に読むため、右端の列を index=0 にする
    # （ピッチ推定は昇順のまま行う必要があるため、この位置で反転する）
    centers = centers[::-1]

    # 各列 × 各縦帯の水平ずれを「列間の隙間（空白）」から測り、帯ごとに
    # 列間ロバストフィットで補完・平滑化する（湾曲はページ全体で滑らかに
    # 変わるため。従来の drift と同じ考え方を帯ごとに適用）。
    # 測定は昇順の中心で行う（隙間は隣接列の間にあるため）。
    centers_asc = centers[::-1]
    paths_asc = measure_gap_paths(binary, centers_asc, pitch)
    raw_paths = _unwrap_half_pitch(paths_asc[::-1], pitch)

    n_bands = len(PATH_BANDS)
    smoothed_per_band = [
        _smooth_drifts([p[j] for p in raw_paths]) for j in range(n_bands)
    ]
    band_y = tuple((y0 + y1) / 2 for y0, y1 in PATH_BANDS)

    bounds = []
    for i, cx in enumerate(centers):
        offsets = tuple(smoothed_per_band[j][i] for j in range(n_bands))
        # 互換のため drift_px（上端-下端の線形ずれ相当）も埋めておく
        drift = (offsets[0] - offsets[-1]) / (band_y[-1] - band_y[0])
        bounds.append(ColumnBounds(
            index=i, center_x=cx, half_width=half_width, drift_px=drift,
            path_band_y=band_y, path_offset=offsets,
        ))
    return bounds


def crop_column_dewarped(page_bgr: np.ndarray, bounds: ColumnBounds) -> np.ndarray:
    """
    ページ湾曲を補正しつつ、1列分を長方形として切り出す。

    湾曲によるズレは非線形（下に向かって加速する。実測で 上0/中-6/下-15px
    程度）なので、3帯の本文重心ずれ（path_offset）に2次多項式を当て、
    行(y)ごとの水平シフトとして cv2.remap で補正する。線形の台形補正では
    中間と下端を同時に合わせられず、下部セルの文字が枠外に切れて
    "[不明]" になる実害があった（例: 母ノ父母の「函館」）。

    path_offset が無い ColumnBounds（旧来の使い方）に対しては、従来どおり
    drift_px による線形の台形（透視変換）補正にフォールバックする。
    """
    h, w = page_bgr.shape[:2]
    cx, half_w = bounds.center_x, bounds.half_width
    out_w = int(half_w * 2)

    if bounds.path_offset is None:
        drift = bounds.drift_px
        top_cx = cx + drift / 2
        bot_cx = cx - drift / 2
        src = np.float32([
            [top_cx - half_w, 0], [top_cx + half_w, 0],
            [bot_cx + half_w, h], [bot_cx - half_w, h],
        ])
        dst = np.float32([[0, 0], [out_w, 0], [out_w, h], [0, h]])
        m = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(page_bgr, m, (out_w, h))

    ys = np.array(bounds.path_band_y, dtype=np.float64) * h
    offs = np.array(bounds.path_offset, dtype=np.float64)
    deg = min(2, len(offs) - 1)
    coeffs = np.polyfit(ys, offs, deg)
    shift = np.polyval(coeffs, np.arange(h, dtype=np.float64))

    # 行yごとに「列中心 cx + shift(y)」を中心とする幅 2*half_w を切り出す
    map_x = (np.float32(shift)[:, None]
             + np.float32(cx - half_w)
             + np.arange(out_w, dtype=np.float32)[None, :])
    map_y = np.repeat(np.arange(h, dtype=np.float32)[:, None], out_w, axis=1)
    return cv2.remap(page_bgr, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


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


# build_row_grid のテンプレート構築（合意方式）のパラメータ。
#
# 旧方式（〜2026-07-14）は「ちょうど期待本数が検出された列」の要素ごとの
# medianをテンプレートにしていたが、2種類の実事故を起こした:
#   (a) page09_left: 最上段罫線が薄く（インク率 0.23〜0.54 < 閾値0.55）
#       大半の列で検出漏れ。偽線で本数だけ合った列がテンプレートになり
#       グリッド全体が1行ずれ、全項目が隣セルの値になった。
#   (b) page13_left: 本数一致した列同士でも構造が違い（上罫線あり/なし×
#       割れた下罫線あり/なし）、要素ごとのmedianが「どの列とも一致しない
#       キメラ」になった。割当が全滅し、全文が最終セルに押し込まれた。
# 現方式は全列の検出罫線を1次元クラスタリングし、支持列数（何列で
# 検出されたか）が過半のクラスタだけを本物と認める。割れた罫線は
# 1クラスタに融合し、偽線は支持不足で落ち、薄い最上段だけは
# 見出し帯より上の狭い窓に限った低閾値検出で救済する。
ROW_RULE_MIN_FRACS = (0.55, 0.40)
TOP_RULE_RESCUE_FRAC = 0.18   # 上部窓内の救済検出閾値（窓外には適用しない）
# クラスタの分割ギャップ: ページ湾曲による列間ドリフト（実測 計~30px）と
# 割れた罫線（~14px差）は同一クラスタに吸収し、本物の罫線間隔
# （実測 最小~54px）は分離できる値。
RULE_CLUSTER_GAP_PX = 30
# テンプレートの妥当性: 本物の最小セル高は実測 ~54px。文字行や割れた
# 罫線の誤検出はこれより狭い間隔を生むため、下限で棄却する。
MIN_CELL_HEIGHT_PX = 35
# 本体の薄い罫線のプーリング救済（実測: koma116右で罫線2本が全列で
# インク率0.4未満＝検出不能）。全列のプロファイルをドリフト整列して
# 平均すると、罫線（全列で同位置・細い）は強め合い（実測ピーク0.82〜
# 0.87）、文字画（位置がばらける）は平均化で埋もれる（同0.25〜0.37）。
POOLED_RULE_MIN_FRAC = 0.5    # 上の実測 0.37 / 0.82 のほぼ中間
POOLED_RULE_MAX_THICKNESS = 10
# 下端際の線を罫線から外す幅（_consensus_template のコメント参照）。実測で表の下枠は
# 下端から 85px 以上（昭和6秋 100〜117・昭和7秋 85〜101・昭和7春 120〜130）、
# 下端際の偽線は 17〜49px。
BOTTOM_EDGE_MARGIN_PX = 60


def _template_aligned(
    template: np.ndarray, header_band_y: tuple[float, float] | None
) -> bool:
    """
    罫線テンプレートが表の構造と整合しているかを検証する。

    確実なアンカーは「見出し（馬名）の帯」: 表の最上段罫線は帯より上に
    ちょうど1本あり、帯の内部に罫線は無い（馬名セルは帯を含む）。
    加えて罫線間隔の下限で、文字行の誤検出をテンプレートから締め出す。
    """
    if float(np.min(np.diff(template))) < MIN_CELL_HEIGHT_PX:
        return False
    if header_band_y is None:
        return True
    top, bottom = header_band_y
    n_above = int(np.sum(template < top))
    n_inside = int(np.sum((template >= top) & (template <= bottom)))
    return n_above == 1 and n_inside == 0


def _rescue_top_rules(
    column_images: list[np.ndarray], band_top: float
) -> list[float | None]:
    """
    最上段罫線を、見出し帯より上の窓に限った低閾値検出で列ごとに救う。

    窓を絞るから低閾値でも安全（窓内にあるのは表の上枠だけ。文字行は
    帯より下にしか無い）。罫線が太く2本に割れて検出されることがあるため、
    帯に最も近い（=馬名セルの上枠である）候補を採る。y<10 はスキャン端の
    アーチファクトなので除く。
    """
    series: list[float | None] = []
    for img in column_images:
        window = img[: int(band_top) + 20]
        cands = [r for r in find_row_rules(window, min_frac=TOP_RULE_RESCUE_FRAC)
                 if r >= 10]
        series.append(float(max(cands)) if cands else None)
    return series


def _cluster_rules(raw: list[list[int]]) -> list[tuple[float, int]]:
    """
    全列の検出罫線を1次元クラスタリングし、(中央値y, 支持列数) の
    リストをy昇順で返す。支持列数 = そのクラスタに罫線を出した列の数
    （同一列の割れた罫線2本は1票）。
    """
    points = sorted(
        (y, col) for col, rules in enumerate(raw) for y in rules
    )
    clusters: list[list[tuple[int, int]]] = []
    for y, col in points:
        if clusters and y - clusters[-1][-1][0] <= RULE_CLUSTER_GAP_PX:
            clusters[-1].append((y, col))
        else:
            clusters.append([(y, col)])
    return [
        (float(np.median([y for y, _ in c])), len({col for _, col in c}))
        for c in clusters
    ]


def _pooled_faint_rules(
    column_images: list[np.ndarray],
    raw: list[list[int]],
    strong_ys: list[float],
) -> tuple[list[tuple[float, float]], list[float]]:
    """
    本体の薄い罫線をドリフト整列プーリングで探す（POOLED_RULE_MIN_FRAC の
    コメント参照）。既知の強い罫線への割当差から列ごとのドリフトを求め、
    全列の行方向インク率プロファイルをテンプレート座標系に整列して平均、
    「高く鋭いピーク」だけを罫線候補として返す。
    戻り値: (候補 [(y, ピーク値)] , 列ごとのドリフト)
    """
    offsets: list[float] = []
    h = column_images[0].shape[0]
    pooled = np.zeros(h)
    for img, rules in zip(column_images, raw):
        diffs = [
            min(rules, key=lambda r: abs(r - t)) - t
            for t in strong_ys
            if rules and abs(min(rules, key=lambda r: abs(r - t)) - t) <= 25
        ]
        off = float(np.median(diffs)) if diffs else 0.0
        offsets.append(off)
        prof = binarize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).mean(axis=1) / 255.0
        pooled += np.interp(np.arange(h), np.arange(h) - off, prof)
    pooled /= len(column_images)

    candidates = []
    is_rule = pooled > POOLED_RULE_MIN_FRAC
    y = 0
    while y < h:
        if is_rule[y]:
            y0 = y
            while y < h and is_rule[y]:
                y += 1
            center = (y0 + y) / 2
            if (y - y0 <= POOLED_RULE_MAX_THICKNESS
                    and all(abs(center - s) > 20 for s in strong_ys)):
                candidates.append((center, float(pooled[y0:y].max())))
        else:
            y += 1
    return candidates, offsets


def _voting_columns(raw: list[list[int]], expected: int) -> list[list[int]]:
    """
    クラスタリングに投票させる列を選ぶ。**罫線が異常に多い列は列ではない**
    （ページ端の余白・綴じ影など）ので投票から外す。

    経緯（2026-07-16、page22_right）: 最左に列でないもの（見出し帯の
    綴じ際のインクを拾った center_x=8 の「列」。窓の半分以上がページ外）が
    検出され、そこから**35本**の偽線が出た。偽線はページ全体に散らばる
    ため、**本物のクラスタとクラスタの隙間を埋めて連鎖併合を起こす**
    （実測: 本来 15 本のクラスタが 13 本に潰れ、テンプレートを構築できず
    停止した）。この列を投票から外すと、残る14列は 15 本ちょうどで一致する。

    クラスタリングは「支持列数の多数決」なので少数の外れ値には強いが、
    偽線が**クラスタの隙間を埋める**形の汚染には多数決が効かない
    （クラスタの個数自体が変わってしまうため）。だから投票前に落とす。

    閾値は expected の2倍。通常の列は expected±1本（page22_right の実測で
    14〜16本／期待15本）で、余白列だけが桁違いに多い。全列が閾値を超える
    ような場合は判断材料がないので、元の全列をそのまま返す。
    """
    kept = [rr for rr in raw if len(rr) <= expected * 2]
    return kept if len(kept) >= max(2, len(raw) / 2) else raw


def _consensus_template(
    raw: list[list[int]],
    expected: int,
    column_images: list[np.ndarray],
    band_y: tuple[float, float] | None,
) -> tuple[np.ndarray, dict[int, list[float | None]]] | None:
    """
    合意方式でテンプレートを構築する（クラスタリングの狙いは
    ROW_RULE_MIN_FRACS のコメント参照）。

    1. 過半の列に支持されたクラスタだけを候補にする
    2. 多すぎれば支持の少ない順に落とす（偽線は支持が低い）
    3. 足りなければ2段階で救済する:
       本体の薄い罫線 = ドリフト整列プーリング（_pooled_faint_rules）、
       最上段 = 見出し帯より上の窓に限った低閾値検出（_rescue_top_rules）
    4. 整合検証（_template_aligned）を通ったものだけ採用。通らなければ
       最弱支持の1本を外した変種でも試す（偽線が過半の支持を得る場合が
       ある。実例: page09_left の割れた下罫線、支持8/16）
    戻り値: (テンプレート, 救済線の {テンプレート内index: 列別y系列})。
    失敗は None。
    """
    # 投票は「列でないもの」を除いた集合で行う（_voting_columns 参照）。
    # 救済（_pooled_faint_rules / _rescue_top_rules）は全列を対象にした
    # ままにする: そちらは列ごとの系列を返す仕組みで、偽線による連鎖併合の
    # 問題が無く、列数を減らすと救済の閾値がずれるため。
    voting = _voting_columns(raw, expected)
    n_cols = len(column_images)
    n_vote = len(voting)
    strong = [c for c in _cluster_rules(voting) if c[1] >= max(2, n_vote / 2)]
    # 見出し帯より上で表の上枠になれるのは帯に最も近い1本だけ。それより上は
    # ページの飾り罫・柱の罫（昭和7春 1036107 で y≈32 に全列で出る）なので落とす。
    # 6秋の巻は帯より上に1本しか無いので挙動は変わらない。
    if band_y is not None:
        above = [c for c in strong if c[0] < band_y[0]]
        if len(above) > 1:
            nearest = max(above, key=lambda c: c[0])
            strong = [c for c in strong if c[0] >= band_y[0] or c is nearest]
    # ページ下端際の線（綴じ・裁ち落としの影や台紙の縁）は表の罫線ではない。
    # 昭和7春 1036107 では表の下枠の下、下端から 20〜50px に全列で出て、15本目の
    # 罫線として採られ、本物の薄い罫線（登録区分と父馬の間など）が落ちて全列で
    # セルが1つずれた（10ページ中8ページ）。他の巻の下枠は下端から 85px 以上。
    h_img = column_images[0].shape[0]
    strong = [c for c in strong if c[0] < h_img - BOTTOM_EDGE_MARGIN_PX]
    while len(strong) > expected:
        strong.remove(min(strong, key=lambda c: (c[1], -c[0])))

    variants = [strong]
    if len(strong) == expected:
        weakest = min(strong, key=lambda c: (c[1], -c[0]))
        variants.append([c for c in strong if c is not weakest])

    for variant in variants:
        ys = [c[0] for c in variant]
        overrides: dict[float, list[float | None]] = {}

        if len(ys) < expected:
            cands, offsets = _pooled_faint_rules(column_images, raw, ys)
            for y, _peak in sorted(cands, key=lambda t: -t[1]):
                if len(ys) >= expected:
                    break
                ys.append(y)
                overrides[y] = [y + off for off in offsets]
            ys.sort()

        if len(ys) < expected:
            # 過半には届かないが複数列が一致して出した線（薄い罫線が一部の列でだけ
            # 閾値を越えた）。実測 昭和7春 koma122右: 体高と産地の間の罫線が
            # 14列中6列でだけ検出され、プーリングでもピークが閾値未満だった。
            # 縦書きの本文はインク率0.55を越える行を作らないので、数列の一致で十分。
            medium = sorted(
                (c for c in _cluster_rules(voting)
                 if max(3, n_vote / 4) <= c[1] < max(2, n_vote / 2)
                 and c[0] < h_img - BOTTOM_EDGE_MARGIN_PX
                 and (band_y is None or c[0] > band_y[1])
                 and all(abs(c[0] - y) > RULE_CLUSTER_GAP_PX for y in ys)),
                key=lambda c: -c[1])
            for y, _support in medium:
                if len(ys) >= expected:
                    break
                ys.append(y)
            ys.sort()

        if (len(ys) == expected - 1 and band_y is not None
                and (not ys or ys[0] > band_y[0])):
            cand = _rescue_top_rules(column_images, band_y[0])
            found = [v for v in cand if v is not None]
            top_y = None
            if len(found) >= n_cols / 2:
                top_y = float(np.median(found))
            elif (len(found) >= 2
                  and max(found) - min(found) <= RULE_CLUSTER_GAP_PX):
                # 最上枠が極端に薄く、過半列で検出できないページの救済
                # （実測 koma125左: per-col 3/14・ドリフト整列プーリングでも
                # ピーク0.06 と検出限界以下。成功ページは 0.10〜0.29）。上端窓
                # （見出し帯より上）には本文が無いので、少数でも近接一致した
                # 候補は本物の最上枠とみなせる（偽陽性になりにくい）。最上枠の
                # y位置は馬名セルに余白が乗るだけでOCRに影響しない。
                top_y = float(np.median(found))
            if top_y is not None:
                ys.append(top_y)
                ys.sort()
                overrides[top_y] = cand

        if len(ys) != expected:
            continue
        template = np.array(ys)
        if not _template_aligned(template, band_y):
            continue
        idx_overrides = {
            int(np.argmin(np.abs(template - y))): series
            for y, series in overrides.items()
        }
        return template, idx_overrides
    return None


def select_table_columns(
    column_images: list[np.ndarray], n_cells: int, min_frac: float = 0.40
) -> list[int]:
    """
    表の列だけを残すための index リストを返す（端から落とす）。

    左ページの余白には節の見出し（例「イ 駈歩、障碍」、昭和7年の巻）が縦書きで
    あり、見出し帯に掛かると列として検出される。表の外の「列」は、表の水平罫線
    （過半の列が共有する位置）をほとんど持たない。大きな見出し文字の横画が
    罫線もどきとして検出されることはあるが、表の罫線の位置には揃わない
    （実測 koma121左 1026115: 余白の2列が表の罫線と一致したのは 0〜3本）。
    そこで、過半の列で検出された罫線クラスタとの一致本数が期待本数の半分に
    満たない列を、端から順に落とす（内側の列は対象外）。
    """
    expected = n_cells + 1
    raw = [find_row_rules(img, min_frac=min_frac) for img in column_images]
    shared = [y for y, n in _cluster_rules(raw) if n >= max(2, len(raw) / 2)]

    def hits(rules: list[int]) -> int:
        return sum(1 for y in shared
                   if any(abs(r - y) <= RULE_CLUSTER_GAP_PX for r in rules))

    counts = [hits(r) for r in raw]
    lo, hi = 0, len(counts)
    while hi - lo > 2 and counts[lo] < expected / 2:
        lo += 1
    while hi - lo > 2 and counts[hi - 1] < expected / 2:
        hi -= 1
    return list(range(lo, hi))


def build_row_grid(
    column_images: list[np.ndarray],
    n_cells: int,
    header_band_frac: tuple[float, float] | None = None,
) -> list[list[int]]:
    """
    ページ内の全列画像から、列ごとの確定罫線位置（n_cells+1 本）を返す。

    罫線位置はページ湾曲・傾きにより列インデックスに対してほぼ線形に
    シフトする（実測 ~1.2px/列）ため:
      1. 全列の検出罫線の合意（支持列数によるクラスタ選別 +
         薄い最上段の救済。_consensus_template）でテンプレートを作る
      2. 各列の検出値をテンプレートに最近傍割当する（対応がなければ欠測）
      3. 罫線ごとに列インデックスに対する線形トレンドへロバストフィットし
         （_smooth_drifts を流用）、欠測・外れ値をフィット値で補完する
    凡例列など罫線パターンが異なる列も、外れ値としてフィット値で補完される。

    header_band_frac（見出し帯の高さ割合。segment_page と同じ値）は
    テンプレートの整合検証のアンカー（帯より上に罫線がちょうど1本）と
    最上段救済の窓に使う。必ず渡すこと（None は検証が弱まる）。
    どの閾値でも整合するテンプレートが作れなければ例外（ずれたグリッドで
    OCRしてゴミを出すより、止まって目視確認を促す方が安全）。
    """
    expected = n_cells + 1
    h = column_images[0].shape[0]
    band_y = (
        (header_band_frac[0] * h, header_band_frac[1] * h)
        if header_band_frac else None
    )

    template = None
    overrides: dict[int, list[float | None]] = {}
    counts_log = []
    for min_frac in ROW_RULE_MIN_FRACS:
        raw = [find_row_rules(img, min_frac=min_frac) for img in column_images]
        counts_log.append((min_frac, [len(r) for r in raw]))
        result = _consensus_template(raw, expected, column_images, band_y)
        if result is not None:
            template, overrides = result
            break
    if template is None:
        raise ValueError(
            f"期待本数({expected})の罫線テンプレートを構築できませんでした"
            f"（合意方式・見出し帯との整合検証込み）。閾値ごとの検出本数: "
            f"{counts_log}。find_row_rules のパラメータかセル数"
            "（fields.yaml）、ページのレイアウト（名簿ではない可能性）を"
            "確認してください。"
        )

    # 割当の許容ずれ: 最小セル高の4割（隣の罫線に誤割当しない範囲）
    tol = float(np.min(np.diff(template))) * 0.4

    # 罫線ごとに列インデックス方向の系列を作り、ロバストフィットで補完
    per_line: list[list[float | None]] = []
    for j in range(expected):
        if j in overrides:
            # 救済線は通常検出に無い（薄い）ので救済時の系列を使う
            per_line.append(_smooth_drifts(overrides[j]))
            continue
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


# --- セルの左へのはみ出し（3巻実証。docs/pilot_3vol_design.md「列の切り出しのはみ出し」） ---
# 列は見出しの字の中心から決まった幅の窓で切る（build_column_bounds）。行は右→左に折り返すので、
# 行数の多いセルでは最後の行（母ノ父母の4行目・名前の折り返しの「ン」「ー」）が窓の左端を越える。
OVERFLOW_MAX_FRAC = 0.25     # 左へ広げてよい幅（列の間隔に対する比。実例の最大は 0.2）
OVERFLOW_FRAG_GAP_FRAC = 0.15  # 窓の端の塊を自分の行とみなす、自分の字までの隙間の上限
OVERFLOW_MERGE_GAP = 4       # これ未満の空白は同じ塊（行間の隙間は 2〜3px）
OVERFLOW_MIN_INK = 30.0      # これ未満のインクの塊はシミとして無視する


def _ink_runs(mask: np.ndarray) -> list[list[int]]:
    out: list[list[int]] = []
    x, w = 0, len(mask)
    while x < w:
        if mask[x]:
            x0 = x
            while x < w and mask[x]:
                x += 1
            if out and x0 - out[-1][1] < OVERFLOW_MERGE_GAP:
                out[-1][1] = x
            else:
                out.append([x0, x])
        else:
            x += 1
    return out


def left_overflow_x(cell_wide: np.ndarray, edge: int, pitch: float,
                    rule_margin: int = 8) -> int:
    """左へ edge px 広げて切ったセルで、自分の字が窓の左端（x=edge）を越えて続いていれば、
    その塊の左端（少し余白を足す）を返す。越えていなければ edge。

    窓の左端にかかる塊（空白 OVERFLOW_MERGE_GAP 未満でつながるインク）を C とする。
    - C が窓の内側へ深く入っている（pitch の 1/4 以上）: 自分の字がそのまま端を越えている。
    - C が端の小さな塊: 自分の字までの隙間が左隣の字までの隙間より狭く、pitch の 0.15 倍以下なら自分の行
      （名前の折り返しの「ン」）。左隣の列の字が窓の端にかかっているだけなら、自分の字まで広い空白がある。
    - C の左端が edge から pitch の 1/4 より遠い（左隣の列の字とつながっている）なら広げない。
    """
    gray = cv2.cvtColor(cell_wide, cv2.COLOR_BGR2GRAY)
    binary = binarize(gray)
    h = binary.shape[0]
    rows = binary[rule_margin:h - rule_margin] if h > rule_margin * 3 else binary
    dens = rows.sum(axis=0) / 255.0
    rs = [r for r in _ink_runs(dens > 2.0) if dens[r[0]:r[1]].sum() >= OVERFLOW_MIN_INK]
    hit = [i for i, r in enumerate(rs) if r[0] < edge + 3 and r[1] > edge - 3]
    if not hit:
        return edge
    i = hit[0]
    c0, c1 = rs[i]
    if c0 >= edge - 1 or edge - c0 > OVERFLOW_MAX_FRAC * pitch:
        return edge
    if c1 < edge + 0.25 * pitch:
        g_own = rs[i + 1][0] - c1 if i + 1 < len(rs) else None
        g_nb = c0 - rs[i - 1][1] if i > 0 else None
        if g_own is None or g_own > OVERFLOW_FRAG_GAP_FRAC * pitch or (
                g_nb is not None and g_own >= g_nb):
            return edge
    return max(0, c0 - 2)


def cells_with_left_overflow(page_bgr: np.ndarray, bounds: "ColumnBounds", rules: list[int],
                             extend: list[bool], pad: int = 3) -> list[np.ndarray]:
    """crop_cells と同じセルを返す。ただし extend が真のセルで、字が窓の左端を越えていれば
    左へ広げる（そのセルだけ幅が広くなる）。"""
    import dataclasses
    pitch = bounds.half_width * 2 - 12    # 窓の幅は列の間隔＋両側の余白 6px（build_column_bounds）
    ext = int(np.ceil(OVERFLOW_MAX_FRAC * pitch)) + 4
    base = crop_column_dewarped(page_bgr, bounds)
    wide = crop_column_dewarped(page_bgr, dataclasses.replace(
        bounds, center_x=bounds.center_x - ext / 2, half_width=bounds.half_width + ext / 2))
    out_w = base.shape[1]
    h = base.shape[0]
    cells = []
    for (y0, y1), ok in zip(zip(rules[:-1], rules[1:]), extend):
        ys = slice(max(0, y0 - pad), min(h, y1 + pad + 1))
        cell = base[ys]
        if ok:
            cw = wide[ys, :ext + out_w]
            x = left_overflow_x(cw, ext, pitch)
            if x < ext:
                cell = cw[:, x:]
        cells.append(cell)
    return cells


def _longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def detect_cell_line_bands(
    cell_bgr: np.ndarray,
    min_ink: float = 2.0,
    min_width: int = 8,
    merge_gap: int = 2,
    rule_margin: int = 8,
    group_gap: int = 15,
    edge_clip_width: int = 20,
    min_narrow_ink: float = 60.0,
    rule_run_px: int = 60,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """
    セル画像から縦書き行の帯（x0, x1）のリスト（左→右の昇順）と
    列方向インク射影を返す。切り出しは行わない（split_cell_lines が行う）。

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
    - さらに、空欄セルでは隣列のはみ込みだけが唯一の帯として残り、
      グループ選別では除去できない（比較対象の本文が無い）。はみ込みは
      セル境界で切られた「セル端に接する幅の狭い断片」として現れるため、
      端に接し幅 < edge_clip_width の帯は除去する（本物の行の幅は実測
      24〜37px。空欄セルをここで空と判定できないと、OCRがはみ込み片を
      読もうとして "[不明]" や創作的な値を返す温床になる）。
    - 長音「ー」1文字だけのぶら下げ折り返し（例: 「キングスター」の ー が
      行の左に細い縦画として組まれる）は幅 3〜7px しかなく min_width で
      シミと一緒に捨てられてしまう＝文字の機械的な取りこぼしになる。
      実測でインク量に明確な段差がある（ー・―は90px²超、シミ・句読点の
      断片は30px²以下）ため、幅 3px 以上かつインク量 min_narrow_ink 以上の
      細帯は救済する。ただし**通常幅の本文帯が1つも無いセルでは救済しない**:
      その場合の細い縦画は體高欄の「―」（記載なし＝空欄が正しい）であり、
      送ると「一」と誤読されるリスクだけがある（ぶら下げは必ず本文行に
      付随する、という資料の性質を利用した区別）。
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
        return [], np.zeros(w)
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

    # 縦罫線（ほぼ全高がインクの細い帯、またはインクが縦に長く途切れず続く細い帯）を
    # 除去。表の端の縦罫線はセルの一部の高さにだけ写り込むことがあり（実例: 7春 koma121右
    # 列0 の馬名セル。下半分だけに罫線）、全高の条件では残って、本文（小さな「イロハ」）より
    # インクが多いため本文として選ばれていた。文字は縦画でも1字分（〜40px）しか続かない
    # （3巻の全セルの細い帯で、文字は 60px 未満）。
    bands = []
    for x0, x1 in merged:
        peak = float(col_density[x0:x1].max())
        if x1 - x0 <= 12 and (peak > 0.75 * interior_h
                              or _longest_run(text_rows[:, x0:x1].any(axis=1)) >= rule_run_px):
            continue
        bands.append((x0, x1))

    # 幅による選別。細帯（ぶら下げの ー 等）はインク量と
    # 「通常幅の本文帯が存在するか」で救済する（docstring 参照）
    wide = [(x0, x1) for x0, x1 in bands if x1 - x0 >= min_width]
    if wide:
        bands = [
            (x0, x1) for x0, x1 in bands
            if x1 - x0 >= min_width
            or (x1 - x0 >= 3 and col_density[x0:x1].sum() >= min_narrow_ink)
        ]
    else:
        bands = wide

    # セル端で切られた隣列のはみ込み片を除去（docstring 参照）
    bands = [
        (x0, x1) for x0, x1 in bands
        if not ((x0 <= 1 or x1 >= w - 1) and x1 - x0 < edge_clip_width)
    ]
    if not bands:
        return [], col_density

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
    return list(bands), col_density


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
    min_narrow_ink: float = 60.0,
) -> list[np.ndarray]:
    """
    セル画像内の縦書きの「行」（縦のテキストライン）を検出し、
    **右から左の順**（=読み順）で切り出して返す。空セルなら空リスト。

    セル方式の実測で、複数行セルの読み順（右→左）をプロンプトで指示しても
    守られない・横書きとして読んで行間で文字が混ざる、という誤りが支配的
    だったため、行の分離と順序も機械側で確定させる。

    帯の検出は detect_cell_line_bands を参照。ここではその結果に対して:
    - 行同士が接触して1つの帯になることがあるため、max_line_width を
      超える帯は密度の谷で再帰的に分割する（1行の幅は実測で24〜33px）。
    - 漢字1文字の欄（性・毛色等）では偏と旁の間の縦隙間が行間ギャップと
      区別できない（例:「牝」が牛と匕に割れる）。行数の上限が既知の欄は
      max_lines で指定し、max_lines=1 の欄は分割せず本文全体を1行として
      返す。
    """
    spans = split_cell_line_spans(
        cell_bgr, min_ink=min_ink, min_width=min_width, merge_gap=merge_gap,
        rule_margin=rule_margin, max_line_width=max_line_width,
        group_gap=group_gap, max_lines=max_lines, min_narrow_ink=min_narrow_ink,
    )
    w = cell_bgr.shape[1]
    return [
        cell_bgr[:, max(0, x0 - pad):min(w, x1 + pad)] for x0, x1 in spans
    ]


def split_cell_line_spans(
    cell_bgr: np.ndarray,
    min_ink: float = 2.0,
    min_width: int = 8,
    merge_gap: int = 2,
    rule_margin: int = 8,
    max_line_width: int = 40,
    group_gap: int = 15,
    max_lines: int | None = None,
    min_narrow_ink: float = 60.0,
) -> list[tuple[int, int]]:
    """
    split_cell_lines が切り出す行の x 範囲 (x0, x1) を読み順（右→左）で返す。
    切り出し画像ではなく座標が要る用途（レビューUIでの行枠の可視化等）向け。
    分割ロジックの実体はこちら（split_cell_lines はこの座標で切るだけ）。
    """
    bands, col_density = detect_cell_line_bands(
        cell_bgr, min_ink=min_ink, min_width=min_width,
        merge_gap=merge_gap, rule_margin=rule_margin, group_gap=group_gap,
        min_narrow_ink=min_narrow_ink,
    )
    if not bands:
        return []

    # 1行と分かっている欄は分割せず、本文全体のバウンディングボックスを返す
    if max_lines == 1:
        return [(bands[0][0], bands[-1][1])]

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
    return lines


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


def split_spread_gutter(spread_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """見開き画像を綴じ目（幅の 40〜60% の範囲で最も暗い縦の帯）で (右ページ, 左ページ) に分ける。
    本を開いて撮った画像（個人送信資料）は綴じ目が中央からずれる（12春の別所蔵で約50px）。"""
    h, w = spread_bgr.shape[:2]
    gray = spread_bgr if spread_bgr.ndim == 2 else cv2.cvtColor(spread_bgr, cv2.COLOR_BGR2GRAY)
    x0, x1 = int(w * 0.4), int(w * 0.6)
    prof = gray[int(h * 0.1):int(h * 0.9), x0:x1].mean(axis=0)
    gut = x0 + int(np.argmin(prof))
    return spread_bgr[:, gut:], spread_bgr[:, :gut]


def segment_page(
    page_bgr: np.ndarray,
    header_band_frac: tuple[float, float] = (0.09, 0.15),
) -> list[np.ndarray]:
    """ページ画像から、右端を先頭とした列画像のリストを返す。"""
    bounds = build_column_bounds(page_bgr, header_band_frac=header_band_frac)
    return [crop_column_dewarped(page_bgr, b) for b in bounds]


# --- 巻ごとの型（セル高さの並び）への当てはめ（3巻実証。docs/pilot_3vol_design.md） ---
#
# build_row_grid は各ページの罫線をゼロから検出し、薄い罫線・偽線・影のたびに
# 例外規則を足してきた（CLAUDE.md §3.1・§3.13、昭和7春の下端際の偽線）。巻の中では
# 表の形はほぼ同じ（実測: セル高さのページ間ばらつき ±3px 以内、3巻とも）なので、
# 巻ごとに測った「型」を各ページに当てはめる。ページごとに推定するのは縮尺 a と
# 上下位置 b の2つだけで、型に合わない線（飾り罫・下端際の線・影）は自然に無視され、
# 検出できない薄い罫線は型の位置で補われる。
PATTERN_SCALE_RANGE = (0.94, 1.06)   # 同じ巻の中の縮尺の揺れ（スキャンの差）
PATTERN_MATCH_TOL_PX = 20            # 型の罫線と検出線の対応の許容（最小セル高 ~54px の4割弱）
PATTERN_EDGE_TOL_PX = 40             # 上枠・下枠（馬名・倶楽部セルは高さの揺れが大きい）
PATTERN_COLUMN_TOL_PX = 12           # 列ごとの湾曲を補正した後の許容
PATTERN_MAX_MISSING = 2              # 型の位置で補ってよい内側の罫線の数
PATTERN_MAX_RESIDUAL_PX = 12         # 型と検出の食い違いの許容（超えれば止める）


def _pattern_candidates(column_images: list[np.ndarray]) -> list[np.ndarray]:
    """列ごとの罫線候補（2つの閾値の和集合）。偽の候補は型に合わないので多くてよい。"""
    out = []
    for img in column_images:
        ys = sorted(set(find_row_rules(img, min_frac=ROW_RULE_MIN_FRACS[0]))
                    | set(find_row_rules(img, min_frac=ROW_RULE_MIN_FRACS[-1])))
        out.append(np.array(ys, dtype=float))
    return out


def _count_matches(cands: list[np.ndarray], pos: np.ndarray, tol: float) -> int:
    n = 0
    for c in cands:
        if len(c):
            n += int(np.sum(np.min(np.abs(c[:, None] - pos[None, :]), axis=0) <= tol))
    return n


def fit_row_pattern(
    cands: list[np.ndarray], heights: list[float]
) -> tuple[float, float]:
    """型（セル高さの並び）を罫線候補に当てはめ、y = a*Q + b の (a, b) を返す。

    当てはめは内側の罫線だけで行う（上枠・下枠は高さの揺れが大きく、下枠の外には
    下端際の偽線がある）。a は範囲内の格子探索、b は「候補 − a*Q」のヒストグラムの
    山から選び、一致した (列, 罫線) の数が最大のものを採る。
    """
    q = np.concatenate([[0.0], np.cumsum(heights)])
    inner = q[1:-1]
    pts = np.concatenate([c for c in cands if len(c)]) if any(len(c) for c in cands) \
        else np.zeros(0)
    if not len(pts):
        raise ValueError("罫線の候補が1本も検出できませんでした")
    best = (-1, 1.0, 0.0)
    for a in np.arange(PATTERN_SCALE_RANGE[0], PATTERN_SCALE_RANGE[1] + 1e-9, 0.0025):
        bs = (pts[:, None] - a * inner[None, :]).ravel()
        hist, edges = np.histogram(bs, bins=np.arange(bs.min() - 4, bs.max() + 8, 4.0))
        for i in np.argsort(hist)[-6:]:
            b = (edges[i] + edges[i + 1]) / 2
            score = _count_matches(cands, a * inner + b, PATTERN_MATCH_TOL_PX)
            if score > best[0]:
                best = (score, float(a), float(b))
    _, a, b = best
    # 一致した線の中央値で最小二乗に詰める
    for _ in range(2):
        xs, ys = [], []
        for qk in inner:
            pred = a * qk + b
            hits = [float(c[np.argmin(np.abs(c - pred))]) for c in cands
                    if len(c) and np.min(np.abs(c - pred)) <= PATTERN_MATCH_TOL_PX]
            if len(hits) >= 2:
                xs.append(qk)
                ys.append(float(np.median(hits)))
        if len(xs) >= 2:
            a, b = (float(v) for v in np.polyfit(xs, ys, 1))
    return a, b


def build_row_grid_pattern(
    column_images: list[np.ndarray],
    heights: list[float],
    header_band_frac: tuple[float, float] | None = None,
    info: dict | None = None,
) -> list[list[int]]:
    """巻の型を当てはめて、列ごとの罫線位置（len(heights)+1 本）を返す。

    1. ページ全体で型の (a, b) を当てはめる（fit_row_pattern）
    2. 列ごとの湾曲（列番号に対して滑らか）を、一致した線のずれの中央値から推定して
       線形トレンドに均す
    3. 各罫線・各列で、補正後の予測位置の近くの検出線を採り、列方向に均す
       （_smooth_drifts）。どの列でも見つからない線は型の位置で補う
    当てはめの検証（いずれかに反すれば例外＝止まって目視を促す）:
    - 型の位置で補った内側の罫線が PATTERN_MAX_MISSING 本以下
    - 検出と型の食い違いが PATTERN_MAX_RESIDUAL_PX 以下
    - 見出し帯（馬名）が馬名セルの中に収まる
    info を渡すと a・b・補った線・食い違いを書き込む（報告・点検用）。
    """
    n_rules = len(heights) + 1
    cands = _pattern_candidates(column_images)
    a, b = fit_row_pattern(cands, heights)
    q = np.concatenate([[0.0], np.cumsum(heights)])
    pred = a * q + b
    tols = [PATTERN_EDGE_TOL_PX if j in (0, n_rules - 1) else PATTERN_MATCH_TOL_PX
            for j in range(n_rules)]

    def nearest(c: np.ndarray, y: float, tol: float) -> float | None:
        if not len(c):
            return None
        k = int(np.argmin(np.abs(c - y)))
        return float(c[k]) if abs(c[k] - y) <= tol else None

    # 列ごとの湾曲（内側の罫線のずれの中央値）を線形トレンドに均す
    drifts: list[float | None] = []
    for c in cands:
        d = [h - pred[j] for j in range(1, n_rules - 1)
             if (h := nearest(c, pred[j], PATTERN_MATCH_TOL_PX)) is not None]
        drifts.append(float(np.median(d)) if len(d) >= 3 else None)
    col_drift = _smooth_drifts(drifts, max_residual=8.0)

    missing, residuals = [], []
    per_line: list[list[float]] = []
    for j in range(n_rules):
        tol = PATTERN_COLUMN_TOL_PX if 0 < j < n_rules - 1 else tols[j]
        series = [nearest(c, pred[j] + col_drift[i], tol) for i, c in enumerate(cands)]
        known = [s for s in series if s is not None]
        if len(known) >= 2:
            line = _smooth_drifts(series)
            if 0 < j < n_rules - 1:    # 上枠・下枠は位置の揺れが本来大きいので数えない
                residuals.append(abs(float(np.median(
                    [s - (pred[j] + col_drift[i]) for i, s in enumerate(series)
                     if s is not None]))))
        else:
            line = [float(pred[j] + col_drift[i]) for i in range(len(cands))]
            missing.append(j)
        per_line.append(line)

    inner_missing = [j for j in missing if 0 < j < n_rules - 1]
    max_res = max(residuals) if residuals else 0.0
    if info is not None:
        info.update(a=round(a, 4), b=round(b, 1), missing=missing,
                    max_residual=round(max_res, 1))
    problems = []
    if len(inner_missing) > PATTERN_MAX_MISSING:
        problems.append(f"型の位置で補った罫線が多すぎる {inner_missing}")
    if max_res > PATTERN_MAX_RESIDUAL_PX:
        problems.append(f"型と検出の食い違い {max_res:.1f}px")
    if header_band_frac is not None:
        h = column_images[0].shape[0]
        top, bottom = header_band_frac[0] * h, header_band_frac[1] * h
        if not (pred[0] < top and pred[1] > bottom):
            problems.append(
                f"見出し帯 {top:.0f}〜{bottom:.0f} が馬名セル {pred[0]:.0f}〜{pred[1]:.0f} に"
                "収まらない")
    if problems:
        raise ValueError("巻の型がこのページに当てはまりません: " + "; ".join(problems)
                         + f"（a={a:.4f}, b={b:.1f}）。画像を目視し、名簿のページか・"
                         "型（volumes.yaml の row_heights）が正しいかを確認してください。")

    grid = []
    for i, img in enumerate(column_images):
        h = img.shape[0]
        positions = sorted(int(round(per_line[j][i])) for j in range(n_rules))
        grid.append([min(max(p, 0), h - 1) for p in positions])
    return grid


def split_side_by_side(
    line_bgr: np.ndarray,
    min_width: int = 34,
    min_gap_frac: float = 0.25,
    pad: int = 3,
) -> list[np.ndarray]:
    """1本にまとめられた行画像が、実は左右に並ぶ2本の行なら、右→左の順に2枚に分ける。

    母ノ父母のぶら下げ小字（母の父の折り返し）は、母の母の行のすぐ右に上下の位置を
    重ねて組まれ、左右の隙間が数pxしかない。列方向の射影（split_cell_lines）では1本の
    帯になり、縦一直線の谷も無いので割れない（実例 6秋 page03左 列8「クヱーア」と
    「内洋、藤花」）。字の塊（連結成分）の横位置で2群に分け、大きな塊の横位置に
    min_gap_frac×行幅 以上の開きがあれば分ける。読点・濁点などの小さな塊は、いちばん
    近い大きな塊の側に付ける（縦書きの「、」は字の右上に付くので、横位置だけで決めると
    隣の行に取られる）。分けない場合は [line_bgr] を返す。
    """
    h, w = line_bgr.shape[:2]
    if w < min_width:
        return [line_bgr]
    gray = cv2.cvtColor(line_bgr, cv2.COLOR_BGR2GRAY) if line_bgr.ndim == 3 else line_bgr
    lo, hi = np.percentile(gray, 5), np.percentile(gray, 95)
    if hi - lo < 40:
        return [line_bgr]
    ink = (gray < (lo + hi) / 2).astype(np.uint8)
    # 字の中の小さな切れ目（画と画の間）を縦方向にだけつなぐ。横にもつなぐと、数pxしか
    # 離れていない隣の行の字と1つの塊になる（実例 6秋 page07左 列6「ル」と「チ」）。
    joined = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(joined, connectivity=8)
    # セルの上下の罫線（横長で薄い）は字ではない。2列の中間に横位置が来て隙間を埋めるので除く。
    comps = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 8
             and not (st[i, cv2.CC_STAT_WIDTH] >= 0.6 * w and st[i, cv2.CC_STAT_HEIGHT] <= 12)]
    if len(comps) < 2:
        return [line_bgr]
    areas = np.array([st[i, cv2.CC_STAT_AREA] for i in comps])
    big_min = max(40.0, 0.3 * float(np.median(areas[areas >= np.percentile(areas, 50)])))
    big = [i for i in comps if st[i, cv2.CC_STAT_AREA] >= big_min]
    if len(big) < 2:
        return [line_bgr]
    xs = sorted((cen[i][0], i) for i in big)
    char_area = 0.5 * float(np.median([st[i, cv2.CC_STAT_AREA] for i in big]))

    def is_line(grp: list[int]) -> bool:
        # 字1つ分以上あるか。縦書きの「、」は字の右に離れて付き（幅9px前後）、横位置だけ
        # 見ると1本の行に見える（実例 6秋 koma113右 父馬「サラ、ガロン」の「、」）。
        x0 = min(st[i, cv2.CC_STAT_LEFT] for i in grp)
        x1 = max(st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH] for i in grp)
        return sum(st[i, cv2.CC_STAT_AREA] for i in grp) >= char_area and x1 - x0 >= 10

    gaps = sorted(((xs[k + 1][0] - xs[k][0], k) for k in range(len(xs) - 1)), reverse=True)
    for gap, k in gaps:
        if gap < min_gap_frac * w:
            return [line_bgr]
        right = {i for _, i in xs[k + 1:]}
        left = {i for _, i in xs[: k + 1]}
        if is_line(list(right)) and is_line(list(left)):
            break
    else:
        return [line_bgr]

    def dist(a: int, b: int) -> float:
        ax, ay, aw, ah = st[a, :4]
        bx, by, bw, bh = st[b, :4]
        dx = max(0, max(ax, bx) - min(ax + aw, bx + bw))
        dy = max(0, max(ay, by) - min(ay + ah, by + bh))
        return float(np.hypot(dx, dy))

    for i in comps:
        if i in right or i in left:
            continue
        j = min(big, key=lambda b: dist(i, b))
        (right if j in right else left).add(i)
    out = []
    for grp in (right, left):
        mask = np.isin(lab, list(grp)) & (ink > 0)
        if not mask.any():
            continue
        xs_ = np.where(mask.any(axis=0))[0]
        x0, x1 = max(0, xs_[0] - pad), min(w, xs_[-1] + 1 + pad)
        img = line_bgr.copy()
        other = (ink > 0) & ~mask
        img[other] = 255
        out.append(img[:, x0:x1])
    return out if len(out) == 2 else [line_bgr]

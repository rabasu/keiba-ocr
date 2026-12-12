"""
reader_ndl.py

読み手B: NDLOCR-Lite v2 の文字認識部分（PARSeq, ONNX）で、既存の切り出し（Layer 1）の
行画像を読む。API不要・CPUのみ・同じ入力なら同じ出力。3巻実証の「独立した第二の読み」
（docs/pilot_3vol_design.md §4）。

要るもの:
- pip: onnxruntime, opencv-python, pyyaml, numpy
- ndl-lab/ndlocr-lite の clone（モデル .onnx と文字リスト NDLmoji.yaml）。
  場所は環境変数 NDLOCR_SRC（clone の src/ ディレクトリ）で指定する。

予備実験（昭和6秋 コマ112、全14項目）で効いた後処理だけを入れている:
- 行画像の上下を数px削る（セルの罫線が「一」「{」として読まれるのを防ぐ）。
  1字だけのセル（毛色・性・年齢）は削ると字が欠けて悪化するので削らない。
- 性・毛色は閉じた語彙に寄せる（PARSeq は 牝→北 の字形混同が多い）。
読み取り値の正規化（小書き・旧字体など）はここではせず、取り込み側でまとめて行う。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import cv2

import numpy as np
import yaml

from src import segment
from tools.eval_csv import normalize as _fold
from src.volumes import (
    KEIRO_VOCAB, SEI_VOCAB, Volume, cell_layout, expand_cells, volume_page_cells,
)

DEFAULT_NDLOCR_SRC = "/home/user/ndl-lab/ndlocr-lite/src"
MODEL_30 = "parseq-ndl-24x256-30-tiny-499epoch-261124.onnx"
MODEL_50 = "parseq-ndl-24x384-50-tiny-278epoch-261124.onnx"

# 削り（px）。1字セルは削らない。
TRIM_PX = 4
NO_TRIM_KEYS = {"keiro", "sei", "nenrei"}
# PARSeq の字形混同（実測）。性の欄でだけ使う。
SEI_CONFUSION = {"北": "牝", "壮": "牡", "牧": "牝", "化": "牝", "壯": "牡"}
STRIP_CHARS = "{}[]\\|「」｛｝［］"


class ParseqReader:
    """PARSeq の行認識。文字ごとの確率の最小値を確信度として返す。"""

    def __init__(self, ndl_src: str | None = None, rec30: str | None = None,
                 squeeze: bool = False):
        """rec30: 30字モデルの差し替え（追加学習したモデル。tools/reader_b_train.py）。
        省略時は環境変数 NDLOCR_REC30、それも無ければ国会図書館の公開モデル。
        squeeze: 字間の空白を詰めてから読む（squeeze_gaps）。そのように学習したモデルと組で使う。"""
        self.squeeze = squeeze
        import onnxruntime  # 遅延 import（読み手Bを使わない処理に依存を持ち込まない）

        src = Path(ndl_src or os.environ.get("NDLOCR_SRC", DEFAULT_NDLOCR_SRC))
        with open(src / "config" / "NDLmoji.yaml", encoding="utf-8") as f:
            self.charlist = list(yaml.safe_load(f)["model"]["charset_train"])
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sessions = {}
        rec30 = rec30 or os.environ.get("NDLOCR_REC30")
        for name in (MODEL_30, MODEL_50):
            path = Path(rec30) if (name == MODEL_30 and rec30) else src / "model" / name
            sess = onnxruntime.InferenceSession(
                str(path), opts, providers=["CPUExecutionProvider"])
            h, w = sess.get_inputs()[0].shape[2:]
            self.sessions[name] = (sess, int(h), int(w))

    def _run(self, img: np.ndarray, model: str) -> tuple[str, float]:
        sess, ih, iw = self.sessions[model]
        h, w = img.shape[:2]
        if h > w * 0.8:   # 縦書きの行は横に倒して読む（NDLOCR-Lite と同じ）
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if self.squeeze:
            img = squeeze_gaps(img)
        x = cv2.resize(img, (iw, ih), interpolation=cv2.INTER_LINEAR)
        x = np.ascontiguousarray(x[:, :, ::-1]).astype(np.float32) / 127.5 - 1.0
        x = x.transpose(2, 0, 1)[np.newaxis]
        logits = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob = e / e.sum(axis=1, keepdims=True)
        idx = prob.argmax(axis=1)
        stop = np.where(idx == 0)[0]
        end = int(stop[0]) if stop.size else len(idx)
        text = "".join(self.charlist[i - 1] for i in idx[:end].tolist())
        # 確信度: 読んだ字（と終端記号）の確率の最小値
        n = min(len(idx), end + 1)
        conf = float(prob[np.arange(n), idx[:n]].min()) if n else 0.0
        return text, conf

    def read_line(self, img: np.ndarray) -> tuple[str, float]:
        if img is None or img.size == 0:
            return "", 0.0
        h, w = img.shape[:2]
        # 長い行（字数がおよそ縦横比で25字超）は50字モデルで読む
        long_line = max(h, w) / max(1, min(h, w)) > 25
        return self._run(img, MODEL_50 if long_line else MODEL_30)


def squeeze_gaps(img: np.ndarray, ratio: float = 0.3) -> np.ndarray:
    """横に倒した行画像（横長）から、字と字の間の長い空白を詰める。

    馬名は欄いっぱいに字間を空けて組まれ（4字で約520px）、モデルの入力幅256に縮めると字が
    約半分になり濁点が潰れる（実測、docs/reader_b_training.md）。空白は情報を持たないので、
    行の太さの ratio 倍を超える空白の列を ratio 倍まで縮め、その分字を大きく残す。
    字の中の隙間（偏と旁の間など）はこれより狭いので詰めない。"""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    lo, hi = np.percentile(gray, 5), np.percentile(gray, 95)
    if hi - lo < 40:                     # ほぼ無地（空欄の汚れ程度）は触らない
        return img
    ink = (gray < (lo + hi) / 2).sum(axis=0) > 1
    gmax = max(3, int(round(h * ratio)))
    keep = np.ones(w, bool)
    x = 0
    while x < w:
        if ink[x]:
            x += 1
            continue
        e = x
        while e < w and not ink[e]:
            e += 1
        if e - x > gmax:                 # 長い空白は中央を残して gmax 幅に
            keep[x + gmax // 2: e - (gmax - gmax // 2)] = False
        x = e
    return img[:, keep] if keep.sum() >= 8 else img


def _trim(img: np.ndarray, px: int) -> np.ndarray:
    h = img.shape[0]
    return img[px:h - px] if px and h > 2 * px + 8 else img


def _snap_keiro(t: str) -> str:
    """毛色を閉じた語彙に寄せる。旧字体（黑鹿）は新字体に畳んでから照合する
    （畳まないと「鹿」に寄って黒鹿を取りこぼす。実測 6秋 koma112左）。"""
    tf = _fold(t, fold_variants=True)
    for v in KEIRO_VOCAB:
        if v in tf:
            return v
    return t


def _post(text: str, keys: list[str]) -> str:
    t = text.strip().strip(STRIP_CHARS)
    if keys == ["sei"]:
        t = "".join(SEI_CONFUSION.get(c, c) for c in t)
        for v in SEI_VOCAB:
            if v in t:
                return v
    if keys == ["keiro"]:
        return _snap_keiro(t)
    if len(keys) > 1 and "sei" in keys:   # 毛色・性・年齢の複合欄
        t = "".join(SEI_CONFUSION.get(c, c) for c in t)
    return t


# --- 罫線・汚れの「一」 -------------------------------------------------------------
# 読み手Bは、行画像の上下に残った罫線や汚れを「一」と読む（昭和6秋の正解データとの
# 比較で、父馬の誤りの過半・特徴の誤りの大半・年齢「八一」等がこれ）。行の切り出しを
# 削り込むと本物の字の端も落ちるので、読んだ後に字種の文脈で落とす。読み手Aは独立に
# 読むので、この規則はBにだけ掛ける（2人の読みを同じ規則で寄せない）。
_NUM_FOR_TRAIL = "十第百"          # 行末の「一」が本物になりうる直前の字（第二十一・第一）
_LEG_NUM = "二三四五六七八九"
DASH_NAME_FIELDS = {"uma_mei", "chichi_uma", "haha_uma", "haha_no_fubo", "sanchi",
                    "shutsuba_club_mei"}



def _strip_line_dashes(s: str, keep_trailing_after: str = _NUM_FOR_TRAIL,
                       trailing: bool = True):
    lead = trail = False
    while s.startswith("一") and len(s) > 1 and s[1] not in "十〇":
        s, lead = s[1:], True
    while (trailing and s.endswith("一") and len(s) > 1 and s[-2] not in keep_trailing_after):
        s, trail = s[:-1], True
    return s, lead, trail


def clean_dashes(value: str, field: str) -> str:
    """罫線由来の「一」を落とす（冪等）。

    - 名前・産地・倶楽部: 各物理行の頭の「一」だけ。末尾の「一」は落とさない（2026-12-10。
      追加学習したモデルは罫線を「一」と読まなくなり、末尾を落とす規則は本物の「一」
      （ギドラン四一・第二世ピルートノ一・鵯一）を消すだけになっていた。5巻の後処理前の読みで
      正解データと比べ、落として正しくなるセル 0、誤りになるセル 14）。
    - 年齢: 頭と末尾（「一〇」「十一」は残す）。
    - 特徴: 行の頭・末尾、項目の頭、「前後左右・数」の前の「一」。脚の白「一白」は
      行の境目で割れていても1つだけ残す。
    - 体高・勝利度数・登録区分は「一」が本物の値なので触らない。
    """
    if not value or "一" not in value:
        return value
    lines = value.split("／")
    if field in DASH_NAME_FIELDS:
        out = [_strip_line_dashes(ln, trailing=False)[0] for ln in lines]
        return "／".join(x for x in out if x)
    if field == "nenrei":
        return _strip_line_dashes(value.replace("／", ""), keep_trailing_after="十")[0]
    if field == "tokuchou":
        res = [list(_strip_line_dashes(ln, keep_trailing_after="")) for ln in lines]
        for a, b in zip(res, res[1:]):
            if (a[2] or b[1]) and b[0].startswith("白") and a[0] \
                    and a[0][-1] not in _LEG_NUM + "一":
                if a[2]:
                    a[0] += "一"
                else:
                    b[0] = "一" + b[0]
        v = "／".join(r[0] for r in res if r[0])
        v = re.sub(r"(^|[、 ])一+", r"\1", v)
        v = re.sub(r"一+(?=[前後左右二三四一])", "", v)
        v = re.sub(rf"(?<=[{_LEG_NUM}])一+", "", v)
        return v
    return value


_KATA = re.compile(r"[ァ-ヶー]")
_BAR_CHARS = set("-_|{}~!1lI")


def _is_lone_bar(t: str) -> bool:
    return bool(t) and set(t) <= _BAR_CHARS


def clean_row(row: dict) -> dict:
    for f in list(row):
        if not f.startswith("conf_") and isinstance(row[f], str):
            row[f] = clean_dashes(row[f], f)
    return row


# 左右に並んだ2本の行が1本にまとめられていたら分ける項目（ぶら下げ小字。segment.split_side_by_side）。
# 環境変数 NDLOCR_SIDE_SPLIT（カンマ区切り。空なら分けない）で差し替えられる（効果の測定用）。
SIDE_SPLIT_KEYS = {"haha_no_fubo", "uma_mei"}


def cell_lines(cell_img: np.ndarray, cell: dict) -> list[np.ndarray]:
    """セル画像を右→左の行画像に分ける（読み取りと教材づくりで共通）。"""
    lines = segment.split_cell_lines(cell_img, max_lines=cell["max_lines"],
                                     min_narrow_ink=cell.get("min_ink", RESIDUAL_MIN_INK))
    env = os.environ.get("NDLOCR_SIDE_SPLIT")
    keys = set(filter(None, env.split(","))) if env is not None else SIDE_SPLIT_KEYS
    if set(cell["keys"]) & keys:
        lines = [part for ln in lines for part in segment.split_side_by_side(ln)]
    return lines


# 行検出（NDLOCR-Lite のレイアウト検出 DEIM）を併用する項目。母ノ父母は 7春 で行どうしが
# 接して空白が無く、列方向の射影では2行が1行に融合する・短いぶら下げ片が落ちる
# （docs/pilot_3vol_design.md「母ノ父母の行の切り出し」）。
DETECT_KEYS = {"haha_no_fubo"}
# 箱で切るときに、箱の外に残ったインクも行として足す（union_lines）。箱＋残りの行が行分割より
# 多ければそれで読む。環境変数 NDLOCR_UNION_CUT=0 で以前の読み方（箱の数だけで比べる。効果の測定用）。
UNION_CUT = os.environ.get("NDLOCR_UNION_CUT", "1") != "0"
DEIM_MODEL = "deim-s-1024x1024-261124.onnx"
EDGE_PX = 8


def _overlap(a, b) -> float:
    """重なりの面積を、小さい方の箱の面積で割った値（大きい箱の一部を切った重複も拾う）。"""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small else 0.0


class LineDetector:
    """DEIM で行の箱を出す。1ページ分の同じ欄のセルを横に並べた帯で検出する
    （ページに近い縮尺のときが最もよく当たる。セル1つずつ・拡大は悪化した）。"""

    def __init__(self, ndl_src: str | None = None):
        import sys
        src = Path(ndl_src or os.environ.get("NDLOCR_SRC", DEFAULT_NDLOCR_SRC))
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        from deim import DEIM  # NDLOCR-Lite の clone（読み手Bの文字認識と同じ場所）
        self.det = DEIM(str(src / "model" / DEIM_MODEL), str(src / "config" / "ndl.yaml"),
                        score_threshold=0.2, conf_threshold=0.2, iou_threshold=0.4)

    def cell_boxes(self, cells: list[np.ndarray],
                   widths: list[int] | None = None) -> list[list[tuple]]:
        """セル（右→左の列順）ごとに、行の箱 (x0, y0, x1, y1) を右→左に並べて返す。

        widths は列の窓の幅（列ごと）。左へのはみ出しを広げたセル（volume_page_cells）は、
        窓の幅に切ってから並べる（広げたセルがあると帯の並びが変わり、同じページの他のセルの
        検出まで変わった。12春155右 列13）。窓の外に出た行は union_lines の「箱の外の残り」で拾う。"""
        if not cells:
            return []
        offs = [0] * len(cells)
        if widths is not None:
            offs = [max(0, c.shape[1] - wd) for c, wd in zip(cells, widths)]
            cells = [c[:, o:] for c, o in zip(cells, offs)]
        h = max(c.shape[0] for c in cells)
        w = max(c.shape[1] for c in cells)
        padded = [cv2.copyMakeBorder(c, 0, h - c.shape[0], 0, w - c.shape[1],
                                     cv2.BORDER_CONSTANT, value=(255, 255, 255)) for c in cells]
        strip = np.hstack(padded[::-1])   # 右の列が右に来るように並べる
        n = len(cells)
        per: list[list[tuple]] = [[] for _ in range(n)]
        for d in self.det.detect(strip):
            if not str(d["class_name"]).startswith("line"):
                continue
            x0, y0, x1, y1 = (int(v) for v in d["box"])
            k = int(((x0 + x1) / 2) // w)
            cx = (x0 + x1) / 2 - k * w
            # 中心がセルの端に寄った箱は隣の列のはみ出し（3巻の全ページで端から8px未満の
            # 箱6本はすべてそれ。本物の行は12px以上内側）
            if 0 <= k < n and EDGE_PX <= cx <= w - EDGE_PX:
                o = offs[n - 1 - k] - k * w
                per[n - 1 - k].append((x0 + o, y0, x1 + o, y1, float(d["confidence"])))
        out = []
        for boxes in per:
            kept = []
            for b in sorted(boxes, key=lambda b: -b[4]):   # 同じ行の二重の箱を落とす
                if all(_overlap(b, o) < 0.5 for o in kept):
                    kept.append(b)
            out.append(sorted((b[:4] for b in kept), key=lambda b: -(b[0] + b[2])))
        return out


def detected_lines(cell_img: np.ndarray, boxes: list[tuple]) -> list[np.ndarray]:
    w = cell_img.shape[1]
    return [cell_img[max(0, y0 - 2):y1 + 2, max(0, x0 - 1):min(w, x1 + 1)]
            for x0, y0, x1, y1 in boxes]


RESIDUAL_MIN_INK = 60.0      # 箱の外に残ったインクを行とみなす下限（segment の細帯救済と同じ）
RESIDUAL_BOX_MARGIN = 2      # 箱の左右をこれだけ広げてから外を見る（箱の縁からはみ出た画の欠片を拾わない）


def residual_spans(cell_img: np.ndarray, boxes: list[tuple], rule_margin: int = 8,
                   rule_run_px: int = 60, edge_clip_width: int = 20,
                   min_ink: float = RESIDUAL_MIN_INK) -> list[tuple[int, int]]:
    """行検出の箱が覆っていない x 範囲に残ったインクの帯（行検出が拾わない1字だけの「ー」、
    箱の漏れた行）。罫線・セル端のはみ込み・シミは segment.detect_cell_line_bands と同じ基準で捨てる。"""
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    binary = segment.binarize(gray)
    h, w = binary.shape
    rows = binary[rule_margin:h - rule_margin] if h > rule_margin * 3 else binary
    covered = np.zeros(w, dtype=bool)
    for x0, _, x1, _ in boxes:
        covered[max(0, x0 - RESIDUAL_BOX_MARGIN):min(w, x1 + RESIDUAL_BOX_MARGIN)] = True
    dens = rows.sum(axis=0) / 255.0
    ink = (dens > 2.0) & ~covered
    runs, x = [], 0
    while x < w:
        if ink[x]:
            x0 = x
            while x < w and ink[x]:
                x += 1
            if runs and x0 - runs[-1][1] <= 2 and not covered[runs[-1][1]:x0].any():
                runs[-1][1] = x              # かすれで割れた画をつなぐ（箱を挟んだものはつながない）
            else:
                runs.append([x0, x])
        else:
            x += 1
    # 点々と散ったシミ（小さな黒い点の集まり）は、帯全体のインクは多くても1つ1つの塊が小さい。
    # 字の画（1字だけの「ー」でも縦の棒1本）は1つの塊として RESIDUAL_MIN_INK 以上ある
    # （実例: 7秋 koma122左 列5「内サラ、ロングトム」の右に散ったシミ）
    n_lab, labels, cc_stats, _ = cv2.connectedComponentsWithStats((rows > 0).astype(np.uint8),
                                                                  connectivity=8)
    out = []
    for x0, x1 in runs:
        lab = labels[:, x0:x1]
        sizes = np.bincount(lab[lab > 0], minlength=n_lab)   # 帯の中にある各塊の画素数
        if sizes.max(initial=0) < min_ink:
            continue
        if x1 - x0 < 3 or dens[x0:x1].sum() < min_ink:
            continue                                   # シミ・画の欠片
        if (x0 <= 1 or x1 >= w - 1) and x1 - x0 < edge_clip_width:
            continue                                   # セル端で切られた隣の列のはみ込み
        if x1 - x0 <= 12 and segment._longest_run(rows[:, x0:x1].any(axis=1)) >= rule_run_px:
            continue                                   # 縦罫線
        out.append((x0, x1))
    return out


def union_lines(cell_img: np.ndarray, boxes: list[tuple], pad: int = 3,
                min_ink: float = RESIDUAL_MIN_INK) -> list[np.ndarray]:
    """行検出の箱で切った行に、箱の外に残った帯（全高で切る）を足し、右→左に並べる。"""
    h, w = cell_img.shape[:2]
    items = [((x0 + x1) / 2, cell_img[max(0, y0 - 2):y1 + 2, max(0, x0 - 1):min(w, x1 + 1)])
             for x0, y0, x1, y1 in boxes]
    items += [((x0 + x1) / 2, cell_img[:, max(0, x0 - pad):min(w, x1 + pad)])
              for x0, x1 in residual_spans(cell_img, boxes, min_ink=min_ink)]
    return [im for _, im in sorted(items, key=lambda t: -t[0])]


def _read_lines(reader: ParseqReader, lines: list[np.ndarray], keys: list[str],
                px: int) -> tuple[list[str], list[float]]:
    texts, cs = [], []
    for ln in lines:
        t, c = reader.read_line(_trim(ln, px))
        t = _post(t, keys)
        # 英数字・記号だけの行は罫線・ノンブル・汚れの誤読（原本の本文に
        # 算用数字・ラテン文字は無い。特徴欄の烙印「S」は他の字と同じ行に出る）。
        # ただし名前の折り返しの「ー」1字だけの行（キリーグレ／ー）は、ほぼ空の
        # 行画像になり「-」「}}}」と読まれる。カナに続く棒状の行は「ー」とみなす。
        if t and all(ord(ch) < 128 for ch in t):
            if (_is_lone_bar(t) and texts and _KATA.match(texts[-1][-1])
                    and set(keys) <= DASH_NAME_FIELDS):
                t = "ー"
            else:
                continue
        if t.strip("、"):          # 読点だけの行は汚れ・隣の行のはみ出し
            texts.append(t)
            cs.append(c)
    return texts, cs


def read_page(
    reader: ParseqReader, page_bgr: np.ndarray, vol: Volume,
    detector: LineDetector | None = None,
) -> list[dict]:
    """1ページを読む。戻り値は列ごとの dict（column_index・各項目・conf_各項目）。

    列の並びは右→左（読み順）。切り出しは読み手A・確認画面と共通の
    volume_page_cells（表の外の列を落として 0 から振り直し、行は巻の型を当てはめる。最後の行が列の窓の左端を越えるセルは左へ広げる）。
    """
    layout = cell_layout(vol)
    n = len(layout)
    cols, grid, page_cells = volume_page_cells(page_bgr, vol)
    # 行検出の箱（欄ごと・列ごと）。今の行分割で読めた行より多くの行を見つけたセルだけ
    # 箱で切って読み直す
    # （箱で全部切ると、きつい切り出し・二重の箱で字の誤読が増える。実測で6秋が悪化）。
    det_boxes = {}
    if detector is not None:
        for j, cell in enumerate(layout):
            if set(cell["keys"]) & DETECT_KEYS:
                det_boxes[j] = detector.cell_boxes([cells[j] for cells in page_cells],
                                                   [col.shape[1] for col in cols])
    rows = []
    for ci, col in enumerate(cols):
        values, confs = [], []
        for j, (cell_img, cell) in enumerate(zip(page_cells[ci], layout)):
            px = 0 if set(cell["keys"]) & NO_TRIM_KEYS else TRIM_PX
            texts, cs = _read_lines(reader, cell_lines(cell_img, cell), cell["keys"], px)
            boxes = det_boxes[j][ci] if j in det_boxes else []
            union = (union_lines(cell_img, boxes, min_ink=cell["residual_min_ink"])
                     if boxes and UNION_CUT else [])
            if len(union) > len(texts):
                # 箱と、箱の外に残ったインク（行検出が拾わない1字だけの「ー」など）で数えた行が、
                # 行分割より多い（行どうしが接している・「ー」が隣の行と2px以内で接している）
                texts, cs = _read_lines(reader, union, cell["keys"], px)
            elif not UNION_CUT and len(boxes) > len(texts):
                texts, cs = _read_lines(reader, detected_lines(cell_img, boxes),
                                        cell["keys"], px)
            values.append("／".join(texts))
            confs.append(min(cs) if cs else 1.0)
        row = {"column_index": ci}
        row.update(expand_cells(layout, values))
        # 複合欄（毛色・性・年齢）から分けた毛色も閉じた語彙に寄せる（頭に付く
        # 罫線の「一」などを落とす）
        row["keiro"] = _snap_keiro(row["keiro"])
        clean_row(row)
        for cell, c in zip(layout, confs):
            for k in cell["keys"]:
                row[f"conf_{k}"] = round(c, 4)
        rows.append(row)
    return rows

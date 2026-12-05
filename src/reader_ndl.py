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
from pathlib import Path

import cv2
import numpy as np
import yaml

from src import segment
from tools.eval_csv import normalize as _fold
from src.volumes import (
    KEIRO_VOCAB, SEI_VOCAB, Volume, cell_layout, expand_cells,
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

    def __init__(self, ndl_src: str | None = None):
        import onnxruntime  # 遅延 import（読み手Bを使わない処理に依存を持ち込まない）

        src = Path(ndl_src or os.environ.get("NDLOCR_SRC", DEFAULT_NDLOCR_SRC))
        with open(src / "config" / "NDLmoji.yaml", encoding="utf-8") as f:
            self.charlist = list(yaml.safe_load(f)["model"]["charset_train"])
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sessions = {}
        for name in (MODEL_30, MODEL_50):
            sess = onnxruntime.InferenceSession(
                str(src / "model" / name), opts, providers=["CPUExecutionProvider"])
            h, w = sess.get_inputs()[0].shape[2:]
            self.sessions[name] = (sess, int(h), int(w))

    def _run(self, img: np.ndarray, model: str) -> tuple[str, float]:
        sess, ih, iw = self.sessions[model]
        h, w = img.shape[:2]
        if h > w * 0.8:   # 縦書きの行は横に倒して読む（NDLOCR-Lite と同じ）
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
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


def read_page(
    reader: ParseqReader, page_bgr: np.ndarray, vol: Volume
) -> list[dict]:
    """1ページを読む。戻り値は列ごとの dict（column_index・各項目・conf_各項目）。

    列の並びは右→左（読み順）。表の外の列は select_table_columns で落とした上で
    0 から振り直す（Claude 側の出力も同じ切り出しを使えば index が揃う）。
    """
    layout = cell_layout(vol)
    n = len(layout)
    cols = segment.segment_page(page_bgr, header_band_frac=vol.header_band)
    keep = segment.select_table_columns(cols, n)
    cols = [cols[i] for i in keep]
    grid = segment.build_row_grid(cols, n, header_band_frac=vol.header_band)
    rows = []
    for ci, col in enumerate(cols):
        values, confs = [], []
        for cell_img, cell in zip(segment.crop_cells(col, grid[ci]), layout):
            lines = segment.split_cell_lines(cell_img, max_lines=cell["max_lines"])
            px = 0 if set(cell["keys"]) & NO_TRIM_KEYS else TRIM_PX
            texts, cs = [], []
            for ln in lines:
                t, c = reader.read_line(_trim(ln, px))
                t = _post(t, cell["keys"])
                # 英数字・記号だけの行は罫線・ノンブル・汚れの誤読（原本の本文に
                # 算用数字・ラテン文字は無い。特徴欄の烙印「S」は他の字と同じ行に出る）
                if t and all(ord(ch) < 128 for ch in t):
                    continue
                if t:
                    texts.append(t)
                    cs.append(c)
            values.append("／".join(texts))
            confs.append(min(cs) if cs else 1.0)
        row = {"column_index": ci}
        row.update(expand_cells(layout, values))
        # 複合欄（毛色・性・年齢）から分けた毛色も閉じた語彙に寄せる（頭に付く
        # 罫線の「一」などを落とす）
        row["keiro"] = _snap_keiro(row["keiro"])
        for cell, c in zip(layout, confs):
            for k in cell["keys"]:
                row[f"conf_{k}"] = round(c, 4)
        rows.append(row)
    return rows

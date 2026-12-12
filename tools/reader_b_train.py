"""
reader_b_train.py
読み手B（NDLOCR-Lite の文字列認識 PARSeq）を、この名簿の正解データで追加学習する
（docs/reader_b_training.md）。

  python -m tools.reader_b_train make-data            # 教材（行画像＋正しい文字列）を作る
  python -m tools.reader_b_train train --ckpt ...     # 国会図書館の学習済みモデルから微調整（GPU）
  python -m tools.reader_b_train export --ckpt ...    # 読み手Bで使える ONNX に変換
  python -m tools.reader_b_train check-export --ckpt ...  # 変換手順の検証（下記）
  python -m tools.reader_b_train gate --old v10.onnx --new v11.onnx --squeeze  # 検査ページで新旧を比べる

教材:
- 正解データ samples/pageXX_side_manual.csv（昭和6秋）の各セルを、読み手Bと同じ切り出し
  （segment_volume_page → split_cell_lines → 上下の削り）で行画像に分け、値を「／」（物理行の
  区切り）で割った断片と1対1に組にする。行数と断片の数が合わないセルは使わない。
- **3巻実証の評価に使う6秋イ節（page02〜11）は教材に入れない**（学習前後を同じ物差しで比べるため）。
- 列の対応は列番号を信じず、今の読み手Bで馬名を読んで正解データの馬名と照らして決める
  （旧パイプラインの列番号と、巻の型による切り出しの列番号がずれうるため）。
- 「[不明]」「?」を含む断片、文字リストに無い字を含む断片は使わない。

学習・変換には PyTorch と parseq（https://github.com/baudm/parseq、strhub）が要る。
教材づくりは onnxruntime と NDLOCR-Lite の clone（環境変数 NDLOCR_SRC）だけで動く。
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SAMPLES = REPO / "samples"
OUT = REPO / "output" / "b_train"
EVAL_PAGES = range(2, 12)          # 3巻実証の評価に使う6秋イ節（教材に入れない）
HOLDOUT_YAML = REPO / "config" / "b_holdout.yaml"   # 検査ページ（教材に入れない。gate で使う）


def holdout_pages(path: Path = HOLDOUT_YAML) -> set[tuple[str, int]]:
    """検査ページ {(巻ID, コマ)}。"""
    import yaml
    if not path.exists():
        return set()
    out = set()
    for item in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("pages") or []:
        vid, _, rng = str(item).partition(":")
        a, _, b = rng.partition("-")
        out.update((vid.strip(), k) for k in range(int(a), int(b or a) + 1))
    return out
VAL_FRAC = 0.05                    # 教材の一部を学習中の確認用に取り分ける（セル単位で無作為）
NAME_MATCH_MIN = 0.5               # 列の対応: 読んだ馬名と正解の馬名の一致度の下限
SKIP_MARKS = ("[不明]", "?", "？")
# 倒した行画像の高さが、その項目の中央値のこの倍を超えるものは使わない。行の分割が
# 2行を1枚にまとめてしまったもの（長い馬名の折り返し・母ノ父母のぶら下げ）で、
# 正しい文字列と画像の行が対応しない。
MERGED_LINE_RATIO = 1.5


def _page_files() -> list[tuple[int, str, Path]]:
    out = []
    for p in sorted(SAMPLES.glob("page*_*_manual.csv")):
        stem = p.name.split("_")
        n = int(stem[0][4:])
        out.append((n, stem[1], p))
    return out


def _koma_of(page: int) -> int:
    return 111 + (page - 2) // 2      # コマ111右 = page02（CLAUDE.md §3.8）


def _name_text(reader, cell_img) -> str:
    from src import segment
    lines = segment.split_cell_lines(cell_img, max_lines=None)
    return "".join(reader.read_line(ln)[0] for ln in lines)


def _align_columns(names_read: list[str], gt_rows: list[dict]) -> dict[int, dict]:
    """切り出した列 → 正解データの行。馬名の一致度で1対1に（貪欲・一致度の高い順）。"""
    def clean(s: str) -> str:
        return s.replace("／", "").replace(" ", "")
    cands = []
    for ci, nm in enumerate(names_read):
        for g in gt_rows:
            r = difflib.SequenceMatcher(None, clean(nm), clean(g.get("uma_mei", ""))).ratio()
            cands.append((r, ci, id(g), g))
    cands.sort(key=lambda t: -t[0])
    used_c, used_g, out = set(), set(), {}
    for r, ci, gid, g in cands:
        if r < NAME_MATCH_MIN or ci in used_c or gid in used_g:
            continue
        used_c.add(ci)
        used_g.add(gid)
        out[ci] = g
    return out


def cmd_make_data(args) -> None:
    import cv2
    import yaml

    from src import segment
    from src.reader_ndl import (DETECT_KEYS, NO_TRIM_KEYS, TRIM_PX, LineDetector, ParseqReader,
                                _trim, cell_lines, union_lines)
    from src.volumes import cell_layout, load_volumes, volume_page_cells

    vols = load_volumes(include_copies=True)   # 別の所蔵（個人送信資料など）も教材にできる
    reader = ParseqReader()
    detector = None if args.no_detect else LineDetector()
    charset = set(reader.charlist)
    out = Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    stats = {"pages": 0, "pages_skipped": [], "columns": 0, "columns_unmatched": 0,
             "cells": 0, "cells_count_mismatch": 0, "lines": 0, "lines_skipped": 0}
    records: list[tuple[str, str, str, str, int]] = []   # (split, 画像, 文字列, 項目, 高さ)
    exclude = set(EVAL_PAGES) if not args.include_eval else set()
    if args.include_pages:                 # 評価用ページの一部だけを教材に入れる（残りで効果を測る）
        for part in args.include_pages.split(","):
            a, _, b = part.partition("-")
            exclude -= set(range(int(a), int(b or a) + 1))
    if args.append:                        # 既にある教材に足す（同じ教材の上に巻を足して比べる）
        for split in ("train", "val"):
            with open(out / f"{split}.tsv", encoding="utf-8") as f:
                for row in csv.reader(f, delimiter="\t"):
                    if len(row) == 2:
                        records.append((split, row[0], row[1], "#既存", 0))
        n_old = len(records)

    from tools.validate_csv import load_errata
    errata = load_errata()
    jobs = []      # (巻, コマ, 側, 正解データ, 画像名の頭, 使う項目, エラッタの page_id)
    koma_only: dict[str, set[int]] = {}    # --koma s12s=151-153,s12k=326-328（残りは評価用に取っておく）
    for part in filter(None, args.koma.split(",")):
        vid, _, rng_ = part.partition("=")
        a, _, b = rng_.partition("-")
        koma_only.setdefault(vid, set()).update(range(int(a), int(b or a) + 1))
    holdout = holdout_pages()
    for vid in args.vols.split(","):
        vol = vols[vid]
        if vol.ground_truth:               # 昭和6秋: 単巻パイプラインの正解データ（全項目）
            for page, side, path in _page_files():
                if page not in exclude:
                    jobs.append((vol, _koma_of(page), side, path, f"p{page:02d}{side[0]}",
                                 None, f"page{page:02d}_{side}"))
        else:                              # 他の巻: 3巻実証の正解データ（人が確かめた項目だけ）
            from src.entity.pipeline import PILOT_GT_FIELDS, gt_path
            # 別の所蔵の巻は、元の巻の同じページの正解データを使う（コマは orig_koma で対応）
            gt_vol = vols[vol.copy_of] if vol.copy_of else vol
            for koma, side in vol.pages():
                if vid in koma_only and koma not in koma_only[vid]:
                    continue
                if (vid, koma) in holdout:     # 検査ページは教材に入れない（config/b_holdout.yaml）
                    if side == "right":
                        print(f"[make-data] {vid} コマ{koma} は検査ページなので教材に入れない")
                    continue
                ok = vol.orig_koma(koma)
                path = gt_path(SAMPLES, gt_vol, ok, side)
                if path:
                    jobs.append((vol, koma, side, path, f"{vid}_{koma}{side[0]}",
                                 set(PILOT_GT_FIELDS), f"{gt_vol.vid}_{ok:04d}_{side}"))

    for vol, koma, side, path, tag, use_fields, page_id in jobs:
        page = tag
        layout = cell_layout(vol)
        from tools.pilot import _load_page   # 読み取りと同じ切り方（crop・のどでの分割）
        try:
            page_img = _load_page(vol, koma, side)
        except FileNotFoundError:
            stats["pages_skipped"].append(f"{tag}: 画像なし（{vol.image_name(koma)}）")
            continue
        try:
            cols, grid, cells_by_col = volume_page_cells(page_img, vol)
        except ValueError as e:
            stats["pages_skipped"].append(f"{tag}: 切り出し失敗（{e}）")
            continue
        with open(path, encoding="utf-8-sig") as f:
            gt_rows = list(csv.DictReader(f))
        names = [_name_text(reader, cells[0]) for cells in cells_by_col]
        # 行検出の箱（読み取りの read_page と同じく、1ページ分の同じ欄を並べた帯で検出する）
        det_boxes = {}
        if detector is not None:
            for j, cell in enumerate(layout):
                if set(cell["keys"]) & DETECT_KEYS:
                    det_boxes[j] = detector.cell_boxes([cells[j] for cells in cells_by_col],
                                                       [col.shape[1] for col in cols])
        match = _align_columns(names, gt_rows)
        stats["pages"] += 1
        stats["columns"] += len(cols)
        stats["columns_unmatched"] += len(cols) - len(match)
        for ci, g in match.items():
            for j, (cell_img, cell) in enumerate(zip(cells_by_col[ci], layout)):
                if len(cell["keys"]) != 1:
                    continue                       # 複合欄（昭和7の毛色・性・年齢など）は対象外
                key = cell["keys"][0]
                if use_fields is not None and key not in use_fields:
                    continue                       # 人が確かめていない項目（読み手Aの下書き）
                ent = errata.get((page_id, str(g.get("column_index", "")), key))
                if ent and ent.get("kind") == "推定":
                    continue                       # 版面で読めない字を他資料で補った値
                value = (g.get(key) or "").strip()
                lines = cell_lines(cell_img, cell)
                if not value:
                    # 空欄なのに行が見つかるのは、汚れ・隣の列のはみ込み・罫線。これを
                    # 「何も書いていない」（空の文字列）として教える。教えないと、学習後の
                    # モデルは汚れも何かの字として読むようになる（実測: 出馬倶楽部の空欄を
                    # 「中」「ア」と読んだ。学習前は記号として読み、後処理で捨てられていた）。
                    split = "val" if rng.random() < VAL_FRAC else "train"
                    px = 0 if key in NO_TRIM_KEYS else TRIM_PX
                    for li, ln in enumerate(lines):
                        im = _trim(ln, px)
                        h, w = im.shape[:2]
                        if h > w * 0.8:
                            im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
                        rel = f"img/{tag}_c{ci:02d}_{key}_{li}_empty.png"
                        cv2.imwrite(str(out / rel), im)
                        records.append((split, rel, "", key + "#empty", im.shape[0]))
                        stats["lines_empty"] = stats.get("lines_empty", 0) + 1
                    continue
                parts = value.split("／")
                stats["cells"] += 1
                boxes = det_boxes[j][ci] if j in det_boxes else []
                union = union_lines(cell_img, boxes, min_ink=cell["residual_min_ink"]) if boxes else []
                if len(lines) != len(parts) and len(union) == len(parts):
                    # 行分割では行数が合わず、行検出の箱（＋箱の外に残った「ー」など）なら合うセル
                    # （行どうしが接して組まれた母ノ父母など）。読み取り（read_page）と同じ切り方
                    lines = union
                    stats["cells_by_detect"] = stats.get("cells_by_detect", 0) + 1
                if len(lines) != len(parts):
                    stats["cells_count_mismatch"] += 1
                    continue
                split = "val" if rng.random() < VAL_FRAC else "train"
                px = 0 if key in NO_TRIM_KEYS else TRIM_PX
                for li, (ln, text) in enumerate(zip(lines, parts)):
                    text = text.strip()
                    if (not text or any(m in text for m in SKIP_MARKS)
                            or not set(text) <= charset or len(text) > args.max_len):
                        stats["lines_skipped"] += 1
                        continue
                    im = _trim(ln, px)
                    h, w = im.shape[:2]
                    if h > w * 0.8:                # 読み手Bと同じく縦の行は横に倒す
                        im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    rel = f"img/{tag}_c{ci:02d}_{key}_{li}.png"
                    cv2.imwrite(str(out / rel), im)
                    records.append((split, rel, text, key, im.shape[0]))
                    stats["lines"] += 1
        print(f"[data] {tag}: 列 {len(cols)}（対応 {len(match)}）"
              f" 累計 {stats['lines']} 行", flush=True)

    import numpy as np
    med = {k: float(np.median([r[4] for r in records if r[3] == k]))
           for k in {r[3] for r in records}}
    for k in [k for k in med if k.endswith("#empty") or k == "#既存"]:
        med[k] = float("inf")
    kept = []
    stats["lines_merged_dropped"] = 0
    for r in records:
        if r[4] > med[r[3]] * MERGED_LINE_RATIO:
            (out / r[1]).unlink(missing_ok=True)
            stats["lines_merged_dropped"] += 1
        else:
            kept.append(r)
    records = kept
    stats["lines"] = len(records)
    if args.append:
        stats["lines_existing"] = n_old
    for split in ("train", "val"):
        with open(out / f"{split}.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            for s, rel, text, _, _ in records:
                if s == split:
                    w.writerow([rel, text])
    stats["train"] = sum(1 for r in records if r[0] == "train")
    stats["val"] = sum(1 for r in records if r[0] == "val")
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------
# 学習（PyTorch + strhub）。strhub のデータ読み込み（lmdb・imgaug）は使わず、
# 教材の png/tsv を直接読む（Windows で入れにくい依存を避ける）。
# ---------------------------------------------------------------------------

def _load_model(ckpt: str):
    """チェックポイントからモデルを作る。国会図書館の公開チェックポイントは中に
    設定値（文字リスト等）を pickle で持つので weights_only=False で読む。
    **信頼できる入手元（lab.ndl.go.jp の公式URL、または自分で学習したもの）の
    ファイルだけを渡すこと**（pickle は読み込み時に任意のコードを実行できる）。"""
    import torch
    from strhub.models.parseq.system import PARSeq
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = PARSeq(**ck["hyper_parameters"])
    model.load_state_dict(ck["state_dict"])
    return model


def _transform(img_size, augment: bool):
    import torchvision.transforms as T
    t = []
    if augment:
        # 印刷のかすれ・濃淡・切り出しのずれ程度の軽い揺らぎ（字形を変える変形はしない）
        t += [T.RandomApply([T.ColorJitter(0.4, 0.4)], p=0.5),
              T.RandomApply([T.GaussianBlur(3, (0.1, 1.0))], p=0.3),
              T.RandomAffine(degrees=1.5, translate=(0.02, 0.06), scale=(0.95, 1.05),
                             fill=255)]
    t += [T.Resize(tuple(img_size), T.InterpolationMode.BICUBIC),
          T.ToTensor(), T.Normalize(0.5, 0.5)]
    return T.Compose(t)


class _LineDataset:
    def __init__(self, root: Path, split: str, transform, squeeze: bool = False):
        self.root = root
        self.squeeze = squeeze
        with open(root / f"{split}.tsv", encoding="utf-8") as f:
            self.items = [row for row in csv.reader(f, delimiter="\t") if len(row) == 2]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        rel, text = self.items[i]
        if self.squeeze:   # 読み手Bの --squeeze と同じ前処理（字間の空白を詰める）
            import cv2
            from src.reader_ndl import squeeze_gaps
            im = squeeze_gaps(cv2.imread(str(self.root / rel)))
            img = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        else:
            img = Image.open(self.root / rel).convert("RGB")
        return self.transform(img), text


def cmd_train(args) -> None:
    import pytorch_lightning as pl
    import torch
    from pytorch_lightning.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader

    torch.set_float32_matmul_precision("medium")
    _patch_eval_for_empty_labels()
    model = _load_model(args.ckpt)
    # 微調整なので学習率は元（0.0007）よりずっと小さく、ウォームアップも短めに
    model.lr = args.lr
    model.batch_size = args.batch
    model.warmup_pct = 0.05
    img_size = model.hparams.img_size
    data = Path(args.data)
    train_ds = _LineDataset(data, "train", _transform(img_size, augment=True), args.squeeze)
    val_ds = _LineDataset(data, "val", _transform(img_size, augment=False), args.squeeze)
    print(f"教材 {len(train_ds)} 行・確認用 {len(val_ds)} 行・画像 {img_size}", flush=True)
    kw = dict(batch_size=args.batch, num_workers=args.workers,
              persistent_workers=args.workers > 0)
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)
    out = Path(args.out)
    ckpt_cb = ModelCheckpoint(dirpath=out, filename="best", monitor="val_accuracy",
                              mode="max")
    # 学習を終えた時点のモデル。Lightning 2.6 の save_last は「最良を更新したとき」にしか
    # 書かれず、最初のエポックが最良のまま並ばれると last も最初のエポックのまま残っていた
    # （run6）。確認用の行の正解率は数百行で揺れるので、本番には学習を終えたモデルを使う。
    final_cb = ModelCheckpoint(dirpath=out, filename="final", monitor=None, save_top_k=1)
    trainer = pl.Trainer(
        max_epochs=args.epochs, max_steps=args.max_steps or -1,
        accelerator="gpu" if torch.cuda.is_available() and not args.cpu else "cpu",
        devices=1, precision="16-mixed" if torch.cuda.is_available() and not args.cpu else 32,
        gradient_clip_val=20, callbacks=[ckpt_cb, final_cb], default_root_dir=out,
        log_every_n_steps=10, num_sanity_val_steps=0,
        limit_val_batches=args.limit_val or 1.0,
    )
    if not args.no_baseline:
        print("学習前の確認用の成績:", flush=True)
        trainer.validate(model, val_dl)
    trainer.fit(model, train_dl, val_dl)
    print(f"保存先: {ckpt_cb.best_model_path}（確認用の成績が最良）／ {final_cb.best_model_path}（学習を終えた時点）")


def _patch_mask_for_onnx() -> None:
    """ONNX 変換の前だけ、因果マスクを bool から等価な float（未来位置 -inf）に置き換える。

    bool のまま書き出すと onnxruntime が実行できない（Where ノード未実装）。国会図書館の手順
    （train/README.md）は dtype を float に変えるだけで、これだと未来位置に +1 が足されるだけの
    別の計算になる。ここでは -inf を置いて PyTorch の計算と同じにする（check-export で確認）。
    """
    import torch
    from strhub.models.parseq import model as pm
    _replace_in_method(
        pm, pm.PARSeq, "forward",
        "torch.triu(torch.ones((num_steps, num_steps), dtype=torch.bool, device=self._device), 1)",
        "torch.triu(torch.full((num_steps, num_steps), float('-inf'), device=self._device), 1)",
        extra_globals={"torch": torch})


def _replace_in_method(module, cls, name: str, old: str, new: str,
                       extra_globals: dict | None = None) -> None:
    """parseq のメソッドのソースの1箇所を置き換えて差し替える（clone を書き換えずに済ませる）。"""
    import inspect
    src = inspect.getsource(getattr(cls, name))
    if old not in src:
        raise RuntimeError(f"parseq の版が想定と違う（{cls.__name__}.{name} に置換箇所が無い）")
    code = "\n".join(line[4:] if line.startswith("    ") else line
                     for line in src.replace(old, new).splitlines())
    ns: dict = {}
    exec(compile(code, module.__file__, "exec"), {**module.__dict__, **(extra_globals or {})}, ns)
    setattr(cls, name, ns[name])


def _patch_eval_for_empty_labels() -> None:
    """strhub の評価（正規化編集距離）は max(len(予測), len(正解)) で割るため、空欄セルの
    教材（正解 ""）を空と正しく読むと 0 除算で落ちる。分母を1以上にする（両方空なら距離0）。"""
    from strhub.models import base
    _replace_in_method(base, base.BaseSystem, "_eval_step",
                       "/ max(len(pred), len(gt))", "/ max(len(pred), len(gt), 1)")


def _export(ckpt: str, out: str) -> None:
    import torch
    system = _load_model(ckpt).eval()
    system.model.refine_iters = 1
    system.model.decode_ar = True
    _patch_mask_for_onnx()
    h, w = system.hparams.img_size
    max_len = system.model.max_label_length

    class _FullLength(torch.nn.Module):
        """書き出しは見本入力で1回実行した流れを写し取る。そのまま（max_length 無し）だと、
        全行が終端に達した時点で逐次生成を打ち切る分岐が見本入力で判定され、打ち切った
        短い手順のまま固定される（空欄を教えたモデルは乱数画像をすぐ「空」と読むので、
        逐次生成が1歩で終わる ONNX になっていた）。max_length を渡して打ち切りを無効にし、
        常に最後まで回す（終端より後ろは捨てるだけなので読みは変わらない）。"""
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x, max_length=max_len)

    dummy = torch.randn([1, 3, h, w])
    kw = {}
    if "dynamo" in torch.onnx.export.__code__.co_varnames:
        kw["dynamo"] = False                    # 旧来の書き出し方式（国会図書館の手順と同じ）
    torch.onnx.export(_FullLength(system), dummy, out, do_constant_folding=True,
                      opset_version=17, input_names=["input"], output_names=["output"], **kw)
    print(f"書き出し: {out}")


def cmd_export(args) -> None:
    _export(args.ckpt, args.out)


def _prep(im, ih: int, iw: int):
    """読み手B（reader_ndl.ParseqReader._run）と同じ前処理。"""
    import cv2
    import numpy as np
    h, w = im.shape[:2]
    if h > w * 0.8:
        im = cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
    x = cv2.resize(im, (iw, ih), interpolation=cv2.INTER_LINEAR)
    x = np.ascontiguousarray(x[:, :, ::-1]).astype(np.float32) / 127.5 - 1.0
    return x.transpose(2, 0, 1)[np.newaxis]


def cmd_check_export(args) -> None:
    """変換手順の検証: チェックポイントを ONNX にし、PyTorch のままのモデルと同じ読みを
    するか、確認用の行画像で比べる（一致しなければ変換手順を疑う）。"""
    import cv2
    import numpy as np
    import onnxruntime
    import torch

    _export(args.ckpt, args.out)
    model = _load_model(args.ckpt).eval()
    sess = onnxruntime.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    ih, iw = model.hparams.img_size
    data = Path(args.data)
    with open(data / "val.tsv", encoding="utf-8") as f:
        items = [r for r in csv.reader(f, delimiter="\t")][: args.n]
    same = 0
    worst = 0.0
    for rel, _ in items:
        x = _prep(cv2.imread(str(data / rel)), ih, iw)
        lo = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
        with torch.no_grad():
            lt = model(torch.from_numpy(x))[0].numpy()
        # 比べるのは読み（終端記号までの文字列）。PyTorch は全行が終端に達すると逐次生成を
        # 打ち切るが、ONNX は最後まで回すので、終端より後ろの出力（捨てられる位置）は違ってよい。
        so, st = (model.tokenizer.decode(torch.from_numpy(v[None]).softmax(-1))[0][0]
                  for v in (lo, lt))
        same += so == st
        n = len(st) + 1
        worst = max(worst, float(np.abs(lo[:n] - lt[:n]).max()))
    print(f"PyTorch と同じ読み: {same}/{len(items)}（終端までの出力の差の最大 {worst:.4f}）")
    if same < len(items):
        sys.exit(1)


GATE_FIELDS = ("uma_mei", "shurui", "keiro", "sei", "nenrei", "sanchi", "kubun_touroku",
               "chichi_uma", "haha_uma", "haha_no_fubo")


def gate_compare(gt: dict, old: dict, new: dict) -> dict:
    """{(ページ, 列, 項目): 値} の正解・旧・新から、項目ごとの (セル数, 旧の正解, 新の正解, 新だけ正しい,
    旧だけ正しい) と合計。"""
    from collections import Counter
    per: dict = {}
    for k, g in gt.items():
        if k not in old or k not in new:
            continue
        c = per.setdefault(k[2], Counter())
        o, n = old[k] == g, new[k] == g
        c["n"] += 1
        c["old"] += o
        c["new"] += n
        c["win"] += n and not o
        c["lose"] += o and not n
    tot = Counter()
    for c in per.values():
        tot.update(c)
    return {"fields": per, "total": tot}


def gate_verdict(res: dict, field_margin: int = 3) -> tuple[bool, list[str]]:
    """採否: 合計で新だけ正しいセルが旧だけ正しいセル以上なら採用。負け越しが field_margin 以上の
    項目は別に返す（数十セルでの数セルは学習の揺らぎでも出るので止めないが、中身を見て確かめる。
    v9→v10 は合計 25勝8敗で母馬だけ 0勝3敗だった）。"""
    t = res["total"]
    warn = [f for f, c in res["fields"].items() if c["lose"] - c["win"] >= field_margin]
    return t["win"] >= t["lose"], warn


def cmd_gate(args) -> None:
    """新旧の読み手Bのモデルで検査ページを読み、正解データと比べて採否を出す（教材に入っていない
    ページだけで測る）。読みは output/b_train/gate/ に置く（別の所蔵の画像の読みも出さない）。"""
    import math
    from src.entity.pipeline import gt_path
    from src.entity.textutil import norm
    from src.normalize import unify_names
    from src.reader_ndl import LineDetector, ParseqReader, read_page
    from src.volumes import load_volumes
    from tools.pilot import _load_page
    vols = load_volumes(include_copies=True)
    pages = sorted(holdout_pages(Path(args.holdout)) if not args.pages else
                   {(p.split(":")[0], k) for p in args.pages.split(",")
                    for k in _range(p.split(":")[1])})
    models = {}
    for tag, path in (("old", args.old), ("new", args.new)):
        rec30 = None if path == "public" else path
        models[tag] = ParseqReader(rec30=rec30, squeeze=args.squeeze and rec30 is not None)
    detector = LineDetector()
    gt, got = {}, {"old": {}, "new": {}}
    for vid, koma in pages:
        vol = vols[vid]
        gvol = vols[vol.copy_of] if vol.copy_of else vol
        for side in ("right", "left"):
            path = gt_path(SAMPLES, gvol, vol.orig_koma(koma), side)
            if path is None:
                print(f"[gate] {vid} コマ{koma}{side}: 正解データが無いので飛ばす")
                continue
            with open(path, encoding="utf-8-sig") as f:
                grows = list(csv.DictReader(f))
            img = _load_page(vol, koma, side)
            reads = {t: read_page(m, img, vol, detector) for t, m in models.items()}
            if any(len(r) != len(grows) for r in reads.values()):
                print(f"[gate] {vid} コマ{koma}{side}: 列数が正解データと合わないので飛ばす")
                continue
            for i, g in enumerate(grows):
                for f in GATE_FIELDS:
                    key = (f"{vid}:{koma}:{side}", i, f)
                    gt[key] = norm(unify_names(g.get(f) or "", f), f)
                    for t, rows in reads.items():
                        got[t][key] = norm(unify_names(rows[i].get(f) or "", f), f)
            print(f"[gate] {vid} コマ{koma}{side}: {len(grows)}列", flush=True)
    res = gate_compare(gt, got["old"], got["new"])
    print("| 項目 | セル | 旧 | 新 | 新だけ正しい | 旧だけ正しい |")
    print("|---|---|---|---|---|---|")
    for f in GATE_FIELDS:
        c = res["fields"].get(f)
        if c:
            print(f"| {f} | {c['n']} | {c['old'] / c['n']:.1%} | {c['new'] / c['n']:.1%} | "
                  f"{c['win']} | {c['lose']} |")
    t = res["total"]
    if not t["n"]:
        sys.exit("[gate] 比べられるセルがありません（検査ページの画像・正解データを確かめる）")
    n = t["win"] + t["lose"]
    p = (min(1.0, 2 * sum(math.comb(n, i) for i in range(min(t["win"], t["lose"]) + 1)) / 2 ** n)
         if n else 1.0)
    print(f"| 計 | {t['n']} | {t['old'] / t['n']:.1%} | {t['new'] / t['n']:.1%} | "
          f"{t['win']} | {t['lose']} |（符号検定 p={p:.3f}）")
    ok, warn = gate_verdict(res)
    for f in warn:
        print(f"[gate] {f} で負け越し。新しいモデルだけ誤ったセル（正解 / 旧 / 新）:")
        for k, g in sorted(gt.items()):
            if k[2] == f and got["old"].get(k) == g and got["new"].get(k) != g:
                print(f"    {k[0]} 列{k[1]}: {g} / {got['old'][k]} / {got['new'][k]}")
    print(f"[gate] {'採用してよい' if ok else '採用しない（今のモデルのまま）'}"
          + (f"。ただし {', '.join(warn)} の負け越しを上で確かめる" if warn else ""))


def _range(s: str) -> range:
    a, _, b = s.partition("-")
    return range(int(a), int(b or a) + 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("make-data")
    d.add_argument("--out", default=str(OUT / "data"))
    d.add_argument("--max-len", type=int, default=30, help="1行の最大字数（30字モデル）")
    d.add_argument("--include-eval", action="store_true",
                   help="評価用の6秋イ節も教材に入れる（評価が甘くなるので通常は使わない）")
    d.add_argument("--vols", default="s06a",
                   help="教材にする巻（カンマ区切り）。s06a 以外は 3巻実証の正解データの、人が確かめた項目")
    d.add_argument("--append", action="store_true",
                   help="--out に既にある教材（train.tsv・val.tsv）に足す")
    d.add_argument("--koma", default="",
                   help="巻ごとに教材に使うコマを絞る（例 s12s=151-153,s12k=326-328）。残りは評価用")
    d.add_argument("--no-detect", action="store_true",
                   help="行検出（DEIM）を使わない（以前の教材づくり）")
    d.add_argument("--include-pages", default="",
                   help="評価用ページのうち教材に入れる範囲（例 6,7,9-11）。残りのページで効果を測る")
    t = sub.add_parser("train")
    t.add_argument("--ckpt", required=True, help="国会図書館の学習済みチェックポイント（.ckpt）")
    t.add_argument("--data", default=str(OUT / "data"))
    t.add_argument("--out", default=str(OUT / "run"))
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--max-steps", type=int, default=0)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--limit-val", type=float, default=0)
    t.add_argument("--cpu", action="store_true")
    t.add_argument("--no-baseline", action="store_true", help="学習前の確認用成績を省く")
    t.add_argument("--squeeze", action="store_true",
                   help="字間の空白を詰めて学習する（読むときも read-b --squeeze で使う）")
    e = sub.add_parser("export")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--out", default=str(OUT / "parseq-keiba-30.onnx"))
    c = sub.add_parser("check-export")
    c.add_argument("--ckpt", required=True)
    c.add_argument("--data", default=str(OUT / "data"))
    c.add_argument("--out", default=str(OUT / "check.onnx"))
    c.add_argument("--n", type=int, default=200)
    g = sub.add_parser("gate", help="新旧のモデルを検査ページで比べて採否を出す")
    g.add_argument("--old", required=True, help="今のモデルの .onnx（公開モデルなら public）")
    g.add_argument("--new", required=True, help="学習し直したモデルの .onnx")
    g.add_argument("--squeeze", action="store_true",
                   help="字間を詰めて読む（--squeeze で学習したモデル。public には当てない）")
    g.add_argument("--holdout", default=str(HOLDOUT_YAML))
    g.add_argument("--pages", help="検査ページを手で与える（例 s12s:154-155,s12k:324）")
    args = p.parse_args()
    {"make-data": cmd_make_data, "train": cmd_train, "export": cmd_export,
     "check-export": cmd_check_export, "gate": cmd_gate}[args.cmd](args)


if __name__ == "__main__":
    main()

"""
pilot_gt.py

3巻実証の昭和7春・7秋（正解データの無い巻）の正解データを作るページ。review_server の /pgt。

6秋の正解データ作り（tools/make_review_html.py の全項目レビュー）と同じ画面を、巻の型
（config/volumes.yaml の layout・row_heights）で切り出したセルで出す:
- 下書きは読み手A（Claude、reads/pilot/A/）の読み。A がまだ無いページは読み手Bの読み（新しい巻で
  A の前に正解データを作るとき）。保存済みの正解データがあればそれを下書きにする（続きから作業できる）。
- 読み手B（reads/pilot/<巻の readers の B、無ければ B_DIR_BY_VOL・B_DIR>/）の読みを第二の読みとして表示する（Aと違うセルは
  紫「B不一致」＋「B: …」の差し替えボタン、同じセルは緑「B一致」）。
- 対象は3巻実証で評価する10項目（EVAL_FIELDS）。毛色・性・年齢は1つの欄なので、
  同じセル画像を3項目に並べて出す。
- 保存先は samples/pilot/<vid>_<コマ4桁>_<side>_manual.csv（6秋の pageXX_*.csv とは
  別のフォルダ。6秋向けの道具が拾わないように）。src.entity.pipeline.gt_path が拾い、
  `python -m tools.pilot run` の評価に入る。

正解データは原本どおりに書く（CLAUDE.md §3.11・§3.12）。他の巻の表記に合わせない。
"""

from __future__ import annotations

import csv
import datetime
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2  # noqa: E402

from src import segment  # noqa: E402
from src.entity.pipeline import reader_dir  # noqa: E402
from src.volumes import cell_layout, load_volumes, volume_page_cells  # noqa: E402
from tools import make_review_html as mrh  # noqa: E402
from tools import name_dict as nd  # noqa: E402
from tools import validate_csv as vcsv  # noqa: E402
from tools.eval_csv import normalize as eval_normalize  # noqa: E402
from src.entity.crossvol import breed_token_fix, name_mark_only  # noqa: E402
from src.normalize import unify_names  # noqa: E402

PID_RE = re.compile(r"^(s\d{2}[sa])_(\d{4})_(right|left)$")
GT_DIR_REL = Path("samples") / "pilot"
A_DIR = "A"     # 読み手A の出力フォルダ名（src/entity/pipeline.reader_dir で探す）
# 第二の読みに使う読み手Bの出力。本番用モデル v9（B_ft9）は3巻の正解データで学習したので、
# その3巻では従来どおり B_ft6s を出し、段階5以降の新しい巻（8秋・12春…）では B_ft9 を出す。
B_DIR = "B_ft9"
B_DIR_BY_VOL = {"s06a": "B_ft6s", "s07s": "B_ft6s", "s07a": "B_ft6s"}
BLOOD_FIELDS = ("chichi_uma", "haha_uma", "haha_no_fubo")
from src.entity.pipeline import PILOT_GT_FIELDS as EVAL_FIELDS  # noqa: E402


def parse_pid(pid: str) -> tuple[str, int, str]:
    m = PID_RE.fullmatch(pid or "")
    if m is None:
        raise ValueError(f"ページIDが不正です: {pid!r}")
    return m.group(1), int(m.group(2)), m.group(3)


def gt_csv(root: Path, pid: str) -> Path:
    parse_pid(pid)
    return root / GT_DIR_REL / f"{pid}_manual.csv"


def b_dir(vol) -> str:
    """読み手Bの出力フォルダ名: 巻の readers（本番）＞ B_DIR_BY_VOL ＞ B_DIR。"""
    return dict(vol.reader_dirs).get("B") or B_DIR_BY_VOL.get(vol.vid, B_DIR)


def draft_path(root: Path, vol, pid: str) -> Path:
    """下書き: 読み手Aの読み。まだ無ければ読み手Bの読み（新しい巻で A の前に正解データを作るとき）。"""
    a = reader_dir(root, A_DIR) / f"{pid}.csv"
    return a if a.exists() else reader_dir(root, b_dir(vol)) / f"{pid}.csv"


def pages(root: Path) -> list[dict]:
    """正解データの無い巻のページ（読み手A か B の出力があるもの）と、作成済みかどうか。"""
    out = []
    for vol in load_volumes().values():
        if vol.ground_truth:
            continue
        for koma, side in vol.pages():
            pid = f"{vol.vid}_{koma:04d}_{side}"
            if not draft_path(root, vol, pid).exists():
                continue
            out.append({"pid": pid, "title": vol.title, "koma": koma, "side": side,
                        "done": gt_csv(root, pid).exists()})
    return out


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _layout(vol) -> tuple[list[dict], list[int]]:
    """巻の欄を「1項目=1要素」に広げる。戻り値: (make_review_html 形式の layout, 物理セルの添字)。"""
    labels = {c["keys"][0]: c["label"] for c in mrh.build_cell_layout()}
    lay, phys = [], []
    for j, c in enumerate(cell_layout(vol)):
        for k in c["keys"]:
            if k not in EVAL_FIELDS:
                continue
            lay.append({"label": labels.get(k, k), "keys": [k],
                        "max_lines": c["max_lines"] if len(c["keys"]) == 1 else 1,
                        "exclude": False})
            phys.append(j)
    return lay, phys


# 6秋の画面の「NDL」（国会図書館のOCR）表示を、ここでは読み手Bの表示として読み替える
_RELABEL = [
    ("NDL不一致", "B不一致"),
    ("NDL一致", "B一致"),
    (">NDL: ", ">B: "),
    (">Claude: ", ">A: "),
    ("国会図書館の独立したOCR", "読み手B（NDLOCR-Lite、追加学習済み）"),
    ("<b>OCR:</b>", "<b>A:</b>"),
]


def build_html(root: Path, pid: str) -> str:
    vid, koma, side = parse_pid(pid)
    vol = load_volumes()[vid]
    gt = gt_csv(root, pid)
    rows = _read(gt if gt.exists() else draft_path(root, vol, pid))
    if not gt.exists():     # 下書き（読み手A）には名前の表記の統一を当てる（src/normalize.unify_names）
        rows = [{k: (unify_names(v, k) if isinstance(v, str) else v) for k, v in r.items()}
                for r in rows]
    b_path = reader_dir(root, b_dir(vol)) / f"{pid}.csv"
    b_rows = {str(r["column_index"]): r for r in _read(b_path)} if b_path.exists() else None
    if b_rows:      # B の読みにも名前の表記の統一（血統名の読点・固定的な誤読）を当ててから比べ・出す
        b_rows = {i: {k: (unify_names(v, k) if isinstance(v, str) else v) for k, v in r.items()}
                  for i, r in b_rows.items()}
    if not gt.exists() and b_rows:      # 馬名の△を B だけが読んだときは下書きも△付きに（name_mark_only）
        for r in rows:
            br = b_rows.get(str(r.get("column_index", "")))
            if br and name_mark_only(r.get("uma_mei") or "", br.get("uma_mei") or "") == br.get("uma_mei"):
                r["uma_mei"] = br["uma_mei"]
            for f in BLOOD_FIELDS:      # 種類トークンを A だけが語彙外に誤読したら下書きは B（breed_token_fix）
                if br and breed_token_fix(r.get(f) or "", br.get(f) or "", f) == "B":
                    r[f] = br[f]

    rules = vcsv.load_rules()
    errata = vcsv.load_errata()
    errata_index = {(k[1], k[2]): e for k, e in errata.items() if k[0] == pid}
    flags = vcsv.validate_rows(rows, rules, page_id=pid, errata=errata)
    flags = [f for f in flags if f.get("field") in EVAL_FIELDS]
    flag_index = mrh.build_flag_index(flags)

    vocab = nd.load_breed_vocab(rules)
    _, tokens = nd.build_dictionary(vocab=vocab)
    sires = nd.build_sire_dictionary(vocab=vocab)
    sgs = nd.find_suggestions(rows, sires, tokens, vocab,
                              conf_pairs=mrh.mr.build_confusable_pairs(rules))
    suggest_index = mrh.build_suggestion_index(sgs, rows)

    ndl_index = None
    if b_rows is not None:
        ndl_index = {}
        for r in rows:
            idx = str(r.get("column_index", ""))
            br = b_rows.get(idx)
            if br is None:
                continue
            for f in EVAL_FIELDS:
                bv = br.get(f, "") or ""
                av = unify_names(r.get(f, "") or "", f)
                agree = eval_normalize(bv, fold_variants=True) == eval_normalize(av, fold_variants=True)
                if not agree and f == "uma_mei":   # △の有無だけの差は一致とみなす（2026-12-10 ユーザー判断）
                    agree = name_mark_only(av.strip(), bv.strip()) is not None
                if not agree and f in BLOOD_FIELDS:  # 種類トークンの語彙外1字違いだけの差（breed_token_fix）
                    agree = breed_token_fix(av, bv, f) is not None
                ndl_index[(idx, f)] = {"text": bv, "agree": agree}

    lay, phys = _layout(vol)
    data = mrh.build_review_data(rows, lay, flag_index, flagged_only=False,
                                 suggest_index=suggest_index, errata_index=errata_index,
                                 ndl_index=ndl_index)

    img = cv2.imread(str(root / "samples" / vol.image_name(koma)))
    if img is None:
        raise FileNotFoundError(f"画像がありません: samples/{vol.image_name(koma)}"
                                "（python -m tools.pilot fetch で取得）")
    right, left = segment.split_spread(img)
    cols, grid, page_cells = volume_page_cells(right if side == "right" else left, vol)
    vlay = cell_layout(vol)
    for col in data:
        ci = int(col["column_index"])
        cells = page_cells[ci]
        for cell in col["cells"]:
            j = phys[cell["cell_pos"]]
            spans = segment.split_cell_line_spans(cells[j], max_lines=vlay[j]["max_lines"])
            cell["img_uri"] = mrh.render_cell_image(cells[j], spans)

    header = list(rows[0].keys()) if rows else ["column_index"]
    text = mrh.render_html(data, csv_name=f"{pid}.csv", header=header, rows=rows,
                           flag_total=len(flags), flagged_only=False)
    for old, new in _RELABEL:
        if old == "<b>OCR:</b>" and gt.exists():
            new = "<b>保存済み:</b>"          # 続きから作業するときの下書きは保存済みの値
        text = text.replace(old, new)
    title = f"正解データ作り: {vol.title} コマ{koma} {'右' if side == 'right' else '左'}"
    return text.replace(f"OCRレビュー: {pid}.csv", title, 2)


def save(root: Path, pid: str, manual_csv: str, diff_csv: str = "",
         now: datetime.datetime | None = None) -> dict:
    """正解データを samples/pilot/ に書く（既存は samples/pilot/backup/ に退避）。"""
    path = gt_csv(root, pid)
    if not manual_csv.strip():
        raise ValueError("manual_csv が空です")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        ts = (now or datetime.datetime.now()).strftime("%Y%m%d-%H%M%S")
        bdir = path.parent / "backup"
        bdir.mkdir(exist_ok=True)
        backup = bdir / f"{pid}_manual.{ts}.csv"
        n = 1
        while backup.exists():
            backup = bdir / f"{pid}_manual.{ts}-{n}.csv"
            n += 1
        path.replace(backup)
    path.write_text(manual_csv.lstrip("﻿"), encoding="utf-8-sig", newline="")
    if diff_csv.strip():
        ddir = root / "output" / "pilot" / "gt_diff"
        ddir.mkdir(parents=True, exist_ok=True)
        (ddir / f"{pid}_diff.csv").write_text(diff_csv.lstrip("﻿"),
                                              encoding="utf-8-sig", newline="")
    return {"ok": True, "path": str(path.relative_to(root))}


def render_index(root: Path, token: str) -> str:
    import html as _h
    items = pages(root)
    n_done = sum(p["done"] for p in items)
    def li(p):
        badge = ('<span class="badge done">済</span>' if p["done"]
                 else '<span class="badge pending">待ち</span>')
        side = "右" if p["side"] == "right" else "左"
        return (f'<li><a href="/t/{token}/pgt/review/{_h.escape(p["pid"])}">'
                f'<span>{_h.escape(p["title"])} コマ{p["koma"]} {side}</span>'
                f'<span class="meta">{badge}</span></a></li>')
    # 未作成のページを上に、作成済みは下にまとめる（作成済みの巻が先頭に並ぶと紛らわしい）。
    todo = "".join(li(p) for p in items if not p["done"])
    done = "".join(li(p) for p in items if p["done"])
    body = (f"<h2>3巻実証の正解データ作り（{n_done}/{len(items)} ページ作成済み）</h2>"
            "<p class='empty'>下書きは読み手A。読み手Bと違う欄は紫「B不一致」。"
            "原本どおりに直して「サーバに保存」（samples/pilot/ に保存されます）。</p>"
            + (f"<h2>未作成</h2><ul>{todo}</ul>" if todo else "")
            + (f"<h2>作成済み</h2><ul>{done}</ul>" if done else ""))
    from tools.review_server import _INDEX_TEMPLATE
    return (_INDEX_TEMPLATE.replace("__BODY__", body)
            .replace("OCRレビュー一覧", "3巻実証の正解データ作り"))

"""
pilot_review.py

3巻実証の「人の確認」ページ（docs/pilot_3vol_design.md §7）。review_server の /pilot。

未確定（unresolved）の 馬×項目 を優先度順（馬名・血統 ＞ 産地・出走 ＞ 体高・特徴）に
並べ、同じ馬の同じ欄を**各巻から切り出したセル画像で並べて**見せる。候補の値（読みと
支持数）をボタンにし、押すだけで選べる（どれも違えば手入力）。判断は SQLite の reviews
に「行（anchor_row）× 項目 → 値」で記録し、次の `tools.pilot run` で確定値として反映
される（馬IDは対応付けのやり直しで変わりうるので行で覚える）。所要秒も記録する（H4）。

季ごとに変わる項目（勝利度数・出馬倶楽部）は行ごと（その巻のそのセルだけ）に確認する。
"""

from __future__ import annotations

import datetime
import html
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2  # noqa: E402

from src import segment  # noqa: E402
from src.entity import db as dbm  # noqa: E402
from src.entity.pipeline import LABELS, TIER  # noqa: E402
from src.entity.resolve import PER_SEASON  # noqa: E402
from src.volumes import cell_layout, load_volumes  # noqa: E402
from tools.make_review_html import img_to_data_uri  # noqa: E402

DB_REL = Path("output") / "pilot" / "pilot.sqlite"
PAGE_SIZE = 40


@lru_cache(maxsize=48)
def _page_cells(root: str, vid: str, koma: int, side: str):
    """1ページの (列画像, 行グリッド)。読み手と同じ切り出し。"""
    vol = load_volumes()[vid]
    img = cv2.imread(str(Path(root) / "samples" / vol.image_name(koma)))
    right, left = segment.split_spread(img)
    page = right if side == "right" else left
    n = len(cell_layout(vol))
    cols = segment.segment_page(page, header_band_frac=vol.header_band)
    keep = segment.select_table_columns(cols, n)
    cols = [cols[i] for i in keep]
    grid = segment.build_row_grid(cols, n, header_band_frac=vol.header_band)
    return cols, grid


def cell_image_uri(root: Path, row_id: str, field: str, with_name: bool = False) -> str:
    vid, koma, side, col = row_id.split(":")
    vol = load_volumes()[vid]
    layout = cell_layout(vol)
    j = next(i for i, c in enumerate(layout) if field in c["keys"])
    cols, grid = _page_cells(str(root), vid, int(koma), side)
    cells = segment.crop_cells(cols[int(col)], grid[int(col)])
    img = cells[j]
    if with_name and j != 0:
        name = cells[0]
        h = max(img.shape[0], name.shape[0])
        pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 6,  # noqa: E731
                                            cv2.BORDER_CONSTANT, value=(255, 255, 255))
        img = cv2.hconcat([pad(img), pad(name)])
    scale = 1.6 if img.shape[0] < 400 else 1.0
    return img_to_data_uri(cv2.resize(img, None, fx=scale, fy=scale))


def collect_items(con) -> list[dict]:
    """未確定の確認項目（人の判断が済んだものは除く）を優先度順に。"""
    reviewed = {(r["anchor_row"], r["field"]) for r in con.execute("SELECT * FROM reviews")}
    members: dict[str, list[str]] = defaultdict(list)
    for r in con.execute("SELECT row_id, horse_id FROM links"):
        members[r["horse_id"]].append(r["row_id"])
    obs: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for r in con.execute("SELECT * FROM observations WHERE reader != 'GT'"):
        obs[(r["row_id"], r["field"])][r["reader"]] = r["raw"]

    items = []
    for d in con.execute("SELECT * FROM resolved WHERE status='unresolved'"):
        rows = sorted(members.get(d["horse_id"], []))
        if any((rw, d["field"]) in reviewed for rw in rows):
            continue
        items.append({"field": d["field"], "rows": rows, "detail": d["detail"],
                      "anchor": rows[0] if rows else d["horse_id"]})
    for d in con.execute("SELECT * FROM row_values WHERE status='unresolved'"):
        if d["field"] not in PER_SEASON or (d["row_id"], d["field"]) in reviewed:
            continue
        items.append({"field": d["field"], "rows": [d["row_id"]], "detail": "",
                      "anchor": d["row_id"]})
    for it in items:
        cands: dict[str, list[str]] = defaultdict(list)
        for rw in it["rows"]:
            for reader, raw in obs.get((rw, it["field"]), {}).items():
                cands[raw].append(f"{rw.split(':')[0]}{reader}")
        it["cands"] = sorted(cands.items(), key=lambda kv: -len(kv[1]))
        it["names"] = sorted({v for rw in it["rows"]
                              for v in obs.get((rw, "uma_mei"), {}).values() if v})
    items.sort(key=lambda it: (TIER.get(it["field"], 9), it["anchor"]))
    return items


_STYLE = """
body{font-family:"Hiragino Sans","Yu Gothic",Meiryo,sans-serif;margin:0;background:#f5f5f2;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:2px solid #ccc;padding:8px 12px;z-index:9}
header h1{font-size:15px;margin:0}
#bar{font-size:13px;color:#555;margin-top:4px}
button.save{font-size:14px;padding:6px 14px;background:#1b7f2e;color:#fff;border:0;border-radius:4px}
.item{background:#fff;margin:10px;padding:10px;border-radius:6px;border:1px solid #ddd}
.item.done{opacity:.45}
.head{font-size:14px;margin-bottom:6px}
.imgs{display:flex;gap:10px;overflow-x:auto;align-items:flex-start}
.imgs figure{margin:0;text-align:center;font-size:11px;color:#666}
.imgs img{max-height:520px;border:1px solid #ccc}
.cands{margin-top:8px;display:flex;flex-wrap:wrap;gap:6px}
.cands button{font-size:15px;padding:6px 10px;border:1px solid #888;border-radius:4px;background:#f0f0f0}
.cands button.sel{background:#1b5fb0;color:#fff}
.cands small{color:#888;font-size:11px}
input.free{font-size:15px;padding:5px;width:12em}
.detail{font-size:11px;color:#999;margin-top:4px}
"""

_SCRIPT = """
const T0 = Date.now(); const seen = {}; const decided = {};
document.querySelectorAll('.item').forEach(el => {
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting && !seen[el.id]) seen[el.id] = Date.now(); }));
  io.observe(el);
});
function pick(id, value) {
  const el = document.getElementById(id);
  el.querySelectorAll('.cands button').forEach(b => b.classList.toggle('sel', b.dataset.v === value));
  decided[id] = {anchor_row: el.dataset.anchor, field: el.dataset.field, value: value,
                 seconds: ((Date.now() - (seen[id] || T0)) / 1000)};
  el.classList.add('done'); upd();
}
function free(id) {
  const v = document.getElementById(id).querySelector('input.free').value.trim();
  if (v !== '') pick(id, v);
}
function upd() {
  document.getElementById('bar').textContent =
    `選択済み ${Object.keys(decided).length} / 表示 ${document.querySelectorAll('.item').length}`;
}
async function save() {
  const ds = Object.values(decided);
  if (!ds.length) return;
  const r = await fetch(location.pathname.replace(/\\/?$/, '/save'), {method: 'POST',
    headers: {'Content-Type': 'application/json'}, body: JSON.stringify({decisions: ds})});
  const j = await r.json();
  alert(j.ok ? `保存しました（${j.saved}件）。再読み込みで次の項目を表示します。` : `失敗: ${j.error}`);
}
upd();
"""


def build_html(root: Path) -> str:
    db = root / DB_REL
    if not db.exists():
        return "<p>output/pilot/pilot.sqlite がありません（tools.pilot run を先に）。</p>"
    con = dbm.connect(db)
    items = collect_items(con)
    total = len(items)
    blocks = []
    for k, it in enumerate(items[:PAGE_SIZE]):
        f = it["field"]
        figs = []
        for rw in it["rows"]:
            try:
                uri = cell_image_uri(root, rw, f, with_name=True)
            except Exception as e:  # noqa: BLE001 — 画像欠落で止めない
                figs.append(f"<figure>画像なし（{html.escape(type(e).__name__)}）</figure>")
                continue
            figs.append(f'<figure><img src="{uri}"><figcaption>{html.escape(rw)}'
                        "</figcaption></figure>")
        btns = []
        for val, who in it["cands"]:
            label = html.escape(val) if val else "（空欄）"
            btns.append(f'<button data-v="{html.escape(val, quote=True)}" '
                        f'onclick="pick(\'i{k}\', this.dataset.v)">{label} '
                        f'<small>{html.escape(" ".join(who))}</small></button>')
        btns.append(f'<input class="free" placeholder="どれも違う→入力">'
                    f'<button onclick="free(\'i{k}\')">決定</button>')
        names = "・".join(it["names"][:3])
        blocks.append(
            f'<div class="item" id="i{k}" data-anchor="{html.escape(it["anchor"])}" '
            f'data-field="{html.escape(f)}">'
            f'<div class="head"><b>{html.escape(LABELS.get(f, f))}</b> ｜ {html.escape(names)}'
            f' ｜ {len(it["rows"])}巻</div>'
            f'<div class="imgs">{"".join(figs)}</div>'
            f'<div class="cands">{"".join(btns)}</div>'
            f'<div class="detail">{html.escape(it["detail"])}</div></div>')
    return (
        '<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>3巻実証 確認</title><style>{_STYLE}</style></head><body>"
        f"<header><h1>3巻実証: 未確定の確認（残り {total} 件中 先頭 {min(total, PAGE_SIZE)} 件）"
        '</h1><div id="bar"></div><button class="save" onclick="save()">サーバに保存</button>'
        "</header>"
        + "".join(blocks)
        + f"<script>{_SCRIPT}</script></body></html>"
    )


def apply_decisions(root: Path, decisions: list[dict]) -> dict:
    con = dbm.connect(root / DB_REL)
    now = datetime.datetime.now().isoformat(timespec="seconds")
    n = 0
    for d in decisions:
        anchor, field, value = d.get("anchor_row"), d.get("field"), d.get("value")
        if not isinstance(anchor, str) or not isinstance(field, str) \
                or not isinstance(value, str):
            raise ValueError(f"不正な判断: {json.dumps(d, ensure_ascii=False)[:200]}")
        secs = d.get("seconds")
        con.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?)",
                    (anchor, field, value, now,
                     float(secs) if isinstance(secs, (int, float)) else None, ""))
        n += 1
    con.commit()
    return {"ok": True, "saved": n}

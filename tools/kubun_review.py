"""
kubun_review.py

登録区分（kubun_touroku）の**未確定セルだけ**をスマホでレビューするための
軽量ページを組み立て、入力値を manual に**外科的に**（登録区分列だけ）反映する。

背景（2026-07-23）: 登録区分を除外解除（fields.yaml）し、除外期間にOCRした
page30〜35 の登録区分を再OCRした。Claude と NDL が一致した66セルは manual に
反映済み。両者が食い違う残りのセルは「原本を人が見て確定」する必要がある。

なぜ専用ページか（通常のレビューUIを使わない理由）:
  tools/review_server.py の通常レビューは **output CSV から全項目を再構築して
  manual を保存**する（make_review_html の buildCorrectedCsv）。既にレビュー済みの
  ページを再保存すると、他項目の修正が output のOCR値に**巻き戻る**。さらに
  「初回OCR値」を保持する output を書き換えるのも避けたい（差分・履歴が消える）。
  そこでこのモジュールは **output を一切触らず**、登録区分の空セルだけを表示し、
  保存も **manual の登録区分列だけを upsert** する（他項目・output は不変）。

対象セルの定義: manual が存在するページで **登録区分が空**の行。人が値を入れて
保存すると空でなくなり、次回から一覧に出ない（＝残りが自然に減る）。
"""

import csv
import datetime
import html
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2  # noqa: E402

from src import segment  # noqa: E402
from src import normalize as src_normalize  # noqa: E402
from src.prompts import build_cell_layout  # noqa: E402
from tools import batch  # noqa: E402
from tools import validate_csv as vcsv  # noqa: E402
from tools import ndl_text as ndl  # noqa: E402
from tools.eval_csv import normalize as eval_normalize  # noqa: E402
from tools.make_review_html import render_cell_image  # noqa: E402

FIELD = "kubun_touroku"
HEADER_BAND = batch.HEADER_BAND
PAGE_ID_RE = re.compile(r"^page\d+_(right|left)$")  # review_server と同じ


def _kubun_cell_index(layout) -> int:
    return [j for j, c in enumerate(layout) if c["keys"][0] == FIELD][0]


def collect_targets(root: Path) -> list[dict]:
    """manual の登録区分が空のセルを、画像・NDL読み込み付きで集める。

    返す各要素: {page_id, side, column_index, uma_mei, ocr(=output値),
                 ndl(正規化済みNDL読み), img_uri}
    """
    layout = build_cell_layout()
    kj = _kubun_cell_index(layout)
    entries = batch.load_manifest()
    if not entries:
        entries = batch.bootstrap_manifest(root)
    batch.refresh_manual_status(entries, root)
    rules = vcsv.load_rules()
    errata = vcsv.load_errata()

    targets: list[dict] = []
    for e in entries:
        if not e.get("manual_csv") or e["side"] not in ("right", "left"):
            continue
        manual_path = root / e["manual_csv"]
        if not manual_path.exists():
            continue
        mrows = vcsv.load_ocr_csv(manual_path)
        # 「登録区分が空」だけでなく「検証層がその空欄をフラグする」行に絞る。
        # 改名の相互参照行（§3.12）や errata 免除セルは検証層が空欄を許すので
        # 対象外になる（＝ルールの二重実装をせず単一の情報源に従う）。
        flags = vcsv.validate_rows(mrows, rules, page_id=e["page_id"], errata=errata)
        empty_idxs = [str(fl["column_index"]) for fl in flags
                      if fl["field"] == FIELD
                      and any("空欄" in r for r in fl["reasons"])]
        if not empty_idxs:
            continue

        # 画像を1回だけ処理（列境界・湾曲シフト・行グリッド・NDLセル）
        image_path = root / e["image"]
        spread = cv2.imread(str(image_path))
        if spread is None:
            continue
        right, left = segment.split_spread(spread)
        page_bgr = right if e["side"] == "right" else left
        bounds = segment.build_column_bounds(page_bgr, header_band_frac=HEADER_BAND)
        columns = [segment.crop_column_dewarped(page_bgr, b) for b in bounds]
        grid = segment.build_row_grid(columns, len(layout), header_band_frac=HEADER_BAND)
        ndl_cells = ndl.page_cell_texts(
            image_path, e["side"], bounds, grid,
            page_w=page_bgr.shape[1], page_h=page_bgr.shape[0],
            full_w=spread.shape[1])

        # output CSV（初回OCR値）を登録区分のヒント表示に使う（書き換えない）
        out_rows = {str(r.get("column_index", "")): r
                    for r in vcsv.load_ocr_csv(root / e["csv"])}
        man_by_idx = {str(r.get("column_index", "")): r for r in mrows}

        for idx in empty_idxs:
            ci = int(idx)
            if ci >= len(columns):
                continue
            cells = segment.crop_cells(columns[ci], grid[ci])
            spans = segment.split_cell_line_spans(
                cells[kj], max_lines=layout[kj]["max_lines"])
            img_uri = render_cell_image(cells[kj], spans)
            ntext_raw = (ndl_cells or {}).get((idx, kj), "")
            ntext = src_normalize.normalize_ndl(
                src_normalize.fold_kogaki(ntext_raw), FIELD)
            targets.append({
                "page_id": e["page_id"],
                "side": e["side"],
                "column_index": idx,
                "uma_mei": man_by_idx.get(idx, {}).get("uma_mei", ""),
                "ocr": (out_rows.get(idx, {}).get(FIELD, "") or ""),
                "ndl": ntext,
                "img_uri": img_uri,
            })
    return targets


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_TEMPLATE = """<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>登録区分レビュー（未確定セル）</title>
<style>
 body{font-family:"Hiragino Sans","Yu Gothic",Meiryo,sans-serif;margin:0;background:#f5f5f2;color:#222}
 header{position:sticky;top:0;background:#fff;border-bottom:2px solid #ccc;padding:10px 14px;z-index:10}
 header h1{font-size:16px;margin:0 0 4px}
 #progress{font-size:13px;color:#555}
 button#save{font-size:14px;padding:8px 16px;margin-top:6px;background:#1b7f2e;color:#fff;border:1px solid #145a20;border-radius:4px;cursor:pointer}
 p.help{font-size:12px;color:#666;margin:6px 0 0}
 .card{background:#fff;margin:12px 10px;border:1px solid #ddd;border-radius:6px;padding:10px 12px}
 .card h2{font-size:14px;margin:0 0 8px;border-bottom:1px solid #eee;padding-bottom:4px}
 .card .ci{color:#888;font-weight:normal;font-size:12px}
 .body{display:flex;gap:12px;align-items:flex-start;flex-wrap:wrap}
 .imgwrap{border:1px solid #ccc;background:#fff;max-height:300px;overflow:auto}
 .imgwrap img{display:block}
 .vals{flex:1;min-width:200px}
 .read{font-size:13px;margin:2px 0}
 .read .k{display:inline-block;width:60px;color:#999}
 .read.claude .v{color:#b00;font-weight:bold}
 .read.ndl .v{color:#6a4fa3}
 .chips{margin:6px 0}
 .chip{display:inline-block;font-size:14px;padding:4px 12px;margin:2px 6px 2px 0;border:1px solid #7a7;background:#fff;color:#2e6b2e;border-radius:4px;cursor:pointer}
 .chip:hover{background:#2e7d32;color:#fff}
 input.fix{font-size:16px;padding:8px;width:100%;box-sizing:border-box;border:1px solid #bbb;border-radius:3px;margin-top:4px}
 input.fix.done{background:#e7f6ea;border-color:#1b7f2e}
 #toast{position:fixed;left:50%;bottom:20px;transform:translateX(-50%);padding:10px 18px;border-radius:6px;background:#2e7d32;color:#fff;opacity:0;transition:opacity .3s;z-index:100}
 #toast.show{opacity:1}#toast.error{background:#c0392b}
 @media(max-width:700px){.body{flex-direction:column}.imgwrap{max-width:100%}.imgwrap img{max-width:100%;height:auto}}
</style></head><body>
<header>
 <h1>登録区分レビュー（未確定セル）</h1>
 <span id="progress"></span>
 <div><button id="save">サーバに保存</button></div>
 <p class="help">除外解除に伴い再OCRした登録区分のうち、Claude と NDL が食い違うセルです。
 原本セル画像を見て正しい値を入れてください（赤=Claude・紫=NDLの読み。緑チップで転記）。
 保存は<b>登録区分列だけ</b>を manual に書き込みます（他項目・output・初回OCR値は不変）。
 空のまま保存したセルは次回もここに残ります。</p>
</header>
__CARDS__
<div id="toast"></div>
<script>
function chip(v){return v && v.trim() ? '<button type="button" class="chip" data-v="'+v.replace(/"/g,'&quot;')+'">'+v+'</button>' : '';}
function updateProgress(){
  const inps=[...document.querySelectorAll('input.fix')];
  const done=inps.filter(i=>i.value.trim()).length;
  document.getElementById('progress').textContent='入力 '+done+' / '+inps.length+' セル';
}
document.querySelectorAll('input.fix').forEach(inp=>{
  const k='kubun18::'+inp.dataset.pid+'::'+inp.dataset.col;
  const s=localStorage.getItem(k); if(s!==null) inp.value=s;
  inp.classList.toggle('done', !!inp.value.trim());
  inp.addEventListener('input',()=>{localStorage.setItem(k,inp.value);inp.classList.toggle('done',!!inp.value.trim());updateProgress();});
});
document.querySelectorAll('.chip').forEach(b=>b.addEventListener('click',()=>{
  const inp=b.closest('.vals').querySelector('input.fix');
  inp.value=b.dataset.v; inp.dispatchEvent(new Event('input'));
}));
updateProgress();
let tt=null;
function toast(msg,ok){const t=document.getElementById('toast');t.textContent=msg;t.classList.toggle('error',!ok);t.classList.add('show');clearTimeout(tt);tt=setTimeout(()=>t.classList.remove('show'),ok?4000:8000);}
document.getElementById('save').addEventListener('click',async()=>{
  const vals=[];
  document.querySelectorAll('input.fix').forEach(inp=>{
    if(inp.value.trim()) vals.push({page_id:inp.dataset.pid,column_index:inp.dataset.col,value:inp.value.trim()});
  });
  if(!vals.length){toast('入力されたセルがありません',false);return;}
  const btn=document.getElementById('save');btn.disabled=true;
  try{
    const res=await fetch(location.pathname.replace(/\\/$/,'')+'/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({values:vals})});
    const data=await res.json().catch(()=>({}));
    if(!res.ok||!data.ok) throw new Error(data.error||('HTTP '+res.status));
    toast('保存しました: '+data.updated+'セル。再読込すると残りだけ表示されます。',true);
  }catch(e){toast('保存に失敗: '+e.message,false);}finally{btn.disabled=false;}
});
</script></body></html>"""


def build_html(root: Path) -> str:
    targets = collect_targets(root)
    if not targets:
        cards = ('<div class="card"><h2>未確定の登録区分セルはありません 🎉</h2>'
                 '<p class="help">すべて確定済みです。</p></div>')
        return _TEMPLATE.replace("__CARDS__", cards)
    cards = []
    for t in targets:
        e = html.escape
        cards.append(f"""
<div class="card">
  <h2>{e(t['page_id'])} <span class="ci">列{e(t['column_index'])}</span> — {e(t['uma_mei'])}</h2>
  <div class="body">
    <div class="imgwrap"><img src="{t['img_uri']}" alt="cell"></div>
    <div class="vals">
      <div class="read claude"><span class="k">Claude</span><span class="v">{e(t['ocr'])}</span></div>
      <div class="read ndl"><span class="k">NDL</span><span class="v">{e(t['ndl'])}</span></div>
      <div class="chips">{_chips(t)}</div>
      <input class="fix" data-pid="{e(t['page_id'])}" data-col="{e(t['column_index'])}"
             placeholder="正しい値（原本で確認）">
    </div>
  </div>
</div>""")
    return _TEMPLATE.replace("__CARDS__", "".join(cards))


def _chips(t: dict) -> str:
    """転記用チップ（Claude値・NDL値・牛耕式を並べ替えた復元候補）。JS 側で
    生成するのは面倒なので、素直な候補だけサーバ側で出す。"""
    out = []
    for v in (t["ocr"], t["ndl"]):
        v = (v or "").strip()
        if v:
            out.append(f'<button type="button" class="chip" '
                       f'data-v="{html.escape(v, quote=True)}">{html.escape(v)}</button>')
    return "".join(out)


# ---------------------------------------------------------------------------
# 保存（manual の登録区分列だけを外科的に upsert）
# ---------------------------------------------------------------------------

def apply_values(root: Path, values: list[dict],
                 now: datetime.datetime | None = None) -> dict:
    """
    values: [{page_id, column_index, value}, ...] を manual に反映する。
    **登録区分(kubun_touroku)列だけ**を書き換え、他項目・output・初回OCR値は
    一切触らない。書き込み前に manual を samples/backup/ へ退避する。
    """
    by_page: dict[str, dict[str, str]] = {}
    for v in values:
        pid = v.get("page_id", "")
        if not PAGE_ID_RE.fullmatch(pid):
            raise ValueError(f"page_id が不正です: {pid!r}")
        by_page.setdefault(pid, {})[str(v["column_index"])] = str(v.get("value", ""))

    samples = root / "samples"
    backup_dir = samples / "backup"
    ts = (now or datetime.datetime.now()).strftime("%Y%m%d-%H%M%S")
    updated = 0
    touched_pages = []
    for pid, col_vals in by_page.items():
        man = samples / f"{pid}_manual.csv"
        if not man.exists():
            raise ValueError(f"manual がありません: {pid}")
        with open(man, encoding="utf-8-sig", newline="") as f:
            r = csv.DictReader(f)
            fields = r.fieldnames
            rows = list(r)
        if FIELD not in fields:
            raise ValueError(f"{pid} に {FIELD} 列がありません")
        page_changed = 0
        for row in rows:
            idx = str(row.get("column_index", ""))
            if idx in col_vals:
                new = col_vals[idx].strip()
                if new and new != (row.get(FIELD, "") or ""):
                    row[FIELD] = new
                    page_changed += 1
        if page_changed == 0:
            continue
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = backup_dir / f"{pid}_manual.{ts}.csv"
        n = 1
        while backup.exists():
            backup = backup_dir / f"{pid}_manual.{ts}-{n}.csv"
            n += 1
        man.replace(backup)
        with open(man, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        updated += page_changed
        touched_pages.append(pid)
    return {"ok": True, "updated": updated, "pages": touched_pages}

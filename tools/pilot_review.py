"""
3巻実証の本番の確認画面（スマホ向け。セルを1枚ずつスワイプで片づける）。

review_server の /t/<token>/pr で開く。材料は `python -m tools.pilot run` が書く
output/pilot/review_queue.json（人が見るセルの一覧。src/entity/review.py）。判断は
samples/pilot/review/decisions.csv に1セル1行で保存し、次の `pilot run` で判定に人の値として戻る。

- 右スワイプ＝採用（選んだ候補の値）、左スワイプ＝保留（後で見る）、上スワイプ＝直す（打ち直す）。
- 既知の馬の後の巻のセルは前の巻の判断（登録値）で変わるので、巻を終えたら「作り直す」。
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

ROW_ID_RE = re.compile(r"^s\d{2}[a-z]:\d{1,4}:(right|left):\d{1,2}$")
QUEUE_REL = Path("output") / "pilot" / "review_queue.json"


def queue(root: Path) -> dict:
    """確認待ちの一覧に、いまの判断（decisions.csv）を重ねて返す。"""
    from src.entity import review
    p = root / QUEUE_REL
    if not p.exists():
        return {"meta": {}, "items": [], "error": "確認待ちの一覧がありません。"
                "`python -m tools.pilot run` を先に実行してください。"}
    data = json.loads(p.read_text(encoding="utf-8"))
    dec = review.load_decisions(root / review.DECISIONS_REL)
    for it in data["items"]:
        d = dec.get((it["row_id"], it["field"]))
        it["decision"] = {"value": d["value"], "action": d["action"]} if d else None
    data["built_at"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))
    data["rebuild"] = dict(_REBUILD)
    return data


def save(root: Path, payload: dict) -> dict:
    from src.entity import review
    rid, field = payload.get("row_id", ""), payload.get("field", "")
    action, value = payload.get("action", ""), payload.get("value", "")
    if not ROW_ID_RE.fullmatch(str(rid)) or field not in review.LABEL:
        raise ValueError(f"セルの指定が不正です: {rid} {field}")
    if not isinstance(value, str) or len(value) > 200:
        raise ValueError("値が不正です")
    if action in ("採用", "直す") and not value.strip():
        raise ValueError("値が空です（空欄なら保留にしてください）")
    return review.save_decision(root / review.DECISIONS_REL, rid, field, value.strip(), action)


def undo(root: Path, payload: dict) -> dict:
    """1セルの判断を取り消す（直前の操作の取り消し用）。"""
    from src.entity import review
    rid, field = payload.get("row_id", ""), payload.get("field", "")
    if not ROW_ID_RE.fullmatch(str(rid)) or field not in review.LABEL:
        raise ValueError(f"セルの指定が不正です: {rid} {field}")
    return {"removed": review.delete_decision(root / review.DECISIONS_REL, rid, field)}


# --- セル画像 -----------------------------------------------------------------

_PAGES: OrderedDict = OrderedDict()     # (vid, koma, side) -> (cols, grid, cells)
_PAGES_MAX = 6
_PAGES_LOCK = threading.Lock()


def _page(vid: str, koma: int, side: str):
    from src.volumes import load_volumes, volume_page_cells
    from tools.pilot import _load_page
    key = (vid, koma, side)
    with _PAGES_LOCK:
        if key in _PAGES:
            _PAGES.move_to_end(key)
            return _PAGES[key]
    vol = load_volumes()[vid]
    res = volume_page_cells(_load_page(vol, koma, side), vol)
    with _PAGES_LOCK:
        _PAGES[key] = res
        while len(_PAGES) > _PAGES_MAX:
            _PAGES.popitem(last=False)
    return res


def _cell_index(vol, field: str) -> int:
    from src.volumes import cell_layout
    for j, c in enumerate(cell_layout(vol)):
        if field in c["keys"]:
            return j
    raise ValueError(f"{vol.vid} に {field} の欄がありません")


def cell_pos(row_id: str, field: str) -> dict:
    """列全体の画像（ctx="col"）の中でのセルの位置（画面がそこへ送るため）。"""
    from src.entity import review
    from src.volumes import load_volumes
    if not ROW_ID_RE.fullmatch(row_id) or field not in review.LABEL:
        raise ValueError("セルの指定が不正です")
    vid, koma, side, col = row_id.split(":")
    cols, grid, _ = _page(vid, int(koma), side)
    ci, j = int(col), _cell_index(load_volumes()[vid], field)
    return {"y0": int(grid[ci][j]), "y1": int(grid[ci][j + 1]), "h": int(cols[ci].shape[0])}


def cell_jpeg(row_id: str, field: str, ctx: str = "") -> bytes:
    """セルの画像（JPEG）。ctx="col" なら列全体に、そのセルを赤枠で示したもの。"""
    import cv2
    from src.entity import review
    from src.volumes import load_volumes
    if not ROW_ID_RE.fullmatch(row_id) or field not in review.LABEL:
        raise ValueError("セルの指定が不正です")
    vid, koma, side, col = row_id.split(":")
    vol = load_volumes()[vid]
    cols, grid, cells = _page(vid, int(koma), side)
    ci, j = int(col), _cell_index(vol, field)
    if ci >= len(cells):
        raise ValueError(f"列 {ci} がありません（{len(cells)}列）")
    if ctx == "col":
        img = cols[ci].copy()
        y0, y1 = grid[ci][j], grid[ci][j + 1]
        cv2.rectangle(img, (1, y0), (img.shape[1] - 2, y1), (0, 0, 255), 3)
    else:
        img = cells[ci][j]
        f = 3 if img.shape[1] < 80 else 2
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("画像を作れませんでした")
    return buf.tobytes()


# --- 作り直す（tools.pilot run をもう一度） --------------------------------------

_REBUILD = {"running": False, "started": "", "finished": "", "success": None, "tail": ""}
_REBUILD_LOCK = threading.Lock()


def rebuild_command(meta: dict) -> list[str]:
    cmd = [sys.executable, "-m", "tools.pilot", "run"]
    for k, v in (meta.get("reader_dirs") or {}).items():
        if k in ("A", "B") and isinstance(v, str) and re.fullmatch(r"[\w,=]+", v):
            cmd += ["--" + k.lower(), v]
    return cmd


def start_rebuild(root: Path) -> dict:
    with _REBUILD_LOCK:
        if _REBUILD["running"]:
            return dict(_REBUILD)
        p = root / QUEUE_REL
        meta = json.loads(p.read_text(encoding="utf-8")).get("meta", {}) if p.exists() else {}
        cmd = rebuild_command(meta)
        _REBUILD.update(running=True, started=time.strftime("%H:%M:%S"), finished="",
                        success=None, tail="")

    def run():
        try:
            r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=1800,
                               encoding="utf-8", errors="replace")
            ok, out = r.returncode == 0, (r.stdout + r.stderr)
        except Exception as e:  # noqa: BLE001 — 失敗は画面に出す
            ok, out = False, f"{type(e).__name__}: {e}"
        with _REBUILD_LOCK:
            _REBUILD.update(running=False, finished=time.strftime("%H:%M:%S"), success=ok,
                            tail=out[-1500:])
    threading.Thread(target=run, daemon=True).start()
    return dict(_REBUILD)


def rebuild_status() -> dict:
    with _REBUILD_LOCK:
        return dict(_REBUILD)


# --- 画面 ---------------------------------------------------------------------

def render(token: str) -> str:
    return _HTML.replace("__BASE__", f"/t/{token}")


_HTML = r"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>確認（3巻実証）</title>
<style>
@font-face{font-family:HackGen;src:url(__BASE__/font/hackgen.woff2) format("woff2");font-display:swap}
:root{--bg:#f4f1ea;--card:#fff;--ink:#222;--sub:#6b665c;--ok:#2e7d4f;--hold:#a06a00;--fix:#2f5fa8;--line:#ddd6c8}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--ink);
  font-family:HackGen,"Hiragino Sans","Noto Sans JP",sans-serif;-webkit-text-size-adjust:100%}
body{display:flex;flex-direction:column;overscroll-behavior:none}
header{padding:8px 12px 4px;display:flex;gap:8px;align-items:center;font-size:13px;color:var(--sub)}
header select{font:inherit;font-size:13px;padding:2px 4px;max-width:46vw}
#bar{height:4px;background:var(--line);margin:0 12px;border-radius:2px;overflow:hidden}
#bar i{display:block;height:100%;background:var(--ok);width:0}
#stage{flex:1;position:relative;overflow:hidden;padding:8px 10px}
.card{position:absolute;inset:8px 10px;background:var(--card);border-radius:14px;
  box-shadow:0 2px 10px rgba(0,0,0,.12);display:flex;flex-direction:column;overflow:hidden;
  touch-action:pan-y;will-change:transform}
.card.anim{transition:transform .22s ease-out,opacity .22s}
.meta{padding:10px 12px 4px;font-size:13px;color:var(--sub);display:flex;flex-wrap:wrap;gap:4px 8px}
.meta b{color:var(--ink);font-size:17px}
.badge{display:inline-block;padding:1px 7px;border-radius:9px;font-size:12px;color:#fff;background:#888}
.b-要確認{background:#b5482c}.b-台帳,.b-裏付け{background:#7a6a3a}
.b-更新の確認{background:#2f5fa8}.b-見直し候補{background:#7b4fa0}
.reason{padding:0 12px 6px;font-size:12px;color:var(--sub)}
.imgbox{flex:1;min-height:120px;display:flex;align-items:center;justify-content:center;
  background:#fbfaf7;border-top:1px solid var(--line);border-bottom:1px solid var(--line);overflow:auto}
.imgbox img{max-width:100%;max-height:100%;object-fit:contain;image-rendering:auto}
.imgbox.col{align-items:flex-start}
.imgbox.col img{max-height:none;max-width:none;height:auto}
.hint{font-size:11px;color:var(--sub);text-align:center;padding:2px 0 0}
.cands{padding:4px 8px 8px;display:flex;flex-direction:column;gap:6px}
.cand{display:flex;gap:8px;align-items:baseline;padding:9px 10px;border:2px solid var(--line);
  border-radius:10px;font-size:19px;line-height:1.35;word-break:break-all}
.cand small{font-size:12px;color:var(--sub);white-space:nowrap;min-width:3.2em}
.cand.sel{border-color:var(--ok);background:#eef7f0}
.cand.done{outline:2px dashed var(--hold)}
.stamp{position:absolute;top:18px;font-size:26px;font-weight:bold;padding:4px 12px;border:3px solid;
  border-radius:8px;opacity:0;pointer-events:none;background:rgba(255,255,255,.85)}
.stamp.ok{left:16px;color:var(--ok);transform:rotate(-12deg)}
.stamp.hold{right:16px;color:var(--hold);transform:rotate(12deg)}
.stamp.fix{left:50%;margin-left:-40px;color:var(--fix)}
footer{display:flex;gap:6px;padding:6px 10px calc(8px + env(safe-area-inset-bottom))}
footer button{flex:1;font:inherit;font-size:15px;padding:12px 0;border-radius:10px;border:0;color:#fff}
#bUndo{background:#8a857a;flex:.7}#bHold{background:var(--hold)}#bFix{background:var(--fix)}#bOk{background:var(--ok)}
.empty{padding:30px 16px;text-align:center;color:var(--sub);line-height:1.8}
.empty button{font:inherit;padding:10px 18px;border-radius:10px;border:0;background:var(--fix);color:#fff;margin:6px}
#fix{position:fixed;inset:0;background:rgba(0,0,0,.45);display:none;align-items:flex-end;z-index:9}
#fix .sheet{background:#fff;width:100%;padding:14px 12px calc(14px + env(safe-area-inset-bottom));border-radius:14px 14px 0 0}
#fix input{width:100%;font:inherit;font-size:20px;padding:10px;border:2px solid var(--fix);border-radius:8px}
#fix .row{display:flex;gap:8px;margin-top:10px}
#fix .row button{flex:1;font:inherit;padding:11px 0;border-radius:9px;border:0;color:#fff;background:var(--fix)}
#fix .row button.c{background:#8a857a}
#fix .help{font-size:12px;color:var(--sub);margin-top:6px;line-height:1.5}
#toast{position:fixed;left:50%;bottom:90px;transform:translateX(-50%);background:#333;color:#fff;
  padding:8px 14px;border-radius:18px;font-size:13px;opacity:0;transition:opacity .2s;z-index:10;max-width:90vw;pointer-events:none}
a.small{color:var(--sub);font-size:12px}
</style></head><body>
<header>
  <select id="vol"></select>
  <label><input type="checkbox" id="showAll"> 済みも</label>
  <span id="count" style="margin-left:auto"></span>
  <a class="small" href="#" id="bRebuild">作り直す</a>
</header>
<div id="bar"><i></i></div>
<div id="stage"></div>
<footer>
  <button id="bUndo">戻る</button>
  <button id="bHold">保留 ←</button>
  <button id="bFix">直す ↑</button>
  <button id="bOk">採用 →</button>
</footer>
<div id="fix"><div class="sheet">
  <div id="fixTitle" style="font-size:13px;color:#6b665c;margin-bottom:6px"></div>
  <input id="fixInput" autocomplete="off" autocapitalize="off" spellcheck="false">
  <div class="help">セル内の改行は「／」。読めない字は〓。空欄は保留にしてください。</div>
  <div class="row"><button class="c" id="fixCancel">やめる</button><button id="fixSave">これで保存</button></div>
</div></div>
<div id="toast"></div>
<script>
const BASE="__BASE__";
let all=[], view=[], pos=0, sel=0, history=[], showCol=false, info={};
const $=s=>document.querySelector(s);
function toast(m,ms){const t=$("#toast");t.textContent=m;t.style.opacity=1;clearTimeout(t._h);t._h=setTimeout(()=>t.style.opacity=0,ms||1600)}
async function api(path,body){
  const r=await fetch(BASE+path,body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{});
  const j=await r.json().catch(()=>({ok:false,error:"応答が読めません"}));
  if(!r.ok||j.ok===false) throw new Error(j.error||("HTTP "+r.status));
  return j;
}
async function load(keepId){
  const d=await api("/pr/queue");
  info=d; all=d.items||[];
  const vs=[...new Set(all.map(i=>i.vid))], cur=$("#vol").value;
  const titles={}; all.forEach(i=>titles[i.vid]=i.title.replace("競馬成績書 ",""));
  $("#vol").innerHTML='<option value="">全巻</option>'+vs.map(v=>{
    const n=all.filter(i=>i.vid==v&&!i.decision).length;
    return `<option value="${v}">${titles[v]}（残${n}）</option>`}).join("");
  if(vs.includes(cur)) $("#vol").value=cur;
  else{const f=vs.find(v=>all.some(i=>i.vid==v&&!i.decision)); if(f) $("#vol").value=f;}
  filter(keepId);
  if(d.error) $("#stage").innerHTML=`<div class="empty">${d.error}</div>`;
}
function filter(keepId){
  const v=$("#vol").value, sa=$("#showAll").checked;
  view=all.filter(i=>(!v||i.vid==v)&&(sa||!i.decision||i.id==keepId));
  pos=Math.max(0,view.findIndex(i=>i.id==keepId)); render();
}
function progress(){
  const v=$("#vol").value, scope=all.filter(i=>!v||i.vid==v), done=scope.filter(i=>i.decision).length;
  $("#count").textContent=`${done} / ${scope.length}`;
  $("#bar i").style.width=(scope.length?100*done/scope.length:0)+"%";
}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
function cur(){return view[pos]}
function render(){
  progress();
  const it=cur(), st=$("#stage");
  if(!it){
    const v=$("#vol").value, left=all.filter(i=>!i.decision).length;
    st.innerHTML=`<div class="empty">${v?"この巻の確認は終わりました。":"確認待ちはありません。"}<br>
      ${v?"後の巻の既知の馬のセルは、この巻の判断で変わります。<br>次の巻へ進む前に「作り直す」を押してください。<br>":""}
      残り（全巻）: ${left}<br><button onclick="rebuild()">作り直す</button>
      <br><span style="font-size:12px">一覧の作成: ${info.built_at||"-"}</span></div>`;
    return;
  }
  sel=0;
  if(it.decision&&it.decision.action=="採用"){
    const k=it.candidates.findIndex(c=>c.value==it.decision.value); if(k>=0) sel=k;
  }
  const side=it.side=="right"?"右":"左";
  const dec=it.decision?`<span class="badge" style="background:#555">済: ${esc(it.decision.action)}${it.decision.value?" "+esc(it.decision.value):""}</span>`:"";
  st.innerHTML=`<div class="card" id="card">
    <div class="stamp ok">採用</div><div class="stamp hold">保留</div><div class="stamp fix">直す</div>
    <div class="meta"><b>${esc(it.label)}</b><span>${esc(it.horse||"")}</span>
      <span class="badge b-${esc(it.stage)}">${esc(it.stage)}</span>${dec}
      <span style="margin-left:auto">${esc(it.title.replace("競馬成績書 ",""))} コマ${it.koma}${side} 列${it.col+1}</span></div>
    <div class="reason">${esc(it.reason)}</div>
    <div class="imgbox${showCol?" col":""}" id="imgbox"><img id="img" alt="セル画像" src="${BASE}/pr/img/${encodeURIComponent(it.row_id)}/${it.field}${showCol?"?ctx=col":""}"></div>
    <div class="hint">${showCol?"画像をタップでセルに戻る":"画像をタップで列全体"}</div>
    <div class="cands">${it.candidates.map((c,k)=>`<div class="cand${k==sel?" sel":""}" data-k="${k}"><small>${esc(c.label)}</small><span>${esc(c.value)||"（空欄）"}</span></div>`).join("")}</div>
  </div>`;
  st.querySelectorAll(".cand").forEach(e=>e.onclick=()=>{sel=+e.dataset.k;
    st.querySelectorAll(".cand").forEach(x=>x.classList.toggle("sel",+x.dataset.k==sel))});
  const img=$("#img");
  img.onclick=()=>{showCol=!showCol;render()};
  img.onerror=()=>{$("#imgbox").innerHTML='<div class="empty">画像を出せません（画像が手元に無い巻など）</div>'};
  if(showCol) Promise.all([api(`/pr/img/${encodeURIComponent(it.row_id)}/${it.field}?ctx=pos`),
      new Promise(r=>{if(img.complete)r();else img.onload=r})]).then(([p])=>{
    const b=$("#imgbox"), k=img.height/p.h;
    b.scrollTop=Math.max(0,(p.y0+p.y1)/2*k-b.clientHeight/2)}).catch(()=>{});
  swipe($("#card"));
  // 次のセルの画像を先に読む
  const nx=view[pos+1]; if(nx){const p=new Image(); p.src=`${BASE}/pr/img/${encodeURIComponent(nx.row_id)}/${nx.field}`;}
}
function swipe(card){
  let x0=0,y0=0,dx=0,dy=0,on=false;
  card.addEventListener("touchstart",e=>{if(e.touches.length!=1)return;on=true;x0=e.touches[0].clientX;y0=e.touches[0].clientY;dx=dy=0;card.classList.remove("anim")},{passive:true});
  card.addEventListener("touchmove",e=>{if(!on)return;dx=e.touches[0].clientX-x0;dy=e.touches[0].clientY-y0;
    if(Math.abs(dx)>Math.abs(dy)||(dy<-30&&!showCol)){e.preventDefault();
      card.style.transform=`translate(${dx}px,${Math.min(0,dy)}px) rotate(${dx/25}deg)`;
      card.querySelector(".ok").style.opacity=Math.max(0,dx/120);
      card.querySelector(".hold").style.opacity=Math.max(0,-dx/120);
      card.querySelector(".fix").style.opacity=Math.abs(dx)<40?Math.max(0,-dy/120):0;}},{passive:false});
  card.addEventListener("touchend",()=>{if(!on)return;on=false;
    const W=window.innerWidth*0.28;
    if(dx>W) act("採用");
    else if(dx<-W) act("保留");
    else if(dy<-110&&Math.abs(dx)<60&&!showCol) openFix();
    else{card.classList.add("anim");card.style.transform="";card.querySelectorAll(".stamp").forEach(s=>s.style.opacity=0)}});
}
function fly(dir){const c=$("#card");if(!c)return;c.classList.add("anim");
  c.style.transform=dir=="up"?"translateY(-120%)":`translateX(${dir=="right"?"":"-"}130%) rotate(${dir=="right"?"":"-"}20deg)`;c.style.opacity=.2}
async function act(action,value){
  const it=cur(); if(!it) return;
  if(action=="採用") value=it.candidates[sel].value;
  if(action=="保留") value="";
  if(action=="採用"&&!value.trim()){toast("空欄の候補は採用できません。直す か 保留 に");render();return}
  fly(action=="採用"?"right":action=="保留"?"left":"up");
  const prev=it.decision;
  try{
    await api("/pr/save",{row_id:it.row_id,field:it.field,value:value,action:action});
  }catch(e){toast("保存できません: "+e.message,3000);render();return}
  it.decision={value:value,action:action}; history.push({id:it.id,prev:prev});
  if(history.length>50) history.shift();
  setTimeout(()=>{
    if($("#showAll").checked) pos++; else view.splice(pos,1);
    render(); refreshVolCounts();},160);
}
function refreshVolCounts(){
  [...$("#vol").options].forEach(o=>{if(!o.value)return;
    const n=all.filter(i=>i.vid==o.value&&!i.decision).length; o.textContent=o.textContent.replace(/（残\d+）/,`（残${n}）`)});
}
async function undoLast(){
  const h=history.pop(); if(!h){toast("戻せる操作がありません");return}
  const it=all.find(i=>i.id==h.id);
  try{
    if(h.prev) await api("/pr/save",{row_id:it.row_id,field:it.field,value:h.prev.value,action:h.prev.action});
    else await api("/pr/undo",{row_id:it.row_id,field:it.field});
  }catch(e){toast("戻せません: "+e.message,3000);history.push(h);return}
  it.decision=h.prev;
  if(!view.includes(it)){view.splice(pos,0,it)} else pos=view.indexOf(it);
  render(); refreshVolCounts(); toast("戻しました");
}
function openFix(){
  const it=cur(); if(!it) return;
  $("#fixTitle").textContent=`${it.label}　${it.horse||""}`;
  $("#fixInput").value=it.candidates[sel]?it.candidates[sel].value:"";
  $("#fix").style.display="flex"; setTimeout(()=>$("#fixInput").focus(),50);
}
function closeFix(){$("#fix").style.display="none";render()}
$("#fixCancel").onclick=closeFix;
$("#fixSave").onclick=()=>{const v=$("#fixInput").value.trim();
  if(!v){toast("空欄は保留にしてください");return}
  $("#fix").style.display="none";
  const it=cur(), same=it.candidates.find(c=>c.value==v);
  act(same?"採用":"直す",v);};
$("#fixInput").addEventListener("keydown",e=>{if(e.key=="Enter")$("#fixSave").click()});
$("#bOk").onclick=()=>act("採用");
$("#bHold").onclick=()=>act("保留");
$("#bFix").onclick=openFix;
$("#bUndo").onclick=undoLast;
$("#vol").onchange=()=>filter();
$("#showAll").onchange=()=>filter(cur()&&cur().id);
async function rebuild(){
  try{await api("/pr/rebuild",{});}catch(e){toast("作り直せません: "+e.message,3000);return}
  toast("作り直し中…（数分かかることがあります）",4000);
  const poll=async()=>{const s=await api("/pr/rebuild");
    if(s.running){setTimeout(poll,3000);return}
    if(s.success){toast("作り直しました");history=[];await load();}
    else{toast("作り直しに失敗しました",4000);$("#stage").innerHTML=`<div class="empty"><pre style="white-space:pre-wrap;text-align:left;font-size:11px">${esc(s.tail)}</pre></div>`}};
  setTimeout(poll,3000);
}
$("#bRebuild").onclick=e=>{e.preventDefault();if(confirm("判断を反映して確認待ちの一覧を作り直しますか？"))rebuild()};
document.addEventListener("keydown",e=>{if($("#fix").style.display=="flex")return;
  if(e.key=="ArrowRight")act("採用");else if(e.key=="ArrowLeft")act("保留");
  else if(e.key=="ArrowUp"){e.preventDefault();openFix()}else if(e.key=="Backspace")undoLast();
  else if(/^[1-9]$/.test(e.key)){const k=+e.key-1;const c=document.querySelector(`.cand[data-k="${k}"]`);if(c)c.click()}});
load().catch(e=>{$("#stage").innerHTML=`<div class="empty">読み込めません: ${esc(e.message)}</div>`});
</script></body></html>
"""

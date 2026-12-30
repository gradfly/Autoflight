"""Web-based semi-automatic gate-corner labeler (no OpenCV GUI required).

Works around opencv-python wheels built without highgui support (namedWindow
fails). Serves a local HTML/Canvas app on 127.0.0.1 so you can drag the 4 inner
corners in a browser. All annotation data logic is shared with
tools/label_gate_corners.py (same annotations.jsonl contract).

Start:
  python tools/label_gate_corners_web.py --dir data/gate_real
  python tools/label_gate_corners_web.py --dir data/gate_real --port 8765 \
      --seed data/gate_real/pseudo_labels.jsonl
Then open http://127.0.0.1:8765 in a browser (present_files can open it too).

Controls mirror tools/label_gate_corners.py:
  drag corner / 1-4 select / arrows nudge (Shift=5px) / V toggle visible /
  Space or Enter save+next / A,D prev,next / Y yellow overlay / G guess /
  R reset to propagated / N jump to next unlabeled frame.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.label_gate_corners import (
    guess_from_yellow, load_annotations, make_record, save_annotations,
    yellow_mask,
)

STATE: dict = {
    "dir": Path("data/gate_real"),
    "ann": Path("data/gate_real/annotations.jsonl"),
    "seed": None,
    "paths": [],
    "names": [],
    "records": {},
    "seeds": {},
    "lock": threading.Lock(),
}

HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Gate Corner Labeler</title>
<style>
  :root{--bg:#f5f6f8;--card:#fff;--line:#d8dce3;--txt:#1f2329;--mut:#6b7280;
        --pri:#2563eb;--ok:#16a34a;--warn:#d97706}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--txt);
       font:14px/1.5 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
  .wrap{max-width:1320px;margin:0 auto;padding:14px 18px}
  h1{font-size:18px;margin:0 0 6px}
  .bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0}
  .bar button,select{font:inherit;padding:6px 12px;border:1px solid var(--line);
       border-radius:6px;background:var(--card);color:var(--txt);cursor:pointer}
  .bar button:hover{border-color:var(--pri)}
  .bar button.pri{background:var(--pri);border-color:var(--pri);color:#fff}
  .stat{color:var(--mut);margin-left:auto;font-variant-numeric:tabular-nums}
  .stage{position:relative;display:inline-block;background:#111;border-radius:8px;
         overflow:hidden;line-height:0}
  canvas{display:block;cursor:crosshair}
  .legend{margin-top:8px;color:var(--mut);font-size:12px}
  .legend b{color:var(--txt)}
  kbd{background:#eef0f4;border:1px solid var(--line);border-radius:4px;
      padding:1px 5px;font:11px monospace}
  .tag{display:inline-block;padding:1px 7px;border-radius:4px;font-size:12px}
  .tag.ok{background:#dcfce7;color:var(--ok)}
  .tag.todo{background:#fef3c7;color:var(--warn)}
</style>
</head>
<body>
<div class="wrap">
  <h1>门四角点半自动标注器 <span id="status" class="tag todo">TODO</span></h1>
  <div class="bar">
    <button class="pri" id="save">保存并下一帧 (Space)</button>
    <button id="prev">上一帧 (A)</button>
    <button id="next">下一帧 (D)</button>
    <button id="todo">跳到未标帧 (N)</button>
    <button id="vis">切换可见 (V)</button>
    <button id="yellow">黄色叠加 (Y)</button>
    <button id="guess">黄色猜测 (G)</button>
    <button id="reset">重置初值 (R)</button>
    <select id="jump" title="跳转到指定帧"></select>
    <span class="stat" id="stat"></span>
  </div>
  <div class="stage"><canvas id="cv"></canvas></div>
  <div class="legend">
    角点顺序 <b>[TL,TR,BR,BL]</b> ·
    颜色 <b>1红 2黄 3蓝 4紫</b> ·
    左键拖拽 / <kbd>1</kbd>-<kbd>4</kbd> 选中 / 方向键微移(Shift=5px) /
    <kbd>V</kbd> 不可见 / <kbd>Space</kbd> 保存下一帧 / <kbd>A</kbd><kbd>D</kbd> 翻帧 /
    标注实时保存到 <b>annotations.jsonl</b>，可随时关闭续标
  </div>
</div>
<script>
const SCALE = 2, W = 640, H = 480;
const NAMES = ["TL","TR","BR","BL"];
const COLORS = ["#ef4444","#eab308","#3b82f6","#d946ef"];
let FRAMES = [], ANN = {}, SEED = {};
let idx = 0, corners = null, visible = [1,1,1,1], selected = 0;
let showYellow = false, yellowImg = null, frameImg = null, drag = -1;
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
cv.width = W*SCALE; cv.height = H*SCALE;
const $ = id => document.getElementById(id);

async function api(p, opt){ const r = await fetch(p, opt); return r.json(); }
async function init(){
  const d = await api("/api/init");
  FRAMES = d.frames; ANN = d.annotations; SEED = d.seed || {};
  const sel = $("jump");
  FRAMES.forEach((n,i)=>{ const o=document.createElement("option");
    o.value=i; o.textContent=(i+1)+". "+n+(ANN[n]?" ✓":""); sel.appendChild(o); });
  // start at first unlabeled frame
  let start = FRAMES.findIndex(n => !ANN[n]);
  loadFrame(start < 0 ? 0 : start);
}
function propCorners(i){
  for(let j=i-1;j>=0;j--){
    const r = ANN[FRAMES[j]];
    if(r && r.visible && r.visible.filter(v=>v).length===4) return r;
  }
  return null;
}
async function loadFrame(i){
  idx = Math.max(0, Math.min(FRAMES.length-1, i));
  const name = FRAMES[idx];
  $("jump").value = idx;
  $("status").textContent = ANN[name] ? "OK" : "TODO";
  $("status").className = "tag " + (ANN[name] ? "ok" : "todo");
  updateStat();
  frameImg = new Image();
  frameImg.onload = draw;
  frameImg.src = "/frame/" + encodeURIComponent(name);
  if(showYellow){ yellowImg = new Image(); yellowImg.onload = draw;
    yellowImg.src = "/yellow/" + encodeURIComponent(name); }
  if(ANN[name]){
    corners = ANN[name].corners.map(p=>p.slice());
    visible = ANN[name].visible.slice();
  } else {
    const seed = SEED[name];
    const prior = propCorners(idx);
    const src = seed || prior;
    if(src){ corners = src.corners.map(p=>p.slice()); visible=[1,1,1,1]; }
    else {
      const g = await api("/api/guess/" + encodeURIComponent(name));
      corners = g.corners || [[220,150],[420,150],[420,330],[220,330]];
      visible=[1,1,1,1];
    }
  }
  draw();
}
function updateStat(){ const done=Object.keys(ANN).length;
  $("stat").textContent = `已标 ${done}/${FRAMES.length} · 第 ${idx+1} 帧`; }
function draw(){
  ctx.fillStyle="#111"; ctx.fillRect(0,0,cv.width,cv.height);
  if(frameImg && frameImg.complete)
    ctx.drawImage(frameImg,0,0,W*SCALE,H*SCALE);
  if(showYellow && yellowImg && yellowImg.complete)
    ctx.drawImage(yellowImg,0,0,W*SCALE,H*SCALE);
  ctx.lineWidth=2;
  ctx.beginPath();
  for(let k=0;k<4;k++){ const [x,y]=corners[k];
    if(k===0)ctx.moveTo(x*SCALE,y*SCALE); else ctx.lineTo(x*SCALE,y*SCALE); }
  ctx.closePath(); ctx.strokeStyle="#22c55e"; ctx.stroke();
  for(let k=0;k<4;k++){
    const [x,y]=corners[k], px=x*SCALE, py=y*SCALE;
    ctx.beginPath(); ctx.arc(px,py,(k===selected?11:8),0,2*Math.PI);
    ctx.lineWidth=k===selected?3:2;
    ctx.fillStyle=visible[k]?(COLORS[k]+"33"):"#6b728033";
    ctx.fill(); ctx.strokeStyle=visible[k]?COLORS[k]:"#9ca3af"; ctx.stroke();
    ctx.fillStyle=visible[k]?COLORS[k]:"#9ca3af"; ctx.font="bold 15px sans-serif";
    ctx.fillText((k+1)+":"+NAMES[k], px+12, py-10);
  }
}
function pos(e){ const r=cv.getBoundingClientRect();
  return [(e.clientX-r.left)/(r.width/W), (e.clientY-r.top)/(r.height/H)]; }
cv.addEventListener("pointerdown",e=>{
  const [x,y]=pos(e); let best=-1,bd=22;
  for(let k=0;k<4;k++){ const d=Math.hypot(corners[k][0]-x,corners[k][1]-y);
    if(d<bd){bd=d;best=k;} }
  if(best>=0){ selected=best; drag=best;
    corners[best]=[x,y]; cv.setPointerCapture(e.pointerId); draw(); }
});
cv.addEventListener("pointermove",e=>{
  if(drag<0)return; const [x,y]=pos(e);
  corners[drag]=[Math.max(0,Math.min(W-1,x)),Math.max(0,Math.min(H-1,y))];
  draw();
});
cv.addEventListener("pointerup",()=>{ drag=-1; });
frameImg && (frameImg.onload=draw);
async function save(){
  const name=FRAMES[idx];
  const rec = await api("/api/annotations",{method:"POST",
    headers:{"Content-Type":"application/json"},
    body:JSON.stringify({image:name,width:W,height:H,corners,visible})});
  ANN[name]=rec; $("status").textContent="OK"; $("status").className="tag ok";
  const o=$("jump").options[idx]; if(o)o.textContent=(idx+1)+". "+name+" ✓";
  updateStat();
}
async function step(d){ await save(); loadFrame(idx+d); }
$("save").onclick = async()=>{ await save(); loadFrame(idx+1); };
$("prev").onclick = ()=>step(-1);
$("next").onclick = ()=>step(1);
$("todo").onclick = ()=>{ const j=FRAMES.findIndex((n,i)=>i>idx&&!ANN[n]);
  const k=j>=0?j:FRAMES.findIndex(n=>!ANN[n]); if(k>=0)loadFrame(k); };
$("vis").onclick = ()=>{ visible[selected]=visible[selected]?0:1; draw(); };
$("yellow").onclick = ()=>{ showYellow=!showYellow; loadFrame(idx); };
$("guess").onclick = async()=>{ const g=await api("/api/guess/"+encodeURIComponent(FRAMES[idx]));
  if(g.corners){ corners=g.corners; visible=[1,1,1,1]; draw(); } };
$("reset").onclick = ()=>loadFrame(idx);
$("jump").onchange = e=>loadFrame(parseInt(e.target.value));
window.addEventListener("keydown",e=>{
  if(e.target.tagName==="SELECT")return;
  const k=e.key;
  if(k>="1"&&k<="4"){selected=parseInt(k)-1;draw();}
  else if(k==="ArrowUp"||k==="ArrowDown"||k==="ArrowLeft"||k==="ArrowRight"){
    e.preventDefault(); const s=e.shiftKey?5:1;
    const dx=k==="ArrowLeft"?-s:k==="ArrowRight"?s:0;
    const dy=k==="ArrowUp"?-s:k==="ArrowDown"?s:0;
    corners[selected][0]=Math.max(0,Math.min(W-1,corners[selected][0]+dx));
    corners[selected][1]=Math.max(0,Math.min(H-1,corners[selected][1]+dy)); draw(); }
  else if(k===" "||k==="Enter"){e.preventDefault();
    (async()=>{await save();loadFrame(idx+1);})();}
  else if(k==="a"||k==="A")step(-1);
  else if(k==="d"||k==="D")step(1);
  else if(k==="v"||k==="V"){visible[selected]=visible[selected]?0:1;draw();}
  else if(k==="y"||k==="Y"){showYellow=!showYellow;loadFrame(idx);}
  else if(k==="g"||k==="G"){api("/api/guess/"+encodeURIComponent(FRAMES[idx]))
    .then(g=>{if(g.corners){corners=g.corners;visible=[1,1,1,1];draw();}});}
  else if(k==="r"||k==="R")loadFrame(idx);
  else if(k==="n"||k==="N"){const j=FRAMES.findIndex((n,i)=>i>idx&&!ANN[n]);
    const t=j>=0?j:FRAMES.findIndex(n=>!ANN[n]); if(t>=0)loadFrame(t);}
});
init();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # quiet

    def _send(self, data: bytes, ctype: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj, code: int = 200):
        self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8", code)

    def _safe_frame(self, name: str) -> Path | None:
        if name not in STATE["names"]:
            return None
        return STATE["dir"] / name

    def do_GET(self):
        u = urlparse(self.path)
        p = unquote(u.path)
        if p == "/":
            self._send(HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif p == "/api/init":
            with STATE["lock"]:
                STATE["records"] = load_annotations(STATE["ann"])
            self._send_json({"frames": STATE["names"],
                             "annotations": STATE["records"],
                             "seed": STATE["seeds"]})
        elif p.startswith("/frame/"):
            f = self._safe_frame(p[len("/frame/"):])
            if f and f.exists():
                self._send(f.read_bytes(), "image/jpeg")
            else:
                self._send(b"", "text/plain", 404)
        elif p.startswith("/yellow/"):
            f = self._safe_frame(p[len("/yellow/"):])
            if f and f.exists():
                img = cv2.imread(str(f))
                m = yellow_mask(img)
                rgba = np.zeros((img.shape[0], img.shape[1], 4), np.uint8)
                rgba[:, :, 1] = m  # green overlay
                rgba[:, :, 3] = (m > 0).astype(np.uint8) * 110
                ok, buf = cv2.imencode(".png", rgba)
                self._send(buf.tobytes(), "image/png") if ok else self._send(b"", "text/plain", 500)
            else:
                self._send(b"", "text/plain", 404)
        elif p.startswith("/api/guess/"):
            f = self._safe_frame(p[len("/api/guess/"):])
            if f and f.exists():
                g = guess_from_yellow(cv2.imread(str(f)))
                self._send_json({"corners": g.tolist() if g is not None else None})
            else:
                self._send_json({"corners": None})
        elif p == "/api/quit":
            self._send_json({"ok": True})
            threading.Thread(target=STATE["httpd"].shutdown, daemon=True).start()
        else:
            self._send(b"", "text/plain", 404)

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/api/annotations":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            rec = make_record(body["image"], body["width"], body["height"],
                              body["corners"], body["visible"])
            with STATE["lock"]:
                STATE["records"][rec["image"]] = rec
                save_annotations(STATE["ann"], STATE["records"])
            self._send_json(rec)
        else:
            self._send_json({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/gate_real")
    ap.add_argument("--ann", default=None)
    ap.add_argument("--seed", default=None,
                    help="pseudo-label annotations.jsonl to seed initial corners")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ext", default="jpg")
    args = ap.parse_args()

    d = Path(args.dir)
    paths = sorted(glob.glob(str(d / f"*.{args.ext}")))
    if not paths:
        raise SystemExit(f"no *.{args.ext} in {d}; run tools/prepare_gate_real.py first")
    STATE["dir"] = d
    STATE["ann"] = Path(args.ann) if args.ann else d / "annotations.jsonl"
    STATE["paths"] = paths
    STATE["names"] = [Path(p).name for p in paths]
    STATE["records"] = load_annotations(STATE["ann"])
    if args.seed:
        STATE["seeds"] = load_annotations(Path(args.seed))
    STATE["httpd"] = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"labeler running at http://127.0.0.1:{args.port}  "
          f"({len(paths)} frames, ann={STATE['ann']})", flush=True)
    try:
        STATE["httpd"].serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

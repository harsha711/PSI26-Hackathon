"""Bonus track: blinded landmark clicking for the alignment evaluation (plan: BONUS_ALIGN_PLAN.md, v3, evidence D).

Serves a small page on 127.0.0.1 only (reach it through an ssh tunnel). The page shows a pair of UNALIGNED neighbouring
sections (display level from align_cache.py). The person clicks the same anatomical structure in the left and right
section, as many times as they can find good correspondences (aim 5-10), or marks a left point as "no match".
The pair list is drawn once with a fixed seed before any alignment result exists; it ends with two repeats of earlier
pairs (click-noise floor). Clicks are saved after every change to OUT_DIR/clicks.json (atomic replace).

Usage: python -I landmark_server.py CACHE_DIR OUT_DIR [--port 8765]
"""
import sys, os, re, json, glob, argparse, random, time
import numpy as np
import cv2
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Landmark Clicker</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#111;--ink:#eee;--muted:#999;--acc:#7fd1a0;--warn:#e8a050}
body{margin:0;background:var(--bg);color:var(--ink);font:14px system-ui,sans-serif}
header{display:flex;gap:12px;align-items:center;padding:8px 12px;flex-wrap:wrap;border-bottom:1px solid #333}
button{background:#2a2a2a;color:var(--ink);border:1px solid #444;border-radius:6px;padding:6px 10px;cursor:pointer}
button:hover{border-color:var(--acc)}
#wrap{display:grid;grid-template-columns:1fr 1fr;gap:6px;height:calc(100vh - 110px);padding:6px}
.pane{position:relative;background:#000;overflow:hidden;border:2px solid #333;border-radius:6px}
.pane.active{border-color:var(--acc)}
.pane canvas{width:100%;height:100%;display:block;cursor:crosshair}
.lbl{position:absolute;left:8px;top:6px;color:var(--muted);pointer-events:none}
#help{padding:4px 12px;color:var(--muted)}
b{color:var(--ink)}
</style></head><body>
<header>
 <span id="title"></span>
 <button id="prev">&larr; Prev pair</button><button id="next">Next pair &rarr;</button>
 <button id="undo">Undo last</button><button id="nomatch">Left point: no match</button>
 <span id="status"></span>
</header>
<div id="help">Click a distinctive structure in the <b>LEFT</b> section (vascular strand, notch in the outline, unusual large cell, tip), then the <b>same</b> structure in the <b>RIGHT</b> section. Sections are rotated differently. Aim for 5-10 pairs spread over the tissue. If you cannot find it on the right, press "no match". Scroll = zoom, drag = pan, double-click = reset view. Saved automatically.</div>
<div id="wrap"><div class="pane" id="pL"><canvas id="cL"></canvas><span class="lbl" id="lL"></span></div>
<div class="pane" id="pR"><canvas id="cR"></canvas><span class="lbl" id="lR"></span></div></div>
<script>
let tasks=[],clicks={},ti=0,imgs={},views={},side='L';
const C={L:document.getElementById('cL'),R:document.getElementById('cR')};
function key(){return 'task'+ti}
function cur(){if(!clicks[key()])clicks[key()]={task:tasks[ti],points:[]};return clicks[key()]}
async function save(){const r=await fetch('/api/save',{method:'POST',body:JSON.stringify(clicks)});
 document.getElementById('status').textContent=r.ok?('saved '+new Date().toLocaleTimeString()):'SAVE FAILED'}
function fit(s){const im=imgs[s],c=C[s];const k=Math.min(c.width/im.width,c.height/im.height);
 views[s]={k:k,x:(c.width-im.width*k)/2,y:(c.height-im.height*k)/2}}
function draw(s){const c=C[s],g=c.getContext('2d'),v=views[s],im=imgs[s];g.fillStyle='#000';g.fillRect(0,0,c.width,c.height);
 if(!im)return;g.imageSmoothingEnabled=v.k<1;g.drawImage(im,v.x,v.y,im.width*v.k,im.height*v.k);
 const P=cur().points;P.forEach((p,i)=>{const q=s=='L'?p.left:p.right;if(!q)return;const X=v.x+q[0]*v.k,Y=v.y+q[1]*v.k;
  g.strokeStyle=p.right===null&&p.nomatch?'#e8a050':'#7fd1a0';g.lineWidth=2;g.beginPath();g.arc(X,Y,7,0,7);g.stroke();
  g.fillStyle='#fff';g.font='bold 13px system-ui';g.fillText(String(i+1),X+9,Y-9)})}
function resize(){for(const s of['L','R']){const c=C[s];const r=c.getBoundingClientRect();c.width=r.width;c.height=r.height;if(imgs[s])fit(s);draw(s)}}
function setActive(){document.getElementById('pL').classList.toggle('active',side=='L');document.getElementById('pR').classList.toggle('active',side=='R')}
async function load(i){ti=i;const t=tasks[i];document.getElementById('title').innerHTML='<b>Pair '+(i+1)+' / '+tasks.length+'</b>';
 document.getElementById('lL').textContent='left';document.getElementById('lR').textContent='right';
 for(const [s,name] of [['L',t.left],['R',t.right]]){const im=new Image();im.src='/img/'+name+'.png';await im.decode();imgs[s]=im;fit(s)}
 const P=cur().points;side=(P.length&&P[P.length-1].right===undefined)?'R':'L';setActive();draw('L');draw('R')}
for(const s of['L','R']){const c=C[s];let drag=null,moved=false;
 c.addEventListener('wheel',e=>{e.preventDefault();const v=views[s],r=c.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top;
  const f=Math.exp(-e.deltaY*0.0015);v.x=mx-(mx-v.x)*f;v.y=my-(my-v.y)*f;v.k*=f;draw(s)},{passive:false});
 c.addEventListener('mousedown',e=>{drag=[e.clientX,e.clientY];moved=false});
 window.addEventListener('mousemove',e=>{if(!drag)return;const dx=e.clientX-drag[0],dy=e.clientY-drag[1];if(Math.abs(dx)+Math.abs(dy)>3)moved=true;
  if(moved){views[s].x+=dx;views[s].y+=dy;drag=[e.clientX,e.clientY];draw(s)}});
 window.addEventListener('mouseup',e=>{if(!drag)return;const wasDrag=moved;drag=null;if(wasDrag||e.target!==c)return;
  const v=views[s],r=c.getBoundingClientRect(),px=(e.clientX-r.left-v.x)/v.k,py=(e.clientY-r.top-v.y)/v.k;
  const im=imgs[s];if(px<0||py<0||px>im.width||py>im.height)return;
  if(s!==side){document.getElementById('status').textContent='click the '+(side=='L'?'LEFT':'RIGHT')+' section next';return}
  const P=cur().points;if(s=='L'){P.push({left:[px,py],right:undefined,t:Date.now()});side='R'}
  else{P[P.length-1].right=[px,py];side='L'}setActive();draw('L');draw('R');save()});
 c.addEventListener('dblclick',()=>{fit(s);draw(s)})}
document.getElementById('next').onclick=()=>{if(ti<tasks.length-1)load(ti+1)};
document.getElementById('prev').onclick=()=>{if(ti>0)load(ti-1)};
document.getElementById('undo').onclick=()=>{const P=cur().points;if(!P.length)return;const p=P[P.length-1];
 if(p.right===undefined||p.nomatch)P.pop();else p.right=undefined;side=(P.length&&P[P.length-1].right===undefined)?'R':'L';setActive();draw('L');draw('R');save()};
document.getElementById('nomatch').onclick=()=>{const P=cur().points;if(!P.length||P[P.length-1].right!==undefined)return;
 const p=P[P.length-1];p.right=null;p.nomatch=true;side='L';setActive();draw('L');draw('R');save()};
window.addEventListener('resize',resize);
(async()=>{tasks=await (await fetch('/api/tasks')).json();clicks=await (await fetch('/api/clicks')).json();resize();load(0)})();
</script></body></html>"""


def make_tasks_from(eligible, n_by_sample, seed, n_repeat=1):
    """eligible: {sample: [(a, b), ...]}; draws n per sample with a fixed seed, then n_repeat repeats."""
    rng = random.Random(seed)
    chosen = []
    for s, n in n_by_sample.items():
        chosen += [(s, a, b) for a, b in rng.sample(sorted(eligible[s]), min(n, len(eligible[s])))]
    rng.shuffle(chosen)
    repeats = rng.sample(chosen, min(n_repeat, len(chosen)))
    tasks = [{"id": i, "sample": s, "left": f"{s}_{a:03d}", "right": f"{s}_{b:03d}", "repeat_of": None}
             for i, (s, a, b) in enumerate(chosen)]
    for r in repeats:
        tasks.append({"id": len(tasks), "sample": r[0], "left": f"{r[0]}_{r[1]:03d}", "right": f"{r[0]}_{r[2]:03d}",
                      "repeat_of": chosen.index(r)})
    return tasks


def multipiece_pairs(cache_dir, frac=0.02):
    """Neighbour pairs where either section has >= 2 tissue pieces each >= frac of its tissue (field level)."""
    from scipy import ndimage as ndi
    secs, multi = {}, set()
    for p in glob.glob(f"{cache_dir}/align-*_*.npz"):
        m = re.search(r"(align-\d)_(\d+)\.npz$", p)
        secs.setdefault(m[1], []).append(int(m[2]))
        t = np.load(p)["f_tissue"] > 0.5
        lab, n = ndi.label(t)
        a = np.bincount(lab.ravel())[1:]
        if (a / max(a.sum(), 1) >= frac).sum() >= 2:
            multi.add((m[1], int(m[2])))
    out = {}
    for s, v in secs.items():
        v = sorted(v)
        out[s] = [(a, b) for a, b in zip(v, v[1:]) if (s, a) in multi or (s, b) in multi]
    return out


def make_tasks(cache_dir, seed=2026):
    secs = {}
    for p in glob.glob(f"{cache_dir}/align-*_*.npz"):
        m = re.search(r"(align-\d)_(\d+)\.npz$", p)
        secs.setdefault(m[1], []).append(int(m[2]))
    pairs = {s: [(a, b) for a, b in zip(sorted(v), sorted(v)[1:])] for s, v in secs.items()}
    rng = random.Random(seed)
    chosen = []
    for s, n in (("align-1", 6), ("align-2", 2)):
        if s in pairs:
            chosen += [(s, a, b) for a, b in rng.sample(pairs[s], min(n, len(pairs[s])))]
    rng.shuffle(chosen)
    repeats = rng.sample(chosen, min(2, len(chosen)))
    tasks = [{"id": i, "sample": s, "left": f"{s}_{a:03d}", "right": f"{s}_{b:03d}", "repeat_of": None}
             for i, (s, a, b) in enumerate(chosen)]
    for r in repeats:
        j = chosen.index(r)
        tasks.append({"id": len(tasks), "sample": r[0], "left": f"{r[0]}_{r[1]:03d}", "right": f"{r[0]}_{r[2]:03d}",
                      "repeat_of": j})
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--multipiece", action="store_true", help="draw pairs only among multi-piece sections (seed 2027)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    tpath = f"{a.out_dir}/tasks.json"
    if os.path.exists(tpath):
        tasks = json.load(open(tpath))          # never redraw once fixed
    else:
        tasks = (make_tasks_from(multipiece_pairs(a.cache_dir), {"align-1": 4, "align-2": 2}, 2027)
                 if a.multipiece else make_tasks(a.cache_dir))
        json.dump(tasks, open(tpath, "w"), indent=1)
    cpath = f"{a.out_dir}/clicks.json"
    names = {t["left"] for t in tasks} | {t["right"] for t in tasks}
    png = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/api/tasks":
                # the page shows only file names; repeat_of is hidden from the clicker
                return self.send(200, json.dumps([{k: t[k] for k in ("id", "left", "right")} for t in tasks]).encode(),
                                 "application/json")
            if self.path == "/api/clicks":
                body = open(cpath, "rb").read() if os.path.exists(cpath) else b"{}"
                return self.send(200, body, "application/json")
            m = re.match(r"^/img/(align-\d_\d{3})\.png$", self.path)
            if m and m[1] in names:
                if m[1] not in png:
                    d = np.load(f"{a.cache_dir}/{m[1]}.npz")["disp"]
                    png[m[1]] = cv2.imencode(".png", d)[1].tobytes()
                return self.send(200, png[m[1]], "image/png")
            self.send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/save":
                return self.send(404, b"", "text/plain")
            n = int(self.headers.get("Content-Length", 0))
            if n > 5_000_000:
                return self.send(413, b"", "text/plain")
            data = json.loads(self.rfile.read(n))
            data["_saved"] = time.strftime("%Y-%m-%d %H:%M:%S")
            tmp = cpath + ".tmp"
            json.dump(data, open(tmp, "w"))
            os.replace(tmp, cpath)
            self.send(200, b"ok", "text/plain")

    print(f"serving {len(tasks)} tasks on 127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()

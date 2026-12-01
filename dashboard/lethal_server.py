"""Live page for the lethal / tracking run: training on the rented box, exams, backups, credit.

    .venv/bin/python dashboard/lethal_server.py            # http://localhost:8053

Reads (never writes): scratch/lethal/results.jsonl + log.md (the Mac phase), scratch/lethal_box/ (what the watchdog
copied back), the box itself over ssh (scripts/lethal/box_status.py, through scratch/lethal_box/bin/ssh), and the
Vast.ai account's credit (vastai CLI). Everything is optional: a source that is missing or unreachable shows as such.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = int(os.environ.get("PORT", "8053"))
RUN = os.environ.get("LETHAL_RUN", "lethal_box1")
INSTANCE = os.environ.get("VAST_INSTANCE", "63406546")
SSH = str(ROOT / "scratch/lethal_box/bin/ssh")
VAST = os.path.expanduser("~/.local/bin/vastai")
STATE = dict(box=None, box_t=0.0, box_err="not polled yet", vast=None, vast_t=0.0)
LOCK = threading.Lock()


def run(cmd, timeout=40):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


def poll_box():
    while True:
        out = run([SSH, "-o", "ConnectTimeout=15", "cs16box",
                   f"cd cs2-ai && .venv/bin/python scripts/lethal/box_status.py {RUN}"]) if os.path.exists(SSH) else ""
        line = next((x for x in reversed(out.splitlines()) if x.startswith("{")), "")
        with LOCK:
            try:
                STATE["box"], STATE["box_t"], STATE["box_err"] = json.loads(line), time.time(), ""
            except Exception:
                STATE["box_err"] = "the box did not answer"
        time.sleep(45)


def poll_vast():
    while True:
        v = {}
        try:
            u = json.loads(run([VAST, "show", "user", "--raw"]))
            v["credit"] = u.get("credit")
        except Exception:
            pass
        try:
            i = json.loads(run([VAST, "show", "instance", INSTANCE, "--raw"]))
            v.update(status=i.get("actual_status"), dph=i.get("dph_total"), gpu=i.get("gpu_name"),
                     cpu=i.get("cpu_name"), cores=i.get("cpu_cores_effective"), geo=i.get("geolocation"),
                     start=i.get("start_date"))
        except Exception:
            v.setdefault("status", "gone")
        with LOCK:
            STATE["vast"], STATE["vast_t"] = v, time.time()
        time.sleep(120)


def read_exams(path):
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        out.append(dict(tag=r["tag"], t=r["t"], summary=r["summary"],
                        rows={n: {k: v.get(k) for k in ("n", "win_rate", "t_kill_s", "t_first_hit_s", "track_lag_deg", "no_contact")}
                              for n, v in r["rows"].items()}))
    return out


def tail(path, n, pat=None):
    if not path.exists():
        return []
    lines = [x for x in path.read_text(errors="replace").splitlines() if x.strip() and (pat is None or re.match(pat, x))]
    return lines[-n:]


def state():
    with LOCK:
        box, box_t, box_err, vast, vast_t = STATE["box"], STATE["box_t"], STATE["box_err"], STATE["vast"], STATE["vast_t"]
    bk = ROOT / "checkpoints" / RUN / "last.pt"
    ex = sorted(p.name for p in (ROOT / "checkpoints" / f"{RUN}_exam").glob("*.pt")) if (ROOT / "checkpoints" / f"{RUN}_exam").exists() else []
    return dict(now=time.time(), run=RUN, box=box, box_age=(time.time() - box_t) if box_t else None, box_err=box_err,
                vast=vast, vast_age=(time.time() - vast_t) if vast_t else None,
                mac_exams=read_exams(ROOT / "scratch/lethal/results.jsonl"),
                backed_exams=read_exams(ROOT / "scratch/lethal_box/results.jsonl"),
                mac_log=tail(ROOT / "scratch/lethal/log.md", 30, r"^## "),
                watchdog=tail(ROOT / "scratch/lethal_box/watchdog.log", 12),
                backup=dict(last_pt=bk.stat().st_mtime if bk.exists() else None, last_pt_mb=round(bk.stat().st_size / 1e6) if bk.exists() else None,
                            exam_ckpts=ex))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CS 1.6 agent: tracking run</title>
<style>
:root{color-scheme:light;--bg:#f4f3f0;--surface:#fcfcfb;--line:#e3e1db;--grid:#eceae5;--text:#0b0b0b;--text2:#52514e;--muted:#85837c;
--s1:#2a78d6;--s2:#eb6834;--good:#0ca30c;--warn:#fab219;--crit:#d03b3b}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#111110;--surface:#1a1a19;--line:#2e2e2b;--grid:#262624;--text:#f0efec;--text2:#c3c2b7;--muted:#8d8c84;
--s1:#3987e5;--s2:#d95926}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:20px 20px 60px}
h1{font-size:20px;margin:0 0 2px}h2{font-size:14px;margin:26px 0 10px;color:var(--text2);font-weight:600;letter-spacing:.02em;text-transform:uppercase}
.sub{color:var(--text2);margin:0 0 14px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.tile .k{color:var(--text2);font-size:12px}.tile .v{font-size:22px;font-weight:650;margin-top:2px;font-variant-numeric:tabular-nums}.tile .n{color:var(--muted);font-size:12px;margin-top:2px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px;vertical-align:1px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:6px 8px;border-bottom:1px solid var(--line)}
th{color:var(--text2);font-weight:600;font-size:12px}td:first-child,th:first-child{text-align:left}tr:last-child td{border-bottom:0}
.up{color:var(--good)}.down{color:var(--crit)}.flat{color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:10px}
.chart h3{font-size:13px;margin:0 0 2px}.chart .cap{color:var(--muted);font-size:12px;margin:0 0 6px}
svg{display:block;width:100%;height:auto;overflow:visible}svg text{fill:var(--text2);font-size:11px}
.legend{font-size:12px;color:var(--text2);margin-top:4px}.legend i{display:inline-block;width:14px;height:2px;vertical-align:middle;margin:0 5px 0 10px}
.tip{position:fixed;pointer-events:none;background:var(--text);color:var(--surface);padding:5px 8px;border-radius:6px;font-size:12px;display:none;z-index:9;white-space:nowrap}
.log{font:12px/1.5 ui-monospace,Menlo,monospace;color:var(--text2);max-height:260px;overflow:auto;white-space:pre-wrap}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:10px}
.note{color:var(--muted);font-size:12px;margin-top:6px}
</style></head><body><main>
<h1>CS 1.6 agent: tracking and lethality run</h1>
<p class="sub" id="sub">Loading…</p>
<div class="tiles" id="tiles"></div>
<h2>Scoreboard: same exam rounds for every checkpoint (160 ms delay)</h2>
<div class="card"><table id="score"></table><p class="note" id="scorenote"></p></div>
<h2>Exams over training</h2><div class="grid" id="examcharts"></div>
<h2>Training on the box (sampled play, noisier than exams)</h2><div class="grid" id="traincharts"></div>
<h2>Activity and backups</h2>
<div class="cols"><div class="card"><b>Run log</b><div class="log" id="log"></div></div><div class="card"><b>Backups on this Mac</b><div class="log" id="bk"></div></div></div>
<div class="tip" id="tip"></div>
<script>
const $=id=>document.getElementById(id), fmt=(v,d=2)=>v==null||isNaN(v)?"–":(+v).toFixed(d), pct=v=>v==null?"–":(100*v).toFixed(1)+"%";
const ago=s=>s==null?"never":s<90?Math.round(s)+" s ago":s<5400?Math.round(s/60)+" min ago":(s/3600).toFixed(1)+" h ago";
const upd=tag=>{const m=/_u(\d+)$/.exec(tag);return m?+m[1]:null};
function chart(el,o){ // o:{title,cap,series:[{name,color,pts:[{x,y,l}]}],ref:{y,label},yf,ymin0}
  const W=360,H=170,L=42,R=14,T=8,B=24; const all=o.series.flatMap(s=>s.pts).filter(p=>p.y!=null);
  let h=`<div class="card chart"><h3>${o.title}</h3><p class="cap">${o.cap||""}</p>`;
  if(!all.length){el.insertAdjacentHTML("beforeend",h+`<p class="note">No data yet.</p></div>`);return}
  let ys=all.map(p=>p.y); if(o.ref&&o.ref.y!=null) ys.push(o.ref.y);
  let y0=o.ymin0?0:Math.min(...ys), y1=Math.max(...ys); if(y1===y0){y1=y0+1} const pad=(y1-y0)*.12; if(!o.ymin0) y0-=pad; y1+=pad;
  const xs=all.map(p=>p.x); let x0=Math.min(...xs), x1=Math.max(...xs); if(x1===x0){x1=x0+1}
  const X=x=>L+(x-x0)/(x1-x0)*(W-L-R), Y=y=>T+(1-(y-y0)/(y1-y0))*(H-T-B);
  let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.title}">`;
  for(let i=0;i<=3;i++){const yv=y0+(y1-y0)*i/3; s+=`<line x1="${L}" x2="${W-R}" y1="${Y(yv)}" y2="${Y(yv)}" stroke="var(--grid)"/><text x="${L-6}" y="${Y(yv)+4}" text-anchor="end">${o.yf(yv)}</text>`}
  s+=`<text x="${L}" y="${H-6}">${o.xf?o.xf(x0):x0}</text><text x="${W-R}" y="${H-6}" text-anchor="end">${o.xf?o.xf(x1):x1}</text><text x="${(L+W-R)/2}" y="${H-6}" text-anchor="middle">${o.xl||"update"}</text>`;
  if(o.ref&&o.ref.y!=null){s+=`<line x1="${L}" x2="${W-R}" y1="${Y(o.ref.y)}" y2="${Y(o.ref.y)}" stroke="var(--muted)" stroke-dasharray="4 4"/><text x="${W-R}" y="${Y(o.ref.y)-4}" text-anchor="end">${o.ref.label} ${o.yf(o.ref.y)}</text>`}
  o.series.forEach(se=>{const p=se.pts.filter(p=>p.y!=null); if(!p.length)return;
    s+=`<polyline fill="none" stroke="${se.color}" stroke-width="2" stroke-linejoin="round" points="${p.map(q=>X(q.x)+","+Y(q.y)).join(" ")}"/>`;
    if(p.length<=40) p.forEach(q=>{s+=`<circle cx="${X(q.x)}" cy="${Y(q.y)}" r="4" fill="${se.color}" stroke="var(--surface)" stroke-width="2"/>`});
    const q=p[p.length-1]; if(o.series.length>1) s+=`<text x="${Math.min(X(q.x)+6,W-R-2)}" y="${Y(q.y)-7}" text-anchor="end">${se.name}</text>`});
  s+=`<line class="cross" x1="0" x2="0" y1="${T}" y2="${H-B}" stroke="var(--muted)" visibility="hidden"/><rect class="hit" x="${L}" y="${T}" width="${W-L-R}" height="${H-T-B}" fill="transparent"/></svg>`;
  if(o.series.length>1) s+=`<div class="legend">`+o.series.map(se=>`<i style="background:${se.color}"></i>${se.name}`).join("")+`</div>`;
  el.insertAdjacentHTML("beforeend",h+s+"</div>");
  const svg=el.lastElementChild.querySelector("svg"), cross=svg.querySelector(".cross"), tip=$("tip");
  svg.querySelector(".hit").addEventListener("mousemove",ev=>{const r=svg.getBoundingClientRect(), px=(ev.clientX-r.left)/r.width*W;
    let best=null; all.forEach(p=>{const d=Math.abs(X(p.x)-px); if(!best||d<best.d) best={d,x:p.x}});
    cross.setAttribute("x1",X(best.x));cross.setAttribute("x2",X(best.x));cross.setAttribute("visibility","visible");
    const rows=o.series.map(se=>{const p=se.pts.find(q=>q.x===best.x&&q.y!=null);return p?`${o.series.length>1?se.name+": ":""}${o.yf(p.y)}${p.l?" ("+p.l+")":""}`:null}).filter(Boolean);
    tip.innerHTML=`<b>${o.xl||"update"} ${o.xf?o.xf(best.x):best.x}</b><br>`+rows.join("<br>"); tip.style.display="block"; tip.style.left=(ev.clientX+12)+"px"; tip.style.top=(ev.clientY+12)+"px"});
  svg.querySelector(".hit").addEventListener("mouseleave",()=>{cross.setAttribute("visibility","hidden");tip.style.display="none"});
}
const METRICS=[
 ["Strafing shooter: win rate","shooter_win",pct,1,"A scripted opponent that strafes, stops and taps back"],
 ["Strafing shooter: median kill time","shooter_kill_s",v=>fmt(v)+" s",-1,"From round start to kill"],
 ["Passive strafer: median kill time","strafe_kill_s",v=>fmt(v)+" s",-1,"A target that only strafes"],
 ["Aim lag behind a strafer","strafe_lag",v=>fmt(v)+"°",-1,"How far the crosshair trails a moving target"],
 ["Aim arena, normal bot: win rate","arena_win",pct,1,""],
 ["Aim arena: median kill time","arena_kill_s",v=>fmt(v)+" s",-1,""],
 ["Expert roaming bot: win rate","bot4_win",pct,1,"Real duel from the spawns"],
 ["Expert roaming bot: time to first hit","bot4_hit_s",v=>fmt(v)+" s",-1,""],
 ["Expert roaming bot: median kill time","bot4_kill_s",v=>fmt(v)+" s",-1,""],
 ["Other duel rows: average win rate","reg_win",pct,1,"Peekers, holders, easy bot"],
 ["Other duel rows: worst row","reg_min_win",pct,1,""]];
function render(d){
  const box=d.box, v=d.vast||{}, last=box&&box.last;
  const boxEx=(box&&box.exams&&box.exams.length?box.exams:d.backed_exams)||[], macEx=d.mac_exams||[];
  const base=boxEx.find(e=>e.tag.startsWith("BOX_BASE"))||macEx.find(e=>e.tag.startsWith("BASE"));
  const seq=[...macEx.filter(e=>!e.tag.startsWith("BASE")),...boxEx.filter(e=>!e.tag.startsWith("BOX_BASE"))].map(e=>({...e,u:upd(e.tag),where:e.tag.startsWith("lethal_l1")?"Mac":"box"})).filter(e=>e.u).sort((a,b)=>a.u-b.u||(a.where==="box"?1:-1));
  const latest=seq[seq.length-1];
  let phase="Unknown", col="var(--muted)";
  if(v.status==="gone"||(v.status&&v.status!=="running")){phase="Rental ended";col="var(--muted)"}
  else if(box&&d.box_age<180){ if(box.trainer_up){phase="Training on the box";col="var(--good)"} else if(box.exam_up){phase="Exam running on the box";col="var(--s1)"} else if(box.supervisor_up){phase="Between steps";col="var(--warn)"} else {phase="Box idle";col="var(--crit)"} }
  else {phase="Box not answering";col="var(--crit)"}
  $("sub").textContent=`Run ${d.run} · page refreshed ${new Date().toLocaleTimeString()} · box status ${ago(d.box_age)}`;
  const hrs=v.credit!=null&&v.dph?Math.max(0,(v.credit-0.9)/v.dph):null;
  const bkAge=d.backup.last_pt?d.now-d.backup.last_pt:null;
  const tiles=[["Status",`<span class="dot" style="background:${col}"></span>${phase}`,box?`${box.engines} game instances · GPU ${(box.gpu||"").split(",")[0]||"–"}%`:d.box_err],
   ["Model update",last?last.update:"–",latest?`last exam: update ${latest.u} (${latest.where})`:""],
   ["Training speed",last?fmt(last.sps,0)+" steps/s":"–","the Mac ran about 90"],
   ["Credit left",v.credit!=null?"$"+fmt(v.credit):"–",hrs!=null?`about ${fmt(hrs,1)} h until the $0.90 cutoff · $${fmt(v.dph)}/h`:""],
   ["Last backup to this Mac",ago(bkAge),`${d.backup.exam_ckpts.length} examined checkpoints saved`],
   ["Machine",v.gpu||"–",v.cores?`${Math.round(v.cores)} vCPU · ${v.geo||""}`:""]];
  $("tiles").innerHTML=tiles.map(t=>`<div class="tile"><div class="k">${t[0]}</div><div class="v">${t[1]}</div><div class="n">${t[2]||""}</div></div>`).join("");
  // scoreboard
  let h=`<tr><th>Metric</th><th>Baseline</th><th>Latest exam</th><th>Change</th><th>Best so far</th></tr>`;
  METRICS.forEach(m=>{const b=base&&base.summary[m[1]], l=latest&&latest.summary[m[1]]; const vals=seq.map(e=>e.summary[m[1]]).filter(x=>x!=null);
    const best=vals.length?(m[3]>0?Math.max(...vals):Math.min(...vals)):null; let ch="–",cls="flat";
    if(b!=null&&l!=null){const dlt=l-b, good=dlt*m[3]>0, rel=Math.abs(dlt)/Math.max(1e-9,Math.abs(b)); cls=rel<0.03?"flat":good?"up":"down"; ch=(cls==="flat"?"≈ same":(good?"▲ better ":"▼ worse "))+(cls==="flat"?"":(m[2]===pct?(dlt>0?"+":"")+(100*dlt).toFixed(1)+" pts":(dlt>0?"+":"")+dlt.toFixed(2)))}
    h+=`<tr><td title="${m[4]}">${m[0]}</td><td>${m[2](b)}</td><td>${m[2](l)}</td><td class="${cls}">${ch}</td><td>${m[2](best)}</td></tr>`});
  $("score").innerHTML=h;
  $("scorenote").textContent=(base?`Baseline: ${base.tag}. `:"No baseline exam yet. ")+(latest?`Latest: update ${latest.u}, examined on the ${latest.where}. `:"")+"Exam rows are 40–100 rounds each, so differences of a few points are noise.";
  // exam charts
  const ec=$("examcharts"); ec.innerHTML="";
  const mk=(title,key,yf,cap,fromRow)=>chart(ec,{title,cap,yf,series:[{name:"model",color:"var(--s1)",pts:seq.map(e=>({x:e.u,y:fromRow?(e.rows[fromRow[0]]||{})[fromRow[1]]:e.summary[key],l:e.where}))}],
     ref:{y:base?(fromRow?(base.rows[fromRow[0]]||{})[fromRow[1]]:base.summary[key]):null,label:"baseline"}});
  mk("Strafing shooter: win rate","shooter_win",v=>(100*v).toFixed(0)+"%","Higher is better");
  mk("Strafing shooter: median kill time","shooter_kill_s",v=>v.toFixed(2)+" s","Lower is better");
  mk("Passive strafer: median kill time","strafe_kill_s",v=>v.toFixed(2)+" s","Lower is better");
  mk("Aim lag behind a strafer","strafe_lag",v=>v.toFixed(1)+"°","Lower is better; a scripted leading aimer sits near 1.5°");
  mk("Expert roaming bot: win rate","bot4_win",v=>(100*v).toFixed(0)+"%","Higher is better");
  mk("Jiggling peeker: median kill time","",v=>v.toFixed(1)+" s","Lower is better",["jig2_T","t_kill_s"]);
  mk("Other duel rows: average win rate","reg_win",v=>(100*v).toFixed(0)+"%","Should not fall");
  mk("Holder on the stone steps: no-contact rounds","",v=>(100*v).toFixed(0)+"%","Lower is better",["steps_T","no_contact"]);
  // training charts
  const tc=$("traincharts"); tc.innerHTML=""; const tr=(box&&box.train)||[];
  const one=(title,cap,f,yf,ymin0)=>chart(tc,{title,cap,yf,ymin0,series:[{name:"training",color:"var(--s1)",pts:tr.map(r=>({x:r.update,y:f(r)}))}]});
  one("Win rate vs the strafing shooter (training)","Sampled play, last 200 rounds",r=>r.kill_strafer,v=>(100*v).toFixed(0)+"%");
  one("Enemy-velocity error","Share of the 'predict nothing' error; lower means the model sees motion better",r=>r.vel_seen_abs?r.vel_seen_err/r.vel_seen_abs:null,v=>(100*v).toFixed(0)+"%");
  chart(tc,{title:"Real-duel win rate in training",cap:"Harder opponent mix than the exams",yf:v=>(100*v).toFixed(0)+"%",series:[{name:"T end",color:"var(--s1)",pts:tr.map(r=>({x:r.update,y:r.duel_win}))},{name:"CT end",color:"var(--s2)",pts:tr.map(r=>({x:r.update,y:r.duel_CT_win}))}]});
  one("Training speed","Agent steps per second",r=>r.sps,v=>v.toFixed(0),true);
  // logs
  const blog=(box&&box.log)||[]; $("log").textContent=[...d.mac_log.slice(-8).map(x=>"[Mac] "+x.replace(/^## /,"")),...blog.map(x=>"[box] "+x.replace(/^## /,""))].reverse().join("\n")||"No log yet.";
  $("bk").textContent=[`last.pt: ${d.backup.last_pt?new Date(d.backup.last_pt*1000).toLocaleTimeString()+" ("+d.backup.last_pt_mb+" MB)":"not copied yet"}`,`examined checkpoints: ${d.backup.exam_ckpts.join(", ")||"none yet"}`,"",...d.watchdog.slice().reverse()].join("\n");
}
async function tick(){try{const r=await fetch("/api/state");render(await r.json())}catch(e){$("sub").textContent="Dashboard server not answering: "+e}}
tick();setInterval(tick,20000);
</script></main></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/api/state"):
            body, ctype = json.dumps(state()).encode(), "application/json"
        else:
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    threading.Thread(target=poll_box, daemon=True).start()
    threading.Thread(target=poll_vast, daemon=True).start()
    print(f"lethal dashboard on http://localhost:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()

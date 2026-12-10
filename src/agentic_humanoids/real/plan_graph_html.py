"""One self-contained HTML page for the graphs of ``real.plan_graph.collect``: the runs on the left (grouped: robot
runs with the agent's plans, then each touch bench run with its summary), the selected run's steps left to right with
their stages stacked under each step; click a box for its numbers. No external files or network.

Example:
    >>> html = render([{"group": "demo", "summary": None, "graphs": [{"id": "r1", "kind": "agent", "title": "touch it",
    ...     "subtitle": "", "status": "ok", "meta": [], "steps": [{"id": "s1", "label": "press_button_stand", "sub": "box_1",
    ...     "depends_on": [], "status": "ok", "detail": [], "stages": []}]}]}])
    >>> html.startswith("<!DOCTYPE html>"), "press_button_stand" in html
    (True, True)
"""

from __future__ import annotations

import json
from typing import Any

__all__ = ["render"]

_CSS = """
:root{--bg:#fbfaf8;--panel:#fff;--ink:#1d1d1b;--mute:#6b6a66;--line:#e3e1dc;--sel:#eef3fb;
--ok:#1f7a4d;--okbg:#e8f4ed;--warn:#9a6200;--warnbg:#fbf1dc;--fail:#b3261e;--failbg:#fbe9e7;--skip:#8a8984;--skipbg:#f1f0ed}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--panel:#1f1f1d;--ink:#ecebe7;--mute:#a09f9a;--line:#33322f;--sel:#22303f;
--ok:#5fc48f;--okbg:#17291f;--warn:#e0a84a;--warnbg:#2c2414;--fail:#f08a80;--failbg:#33191a;--skip:#8f8e89;--skipbg:#262624}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--ink);
display:grid;grid-template-columns:330px 1fr;height:100vh}
aside{border-right:1px solid var(--line);overflow:auto;background:var(--panel)}
aside header{padding:14px 16px 8px;position:sticky;top:0;background:var(--panel);border-bottom:1px solid var(--line)}
aside h1{font-size:15px;margin:0 0 8px}input{width:100%;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
.grp{padding:10px 16px 4px;font-weight:600;font-size:12px;color:var(--mute);text-transform:uppercase;letter-spacing:.04em}
.gt{float:right;font-weight:400;text-transform:none;letter-spacing:0}
.gsum{padding:0 16px 6px;font-size:12px;color:var(--mute)}
.it{display:flex;gap:8px;align-items:baseline;padding:5px 16px;cursor:pointer;border-left:3px solid transparent}
.it:hover{background:var(--bg)}.it.on{background:var(--sel);border-left-color:var(--ink)}
.it .t{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.it .m{font-size:12px;color:var(--mute);font-variant-numeric:tabular-nums}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;flex:none;transform:translateY(1px)}
.d-ok{background:var(--ok)}.d-warn{background:var(--warn)}.d-fail{background:var(--fail)}.d-skip{background:var(--skip)}
main{overflow:auto;padding:22px 28px}h2{margin:0;font-size:20px}.sub{color:var(--mute);margin:4px 0 14px}
details.meta{margin-bottom:18px}details.meta summary{cursor:pointer;color:var(--mute)}
table{border-collapse:collapse;font-size:13px}td{padding:3px 12px 3px 0;vertical-align:top}td:first-child{color:var(--mute);white-space:nowrap}
.row{display:flex;align-items:flex-start;gap:0;overflow-x:auto;padding-bottom:10px}
.col{display:flex;flex-direction:column;align-items:stretch;width:230px;flex:none}
.arrow{flex:none;width:34px;align-self:flex-start;margin-top:22px;text-align:center;color:var(--mute);font-size:18px}
.card{border:1px solid var(--line);border-left-width:4px;border-radius:7px;padding:8px 10px;background:var(--panel);cursor:pointer}
.card:hover{box-shadow:0 1px 4px rgba(0,0,0,.08)}.card.on{outline:2px solid var(--ink);outline-offset:1px}
.card .l{font-weight:600}.card .s{font-size:12px;color:var(--mute);margin-top:2px;word-break:break-word}
.step .l{font-size:15px}.step .n{font-size:11px;color:var(--mute)}
.vl{width:2px;height:12px;background:var(--line);margin-left:20px}
.c-ok{border-left-color:var(--ok)}.c-warn{border-left-color:var(--warn);background:var(--warnbg)}
.c-fail{border-left-color:var(--fail);background:var(--failbg)}.c-skip{border-left-color:var(--skip);background:var(--skipbg);opacity:.8}
#det{margin-top:18px;border-top:1px solid var(--line);padding-top:14px}#det h3{margin:0 0 8px;font-size:15px}
#det pre{margin:0;white-space:pre-wrap;font:12px/1.4 ui-monospace,Menlo,monospace}
#live{font-size:12px;color:var(--mute);margin:-4px 0 8px}#live.live::before{content:"";display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--ok);margin-right:6px}
#live.off::before{background:var(--fail)}
.u-agent{--u:#6b4fbb}.u-perc{--u:#1f6fb5}.u-perc_gt{--u:#1f6fb5}.u-dc{--u:#c25a00}.u-sonic{--u:#0f7b7b}.u-sim{--u:#5b6573}.u-ours{--u:#8a8984}
@media (prefers-color-scheme:dark){.u-agent{--u:#b6a2f0}.u-perc,.u-perc_gt{--u:#79b4ec}.u-dc{--u:#f0a25a}.u-sonic{--u:#5cc8c8}.u-sim{--u:#a8b1bd}.u-ours{--u:#a09f9a}}
.chips{display:flex;flex-wrap:wrap;gap:4px;margin-top:6px}
.chip{font-size:11px;line-height:1;padding:3px 6px;border-radius:9px;border:1px solid var(--u);color:var(--u);background:transparent;cursor:pointer;white-space:nowrap}
.chip.f{background:var(--u);color:var(--panel)}.chip.u-perc_gt,.chip.u-ours{border-style:dashed}
.comp{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:10px;font-size:12px;color:var(--mute)}
.comp .chip{font-size:12px;padding:4px 9px}.comp .chip.on{background:var(--u);color:var(--panel)}
.gen{display:inline-block;margin-top:5px;font-size:11.5px;font-weight:600;padding:2px 7px;border-radius:5px}
.g-new{background:#c25a00;color:#fff}.g-saved{background:transparent;color:var(--ink);border:1.5px solid #c25a00}
.g-cache{border:1.5px dashed #c25a00;color:var(--ink)}.g-none,.g-unknown{border:1px solid var(--line);color:var(--mute)}
.it .gt2{font-size:10.5px;padding:1px 5px;border-radius:4px;flex:none}
.card.dim{opacity:.28}.card.hit{box-shadow:0 0 0 2px var(--u2,transparent)}
#det .uses td:first-child{padding-right:8px}
.legend{display:flex;gap:14px;font-size:12px;color:var(--mute);margin-bottom:14px}.legend span{display:flex;gap:5px;align-items:center}
"""

_JS = """
let G=JSON.parse(document.getElementById('data').textContent);let cur=null;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const val=v=>typeof v==='object'&&v!==null?JSON.stringify(v):String(v);
function fmtM(v){return v==null?'':(v*1000).toFixed(0)+' mm'}
function when(t){const d=new Date(t*1000),n=new Date();return d.toDateString()===n.toDateString()?d.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'}):d.toLocaleDateString([], {month:'short',day:'numeric'})+' '+d.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})}
function newest(){let b=null;for(const g of G)for(const x of g.graphs)if(!b||(x.time||0)>(b.time||0))b=x;return b?b.id:null}
const NAMES={agent:'agent',perc:'Perception',perc_gt:'Ground truth (no camera)',dc:'DreamControl',sonic:'SONIC',sim:'MuJoCo sim',ours:'our code'};
const ORDER=['agent','perc','perc_gt','dc','sonic','sim','ours'];let hl=null;
function short(u){if(u.k==='dc')return /^NEW/.test(u.t)?'DreamControl diffusion':/^SAVED/.test(u.t)?'DreamControl saved clip':/^REUSED/.test(u.t)?'DreamControl (cached)':'DreamControl';
 if(u.k==='sonic')return /planner/.test(u.t)?'SONIC planner':/format/.test(u.t)?'SONIC format':'SONIC policy';
 if(u.k==='agent')return /^Claude/.test(u.t)?'Claude agent':'keyword agent';return NAMES[u.k]||u.k}
function chips(us){const seen=new Set();return (us||[]).filter(u=>{const s=short(u);if(seen.has(s))return false;seen.add(s);return true})
 .sort((a,b)=>ORDER.indexOf(a.k)-ORDER.indexOf(b.k)).map(u=>`<span class="chip u-${u.k}${u.k==='dc'||u.k==='sonic'||u.k==='perc'?' f':''}" data-u="${u.k}" title="${esc(u.t)}">${esc(short(u))}</span>`).join('')}
function paint(){const m=document.querySelector('main');m.querySelectorAll('.comp .chip').forEach(c=>c.classList.toggle('on',c.dataset.u===hl));
 m.querySelectorAll('.card').forEach(c=>{const ks=(c.dataset.uses||'').split(' ');const on=hl&&ks.includes(hl);c.classList.toggle('dim',!!hl&&!on);c.classList.toggle('hit',!!on);
  if(on)c.style.setProperty('--u2',getComputedStyle(m.querySelector('.comp .chip.u-'+hl)).getPropertyValue('--u'));else c.style.removeProperty('--u2')})}
function toggle(k){hl=hl===k?null:k;paint()}
function find(id){for(const g of G)for(const x of g.graphs)if(x.id===id)return x;return null}
function side(){const q=document.getElementById('q').value.toLowerCase();let h='';
 G.forEach(g=>{const items=g.graphs.filter(x=>!q||(x.title+' '+x.subtitle+' '+x.id).toLowerCase().includes(q));
  if(!items.length)return;h+=`<div class=grp>${esc(g.group)}${g.time?`<span class=gt>${esc(when(g.time))}</span>`:''}</div>`;
  if(g.summary){const s=g.summary,e=s.err_m||{};h+=`<div class=gsum>${s.n} trials · ${s.planned} planned · ${s.touched} touched · ${s.valid} valid · ${s.collisions} with collisions${e.median!=null?' · err median '+fmtM(e.median):''}${g.sets&&g.sets.length?'<br>'+esc(g.sets.join(' ')):''}</div>`}
  items.forEach(x=>{const m=x.kind==='bench'?(x.metric!=null?fmtM(x.metric):''):x.id;
   h+=`<div class="it${cur===x.id?' on':''}" data-k="${esc(x.id)}"><span class="dot d-${x.status}"></span><span class=t title="${esc(x.title)}">${esc(x.kind==='bench'?x.title.split(' · ').pop():x.title)}</span>${x.gen&&x.gen!=='unknown'?`<span class="gt2 gen g-${x.gen}" title="${esc(x.gen_label)}">${x.gen==='new'?'diffusion':x.gen==='saved'?'saved+IK':x.gen}</span>`:''}<span class=m>${esc(m)}</span></div>`})});
 const a=document.getElementById('list');const st=a.scrollTop;a.innerHTML=h;a.scrollTop=st;a.querySelectorAll('.it').forEach(e=>e.onclick=()=>show(e.dataset.k))}
const GI={new:'✦ ',saved:'⟲ ',cache:'↺ ',none:'',unknown:''};
function genb(o){return o.gen?`<div><span class="gen g-${o.gen}" title="how the trajectory was made">${GI[o.gen]||''}${esc(o.gen_label)}</span></div>`:''}
function card(o,cls,key,extra){const us=o.uses||[];return `<div class="card ${cls} c-${o.status}" data-d="${key}" data-uses="${[...new Set(us.map(u=>u.k))].join(' ')}">${extra||''}<div class=l>${esc(o.label)}</div>${o.sub?`<div class=s>${esc(o.sub)}</div>`:''}${genb(o)}${us.length?`<div class=chips>${chips(us)}</div>`:''}</div>`}
function show(id,keepCard){const x=find(id);if(!x)return;cur=id;side();const D={};
 const m=document.querySelector('main'),oldRow=m.querySelector('.row'),rs=oldRow?oldRow.scrollLeft:0,ms=m.scrollTop,openMeta=m.querySelector('details.meta')?.open;
 let h=`<h2>${esc(x.title)}</h2><div class=sub>${esc(x.subtitle)}</div>`;
 if(x.meta&&x.meta.length)h+=`<details class=meta ${(keepCard!==undefined?openMeta:x.kind==='agent')?'open':''}><summary>${x.kind==='agent'?'Agent':'Run'}</summary><table>${x.meta.map(([a,b])=>`<tr><td>${esc(a)}</td><td>${esc(val(b))}</td></tr>`).join('')}</table></details>`;
 h+=`<div class=legend><span><i class="dot d-ok"></i>ok</span><span><i class="dot d-warn"></i>warning</span><span><i class="dot d-fail"></i>failed / refused</span><span><i class="dot d-skip"></i>skipped</span></div>`;
 const all=[];x.steps.forEach(s=>{all.push(...(s.uses||[]));(s.stages||[]).forEach(t=>all.push(...(t.uses||[])))});const ks=ORDER.filter(k=>all.some(u=>u.k===k));
 if(ks.length)h+=`<div class=comp>Uses (click to highlight): ${ks.map(k=>`<span class="chip u-${k}" data-u="${k}">${esc(k==='agent'?(all.find(u=>u.k==='agent').t.startsWith('Claude')?'Claude agent':'keyword agent'):NAMES[k])}</span>`).join('')}</div>`;
 h+=`<div class=row>`;
 x.steps.forEach((s,si)=>{if(si)h+=`<div class=arrow>→</div>`;const key='s'+si;D[key]={t:s.label+(s.sub?' · '+s.sub:''),d:s.detail,u:s.uses};
  const prev=si?x.steps[si-1].id:null;const dep=(s.depends_on||[]).filter(d=>d!==prev);
  h+=`<div class=col>`+card(s,'step',key,`<div class=n>${esc(s.id)}${dep.length?' · after '+esc(dep.join(', ')):''}</div>`);
  (s.stages||[]).forEach((t,ti)=>{const kk=key+'_'+ti;D[kk]={t:t.label,d:t.detail,u:t.uses};h+=`<div class=vl></div>`+card(t,'',kk)});h+=`</div>`});
 h+=`</div><div id=det><div class=sub>Click a box for its numbers.</div></div>`;
 m.innerHTML=h;
 m.querySelectorAll('.chip[data-u]').forEach(c=>c.addEventListener('click',e=>{e.stopPropagation();toggle(c.dataset.u)}));
 m.querySelectorAll('.card').forEach(c=>c.onclick=()=>{m.querySelectorAll('.card.on').forEach(e=>e.classList.remove('on'));c.classList.add('on');
  const o=D[c.dataset.d];const rows=(o.d||[]).filter(r=>r[1]!=null);
  const uses=(o.u||[]).length?`<table class=uses>${o.u.map(u=>`<tr><td><span class="chip u-${u.k} f">${esc(short(u))}</span></td><td>${esc(u.t)}</td></tr>`).join('')}</table><br>`:'';
  document.getElementById('det').innerHTML=`<h3>${esc(o.t)}</h3>`+uses+(rows.length?`<table>${rows.map(([a,b])=>`<tr><td>${esc(a)}</td><td><pre>${esc(typeof b!=='object'||b===null?b:(Array.isArray(b)&&b.every(v=>typeof v!=='object')?JSON.stringify(b):JSON.stringify(b,null,1)))}</pre></td></tr>`).join('')}</table>`:'<div class=sub>No numbers recorded.</div>')});
 if(keepCard!==undefined){m.querySelector('.row').scrollLeft=rs;m.scrollTop=ms;const c=keepCard&&m.querySelector(`.card[data-d="${keepCard}"]`);if(c)c.click()}
 paint();history.replaceState(null,'','#'+encodeURIComponent(x.id))}
document.getElementById('q').oninput=side;
const h0=decodeURIComponent(location.hash.slice(1));const first=newest();
if(find(h0))show(h0);else if(first)show(first);else side();
const POLL=Number(document.body.dataset.poll||0);
if(POLL){let last=JSON.stringify(G);const tag=document.getElementById('live');
 const tick=()=>fetch('data.json',{cache:'no-store'}).then(r=>{if(!r.ok)throw r.status;return r.text()}).then(t=>{
  tag.className='live';tag.textContent='live · updated '+new Date().toLocaleTimeString();
  if(t===last)return;const before=JSON.stringify(find(cur));last=t;G=JSON.parse(t);
  if(!cur||!find(cur)){const f=newest();if(f)show(f);else side();return}
  if(JSON.stringify(find(cur))!==before)show(cur,document.querySelector('.card.on')?.dataset.d||null);else side();
 }).catch(()=>{tag.className='live off';tag.textContent='live · server not answering, retrying'}).finally(()=>setTimeout(tick,POLL*1000));
 tag.className='live';tag.textContent='live';setTimeout(tick,POLL*1000)}
"""


def render(groups: list[dict[str, Any]], title: str = "What each run tried", poll_s: float = 0.0) -> str:
    """The page for ``groups`` (``real.plan_graph.collect``). ``poll_s`` > 0: a live page, served by
    ``make_plan_graph.py --serve``, that fetches ``data.json`` every ``poll_s`` seconds and redraws what changed (the
    selected run and box stay selected). Example: see the module doc."""
    data = json.dumps(groups, default=str).replace("</", "<\\/")
    return (f"<!DOCTYPE html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width'>"
            f"<title>{title}</title><style>{_CSS}</style></head><body data-poll='{poll_s:g}'>"
            f"<aside><header><h1>{title}</h1><div id=live></div><input id=q placeholder='Filter runs'></header><div id=list></div></aside>"
            f"<main></main><script type=application/json id=data>{data}</script><script>{_JS}</script></body></html>")

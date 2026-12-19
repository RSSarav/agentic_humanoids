// Plan panel of a typed-task run: the plan graph's steps left to right, under each step every attempt (newest open,
// earlier ones folded to one line with their failure), each attempt a stack of stages with status colours, "uses"
// chips (click one to highlight every box that used it) and the numbers of a box on click. The view itself is
// computed by the server (ui/plan_view.py, GET /api/run/<run>/plan); the page refetches it, at most every
// refresh_ms, while the run's plan events arrive over the WebSocket (app.js calls window.ahPlan.onEvent).
// Design adapted from plan_graph_html.py on feat/touch-harness-encoder-offsets (Shamak Gowda). No external files.
"use strict";

const PLAN_KINDS = ["plan_graph", "plan_stage", "tool_call_start", "tool_call_result", "skill_stage", "approval_request",
  "approval_result", "detector_status", "task_complete", "session_state", "user_message"];
const PLAN_NAMES = { agent: "Claude agent", perc: "Perception", dc: "DreamControl", sonic: "SONIC", hand: "Inspire hand",
  user: "you (approval)", ours: "our code", sim: "MuJoCo sim" };
const PLAN_ORDER = ["agent", "perc", "dc", "sonic", "hand", "user", "ours", "sim"];
const PLAN_STATUS_WORD = { ok: "ok", warn: "warning", fail: "failed / refused", skip: "skipped", running: "running", pending: "waiting for you" };

function planEsc(s) { return String(s === null || s === undefined ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

// the chip text of one "uses" entry ({k, t}): DreamControl says how the motion was made, SONIC which part ran
function planChipLabel(u) {
  const t = String(u.t || "");
  if (u.k === "dc") return /^NEW/.test(t) ? "DreamControl new" : /^(CACHED|REUSED)/.test(t) ? "DreamControl cached" : /^SAVED/.test(t) ? "DreamControl saved" : "DreamControl";
  if (u.k === "sonic") return /planner/i.test(t) ? "SONIC planner" : "SONIC policy";
  return PLAN_NAMES[u.k] || u.k;
}

// one-line header of an attempt: number, why it was tried again, and (folded) why it failed
function planAttemptLine(a, folded) {
  let s = "attempt " + a.n;
  if (a.why) s += " · why: " + a.why;
  if (folded && a.failure) s += " · " + a.failure;
  return s;
}

// the components used anywhere in a view, in legend order
function planComponents(view) {
  const ks = new Set();
  for (const s of view.steps || []) {
    for (const u of s.uses || []) ks.add(u.k);
    for (const a of s.attempts || []) for (const t of a.stages || []) for (const u of t.uses || []) ks.add(u.k);
  }
  return PLAN_ORDER.filter(k => ks.has(k)).concat([...ks].filter(k => !PLAN_ORDER.includes(k)).sort());
}

// the "now" line of the harness: step (tool) · attempt k of n · stage · its one-line summary
function planNowLine(now) {
  if (!now) return "";
  return [now.step + (now.tool ? " (" + now.tool + ")" : ""), now.n_attempts > 1 ? "attempt " + now.attempt + " of " + now.n_attempts : null,
    now.stage, now.sub || null].filter(Boolean).join(" · ");
}

// the harness counters as [text, bad] chips: explore moves, retries, replans, refused plans, gate verdicts
function planCounts(c) {
  if (!c) return [];
  const out = [["explore moves " + (c.explore || 0), false], ["retries " + (c.retries || 0), false], ["replans " + (c.replans || 0), false]];
  if (c.refused) out.push(["refused plans " + c.refused, true]);
  out.push(["gates " + (c.gates_pass || 0) + " pass", false]);
  if (c.gates_fail) out.push([c.gates_fail + " fail", true]);
  return out;
}

// a gate chip: id, verdict and (when known) the measured value vs its threshold
function planGateText(g) {
  return g.gate_id + " " + (g.passed ? "pass" : "FAIL") + (g.overridden ? " (overridden)" : "") + (g.brief ? " · " + g.brief : "");
}

// seconds since a stamp (epoch s), as "12 s" / "2 min 5 s"
function planSince(stamp, nowS) {
  if (typeof stamp !== "number") return "";
  const d = Math.max(0, Math.round(nowS - stamp));
  return d < 60 ? d + " s" : Math.floor(d / 60) + " min " + (d % 60) + " s";
}

const PlanHelpers = { PLAN_KINDS, planChipLabel, planAttemptLine, planComponents, planEsc, planNowLine, planCounts, planGateText, planSince };
if (typeof module !== "undefined" && module.exports) module.exports = PlanHelpers;

if (typeof document !== "undefined") (function planPanel() {
  const P = { userScroll: 0, run: null, live: false, seq: -1, view: null, text: "", timer: null, busy: false, again: false, last: 0, refreshMs: 400,
    hl: null, sel: null, open: {}, collapsed: false, D: {} };
  try { P.collapsed = localStorage.getItem("ahPlanCollapsed") === "1"; } catch (e) { /* no storage */ }
  const root = () => document.getElementById("plan-panel");
  const esc = planEsc;

  function chips(us) {
    const seen = new Set();
    return (us || []).filter(u => { const l = planChipLabel(u); if (seen.has(l)) return false; seen.add(l); return true; })
      .sort((a, b) => PLAN_ORDER.indexOf(a.k) - PLAN_ORDER.indexOf(b.k))
      .map(u => `<button type="button" class="pv-chip u-${esc(u.k)}${["dc", "sonic", "perc"].includes(u.k) ? " f" : ""}" data-u="${esc(u.k)}" aria-pressed="${P.hl === u.k}" title="${esc(u.t)} (highlight every box that used it)">${esc(planChipLabel(u))}</button>`).join("");
  }
  function usesAttr(us) { return [...new Set((us || []).map(u => u.k))].join(" "); }
  function card(o, cls, key, head, extra) {
    P.D[key] = o;
    const us = o.uses || [];
    return `<div class="pv-card ${cls} c-${esc(o.status)}" data-d="${esc(key)}" data-uses="${esc(usesAttr(us))}" role="button" tabindex="0" aria-pressed="${P.sel === key}" aria-label="${esc((o.label || "") + ": " + (PLAN_STATUS_WORD[o.status] || o.status) + (o.sub ? ", " + o.sub : ""))}">${head || ""}` +
      `<div class="pv-l">${esc(o.label)}</div>${o.sub ? `<div class="pv-s">${esc(o.sub)}</div>` : ""}${extra || ""}` +
      (us.length ? `<div class="pv-chips">${chips(us)}</div>` : "") + `</div>`;
  }
  function stageExtra(t) {
    let h = "";
    if (t.gen) h += `<span class="pv-gen g-${esc(t.gen)}">${esc({ new: "new diffusion", cached: "cached", saved: "saved clip" }[t.gen] || t.gen)}</span>`;
    if (t.hero && (t.hero.error_mm !== null && t.hero.error_mm !== undefined || t.hero.decision))
      h += `<span class="pv-hero h-${esc(t.hero.decision || "none")}" title="palm-to-target error and the HERO window decision">` +
        `${t.hero.error_mm !== null && t.hero.error_mm !== undefined ? esc(Math.round(t.hero.error_mm)) + " mm" : ""}${t.hero.decision ? " → " + esc(t.hero.decision) : ""}</span>`;
    if (t.gate) h += `<span class="pv-gate ${t.gate.passed ? "ok" : "fail"}" title="${esc((t.gate.deciding || "") + (t.gate.sensor_kind ? " (" + t.gate.sensor_kind + ")" : ""))}">${esc(planGateText(t.gate))}</span>`;
    if (t.key === "approval" && t.approval_id && t.status === "pending") h += `<a class="pv-goto" href="#" data-a="${esc(t.approval_id)}">open the approval card ↓</a>`;
    return h ? `<div class="pv-x">${h}</div>` : "";
  }

  // the data-* attribute that names a focusable element of the panel (to give the focus back after a re-render)
  function focusKey(el) {
    if (!el || !root() || !root().contains(el)) return null;
    for (const a of ["d", "t", "u", "a"]) if (el.dataset && el.dataset[a] !== undefined) return [a, el.dataset[a], el.closest(".pv-comp") ? ".pv-comp " : ""];
    return el.classList && el.classList.contains("pv-fold") ? ["fold"] : null;
  }
  // the harness's current step / stage and its counters (server: plan_view.harness_summary)
  function nowBar(v) {
    const n = v.now, cs = planCounts(v.counts);
    if (!n && !cs.length) return "";
    const st = v.final ? (v.status === "ok" ? "ok" : "fail") : n ? n.status : "running";
    const tag = v.final ? "TASK " + esc(String(v.final.status || "").toUpperCase()) : n && n.status === "pending" ? "WAITING" : n && ["running"].includes(n.status) ? "NOW" : "LAST";
    return `<div class="pv-now s-${esc(st)}"><b>${tag}</b>` + (n ? `<span class="pv-nstep">${esc(n.step)}</span><span>${esc(planNowLine(Object.assign({}, n, { step: "" })).trim())}</span>` +
      (n.status === "running" || n.status === "pending" ? `<span class="pv-since" data-since="${esc(n.since)}">${esc(planSince(n.since, Date.now() / 1000))}</span>` : "") : "") +
      `<span class="pv-cnt">${cs.map(([t, bad]) => `<span class="${bad ? "bad" : ""}">${esc(t)}</span>`).join("")}</span></div>`;
  }
  function render() {
    const r = root(), v = P.view;
    if (!r) return;
    const wrap = document.getElementById("plan-wrap");
    const empty = !v || (!(v.steps || []).length && !(v.versions || []).length);
    r.classList.toggle("hidden", empty);
    if (wrap) wrap.classList.toggle("hidden", empty);  // no plan: no gap above the chat either
    if (empty) {  // the one-screen layout keeps the panel's place: say what will appear there
      r.querySelector(".pv-head").innerHTML = `<b>Plan</b><span class="pv-meta">${v && v.task ? esc(v.task) : ""}</span>`;
      r.querySelector(".pv-body").innerHTML = `<div class="pv-empty">The agent's plan appears here: Claude declares a plan graph first (plan_graph), then each step runs with its attempts, stages and gate verdicts.</div>`;
      return;
    }
    if (P.sel && P.sel.startsWith("g:")) {  // keep the attempt of the selected stage open when a newer attempt arrives
      const tk = P.sel.slice(2, P.sel.lastIndexOf(":"));
      if (P.open[tk] === undefined) P.open[tk] = true;
    }
    const fk = focusKey(document.activeElement);
    const body = r.querySelector(".pv-body"), oldRow = r.querySelector(".pv-row"), oldDet = r.querySelector(".pv-det");
    const rs = oldRow ? oldRow.scrollLeft : 0, rt = oldRow ? oldRow.scrollTop : 0, dt = oldDet ? oldDet.scrollTop : 0;
    const atEnd = !oldRow || oldRow.scrollLeft + oldRow.clientWidth >= oldRow.scrollWidth - 4;
    P.D = {};
    const n = (v.steps || []).length, nAtt = (v.steps || []).reduce((k, s) => k + (s.attempts || []).length, 0);
    r.querySelector(".pv-head").innerHTML = `<span class="pv-dot d-${esc(v.status)}" role="img" aria-label="${esc(PLAN_STATUS_WORD[v.status] || v.status)}" title="${esc(PLAN_STATUS_WORD[v.status] || v.status)}"></span>` +
      `<b>Plan</b><span class="pv-task">${esc(v.task || "")}</span><span class="pv-meta">${v.graph_version ? "graph v" + esc(v.graph_version) + " · " : ""}${n} steps · ${nAtt} attempts · ${esc(v.n_gate_verdicts)} gate verdicts` +
      `${v.final ? " · task " + esc(v.final.status) : ""}</span><button type="button" class="pv-fold" aria-expanded="${!P.collapsed}">${P.collapsed ? "show" : "hide"}</button>` +
      nowBar(v);
    body.classList.toggle("hidden", P.collapsed);
    if (P.collapsed) { refocus(fk); return; }
    let h = "";
    if ((v.versions || []).length > 1 || (v.versions || []).some(x => !x.accepted)) {
      h += `<div class="pv-versions">plan versions:` + v.versions.map(x => `<span class="pv-ver${x.accepted && x.version === v.graph_version ? " on" : ""}${x.accepted ? "" : " refused"}" title="${esc((x.accepted ? "" : "refused by the static check: " + (x.issues || []).join("; ") + " ") + (x.reason || ""))}">v${esc(x.version)}${x.reason ? " · " + esc(x.reason) : ""}${x.accepted ? "" : " (refused)"} · ${esc(x.n_steps)} steps</span>`).join("<span class=pv-varr>→</span>") + `</div>`;
    }
    h += `<div class="pv-legend">` + ["ok", "warn", "fail", "skip", "running", "pending"].map(s => `<span><i class="pv-dot d-${s}"></i>${PLAN_STATUS_WORD[s]}</span>`).join("") + `</div>`;
    const ks = planComponents(v);
    if (ks.length) h += `<div class="pv-comp">Uses (click to highlight): ${ks.map(k => `<button type="button" class="pv-chip u-${esc(k)}${P.hl === k ? " on" : ""}" data-u="${esc(k)}" aria-pressed="${P.hl === k}">${esc(PLAN_NAMES[k] || k)}</button>`).join("")}</div>`;
    h += `<div class="pv-row">`;
    (v.steps || []).forEach((s, si) => {
      if (si) h += `<div class="pv-arrow">→</div>`;
      const prev = si ? v.steps[si - 1].id : null, dep = (s.depends_on || []).filter(d => d !== prev);
      const head = `<div class="pv-n">${esc(s.id)}${dep.length ? " · after " + esc(dep.join(", ")) : ""}${s.dropped ? " · not in the current plan" : ""}${(s.attempts || []).length > 1 ? " · " + s.attempts.length + " attempts" : ""}</div>`;
      const gate = s.gate ? `<div class="pv-x"><span class="pv-gate">${esc(s.gate)}</span></div>` : "";
      h += `<div class="pv-col${s.dropped ? " dropped" : ""}${v.now && v.now.step === s.id && !v.final ? " cur" : ""}" data-step="${esc(s.id)}">` + card(s, "pv-step", "s:" + s.id, head, gate);
      const atts = s.attempts || [];
      atts.forEach((a, ai) => {
        const tk = s.id + ":" + a.n, newest = ai === atts.length - 1;
        const open = P.open[tk] === undefined ? newest : P.open[tk];
        const au = usesAttr((a.stages || []).flatMap(t => t.uses || []));
        h += `<div class="pv-vl"></div><div class="pv-att a-${esc(a.status)}${open ? " open" : ""}" data-uses="${esc(au)}">` +
          `<button type="button" class="pv-ath" data-t="${esc(tk)}" aria-expanded="${open}" title="${esc(open ? "fold" : "unfold")} this attempt"><span class="pv-dot d-${esc(a.status)}" role="img" aria-label="${esc(PLAN_STATUS_WORD[a.status] || a.status)}"></span>${open ? "▾" : "▸"} ${esc(planAttemptLine(a, !open))}</button>`;
        if (open) {
          if (a.feedback) h += `<div class="pv-fb">${esc(a.feedback)}</div>`;
          (a.stages || []).forEach((t, ti) => { h += (ti ? `<div class="pv-vl"></div>` : "") + card(t, "", "g:" + tk + ":" + ti, "", stageExtra(t)); });
          if (!(a.stages || []).length) h += `<div class="pv-s">no stages recorded</div>`;
          if (a.failure) h += `<div class="pv-why ${a.status === "warn" ? "w" : ""}">✗ ${esc(a.failure)}</div>`;
        }
        h += `</div>`;
      });
      h += `</div>`;
    });
    h += `</div><div class="pv-det none"><div class="pv-s">Click a box for its numbers.</div></div>`;
    body.innerHTML = h;
    const row = body.querySelector(".pv-row");
    const cur = P.live && v.now && Date.now() - P.userScroll > 8000 ? row.querySelector(`.pv-col[data-step="${CSS.escape(String(v.now.step))}"]`) : null;
    if (cur) row.scrollLeft = Math.max(0, cur.offsetLeft - row.offsetLeft - (row.clientWidth - cur.offsetWidth) / 2);  // keep the current step in view
    else row.scrollLeft = P.live && atEnd ? row.scrollWidth : rs;
    row.scrollTop = rt;
    row.addEventListener("wheel", () => { P.userScroll = Date.now(); }, { passive: true });
    row.addEventListener("pointerdown", () => { P.userScroll = Date.now(); }, { passive: true });
    paint();
    if (P.sel && P.D[P.sel]) select(P.sel); else P.sel = null;
    body.querySelector(".pv-det").scrollTop = dt;
    refocus(fk);
  }
  function refocus(fk) {
    if (!fk) return;
    const r = root();
    const el = fk[0] === "fold" ? r.querySelector(".pv-fold") : r.querySelector(`${fk[2]}[data-${fk[0]}="${CSS.escape(fk[1])}"]`);
    if (el) el.focus({ preventScroll: true });
  }

  function paint() {
    const r = root();
    r.querySelectorAll(".pv-chip").forEach(c => c.setAttribute("aria-pressed", String(c.dataset.u === P.hl)));
    r.querySelectorAll(".pv-comp .pv-chip").forEach(c => c.classList.toggle("on", c.dataset.u === P.hl));
    r.querySelectorAll(".pv-card, .pv-att:not(.open)").forEach(c => {  // a folded attempt shows what its stages used
      const on = !!P.hl && (c.dataset.uses || "").split(" ").includes(P.hl);
      c.classList.toggle("dim", !!P.hl && !on); c.classList.toggle("hit", on);
      if (on) c.dataset.hl = P.hl; else delete c.dataset.hl;
    });
  }
  function fmt(b) {
    if (typeof b !== "object" || b === null) return String(b);
    return Array.isArray(b) && b.every(x => typeof x !== "object" || x === null) ? JSON.stringify(b) : JSON.stringify(b, null, 1);
  }
  function select(key) {
    const r = root(), o = P.D[key];
    if (!o) return;
    P.sel = key;
    const det = r.querySelector(".pv-det");
    if (det) det.classList.remove("none");
    r.querySelectorAll(".pv-card.on").forEach(e => { e.classList.remove("on"); e.setAttribute("aria-pressed", "false"); });
    const c = r.querySelector(`.pv-card[data-d="${CSS.escape(key)}"]`);
    if (c) { c.classList.add("on"); c.setAttribute("aria-pressed", "true"); }
    const rows = (o.detail || []).filter(x => x[1] !== null && x[1] !== undefined);
    const uses = (o.uses || []).length ? `<table class="pv-uses">${o.uses.map(u => `<tr><td><span class="pv-chip u-${esc(u.k)} f">${esc(planChipLabel(u))}</span></td><td>${esc(u.t)}</td></tr>`).join("")}</table>` : "";
    const when = o.stamp ? new Date(o.stamp * 1000).toLocaleTimeString() + (o.t_end && o.t_end !== o.stamp ? " → " + new Date(o.t_end * 1000).toLocaleTimeString() + " (" + (o.t_end - o.stamp).toFixed(1) + " s)" : "") : "";
    r.querySelector(".pv-det").innerHTML = `<h3>${esc(o.label)}${o.sub ? ` <span class="pv-s">${esc(o.sub)}</span>` : ""}</h3>` +
      `<div class="pv-s">${esc(PLAN_STATUS_WORD[o.status] || o.status)}${when ? " · " + esc(when) : ""}</div>` + uses +
      (rows.length ? `<table class="pv-rows">${rows.map(([a, b]) => `<tr><td>${esc(a)}</td><td><pre>${esc(fmt(b))}</pre></td></tr>`).join("")}</table>` : `<div class="pv-s">No numbers recorded.</div>`);
  }

  function onClick(e) {
    const r = root();
    const u = e.target.closest("[data-u]");
    if (u && r.contains(u)) { e.stopPropagation(); P.hl = P.hl === u.dataset.u ? null : u.dataset.u; paint(); return; }
    const a = e.target.closest("[data-a]");
    if (a) {
      e.preventDefault();
      const c = document.querySelector(`.approval[data-approval-id="${CSS.escape(a.dataset.a)}"]`);
      if (c) { c.scrollIntoView({ block: "center", behavior: "smooth" }); c.classList.add("flash"); setTimeout(() => c.classList.remove("flash"), 1600); }
      return;
    }
    const t = e.target.closest("[data-t]");
    if (t) {
      const k = t.dataset.t, s = (P.view.steps || []).find(x => k.startsWith(x.id + ":"));
      const newest = s && s.attempts.length && (s.id + ":" + s.attempts[s.attempts.length - 1].n) === k;
      const open = P.open[k] === undefined ? newest : P.open[k];
      P.open[k] = !open; render(); return;
    }
    if (e.target.closest(".pv-fold")) {
      P.collapsed = !P.collapsed;
      try { localStorage.setItem("ahPlanCollapsed", P.collapsed ? "1" : "0"); } catch (err) { /* no storage */ }
      render(); return;
    }
    const c = e.target.closest(".pv-card");
    if (c) select(c.dataset.d);
  }

  async function fetchPlan() {
    P.timer = null;
    if (!P.run) return;
    if (P.busy) { P.again = true; return; }
    P.busy = true; P.last = Date.now();
    const run = P.run;
    try {
      const q = !P.live && P.seq >= 0 ? "?until_seq=" + P.seq : "";  // a replay: the plan as it stood at the event on screen
      const resp = await fetch("/api/run/" + encodeURIComponent(run) + "/plan" + q, { cache: "no-store" });
      if (resp.ok && run === P.run) {
        const text = await resp.text();
        if (text !== P.text) {
          P.text = text; P.view = JSON.parse(text);
          if (P.view.refresh_ms) P.refreshMs = P.view.refresh_ms;
          render();
        }
      }
    } catch (e) { /* server busy / restarting: the next event refetches */ }
    P.busy = false;
    if (P.again) { P.again = false; schedule(); }
  }
  function schedule() {
    if (P.timer || !P.run) return;
    P.timer = setTimeout(fetchPlan, Math.max(0, P.refreshMs - (Date.now() - P.last)));
  }

  window.ahPlan = {
    // the page switched to run folder `runDir` (live or replay): start over and fetch its plan
    setRun(runDir, live) {
      P.live = !!live;
      if (runDir === P.run) { schedule(); return; }
      P.run = runDir || null; P.view = null; P.text = ""; P.sel = null; P.open = {}; P.hl = null; P.seq = -1;
      if (P.timer) { clearTimeout(P.timer); P.timer = null; }
      render();
      if (P.run) schedule();
    },
    // one event of the run's stream: refetch (debounced) when it can change the plan
    onEvent(ev) {
      if (!ev) return;
      if (typeof ev.seq === "number") { if (ev.seq < P.seq) P.text = ""; P.seq = ev.seq; }  // a smaller seq: the replay restarted
      if (PLAN_KINDS.includes(ev.kind)) schedule();
    },
    refresh() { schedule(); },
    view() { return P.view; },
  };
  // Enter / Space on a focused box selects it (the chips, attempt headers and links are buttons / links already)
  function onKey(e) {
    if (e.key !== "Enter" && e.key !== " ") return;
    const c = e.target.closest && e.target.closest('.pv-card[role="button"]');
    if (!c || e.target !== c) return;
    e.preventDefault();
    select(c.dataset.d);
  }
  function attach() { const r = root(); if (r && !r.dataset.pvOn) { r.dataset.pvOn = "1"; r.addEventListener("click", onClick); r.addEventListener("keydown", onKey); } }
  setInterval(() => {  // the "now" line's elapsed time
    const e = root() && root().querySelector(".pv-since[data-since]");
    if (e) e.textContent = planSince(Number(e.dataset.since), Date.now() / 1000);
  }, 1000);
  document.addEventListener("DOMContentLoaded", attach);
  if (document.readyState !== "loading") attach();
})();

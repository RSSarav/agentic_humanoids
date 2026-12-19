// Agent UI (replay: ticket M8, live: ticket M9, harness: chat page that starts a sort run): vanilla JS, no build step. Reads /api/run, then streams the run's
// events over /ws and turns them into chat cards (one per agent tool call), status, detector chips, a top-down scene
// and video seeks. Live mode: events arrive as the episode writes them, state rows as "state" messages, the Isaac
// cameras as MJPEG (/live/mjpeg/<camera>); once the run has finished the page switches to the encoded mp4s.
// Harness: a chat box POSTs the typed task to /api/start, the page follows the new run live; agent_prompt events become
// "Prompt -> Claude" cards with a "Claude is thinking" indicator until the turn's answer; each tool call card is labelled
// with its skill kind (configs/ui.yaml `skills`: perception skill, DC-SONIC motion, IK motion, ...); Stop = /api/stop.
// Event schema: src/agentic_humanoids/schemas/ui_events.py. WebSocket protocol: src/agentic_humanoids/ui/server.py.
// The pure helpers at the top are exported for node (`node -e "require('./app.js')"`); the page code runs in browsers.
"use strict";

// ---------------------------------------------------------------------------------------------------- pure helpers
function fmtValue(v) {
  if (v === null || v === undefined) return "null";
  if (typeof v === "string") return v;
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : String(Math.round(v * 1000) / 1000);
  return JSON.stringify(v);
}

// place + {object_id: "bucket_red", release_point: "center"} -> parts of `place(bucket_red, release_point=center)`
function callParts(skill, args) {
  const parts = [];
  const a = Object.assign({}, args || {});
  if ("object_id" in a) { parts.push({ key: null, value: fmtValue(a.object_id) }); delete a.object_id; }
  for (const k of Object.keys(a)) parts.push({ key: k, value: fmtValue(a[k]) });
  return { skill: skill, parts: parts };
}

function callSignature(skill, args) {
  const c = callParts(skill, args);
  return c.skill + "(" + c.parts.map(p => (p.key ? p.key + "=" : "") + p.value).join(", ") + ")";
}

const DETAIL_KEY = /(^|_)(err|error|margin|dist|distance)(_|$)|_mm$/;

// Short measured details of a finished call: numeric error / margin metrics, "still holding X" after a failure,
// wrist angles reached vs requested. tcr = tool_call_result event, sr = skill_result event (or null).
function errorDetails(tcr, sr) {
  const out = [];
  const metrics = (sr && sr.metrics) || {};
  for (const k of Object.keys(metrics)) {
    if (typeof metrics[k] === "number" && DETAIL_KEY.test(k)) out.push(k + "=" + fmtValue(metrics[k]));
  }
  const data = (tcr && tcr.data) || {};
  const failed = tcr && tcr.status !== "ok";
  const st = data.state || (("holding" in data) ? data : null);
  const held = st ? st.holding : (metrics.holding_after || null);
  if (failed && held) out.push("still holding " + held);
  if (data.wrist && failed) {
    const w = data.wrist;
    out.push("reached " + fmtValue(w.measured_final_deg) + " of " + fmtValue(w.requested_target_deg) + " deg, limits " + JSON.stringify(w.limits_deg));
  }
  return out;
}

// Verdict chip of one object: final per_object verdict if the task is complete, else derived from the world state.
function verdictOf(obj, worldState, perObject) {
  if (perObject && obj in perObject) {
    const v = perObject[obj];
    return { text: String(v), cls: v === "correct" ? "ok" : "failed" };
  }
  const ws = worldState || {};
  if (ws.holding === obj) return { text: "held", cls: "pending" };
  if (ws.placed && ws.placed[obj]) return { text: "in " + ws.placed[obj], cls: "pending" };
  return { text: "on table", cls: "" };
}

// world/robot_base (x forward, y left) -> canvas pixels (forward = up, left = left)
function toCanvas(x, y, canvas, xr, yr) {
  const px = (yr[1] - y) / (yr[1] - yr[0]) * canvas.w;
  const py = (xr[1] - x) / (xr[1] - xr[0]) * canvas.h;
  return [px, py];
}

// The state.jsonl row to show for an event at wall time t (last row with t_wall <= t, else the first).
function stateRowAt(rows, t) {
  if (!rows || !rows.length) return null;
  let lo = 0, hi = rows.length - 1, best = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (rows[mid].t_wall <= t) { best = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return rows[best];
}

// Who decided a tool call: the model named on the tool_call_start event (a replayed cassette names the model it was
// recorded with), else the provider from session_state (a mock or scripted policy), else "the agent".
// replayed = true adds " (replayed)" after a model when the provider is the replay cassette.
function deciderLabel(provider, model, replayed) {
  if (model) return model + (replayed && provider === "replay" ? " (replayed)" : "");
  return provider || "the agent";
}

function yawOfWxyz(q) {
  if (!q || q.length !== 4) return 0;
  const [w, x, y, z] = q;
  return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
}

// A perceived centroid (x, y of `xyz`, in perception frame `frame`) in world, or null when that cannot be known.
// robot_base is yaw-only at the pelvis xy when the scene was perceived (frames/transforms.py), so it needs the
// state.jsonl row of that moment (`rbRow`: root_pos + root_quat_wxyz); world passes through; any other frame: null.
function perceivedToWorld(xyz, frame, rbRow) {
  if (!xyz || xyz.length < 2) return null;
  if (frame === "world") return [xyz[0], xyz[1]];
  if (frame !== "robot_base" || !rbRow || !rbRow.root_pos || !rbRow.root_quat_wxyz || rbRow.root_quat_wxyz.length !== 4) return null;
  const yaw = yawOfWxyz(rbRow.root_quat_wxyz), c = Math.cos(yaw), s = Math.sin(yaw);
  return [rbRow.root_pos[0] + c * xyz[0] - s * xyz[1], rbRow.root_pos[1] + s * xyz[0] + c * xyz[1]];
}

// Label of a tool call card in the project's wording (configs/ui.yaml `skills`): perception skill, DC-SONIC motion
// (DreamControl generates, SONIC tracks), IK motion (IK computes, SONIC tracks), ... null when the tool has no entry.
function skillLabel(skillsCfg, tool) {
  const cfg = skillsCfg || {}, t = (cfg.tools || {})[tool];
  if (!t) return null;
  const kinds = (t.kinds || []).map(k => Object.assign({ kind: k }, (cfg.kinds || {})[k] || { label: k, how: "" }));
  return { kinds: kinds, label: kinds.map(k => k.label).join(" + "), how: kinds.map(k => k.how).filter(Boolean).join("; "),
    detail: t.detail || "" };
}

// The instruction inside the loop's first user message ("<instruction>\n...\n</instruction>"), or null.
function instructionOf(content) {
  const m = /<instruction>\s*([\s\S]*?)\s*<\/instruction>/.exec(content || "");
  return m ? m[1] : null;
}

// One line for a tool-result message the loop sent back to the model: "OK: scene perceived" / "FAILED TARGET_UNREACHABLE: ...".
function toolResultLine(content) {
  let r;
  try { r = JSON.parse(content); } catch (e) { return String(content || "").slice(0, 200); }
  if (!r || typeof r !== "object") return String(content).slice(0, 200);
  const head = r.ok ? "OK" : "FAILED" + (r.error_code ? " " + r.error_code : "");
  return head + (r.message ? ": " + r.message : "");
}

// "1.2k" style character counts.
function fmtChars(n) { return n >= 1000 ? (Math.round(n / 100) / 10) + "k" : String(n || 0); }

// ------------------------------------------------------------------------------------- pipeline stages (skill_stage)
// Pipeline order of the stages a skill call can show (schemas/ui_events.py STAGES) and their strip labels.
const STAGE_ORDER = ["perceive", "segment", "localize", "approach", "plan", "generate", "refine", "track", "grasp", "release", "verify", "execute"];
const STAGE_LABEL = { perceive: "camera", segment: "segment", localize: "3D position", approach: "approach", plan: "plan",
  generate: "DreamControl", refine: "IK refine", track: "SONIC track", grasp: "grasp", release: "release", verify: "verify", execute: "result" };

// Merge a skill_stage event into a card's stage map: the newest event of a stage wins, except that a late "running"
// marker never hides a finished stage. Returns the stage names in pipeline order.
function mergeStage(stages, ev) {
  const cur = stages[ev.stage];
  if (!(cur && cur.status !== "running" && ev.status === "running")) stages[ev.stage] = ev;
  return STAGE_ORDER.filter(n => n in stages);
}

// Stages of a call still "running" when its skill_result arrives never reported (e.g. an exception after the marker):
// the failed stage events that close them, so no chip spins forever.
function closeRunningStages(stages, result) {
  const out = [];
  for (const n of STAGE_ORDER) {
    const st = stages[n];
    if (st && st.status === "running")
      out.push({ ...st, status: "failed", summary: "no result: the call ended (" + ((result && result.status) || "unknown") + ") before this stage reported" });
  }
  return out;
}

// Where the numbers of a stage come from, as a short badge: {text, cls}. Privileged simulator data is marked as such.
function sourceBadge(source) {
  const s = String(source || "");
  if (!s) return null;
  if (/privileged|^sim|detector/.test(s) && /camera/.test(s)) return { text: "simulator (privileged) + camera: " + s, cls: "src-priv" };
  if (/camera/.test(s)) return { text: "camera", cls: "src-camera" };
  if (/privileged|^sim/.test(s)) return { text: "simulator (privileged): " + s, cls: "src-priv" };
  if (/^(bank|cache|live)$/.test(s)) return { text: "DreamControl " + s, cls: "src-dc" };
  if (/detector/.test(s)) return { text: s, cls: "src-priv" };
  return { text: s, cls: "src-other" };
}

// URL of a stage picture: a run file (/api/file/...), a camera frame (/api/frame/<cam>/<k>), or null (placeholder).
function stageImageUrl(img) {
  if (!img || img.placeholder) return null;
  if (img.path) return "/api/file/" + String(img.path).split("/").map(encodeURIComponent).join("/");
  if (img.camera && img.video_frame !== null && img.video_frame !== undefined) return "/api/frame/" + encodeURIComponent(img.camera) + "/" + img.video_frame;
  return null;
}

// The one-screen layout (chat over the Plan view | scene camera over the head camera) on or off: the page's ?layout=dash|page wins,
// then configs/ui.yaml real.dashboard (on / off / auto = on when the sim's scene camera is there). Only a real page.
function dashboardOn(param, configured, hasScene, realPage) {
  if (!realPage) return false;
  if (param === "dash") return true;
  if (param === "page") return false;
  if (configured === "on") return true;
  if (configured === "off") return false;
  return !!hasScene;
}

// What the page calls the robot of a hosts profile (AH_ROBOT_KIND): the sim profile's MuJoCo G1 is the "sim robot",
// anything else the real one ("real robot"; short: "real G1" / "sim G1").
function robotWord(kind, short) {
  const sim = kind === "sim";
  return short ? (sim ? "sim G1" : "real G1") : (sim ? "sim robot" : "real robot");
}

// The head-camera line of a perception call: what was located where, or why it was not (sensor_call event).
function detectionLine(ev) {
  const v = ev.values || {}, ph = (ev.request && ev.request.phrase) || "";
  if (ev.status === "failed") return "perception: " + (ev.summary || (ph + " not found"));
  const p = v.point_rb ? " at (" + v.point_rb.map(x => Number(x).toFixed(2)).join(", ") + ") m robot_base" : "";
  const c = v.confidence !== undefined && v.confidence !== null ? " · conf " + Number(v.confidence).toFixed(2) : "";
  return "perception: " + (ph || ev.summary || ev.sensor) + p + c + (ev.backend ? " · " + ev.backend : "");
}

// ---- sensor calls (sensor_call events; schema ui_events.SensorCall): one renderer for every sensor
const OVERLAY_KINDS = ["mask", "box", "point", "text"];
const OVERLAY_PALETTE = ["#f59e0b", "#0891b2", "#be185d", "#4d7c0f", "#7c3aed", "#b45309"];

// Draw operations for one image's overlays, in canvas pixels (scale = canvas px per image px), for the overlay kinds
// switched on in `show` ({box: true, ...}; missing = on). Colours: the overlay's own, else one per label.
function overlayOps(media, show, scale) {
  const s = scale || 1, on = k => !show || show[k] !== false, ops = [], byLabel = {};
  const colorOf = o => o.color || (byLabel[o.label] = byLabel[o.label] || OVERLAY_PALETTE[Object.keys(byLabel).length % OVERLAY_PALETTE.length]);
  for (const o of (media && media.overlays) || []) {
    if (!on(o.type)) continue;
    const c = colorOf(o);
    if (o.type === "box" && o.box) ops.push({ op: "rect", x: o.box[0] * s, y: o.box[1] * s, w: (o.box[2] - o.box[0]) * s, h: (o.box[3] - o.box[1]) * s, color: c, label: o.label || "" });
    else if (o.type === "mask" && o.path) ops.push({ op: "mask", url: stageImageUrl({ path: o.path }), color: c, label: o.label || "" });
    else if (o.type === "point" && o.uv) ops.push({ op: "dot", x: o.uv[0] * s, y: o.uv[1] * s, color: c, label: o.label || "" });
    else if (o.type === "text" && o.uv && o.text) ops.push({ op: "text", x: o.uv[0] * s, y: o.uv[1] * s, text: o.text, color: c });
  }
  const order = { mask: 0, rect: 1, dot: 2, text: 3 };   // masks under boxes under points under labels
  return ops.sort((a, b) => order[a.op] - order[b.op]);
}

// A sensor call's readings as [name, text] rows: one row per object for "objects" maps, else one per value.
function sensorValueRows(values) {
  const rows = [];
  for (const [k, v] of Object.entries(values || {})) {
    if (v && typeof v === "object" && !Array.isArray(v) && Object.values(v).every(x => x && typeof x === "object" && !Array.isArray(x))) {
      for (const [id, o] of Object.entries(v)) {
        const xyz = o.xyz ? "(" + o.xyz.map(x => Number(x).toFixed(3)).join(", ") + ")" : null;
        const txt = [o.class_name || o.class, o.color_name || o.color, xyz, o.score !== undefined && o.score !== null ? "score " + fmtValue(o.score) : null,
          o.source].filter(x => x !== undefined && x !== null && x !== "").join(" · ");
        // not a perceived object (e.g. per-finger forces of one hand): "key value" pairs
        rows.push([id, txt || Object.entries(o).map(([a, b]) => a + " " + fmtValue(b)).join(" · ")]);
      }
    } else rows.push([k, fmtValue(v)]);
  }
  return rows;
}

// The progress line of a generation_status event; the DreamControl text prompt (and where it came from) when present.
function generationLine(ev) {
  const t = ev.text ? ' "' + ev.text + '"' + (ev.prompt_source ? " (" + ev.prompt_source + ")" : "") : "";
  return "generating motion" + t + ": " + ev.stage + " (" + Number(ev.elapsed_s || 0).toFixed(0) + " s)";
}

// The badge line of a sensor call: sensor (kind) · tool · backend · privileged · duration.
function sensorHeader(ev) {
  return [ev.sensor + (ev.sensor_kind && ev.sensor_kind !== ev.sensor ? " (" + ev.sensor_kind + ")" : ""), "by " + ev.tool,
    ev.backend ? "backend " + ev.backend : null, ev.privileged ? "simulator-privileged" : null,
    ev.duration_s !== null && ev.duration_s !== undefined ? fmtValue(ev.duration_s) + " s" : null].filter(Boolean).join(" · ");
}

// SVG polyline points of ys over xs in a w x h box (null values break nothing: they are skipped); also the ranges.
function sparkPoints(xs, ys, w, h, yr) {
  const pts = [];
  const xv = xs.filter(v => v !== null && v !== undefined), yv = ys.filter(v => v !== null && v !== undefined);
  if (!xv.length || !yv.length) return { points: "", x: [0, 0], y: [0, 0] };
  const x0 = Math.min(...xv), x1 = Math.max(...xv);
  const y0 = yr ? yr[0] : Math.min(0, ...yv), y1 = yr ? yr[1] : Math.max(...yv);
  for (let i = 0; i < Math.min(xs.length, ys.length); i++) {
    if (xs[i] === null || ys[i] === null || xs[i] === undefined || ys[i] === undefined) continue;
    const px = x1 === x0 ? w / 2 : (xs[i] - x0) / (x1 - x0) * w;
    const py = y1 === y0 ? h / 2 : h - (ys[i] - y0) / (y1 - y0) * h;
    pts.push(px.toFixed(1) + "," + py.toFixed(1));
  }
  return { points: pts.join(" "), x: [x0, x1], y: [y0, y1] };
}

// Plots of a stage's series: [{x: key, y: key, xs, ys}] for every series that is not the x axis
// (x axis = "t_s", "check", or the first key; "servo_*" series pair with "servo_t_s").
function seriesPlots(series) {
  if (!series) return [];
  const keys = Object.keys(series);
  const xk = keys.includes("t_s") ? "t_s" : keys.includes("check") ? "check" : keys[0];
  const out = [];
  for (const k of keys) {
    if (k === xk || k === "servo_t_s") continue;
    const x = k.startsWith("servo_") && series.servo_t_s ? "servo_t_s" : xk;
    out.push({ x: x, y: k, xs: series[x] || [], ys: series[k] || [] });
  }
  return out;
}

// Robot-sensor cards (perception.sensors via orchestrator.sensor_calls.reading_sensor_call): per-finger force bars.
// values.forces_n = {hand: {finger|palm: N or null}} -> [{hand, part, n, frac}] (frac of the largest force, min scale 5 N).
function forceBars(values) {
  const f = (values && values.forces_n) || {}, out = [];
  let mx = 5;
  for (const h of Object.keys(f)) for (const v of Object.values(f[h] || {})) if (typeof v === "number") mx = Math.max(mx, v);
  for (const h of Object.keys(f)) for (const [p, v] of Object.entries(f[h] || {}))
    out.push({ hand: h, part: p, n: typeof v === "number" ? v : null, frac: typeof v === "number" ? Math.max(0, v) / mx : 0 });
  return out;
}

// IMU card: pelvis tilt / roll / pitch and the stable flag from the values table ("pelvis rpy (deg)" = [r, p, y]).
function imuTilt(values) {
  const v = values || {}, rpy = v["pelvis rpy (deg)"] || [0, 0, 0];
  return { tilt: Number(v["pelvis tilt (deg)"] || 0), roll: Number(rpy[0] || 0), pitch: Number(rpy[1] || 0),
    torso_tilt: Number(v["torso tilt (deg)"] || 0), stable: !!v.stable };
}

const Helpers = { forceBars, imuTilt, fmtValue, callParts, callSignature, errorDetails, verdictOf, toCanvas, stateRowAt, yawOfWxyz, deciderLabel,
  perceivedToWorld, skillLabel, instructionOf, toolResultLine, fmtChars, STAGE_ORDER, mergeStage, closeRunningStages, sourceBadge, stageImageUrl,
  sparkPoints, seriesPlots, overlayOps, sensorValueRows, sensorHeader, OVERLAY_KINDS, generationLine, dashboardOn, detectionLine, robotWord };
if (typeof module !== "undefined" && module.exports) module.exports = Helpers;

// ------------------------------------------------------------------------------------------------------- page
if (typeof document !== "undefined") (function page() {
  const $ = id => document.getElementById(id);
  const COLORS = { red: "#d93a3a", green: "#2f9e44", blue: "#2563eb", orange: "#f08c00", yellow: "#e8b100", purple: "#7c3aed" };
  const S = {
    run: null, ws: null, lastSeq: -1, ended: false, userClosed: false, paused: false, speed: 1, retry: 0,
    cards: {}, turnText: {}, turnThinking: {}, objects: {}, frame: null, worldState: { holding: null, placed: {} },
    perObject: null, nCalls: 0, nFail: 0, turn: 0, provider: null, model: null, videoFps: null, stateRows: [], tWall: 0,
    nDetectors: 0, live: false, stateNext: 0, clockOffset: 0, lagMs: null, connectT: null,
    harness: null, thinking: null, prompts: {}, skills: {}, lastPerceiveSeq: -1,
  };
  // what a headless recorder reads back: emit-to-browser lag of every live event (ms), events handled
  const stats = { lags: [], events: 0, runs: [] };
  window.ahStats = stats;

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }
  function chip(text, cls) { return el("span", "chip " + (cls || ""), text); }
  function addChat(node) { $("chat").appendChild(node); followChat(); return node; }
  // Auto-scroll: while the page is at (or near) the bottom, the chat follows everything that grows it (new cards, stages
  // filling in, pictures loading); scrolling up pauses it and shows "Jump to latest"; scrolling back down resumes it.
  const chatFollow = { on: true };
  // (the one-screen layout scrolls the chat inside its column, the page layout scrolls the window)
  const dash = () => document.body.classList.contains("dash");
  function atBottom() {
    if (dash()) { const c = $("chat"); return c.scrollTop + c.clientHeight >= c.scrollHeight - 150; }
    return window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 150;
  }
  function followChat() {
    if (!chatFollow.on) return;
    requestAnimationFrame(() => { if (dash()) $("chat").scrollTop = $("chat").scrollHeight; else window.scrollTo({ top: document.documentElement.scrollHeight }); });
  }
  function onChatScroll() {
    chatFollow.on = atBottom();
    const b = $("jump-latest");
    if (b) b.classList.toggle("hidden", chatFollow.on);
  }
  window.addEventListener("scroll", () => { if (!dash()) onChatScroll(); }, { passive: true });
  if ($("chat")) $("chat").addEventListener("scroll", () => { if (dash()) onChatScroll(); }, { passive: true });
  if (window.ResizeObserver && $("chat")) new ResizeObserver(followChat).observe($("chat"));
  if ($("jump-latest")) $("jump-latest").onclick = () => { chatFollow.on = true; $("jump-latest").classList.add("hidden"); followChat(); };
  function nowServer() { return Date.now() / 1000 + S.clockOffset; }
  function details(summary, body, open) {
    const d = el("details");
    if (open) d.open = true;
    d.appendChild(el("summary", null, summary));
    d.appendChild(typeof body === "string" ? el("pre", null, body) : body);
    return d;
  }

  function setPill(state) {
    const p = $("status-pill");
    p.textContent = state;
    p.className = "pill pill-" + (["running", "finished", "failed", "stopped", "paused"].includes(state) ? state : "idle");
  }
  function counters() {
    $("c-turn").textContent = S.turn; $("c-calls").textContent = S.nCalls; $("c-fail").textContent = S.nFail;
    $("c-events").textContent = S.lastSeq + 1; $("c-total").textContent = S.live ? "live" : S.run ? S.run.n_events : 0;
  }
  function setConn(state) {
    const c = $("conn");
    c.textContent = state;
    c.className = "conn " + (state === "live" || state === "done" ? "conn-on" : state === "offline" ? "conn-off" : "conn-wait");
  }

  function showAgent() { $("provider").textContent = "agent: " + deciderLabel(S.provider, S.model, true); }

  // ------------------------------------------------------------------------------------- prompt / thinking / answer
  function renderMessage(m, turn) {
    const box = el("div", "pm pm-" + m.role);
    const cut = m.truncated ? " (cut: " + fmtChars(m.chars) + " chars sent)" : "";
    if (m.role === "system") {
      box.appendChild(details("system prompt · " + fmtChars(m.chars) + " chars" + cut, m.content || ""));
    } else if (m.role === "user") {
      const ins = instructionOf(m.content);
      if (ins !== null) {
        const row = el("div", "pm-line");
        row.appendChild(el("b", null, "instruction: "));
        row.appendChild(el("span", "instr", ins));
        box.appendChild(row);
        box.appendChild(details("full user message (instruction + scene graph) · " + fmtChars(m.chars) + " chars" + cut, m.content || ""));
      } else {
        box.appendChild(el("div", "pm-line", "user: " + (m.content || "")));
      }
    } else if (m.role === "assistant") {
      const calls = (m.tool_calls || []).map(c => callSignature(c.name, c.arguments)).join(", ");
      box.appendChild(el("div", "pm-line muted", "its own previous reply, sent back: " + (calls || "(no tool call)")));
    } else if (m.role === "tool") {
      const line = el("div", "pm-line");
      line.appendChild(el("b", null, "tool result · " + (m.name || "?") + " (" + (m.tool_call_id || "") + "): "));
      line.appendChild(el("span", /^OK/.test(toolResultLine(m.content)) ? "ok-text" : "fail-text", toolResultLine(m.content)));
      box.appendChild(line);
      box.appendChild(details("full result · " + fmtChars(m.chars) + " chars" + cut, m.content || ""));
    }
    return box;
  }

  function renderPrompt(ev) {
    const node = el("div", "prompt");
    const head = el("div", "prompt-head");
    head.appendChild(el("span", "turn", "T" + ev.turn));
    head.appendChild(el("b", null, "Prompt → Claude"));
    head.appendChild(el("span", "muted small", (ev.turn === 1 ? "" : "new since last turn · ") + "transcript " +
      ev.n_messages + " messages, " + fmtChars(ev.chars) + " chars" + (ev.provider ? " · via " + ev.provider : "")));
    node.appendChild(head);
    for (const m of ev.messages || []) node.appendChild(renderMessage(m, ev.turn));
    if (ev.tools) {
      const list = el("div", "tools-list");
      for (const t of ev.tools) {
        const row = el("div", "tool-row");
        row.appendChild(el("code", null, t.name));
        const lab = skillLabel(S.skills, t.name);
        if (lab) row.appendChild(el("span", "kind-mini", lab.label));
        row.appendChild(el("div", "small muted", t.description || ""));
        row.appendChild(details("arguments schema", JSON.stringify(t.parameters || {}, null, 1)));
        list.appendChild(row);
      }
      node.appendChild(details("tool list sent (" + ev.tools.length + "): " + (ev.tool_names || []).join(", "), list));
    } else {
      node.appendChild(el("div", "small muted", "tool list unchanged (" + (ev.tool_names || []).length + " tools)"));
    }
    S.prompts[ev.turn] = ev;
    addChat(node);
  }

  function startThinking(ev) {
    stopThinking();
    const node = el("div", "thinking");
    node.appendChild(el("span", "spinner"));
    const t = el("span", null, "Claude is thinking… (turn " + ev.turn + ")");
    node.appendChild(t);
    S.thinking = { turn: ev.turn, t0: ev.t_wall, node: node, text: t };
    addChat(node);
  }
  function stopThinking() {
    if (S.thinking) { S.thinking.node.remove(); S.thinking = null; }
  }
  function answerHeader(ev) {  // "Claude answered · turn N · 8.4 s" once per turn
    const p = S.prompts[ev.turn];
    if (p && !p.answered) {
      p.answered = true;
      const dt = ev.t_wall - p.t_wall;
      const h = el("div", "answer-head");
      h.appendChild(el("span", "turn", "T" + ev.turn));
      h.appendChild(el("b", null, "Claude answered"));
      h.appendChild(el("span", "muted small", "after " + dt.toFixed(1) + " s" + (ev.model ? " · " + ev.model : "")));
      addChat(h);
    }
  }

  // ------------------------------------------------------------------------------------------- tool-call cards
  function sigNode(skill, args) {
    const c = callParts(skill, args);
    const code = el("code", "sig");
    code.appendChild(document.createTextNode(c.skill + "("));
    c.parts.forEach((p, i) => {
      if (i) code.appendChild(document.createTextNode(", "));
      if (p.key) code.appendChild(el("span", "key", p.key + "="));
      code.appendChild(el("span", "arg", p.value));
    });
    code.appendChild(document.createTextNode(")"));
    return code;
  }

  function newCard(ev) {
    const node = el("div", "card");
    const lab = skillLabel(S.skills, ev.skill);
    if (lab) {
      const k = el("div", "kinds");
      for (const kd of lab.kinds) { const c = el("span", "kind kind-" + kd.kind, kd.label); c.title = kd.how; k.appendChild(c); }
      k.appendChild(el("span", "small muted", lab.how));
      node.appendChild(k);
    }
    const head = el("div", "card-head");
    head.appendChild(el("span", "turn", "T" + ev.turn));
    head.appendChild(sigNode(ev.skill, ev.args));
    if (ev.tool_kind && ev.tool_kind !== "skill" && !lab) head.appendChild(chip(ev.tool_kind));
    if (ev.attempt > 1) head.appendChild(chip("attempt " + ev.attempt + (ev.retry_of ? " · retry of " + ev.retry_of : ""), "retry"));
    head.appendChild(el("span", "decided", "chosen by " + deciderLabel(S.provider, ev.model, false)));
    node.appendChild(head);
    if (lab && lab.detail) node.appendChild(el("div", "small muted", lab.detail));
    const result = el("div", "result");
    result.appendChild(el("span", "spinner"));
    const running = el("span", "muted small", "running");
    result.appendChild(running);
    node.appendChild(result);
    const progress = el("div", "summary muted hidden");
    node.appendChild(progress);
    const summary = el("div", "summary hidden");
    node.appendChild(summary);
    const dets = el("div", "dets");
    node.appendChild(dets);
    const sensors = el("div", "sensors");
    node.appendChild(sensors);
    const strip = el("div", "stage-strip hidden"), stageBox = el("div", "stage-detail hidden");
    node.appendChild(strip); node.appendChild(stageBox);
    const toggles = el("div", "toggles");
    const bWhy = el("button", null, "why?"), bDet = el("button", null, "details");
    toggles.appendChild(bWhy); toggles.appendChild(bDet);
    node.appendChild(toggles);
    const why = el("div", "why hidden"), detailsBox = el("div", "details hidden");
    node.appendChild(why); node.appendChild(detailsBox);
    const card = { ev, node, result, running, progress, summary, dets, sensors, why, details: detailsBox, sr: null, tcr: null, extra: [], done: false,
      strip, stageBox, stages: {}, shown: null, pinned: false };
    bWhy.onclick = e => { e.stopPropagation(); renderWhy(card); why.classList.toggle("hidden"); };
    bDet.onclick = e => { e.stopPropagation(); renderDetails(card); detailsBox.classList.toggle("hidden"); };
    node.onclick = () => seekTo(ev);
    S.cards[ev.call_id] = card;
    addChat(node);
    for (const c of document.querySelectorAll(".card.current")) c.classList.remove("current");
    node.classList.add("current");
    return card;
  }

  // ------------------------------------------------------------------------------- sensor calls in the chat
  // One renderer for every sensor: the image(s) with the overlays drawn client-side (toggle per kind), and the readings
  // as a compact table. A call outside a tool card (the loop's own perceive) gets its own chat bubble.
  function drawSensorImage(canvas, img, media, show) {
    const W = canvas.width, H = canvas.height, s = W / (media.width || img.naturalWidth || W);
    const g = canvas.getContext("2d");
    g.clearRect(0, 0, W, H); g.drawImage(img, 0, 0, W, H);
    const ops = overlayOps(media, show, s);
    const later = [];
    for (const op of ops) {
      if (op.op === "mask") {
        const m = new Image();
        later.push(new Promise(res => { m.onload = () => res([op, m]); m.onerror = () => res(null); }));
        m.src = op.url;
      }
    }
    Promise.all(later).then(masks => {
      g.clearRect(0, 0, W, H); g.drawImage(img, 0, 0, W, H);
      for (const mm of masks) {
        if (!mm) continue;
        const [op, m] = mm, off = document.createElement("canvas");
        off.width = W; off.height = H;
        const o = off.getContext("2d");
        o.drawImage(m, 0, 0, W, H);
        const d = o.getImageData(0, 0, W, H), rgb = hexRgb(op.color);
        for (let i = 0; i < d.data.length; i += 4) {
          const on = d.data[i] > 127;
          d.data[i] = rgb[0]; d.data[i + 1] = rgb[1]; d.data[i + 2] = rgb[2]; d.data[i + 3] = on ? 110 : 0;
        }
        o.putImageData(d, 0, 0);
        g.drawImage(off, 0, 0);
      }
      g.lineWidth = 2; g.font = "12px sans-serif"; g.textBaseline = "bottom";
      for (const op of ops) {
        g.strokeStyle = op.color; g.fillStyle = op.color;
        if (op.op === "rect") g.strokeRect(op.x, op.y, op.w, op.h);
        else if (op.op === "dot") { g.beginPath(); g.arc(op.x, op.y, 4, 0, 2 * Math.PI); g.fill(); g.strokeStyle = "#fff"; g.lineWidth = 1; g.stroke(); g.lineWidth = 2; }
        else if (op.op === "text") {
          const w = g.measureText(op.text).width + 6;
          g.fillStyle = "rgba(255,255,255,0.85)"; g.fillRect(op.x, op.y - 15, w, 15);
          g.fillStyle = op.color; g.fillText(op.text, op.x + 3, op.y - 1);
        }
      }
    });
  }
  function hexRgb(c) {
    const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(String(c || ""));
    return m ? [parseInt(m[1], 16), parseInt(m[2], 16), parseInt(m[3], 16)] : [245, 158, 11];
  }
  function svgEl(tag, attrs, text) {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
    if (text !== undefined) n.textContent = text;
    return n;
  }

  // Per-finger force bars (one row per hand part; grey "n/a" when the sensor has no value).
  function forceBarsSvg(values) {
    const bars = forceBars(values), W = 300, row = 13;
    const svg = svgEl("svg", { width: W, height: bars.length * row + 4, class: "sensor-force" });
    bars.forEach((b, i) => {
      const y = i * row + 2;
      svg.appendChild(svgEl("text", { x: 0, y: y + 10, "font-size": 10, fill: "#64748b" }, b.hand + " " + b.part));
      svg.appendChild(svgEl("rect", { x: 92, y: y, width: 150, height: 10, fill: "#f1f5f9" }));
      if (b.n !== null) svg.appendChild(svgEl("rect", { x: 92, y: y, width: Math.max(1, 150 * b.frac), height: 10, fill: "#0891b2" }));
      svg.appendChild(svgEl("text", { x: 248, y: y + 10, "font-size": 10, fill: "#334155" }, b.n === null ? "n/a" : fmtValue(b.n) + " N"));
    });
    return svg;
  }

  // IMU tilt: a bubble level (roll right, pitch forward = up; ring = 10 deg) and the stable flag.
  function imuTiltSvg(values) {
    const t = imuTilt(values), R = 40, c = R + 4, s = R / 20;   // 20 deg at the rim
    const svg = svgEl("svg", { width: 2 * c + 150, height: 2 * c, class: "sensor-imu" });
    svg.appendChild(svgEl("circle", { cx: c, cy: c, r: R, fill: "#f8fafc", stroke: "#94a3b8" }));
    svg.appendChild(svgEl("circle", { cx: c, cy: c, r: 10 * s, fill: "none", stroke: "#cbd5e1", "stroke-dasharray": "3 2" }));
    const x = c + Math.max(-R, Math.min(R, t.roll * s)), y = c - Math.max(-R, Math.min(R, t.pitch * s));
    svg.appendChild(svgEl("circle", { cx: x, cy: y, r: 5, fill: t.stable ? "#16a34a" : "#dc2626" }));
    svg.appendChild(svgEl("text", { x: 2 * c + 6, y: 18, "font-size": 11, fill: "#334155" }, "tilt " + fmtValue(t.tilt) + " deg"));
    svg.appendChild(svgEl("text", { x: 2 * c + 6, y: 34, "font-size": 11, fill: "#334155" }, "torso " + fmtValue(t.torso_tilt) + " deg"));
    svg.appendChild(svgEl("text", { x: 2 * c + 6, y: 50, "font-size": 11, fill: t.stable ? "#16a34a" : "#dc2626" }, t.stable ? "stable" : "NOT stable"));
    return svg;
  }

  function renderSensorCall(ev) {
    const box = el("div", "sensor-call" + (ev.status === "failed" ? " failed" : "") + (ev.privileged ? " privileged" : ""));
    box.appendChild(el("div", "sensor-head small", sensorHeader(ev)));
    if (ev.summary) box.appendChild(el("div", "summary", ev.summary));
    for (const m of ev.media || []) {
      const url = stageImageUrl(m);
      if (!url) continue;
      const fig = el("div", "sensor-media");
      const cv = el("canvas", "sensor-canvas");
      const show = {};
      const img = new Image();
      img.onload = () => {
        const w = m.width || img.naturalWidth, h = m.height || img.naturalHeight;
        cv.width = w; cv.height = h;
        drawSensorImage(cv, img, m, show);
      };
      img.src = url;
      cv.title = (m.caption || "") + " (click: full size)";
      cv.onclick = e => { e.stopPropagation(); window.open(url, "_blank"); };
      fig.appendChild(cv);
      const kinds = OVERLAY_KINDS.filter(k => (m.overlays || []).some(o => o.type === k));
      if (kinds.length) {
        const bar = el("div", "sensor-toggles small");
        for (const k of kinds) {
          const lab = el("label"), cb = el("input");
          cb.type = "checkbox"; cb.checked = true;
          cb.onclick = e => e.stopPropagation();
          cb.onchange = () => { show[k] = cb.checked; if (img.complete && img.naturalWidth) drawSensorImage(cv, img, m, show); };
          lab.appendChild(cb); lab.appendChild(document.createTextNode(" " + k + (k === "box" ? "es" : "s")));
          bar.appendChild(lab);
        }
        const srcs = [...new Set((m.overlays || []).filter(o => o.type === "box" && o.source).map(o => o.source))];
        if (srcs.length) bar.appendChild(el("span", "muted", "boxes: " + srcs.join(", ")));
        fig.appendChild(bar);
      }
      if (m.caption) fig.appendChild(el("div", "small muted", m.caption));
      box.appendChild(fig);
    }
    if (ev.sensor_kind === "force") box.appendChild(forceBarsSvg(ev.values));
    if (ev.sensor_kind === "imu") box.appendChild(imuTiltSvg(ev.values));
    const rows = sensorValueRows(ev.values);
    if (rows.length) {
      const t = el("table", "sensor-values small");
      for (const [k, v] of rows) { const tr = el("tr"); tr.appendChild(el("td", "k", k)); tr.appendChild(el("td", null, v)); t.appendChild(tr); }
      box.appendChild(t);
    }
    return box;
  }

  // ------------------------------------------------------------------------------- pipeline stages of a call
  // A card's stage strip: one button per stage in pipeline order, coloured by status; clicking one shows its numbers,
  // plot and pictures below the strip (the newest finished stage is shown until the user picks one).
  function stageCardFor(ev) {
    if (ev.call_id && S.cards[ev.call_id]) return S.cards[ev.call_id];
    // a stage outside a tool call (the loop's own perception before turn 1): its own small card
    const key = "stages:" + (ev.request_id || ev.skill) + ":" + (ev.call_id || "") + ":" + S.lastPerceiveSeq;
    if (S.cards[key]) return S.cards[key];
    const node = el("div", "card st-ok stage-only");
    const head = el("div", "card-head");
    head.appendChild(el("b", null, ev.skill === "perceive" ? "Perception (the loop's scene for Claude)" : ev.skill));
    node.appendChild(head);
    const strip = el("div", "stage-strip"), stageBox = el("div", "stage-detail hidden");
    node.appendChild(strip); node.appendChild(stageBox);
    const card = { ev: ev, node: node, strip: strip, stageBox: stageBox, stages: {}, shown: null, pinned: false, done: true, extra: [] };
    S.cards[key] = card;
    addChat(node);
    return card;
  }

  function addStage(card, ev) {
    const names = mergeStage(card.stages, ev);
    card.strip.classList.remove("hidden");
    card.strip.textContent = "";
    card.strip.appendChild(el("span", "small muted strip-label", "pipeline:"));
    for (const n of names) {
      const st = card.stages[n];
      const b = el("button", "stage st-" + st.status + (card.shown === n ? " sel" : ""), STAGE_LABEL[n] || n);
      if (st.status === "running") b.prepend(el("span", "spinner"));
      b.title = (st.title || n) + (st.summary ? ": " + st.summary : "");
      b.onclick = e => { e.stopPropagation(); card.pinned = true; showStage(card, n); };
      card.strip.appendChild(b);
    }
    if (!card.pinned && (ev.status !== "running" || !card.shown)) showStage(card, ev.stage);
    else if (card.shown === ev.stage) showStage(card, ev.stage);
  }

  function showStage(card, name) {
    const st = card.stages[name];
    if (!st) return;
    card.shown = name;
    for (const b of card.strip.querySelectorAll("button.stage")) b.classList.toggle("sel", b.textContent.endsWith(STAGE_LABEL[name] || name));
    const box = card.stageBox;
    box.textContent = "";
    box.classList.remove("hidden");
    const head = el("div", "stage-head");
    head.appendChild(el("b", null, st.title || name));
    head.appendChild(chip(st.status, st.status === "ok" ? "ok" : st.status === "failed" ? "failed" : st.status === "running" ? "pending" : ""));
    const sb = sourceBadge(st.source);
    if (sb) head.appendChild(el("span", "src " + sb.cls, sb.text));
    if (st.duration_s) head.appendChild(el("span", "muted small", st.duration_s + " s"));
    if (st.frame_start !== null && st.frame_start !== undefined || st.frame_end !== null && st.frame_end !== undefined) {
      const f = st.frame_start !== null && st.frame_start !== undefined ? st.frame_start : st.frame_end;
      const a = el("a", "small seek", "video frame " + f + (st.frame_end !== null && st.frame_end !== undefined && st.frame_end !== f ? "–" + st.frame_end : ""));
      a.href = "#"; a.onclick = e => { e.preventDefault(); e.stopPropagation(); seekTo({ video_frame: f + 1 }); };
      head.appendChild(a);
    }
    box.appendChild(head);
    if (st.summary) box.appendChild(el("div", "summary", st.summary));
    const imgs = st.images || [];
    if (imgs.length) {
      const row = el("div", "stage-imgs");
      for (const im of imgs) row.appendChild(stageImage(im));
      box.appendChild(row);
    }
    for (const p of seriesPlots(st.series)) box.appendChild(plotNode(p));
    const nums = st.numbers || {};
    if (Object.keys(nums).length) box.appendChild(numbersTable(nums));
  }

  function numbersTable(nums) {
    const t = el("table", "nums");
    for (const k of Object.keys(nums)) {
      const tr = el("tr");
      tr.appendChild(el("th", null, k));
      const v = nums[k];
      tr.appendChild(el("td", "mono", typeof v === "object" && v !== null ? JSON.stringify(v) : fmtValue(v)));
      t.appendChild(tr);
    }
    return t;
  }

  function plotNode(p) {
    const W = 320, H = 70, NS = "http://www.w3.org/2000/svg";
    const wrap = el("div", "plot");
    const sp = sparkPoints(p.xs, p.ys, W, H);
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "-2 -4 " + (W + 4) + " " + (H + 8)); svg.setAttribute("width", W); svg.setAttribute("height", H + 8);
    const line = document.createElementNS(NS, "polyline");
    line.setAttribute("points", sp.points); line.setAttribute("fill", "none"); line.setAttribute("stroke", "#1d4ed8"); line.setAttribute("stroke-width", "1.5");
    svg.appendChild(line);
    if (p.xs.length < 12) for (const pt of sp.points.split(" ").filter(Boolean)) {
      const [cx, cy] = pt.split(","), c = document.createElementNS(NS, "circle");
      c.setAttribute("cx", cx); c.setAttribute("cy", cy); c.setAttribute("r", "3"); c.setAttribute("fill", "#1d4ed8"); svg.appendChild(c);
    }
    wrap.appendChild(el("div", "small", p.y + " vs " + p.x + "  ·  y " + fmtValue(sp.y[0]) + " … " + fmtValue(sp.y[1]) + ", x " + fmtValue(sp.x[0]) + " … " + fmtValue(sp.x[1])));
    wrap.appendChild(svg);
    return wrap;
  }

  // A stage picture: a run file or camera frame from the server; when the server cannot decode the frame, it is grabbed
  // from the camera's mp4 in the browser; a placeholder is an empty box with its caption.
  function stageImage(im) {
    const fig = el("figure", "stage-img" + (im.placeholder ? " ph" : ""));
    const url = stageImageUrl(im);
    if (!url) {
      fig.appendChild(el("div", "ph-box", "placeholder"));
    } else {
      const img = el("img");
      img.alt = im.caption || "";
      img.onerror = () => { img.onerror = null; if (im.camera) grabFrame(im.camera, im.video_frame).then(u => { if (u) img.src = u; else fig.classList.add("ph"); }); };
      img.src = url;
      img.onclick = e => { e.stopPropagation(); window.open(img.src, "_blank"); };
      fig.appendChild(img);
    }
    fig.appendChild(el("figcaption", "small muted", (im.placeholder ? "placeholder: " : "") + (im.caption || "")));
    return fig;
  }

  const grabbers = {};
  function grabFrame(camera, k) {  // frame k of <camera>_camera.mp4, as a data URL (null when the run has no such mp4)
    const name = camera + "_camera.mp4";
    const vids = (S.run && S.run.videos) || [];
    const it = vids.find(v => v.name === name);
    if (!it || !S.videoFps) return Promise.resolve(null);
    const g = grabbers[camera] || (grabbers[camera] = { video: null, queue: Promise.resolve() });
    g.queue = g.queue.then(() => new Promise(resolve => {
      if (!g.video) { g.video = document.createElement("video"); g.video.muted = true; g.video.preload = "auto"; g.video.src = it.url; }
      const v = g.video;
      const done = () => {
        v.removeEventListener("seeked", done);
        try {
          const c = document.createElement("canvas"); c.width = v.videoWidth / 2; c.height = v.videoHeight / 2;
          c.getContext("2d").drawImage(v, 0, 0, c.width, c.height); resolve(c.toDataURL("image/jpeg", 0.8));
        } catch (e) { resolve(null); }
      };
      v.addEventListener("seeked", done);
      const seek = () => { v.currentTime = Math.max(0, (k + 0.5) / S.videoFps); };
      if (v.readyState >= 1) seek(); else v.addEventListener("loadedmetadata", seek, { once: true });
      setTimeout(() => resolve(null), (S.run && S.run.config.replay.frame_grab_timeout_ms) || 8000);
    }));
    return g.queue;
  }

  function renderWhy(card) {
    const w = card.why;
    w.textContent = "";
    w.appendChild(el("div", "small muted", "What the agent wrote in turn " + card.ev.turn + ":"));
    const text = S.turnText[card.ev.turn];
    w.appendChild(el("blockquote", null, text || "(no text this turn: the reply was only the tool call)"));
    const th = S.turnThinking[card.ev.turn];
    if (th) { w.appendChild(el("div", "small muted", "Reasoning summary:")); w.appendChild(el("blockquote", null, th)); }
    const tw = (card.tcr && card.tcr.why) || {}, sw = (card.sr && card.sr.why) || {};
    const path = [];
    if (card.ev.catalogue_ref || tw.catalogue_ref) path.push("catalogue " + (card.ev.catalogue_ref || tw.catalogue_ref));
    if (sw.executor || tw.executor_kind) path.push("executor " + (sw.executor || tw.executor_kind));
    if (sw.motion_source) path.push("motion " + sw.motion_source + (sw.motion_mode && sw.motion_mode !== sw.motion_source ? " (asked " + sw.motion_mode + ")" : ""));
    if (sw.handler || tw.handler) path.push("handler " + (sw.handler || tw.handler));
    if (card.sr && card.sr.grasp_mode) path.push("grasp " + card.sr.grasp_mode);
    if (path.length) w.appendChild(el("div", "path", "Handled by: " + path.join(" → ")));
    if (sw.motion_text) w.appendChild(el("div", "path", "DreamControl text (" + (sw.motion_text_source === "request" ? "the agent's motion_prompt" : "catalogue") + "): " + sw.motion_text));
    if (sw.motion_prompt && !sw.motion_prompt.applied) w.appendChild(el("div", "path", "motion_prompt not applied: " + sw.motion_prompt.reason));
    if (sw.motion_fallback) w.appendChild(el("div", "path", "bank fallback after " + sw.motion_fallback.error + " (" + sw.motion_fallback.from_mode + " request failed)"));
  }

  function renderDetails(card) {
    const d = { arguments: card.ev.args };
    if (card.tcr) Object.assign(d, { status: card.tcr.status, error_code: card.tcr.error_code, data: card.tcr.data, duration_s: card.tcr.duration_s });
    if (card.sr) Object.assign(d, { skill_status: card.sr.status, failure_mode: card.sr.failure_mode, metrics: card.sr.metrics, skill_why: card.sr.why });
    if (card.extra.length) d.events = card.extra;
    card.details.textContent = "";
    card.details.appendChild(el("pre", null, JSON.stringify(d, null, 1)));
  }

  function finishCard(card, ev) {
    card.tcr = ev; card.done = true;
    card.node.classList.add("st-" + ev.status);
    const r = card.result;
    r.textContent = "";
    r.appendChild(chip(ev.status === "ok" ? "OK" : ev.status.toUpperCase(), ev.status));
    if (ev.error_code) r.appendChild(chip(ev.error_code, "code failed"));
    if (card.sr && card.sr.failure_mode) r.appendChild(chip(card.sr.failure_mode, "code failed"));
    for (const d of errorDetails(ev, card.sr)) r.appendChild(el("span", "detail", d));
    r.appendChild(el("span", "muted small", (ev.duration_s || 0).toFixed(2) + " s"));
    if (card.sr && card.sr.why && card.sr.why.motion_source) r.appendChild(el("span", "muted small", "· motion: " + card.sr.why.motion_source));
    if (ev.summary) { card.summary.textContent = ev.summary; card.summary.classList.remove("hidden"); }
    const data = ev.data || {};
    if (data.logs && typeof data.logs === "object") {  // real bring-up failure: why it failed, down to the command output
      const links = el("span", "small log-links", "Logs: ");
      for (const [name, url] of Object.entries(data.logs)) {
        if (typeof url !== "string" || !url.startsWith("/api/run/")) continue;
        const a = el("a", null, name); a.href = url; a.target = "_blank"; a.rel = "noopener";
        links.appendChild(a); links.appendChild(document.createTextNode(" "));
      }
      r.appendChild(links);
    }
    if (Array.isArray(data.output_tail) && data.output_tail.length) {
      const pre = el("pre", "output-tail", data.output_tail.join("\n"));
      const d = details("last output" + (data.command ? " of " + data.command : ""), pre, ev.status !== "ok");
      d.classList.add("details");
      card.node.appendChild(d);
    }
    card.progress.classList.add("hidden");
  }

  function interruptCards(why) {  // a run that ended (stopped / job died) while a call was running: no result exists
    for (const c of Object.values(S.cards)) {
      if (c.done) continue;
      c.done = true; c.node.classList.add("st-failed");
      c.result.textContent = "";
      c.result.appendChild(chip("NO RESULT", "failed"));
      c.result.appendChild(el("span", "muted small", why));
    }
  }

  // live timers: "Claude is thinking… 12 s", "running 34 s"
  function tick() {
    if (!S.live || S.ended) return;
    const now = nowServer();
    if (S.thinking) S.thinking.text.textContent = "Claude is thinking… (turn " + S.thinking.turn + ", " + Math.max(0, now - S.thinking.t0).toFixed(0) + " s)";
    for (const c of Object.values(S.cards)) if (!c.done) c.running.textContent = "running " + Math.max(0, now - c.ev.t_wall).toFixed(0) + " s";
  }
  setInterval(tick, 250);

  // --------------------------------------------------------------------------------------------- side panels
  function renderVerdicts() {
    const box = $("verdict-chips");
    box.textContent = "";
    const cubes = Object.keys(S.objects).filter(id => !/bucket|basket|bin/.test(S.objects[id].cls || ""));
    if (!cubes.length) { box.appendChild(el("span", "muted small", "no objects perceived yet")); return; }
    for (const id of cubes) {
      const v = verdictOf(id, S.worldState, S.perObject);
      box.appendChild(chip(id + ": " + v.text, v.cls));
    }
  }

  function addDetector(ev) {
    const box = $("detector-chips");
    if (!S.nDetectors) box.textContent = "";
    S.nDetectors++;
    const verdict = ev.passed === true ? "✓" : ev.passed === false ? "✗" : "…";
    const cls = ev.passed === true ? "ok" : ev.passed === false ? "failed" : "pending";
    const c = chip(ev.name + (ev.subject ? " · " + ev.subject : "") + " " + verdict, cls);
    // subtask-chain checks carry a one-line verdict with the measured numbers (and the sim's ground-truth verdict)
    const why = (ev.subtask ? ev.subtask + ": " : "") + (ev.message || "") +
      (ev.gt_passed === true || ev.gt_passed === false ? " (ground truth " + (ev.gt_passed ? "pass" : "fail") + ")" : "");
    c.title = (why ? why + "\n" : "") + JSON.stringify(ev.value || {});
    box.appendChild(c);
    const card = chip(ev.name + " " + verdict + (ev.message ? " · " + ev.message : ""), cls);
    card.title = c.title;
    return card;
  }

  function drawScene() {
    const cv = $("scene"), cfg = (S.run && S.run.config.canvas) || {};
    const ctx = cv.getContext("2d");
    const xr = cfg.x_range_m || [-0.3, 1.2], yr = cfg.y_range_m || [-0.9, 0.9], fp = cfg.footprint_m || { default: 0.08 };
    const dims = { w: cv.width, h: cv.height };
    const P = (x, y) => toCanvas(x, y, dims, xr, yr);
    const mPerPx = (xr[1] - xr[0]) / cv.height;
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.strokeStyle = "#eceef2"; ctx.lineWidth = 1;
    for (let x = Math.ceil(xr[0] * 4) / 4; x <= xr[1]; x += 0.25) { const [, py] = P(x, 0); ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(cv.width, py); ctx.stroke(); }
    for (let y = Math.ceil(yr[0] * 4) / 4; y <= yr[1]; y += 0.25) { const [px] = P(0, y); ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, cv.height); ctx.stroke(); }
    const row = stateRowAt(S.stateRows, S.live ? Infinity : S.tWall);
    const pelvis = row && row.root_pos ? [row.root_pos[0], row.root_pos[1]] : [0, 0];
    const yaw = row ? yawOfWxyz(row.root_quat_wxyz) : 0;
    const pos = {}, moved = [], skipped = [];
    for (const id of Object.keys(S.objects)) {
      const o = S.objects[id];
      const r = row && row.objects && row.objects[id];
      if (r) pos[id] = [r[0], r[1]];
      else if (!row) pos[id] = [o.xyz[0], o.xyz[1]];
      else {
        const w = perceivedToWorld(o.xyz, o.frame, stateRowAt(S.stateRows, o.tWall));
        if (w) { pos[id] = w; moved.push(id); } else skipped.push(id);
      }
    }
    let label = row ? "world frame (robot and objects from state.jsonl)" : (S.frame ? S.frame + " frame (perception), robot at its origin" : "");
    if (moved.length) label += "; " + moved.join(", ") + ": perceived, " + (S.frame || "?") + " → world at perception time";
    if (skipped.length) label += "; not drawn (no world pose): " + skipped.join(", ");
    $("scene-frame").textContent = label;
    const ho = cfg.hand_offset_m || [0.3, -0.2];
    const hand = [pelvis[0] + ho[0] * Math.cos(yaw) - ho[1] * Math.sin(yaw), pelvis[1] + ho[0] * Math.sin(yaw) + ho[1] * Math.cos(yaw)];
    if (!row) {
      const ws = S.worldState || {};
      const k = {};
      for (const [cube, b] of Object.entries(ws.placed || {})) if (pos[b]) { k[b] = (k[b] || 0) + 1; pos[cube] = [pos[b][0] + 0.04 * (k[b] - 2), pos[b][1]]; }
      if (ws.holding && pos[ws.holding]) pos[ws.holding] = hand;
    }
    const isCont = id => /bucket|basket|bin/.test(S.objects[id].cls || "");
    const order = Object.keys(pos).filter(id => id in S.objects).sort((a, b) => (isCont(a) ? 0 : 1) - (isCont(b) ? 0 : 1));
    const placed = (S.worldState || {}).placed || {};
    let nCont = 0;
    for (const id of order) {
      const o = S.objects[id], [px, py] = P(pos[id][0], pos[id][1]);
      const side = (fp[o.cls] || fp.default || 0.08) / mPerPx;
      const col = COLORS[o.color] || "#888";
      const isContainer = /bucket|basket|bin/.test(o.cls || "");
      ctx.lineWidth = isContainer ? 3 : 1.5;
      ctx.strokeStyle = col;
      ctx.fillStyle = isContainer ? col + "22" : col;
      ctx.fillRect(px - side / 2, py - side / 2, side, side);
      ctx.strokeRect(px - side / 2, py - side / 2, side, side);
      if ((S.worldState || {}).holding === id) { ctx.strokeStyle = "#111"; ctx.setLineDash([3, 3]); ctx.strokeRect(px - side / 2 - 3, py - side / 2 - 3, side + 6, side + 6); ctx.setLineDash([]); }
      ctx.fillStyle = "#374151"; ctx.font = "11px sans-serif"; ctx.textAlign = "center";
      if (isContainer) ctx.fillText(id, px, nCont++ % 2 ? py + side / 2 + 13 : py - side / 2 - 5);
      else if (!placed[id]) ctx.fillText(id, px, py + side / 2 + 12);
      ctx.textAlign = "left";
    }
    const [rx, ry] = P(pelvis[0], pelvis[1]);
    ctx.fillStyle = "#1f2937"; ctx.beginPath(); ctx.arc(rx, ry, 9, 0, 2 * Math.PI); ctx.fill();
    const [hx, hy] = P(pelvis[0] + 0.15 * Math.cos(yaw), pelvis[1] + 0.15 * Math.sin(yaw));
    ctx.strokeStyle = "#1f2937"; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(hx, hy); ctx.stroke();
    ctx.fillStyle = "#374151"; ctx.fillText("robot", rx + 12, ry + 4);
  }

  // -------------------------------------------------------------------------------------------------- video
  function resetVideo() {
    const v = $("video"), img = $("live-img");
    v.pause(); v.removeAttribute("src"); v.hidden = true; $("video-select").textContent = ""; $("video-select").hidden = true;
    img.hidden = true; img.removeAttribute("src"); $("camera-select").hidden = true;
    $("video-wait").classList.add("hidden"); $("video-none").classList.remove("hidden");
  }
  function setupVideo(videos) {
    const sel = $("video-select"), v = $("video");
    if (!videos.length) return;
    $("video-none").classList.add("hidden");
    v.hidden = false; sel.hidden = videos.length < 2;
    sel.textContent = "";
    for (const it of videos) { const o = el("option", null, it.name); o.value = it.url; sel.appendChild(o); }
    v.src = videos[0].url;
    sel.onchange = () => { const t = v.currentTime; v.src = sel.value; v.currentTime = t; };
  }
  function seekTo(ev, onlyIfFollow) {
    if (!onlyIfFollow && window.ahSim3d) window.ahSim3d.seek(ev);   // a click: the 3D view jumps there too
    const v = $("video");
    if (v.hidden || ev.video_frame === null || ev.video_frame === undefined || !S.videoFps) return;
    if (onlyIfFollow && !$("video-follow").checked) return;
    v.currentTime = Math.max(ev.video_frame - 1, 0) / S.videoFps;
  }

  // ------------------------------------------------------------------------------------------- event handling
  // ------------------------------------------------------------------------------------------- approval mode
  // approval_request: the run (scripts/real/ui_run.py) waits before an execution step; the buttons answer through
  // POST /api/approval/<id>, the run then writes approval_result (which closes the card here).
  function renderApproval(ev) {
    S.approvals = S.approvals || {};
    const c = el("div", "approval");
    c.dataset.approvalId = ev.approval_id;  // the Plan panel's approval stage scrolls to this card
    c.appendChild(el("div", "approval-head", "Approval needed: " + ev.tool + "(" + Object.entries(ev.args || {}).map(([k, v]) => k + "=" + fmtValue(v)).join(", ") + ")"));
    if (ev.summary) c.appendChild(el("div", "small", ev.summary));
    const tbl = el("table", "approval-details");
    for (const [k, v] of Object.entries(ev.details || {})) {
      const tr = el("tr");
      tr.appendChild(el("th", null, k.replace(/_/g, " ")));
      tr.appendChild(el("td", null, typeof v === "string" ? v : JSON.stringify(v, null, 1)));
      tbl.appendChild(tr);
    }
    c.appendChild(tbl);
    const row = el("div", "approval-row");
    const note = el("input"); note.type = "text"; note.placeholder = "note for Claude (why, what instead)";
    const ok = el("button", "primary", "Approve"), no = el("button", "danger", "Reject");
    const status = el("span", "small muted", S.live ? "the robot waits for you" : "(recorded run)");
    async function answer(decision) {
      ok.disabled = no.disabled = true;
      status.textContent = "sending...";
      try {
        const r = await fetch("/api/approval/" + encodeURIComponent(ev.approval_id), { method: "POST",
          headers: { "Content-Type": "application/json", "X-AH-UI": "1" }, body: JSON.stringify({ decision, note: note.value || null }) });
        const b = await r.json();
        status.textContent = r.ok ? decision + " (waiting for the run)" : (b.error || "failed");
        if (!r.ok) ok.disabled = no.disabled = false;
      } catch (e) { status.textContent = "failed: " + e; ok.disabled = no.disabled = false; }
    }
    ok.onclick = () => answer("approved");
    no.onclick = () => answer("rejected");
    if (!S.live) ok.disabled = no.disabled = note.disabled = true;
    row.append(note, ok, no, status);
    c.appendChild(row);
    S.approvals[ev.approval_id] = { card: c, ok, no, note, status };
    addChat(c);
  }
  function decideApproval(ev) {
    const a = (S.approvals || {})[ev.approval_id];
    if (!a) { addChat(el("div", "bubble note", "approval " + ev.approval_id + ": " + ev.decision)); return; }
    a.ok.disabled = a.no.disabled = a.note.disabled = true;
    a.card.classList.add(ev.decision === "approved" ? "approved" : "rejected");
    a.status.textContent = ev.decision + " by " + ev.by + (ev.note ? ": " + ev.note : "") + (ev.wait_s !== null && ev.wait_s !== undefined ? " · waited " + Math.round(ev.wait_s) + " s" : "");
  }
  function showApprovalToggle(h) {
    const b = $("btn-approval");
    if (!h.real) { b.classList.add("hidden"); return; }
    b.classList.remove("hidden");
    b.textContent = "Approval: " + (h.real.approval ? "ON" : "OFF");
    b.classList.toggle("on", !!h.real.approval);
    b.onclick = async () => {
      const r = await fetch("/api/approval_mode", { method: "POST", headers: { "Content-Type": "application/json", "X-AH-UI": "1" },
        body: JSON.stringify({ on: !h.real.approval }) });
      if (r.ok) { h.real.approval = (await r.json()).approval; showApprovalToggle(h); }
    };
  }
  function showSimGateToggle(h) {  // opt-in advisory sim check for the next runs (POST /api/sim_gate_mode); never blocks
    const b = $("btn-simgate");
    if (!b) return;
    if (!h.real || h.real.dry_run) { b.classList.add("hidden"); return; }
    b.classList.remove("hidden");
    b.textContent = "Sim check: " + (h.real.sim_gate ? "ON" : "OFF");
    b.classList.toggle("on", !!h.real.sim_gate);
    b.onclick = async () => {
      const r = await fetch("/api/sim_gate_mode", { method: "POST", headers: { "Content-Type": "application/json", "X-AH-UI": "1" },
        body: JSON.stringify({ on: !h.real.sim_gate }) });
      if (r.ok) { h.real.sim_gate = (await r.json()).sim_gate; showSimGateToggle(h); }
    };
  }
  function showLlmPicker(h) {  // header LLM selector (POST /api/llm; Verify: POST /api/llm/verify)
    const box = $("llm-picker");
    if (!box || !h.llm || !h.real) { if (box) box.classList.add("hidden"); return; }
    box.classList.remove("hidden");
    const ps = $("llm-provider"), ms = $("llm-model"), other = $("llm-other"), out = $("llm-verify-out");
    const OTHER = "__other__";
    const cur = { provider: h.llm.provider, model: h.llm.model };
    if (document.activeElement === ps || document.activeElement === ms || document.activeElement === other) return;  // user is choosing
    ps.innerHTML = "";
    (h.llm.providers || [cur.provider]).forEach(p => { const o = document.createElement("option"); o.value = o.textContent = p; ps.appendChild(o); });
    ps.value = cur.provider;
    const fillModels = (prov, sel) => {
      ms.innerHTML = "";
      const list = ((h.llm.choices || {})[prov] || []).slice();
      if (sel && sel !== "(provider default)" && !list.includes(sel)) list.unshift(sel);
      list.forEach(m => { const o = document.createElement("option"); o.value = o.textContent = m; ms.appendChild(o); });
      const o = document.createElement("option"); o.value = OTHER; o.textContent = "Other..."; ms.appendChild(o);
      ms.value = list.includes(sel) ? sel : (list[0] || OTHER);
      other.classList.toggle("hidden", ms.value !== OTHER);
    };
    fillModels(cur.provider, cur.model);
    const busy = !!h.busy;
    [ps, ms, other].forEach(x => { x.disabled = busy; });
    box.title = busy ? "a run is going: change the model when it has finished" : box.title;
    const send = async () => {
      const model = ms.value === OTHER ? other.value.trim() : ms.value;
      if (!model) return;
      out.textContent = "saving...";
      const r = await fetch("/api/llm", { method: "POST", headers: { "Content-Type": "application/json", "X-AH-UI": "1" },
        body: JSON.stringify({ provider: ps.value, model }) });
      const body = await r.json();
      if (!r.ok) { out.textContent = body.error || ("failed (" + r.status + ")"); out.style.color = "#e03131"; return; }
      out.style.color = ""; out.textContent = "set: " + body.choice.model + " (next runs)";
      h.llm = body.llm; showModeSwitch(h);
    };
    ps.onchange = () => { fillModels(ps.value, null); if (ms.value !== OTHER) send(); };
    ms.onchange = () => { other.classList.toggle("hidden", ms.value !== OTHER); if (ms.value === OTHER) other.focus(); else send(); };
    other.onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); send(); other.blur(); } };
    $("llm-verify").onclick = async () => {
      out.style.color = ""; out.textContent = "asking the model...";
      const r = await fetch("/api/llm/verify", { method: "POST", headers: { "X-AH-UI": "1" } });
      const v = await r.json();
      if (!v.ok) { out.style.color = "#e03131"; out.textContent = "verify failed: " + (v.error || r.status); return; }
      const used = (v.answered_by || []).join(", ") || ("reply: " + v.reply);
      const want = v.configured || "(default)";
      const match = !v.configured || (v.answered_by || []).includes(v.configured);
      out.style.color = match ? "#2f9e44" : "#e03131";
      out.textContent = "answered by " + used + (match ? "" : " (configured " + want + ")");
    };
  }
  function showModeSwitch(h) {  // Dry run <-> Real robot (POST /api/mode); to the robot: the init checklist runs
    const li = $("llm-info");
    if (h.llm) {  // which LLM / account drives the agent; not signed in / a missing credential is shown in red
      const lg = h.llm.login;  // claude_cli: the CLI's login file (exists + mtime; never its contents)
      const login = lg ? (lg.signed_in ? " · CLI signed in (login " + (lg.mtime || "?") + ")" : " · CLI NOT signed in") : "";
      li.textContent = "LLM: " + h.llm.provider + " · " + (h.llm.model || "") + (h.llm.account ? " · " + h.llm.account : "")
        + login + (h.llm.error ? " · " + h.llm.error : "");
      li.title = "configs/llm.yaml; credentials: " + JSON.stringify(h.llm.credentials || {})
        + (lg ? "; login file: " + lg.credentials_file : "");
      li.style.color = h.llm.error || h.llm.ok === false ? "#e03131" : "";
      li.classList.remove("hidden");
    }
    const b = $("btn-mode"), ri = $("btn-reinit"), bu = $("btn-bringup"), ss = $("btn-softstop"), hm = $("btn-home");
    if (!h.real) { [b, ri, bu, ss, hm].forEach(x => x.classList.add("hidden")); return; }
    [b, ri, bu, ss, hm].forEach(x => x.classList.remove("hidden"));
    hm.disabled = !!h.busy || !!h.real.dry_run;  // Home moves the robot: real mode only, never during a run
    hm.onclick = async () => {  // no browser confirm: the run's one approval card in the chat is the confirmation
      const r = await fetch("/api/home", { method: "POST", headers: { "X-AH-UI": "1" } });
      const body = await r.json();
      if (!r.ok) { $("composer-error").textContent = body.error || ("home failed (" + r.status + ")"); return; }
      stats.runs.push(body.job); await beginRun();
    };
    bu.disabled = !!h.busy || !!h.real.dry_run;  // Init moves the robot: real mode only
    bu.title = h.real.dry_run ? "switch Mode to REAL ROBOT first" : bu.title;
    bu.onclick = async () => {
      if (!confirm("Init the robot?\n\nChecks first, then each of these asks for Approve in the chat:\n1. release Unitree built-in locomotion (the robot goes LIMP: it must hang on the gantry)\n2. start the SONIC controller (robot ramps to standing over 3 s)\n3. stand under the policy\n4. open both hands\n\nE-stop in hand?")) return;
      const r = await fetch("/api/bringup", { method: "POST", headers: { "X-AH-UI": "1" } });
      const body = await r.json();
      if (!r.ok) { $("composer-error").textContent = body.error || ("init failed (" + r.status + ")"); return; }
      stats.runs.push(body.job); await beginRun();
    };
    ss.onclick = async () => {  // no confirm: a stop must be one click
      const r = await fetch("/api/soft_stop", { method: "POST", headers: { "X-AH-UI": "1" } });
      const body = await r.json();
      $("composer-error").textContent = body.message || body.error || ("soft stop failed (" + r.status + ")");
    };
    b.textContent = "Mode: " + (h.real.dry_run ? "DRY RUN" : robotWord(S.run && S.run.robot_kind).toUpperCase());
    b.classList.toggle("real", !h.real.dry_run);
    b.disabled = ri.disabled = !!h.busy;
    b.onclick = async () => {
      const to = !h.real.dry_run;
      if (!to && !confirm("Switch to the " + robotWord(S.run && S.run.robot_kind).toUpperCase() + "? The read-only init checks run now (no motion; motion still needs approval).")) return;
      const r = await fetch("/api/mode", { method: "POST", headers: { "Content-Type": "application/json", "X-AH-UI": "1" }, body: JSON.stringify({ dry_run: to }) });
      const body = await r.json();
      if (!r.ok) { $("composer-error").textContent = body.error || ("switch failed (" + r.status + ")"); return; }
      h.real.dry_run = body.dry_run;
      const img = $("headcam-img"); img.src = "/real/camera.mjpg?t=" + Date.now();
      if (body.init && body.init.job) { stats.runs.push(body.init.job); await beginRun(); } else { refreshHarness(); }
    };
    ri.onclick = async () => {
      const r = await fetch("/api/init", { method: "POST", headers: { "X-AH-UI": "1" } });
      const body = await r.json();
      if (!r.ok) { $("composer-error").textContent = body.error || ("init failed (" + r.status + ")"); return; }
      stats.runs.push(body.job); await beginRun();
    };
  }
  function setupHeadCamera(cam) {  // the robot head camera, all the time (not only at perception steps)
    const p = $("headcam-panel");
    if (!cam) { p.classList.add("hidden"); return; }
    p.classList.remove("hidden");
    const img = $("headcam-img");
    if (!img.src) img.src = "/real/camera.mjpg";
    img.onerror = () => { setTimeout(() => { img.src = "/real/camera.mjpg?t=" + Date.now(); }, 2000); };
    const info = c => (c.stale ? "NO LIVE FRAME (" + (c.age_s == null ? "none yet" : "last " + Math.round(c.age_s) + " s ago") + ") · " : "")
      + (c.source || "") + (c.measured_fps ? " · " + c.measured_fps + " fps" : c.fps ? " · " + c.fps + " fps" : "") + (c.error ? " · " + c.error : "");
    $("headcam-info").textContent = info(cam);
    if (!S.camTimer) S.camTimer = setInterval(async () => {
      try { const r = await (await fetch("/api/run")).json(); if (r.head_camera) $("headcam-info").textContent = info(r.head_camera); } catch (e) { /* retry */ }
    }, 3000);
  }

  function setupSceneCamera(cam) {  // the sim's third-person camera (sim hosts profile only; ui/scene_camera.py)
    const p = $("scenecam-panel");
    if (!cam) { p.classList.add("hidden"); return; }
    p.classList.remove("hidden");
    const img = $("scenecam-img");
    if (!img.src) img.src = "/real/scene.mjpg";
    img.onerror = () => { setTimeout(() => { img.src = "/real/scene.mjpg?t=" + Date.now(); }, 2000); };
    const info = c => (c.stale ? "NO LIVE FRAME (" + (c.age_s == null ? "none yet" : "last " + Math.round(c.age_s) + " s ago") + ") · " : "")
      + (c.source || "") + (c.measured_fps ? " · " + c.measured_fps + " fps" : "") + (c.error ? " · " + c.error : "");
    $("scenecam-info").textContent = info(cam);
    if (!S.sceneTimer) S.sceneTimer = setInterval(async () => {
      try { const r = await (await fetch("/api/run")).json(); if (r.scene_camera) $("scenecam-info").textContent = info(r.scene_camera); } catch (e) { /* retry */ }
    }, 3000);
  }

  // the one-screen layout: body.dash (style.css), the Plan view moved into the grid, the header height as --hdr
  function applyLayout(on) {
    document.body.classList.toggle("dash", on);
    const wrap = $("plan-wrap"), main = document.querySelector("main");
    if (on && wrap.parentNode !== main) main.appendChild(wrap);
    if (!on && wrap.parentNode === main) main.parentNode.insertBefore(wrap, main);
    const b = $("btn-layout");
    if (b) b.textContent = "Layout: " + (on ? "one screen" : "page");
    const hdr = () => document.documentElement.style.setProperty("--hdr", $("top").offsetHeight + "px");
    hdr();
    if (!S.hdrObs && window.ResizeObserver) { S.hdrObs = new ResizeObserver(hdr); S.hdrObs.observe($("top")); }
    if (window.ahPlan) window.ahPlan.refresh();
    chatFollow.on = true; followChat();
  }
  function setupLayout(run) {
    const real = !!run.head_camera, b = $("btn-layout");
    if (!real) return;
    b.classList.remove("hidden");
    if (S.layoutSet) return;
    S.layoutSet = true;
    const param = new URLSearchParams(location.search).get("layout");
    applyLayout(dashboardOn(param, run.dashboard, !!run.scene_camera, real));
    b.onclick = () => applyLayout(!document.body.classList.contains("dash"));
  }

  // the newest perception call drawn on the live head camera: its boxes / points over the image for a few seconds
  // (the robot moves: they fade), and one line under it (what was located where, or why not)
  function showDetection(ev) {
    const line = $("headcam-det");
    if (!line || $("headcam-panel").classList.contains("hidden")) return;
    line.textContent = detectionLine(ev);
    line.classList.toggle("failed", ev.status === "failed");
    line.classList.remove("hidden");
    const m = (ev.media || []).find(x => (x.overlays || []).length);
    const cv = $("headcam-overlay"), cam = $("headcam-img");
    if (!m || !cv || !cam) return;
    const draw = (iw, ih) => {
      // the overlay covers the image element; the picture inside it is letterboxed (object-fit: contain)
      const W = cam.clientWidth, H = cam.clientHeight, s = Math.min(W / iw, H / ih), ox = (W - iw * s) / 2, oy = (H - ih * s) / 2;
      cv.width = W; cv.height = H; cv.style.width = W + "px"; cv.style.height = H + "px";
      cv.style.left = cam.offsetLeft + "px"; cv.style.top = cam.offsetTop + "px";
      const g = cv.getContext("2d");
      g.clearRect(0, 0, W, H);
      g.save(); g.translate(ox, oy);
      g.lineWidth = 3; g.font = "bold 14px sans-serif"; g.textBaseline = "bottom";
      for (const op of overlayOps(m, { mask: false }, s)) {
        g.strokeStyle = op.color; g.fillStyle = op.color;
        if (op.op === "rect") {
          g.strokeRect(op.x, op.y, op.w, op.h);
          const w = g.measureText(op.label).width + 8;
          g.fillStyle = "rgba(0,0,0,0.6)"; g.fillRect(op.x, Math.max(0, op.y - 18), w, 18);
          g.fillStyle = op.color; g.fillText(op.label, op.x + 4, Math.max(18, op.y) - 2);
        } else if (op.op === "dot") { g.beginPath(); g.arc(op.x, op.y, 5, 0, 2 * Math.PI); g.fill(); }
      }
      g.restore();
      cv.classList.remove("faded");
      clearTimeout(S.detFade); S.detFade = setTimeout(() => cv.classList.add("faded"), 8000);
    };
    if (m.width && m.height) draw(m.width, m.height);
    else { const im = new Image(); im.onload = () => draw(im.naturalWidth, im.naturalHeight); im.src = stageImageUrl(m); }
  }

  function handle(ev) {
    if (ev.seq <= S.lastSeq) return;
    S.lastSeq = ev.seq;
    S.tWall = ev.t_wall;
    stats.events++;
    if (window.ahSim3d) window.ahSim3d.follow(ev);
    else if (window.ahSim3dQueue !== null && (window.ahSim3dQueue = window.ahSim3dQueue || []).length < 50000) window.ahSim3dQueue.push(ev);  // sim3d.js may load later
    const card = ev.call_id ? S.cards[ev.call_id] : null;
    switch (ev.kind) {
      case "session_state": {
        setPill(ev.state);
        const m = /provider=([^\s,]+)/.exec(ev.detail || "");
        if (m) { S.provider = m[1]; showAgent(); }
        if (ev.state !== "running" && ev.state !== "paused") addChat(el("div", "bubble note", "session " + ev.state + (ev.detail ? " (" + ev.detail + ")" : "")));
        break;
      }
      case "approval_request": renderApproval(ev); break;
      case "approval_result": decideApproval(ev); break;
      case "user_message": addChat(el("div", "bubble user", ev.text)); break;
      case "agent_prompt": renderPrompt(ev); startThinking(ev); break;
      case "agent_text": {
        S.turn = Math.max(S.turn, ev.turn);
        S.turnText[ev.turn] = ev.text;
        if (ev.thinking) S.turnThinking[ev.turn] = ev.thinking;
        if (S.thinking && S.thinking.turn === ev.turn) stopThinking();
        answerHeader(ev);
        const b = el("div", "bubble agent");
        b.appendChild(el("div", "small muted", "Claude, turn " + ev.turn + ":"));
        b.appendChild(document.createTextNode(ev.text));
        addChat(b);
        break;
      }
      case "tool_call_start":
        S.turn = Math.max(S.turn, ev.turn);
        if (ev.model && ev.model !== S.model) { S.model = ev.model; showAgent(); }
        if (S.thinking && S.thinking.turn === ev.turn) stopThinking();
        answerHeader(ev);
        newCard(ev);
        break;
      case "skill_start": if (card) card.extra.push(ev); break;
      case "skill_result":
        if (card) {
          card.sr = ev; card.extra.push(ev);
          for (const st of closeRunningStages(card.stages || {}, ev)) addStage(card, st);
        }
        break;
      case "detector_status": { const c = addDetector(ev); if (card) { card.dets.appendChild(c); card.extra.push(ev); } break; }
      case "generation_status":
        if (card) {
          card.extra.push(ev);
          const how = (ev.mode ? ev.mode : "") + (ev.source ? " -> " + ev.source : "") + (ev.fallback ? " (bank fallback)" : "");
          card.progress.textContent = generationLine(ev) + (how ? " [" + how + "]" : "");
          card.progress.classList.remove("hidden");
          // the text DreamControl sampled from (wave6): the agent's motion_prompt or the catalogue text
          if (ev.stage !== "requested" && ev.text) card.dets.appendChild(chip("DreamControl text (" + (ev.prompt_source === "request" ? "from the agent" : "catalogue") + "): " + ev.text));
        }
        break;
      case "motion_progress":
        if (card) { card.progress.textContent = ev.source + " motion, frame " + ev.frame + "/" + ev.n_frames + (ev.phase ? " · " + ev.phase : ""); card.progress.classList.remove("hidden"); }
        break;
      case "skill_stage": { const c = stageCardFor(ev); addStage(c, ev); if (c.extra) c.extra.push(ev); break; }
      case "sensor_call": {
        if (ev.sensor_kind === "rgbd" || (ev.media || []).length) showDetection(ev);
        const n = renderSensorCall(ev);
        if (card && card.sensors) { card.sensors.appendChild(n); card.extra.push(ev); }
        else { const b = el("div", "bubble note sensor-bubble"); b.appendChild(n); addChat(b); }
        break;
      }
      case "perception_result": {
        if (!card) S.lastPerceiveSeq = ev.seq;
        S.objects = {};
        for (const o of ev.objects || []) S.objects[o.id] = { cls: o.class, color: o.color, xyz: o.xyz, frame: ev.frame, tWall: ev.t_wall };
        S.frame = ev.frame;
        const note = "perception skill: " + ev.n_objects + " objects · backend " + ev.backend + (ev.algorithm ? " (" + ev.algorithm + ")" : "");
        if (card) { card.extra.push(ev); card.dets.appendChild(chip(note)); }
        else addChat(el("div", "bubble note", note));
        break;
      }
      case "tool_call_result": {
        S.nCalls++;
        if (ev.status !== "ok") S.nFail++;
        const data = ev.data || {};
        if (data.state) S.worldState = data.state;
        else if ("holding" in data && "placed" in data) S.worldState = data;
        if (card) finishCard(card, ev);
        break;
      }
      case "video": if (ev.fps) S.videoFps = ev.fps; break;
      case "error": {
        if (S.thinking) stopThinking();
        const b = addChat(el("div", "bubble error", ev.code + ": " + ev.message + (ev.recoverable ? " (recoverable)" : "")));
        if (S.turnText[S.turn]) b.appendChild(el("div", "small", "agent text: " + S.turnText[S.turn]));
        S.nFail++;
        break;
      }
      case "task_complete": {
        stopThinking();
        interruptCards("the run ended (" + ev.status + ") while this call was running");
        S.perObject = ev.per_object || {};
        const ok = ev.success === true;
        const f = el("div", "final " + (ok ? "ok" : ev.success === false || ev.status === "stopped" || ev.status === "job_exited" ? "bad" : ""));
        f.appendChild(el("b", null, "Task " + ev.status + (ev.success === null || ev.success === undefined ? "" : ok ? ": success" : ": not successful")));
        if (ev.summary) f.appendChild(el("div", "summary", (ev.status === "done" || ev.status === "infeasible" ? "agent summary: " : "") + ev.summary));
        const m = ev.metrics || {};
        const keys = ["n_sorted", "n_cubes", "n_tool_calls", "n_failures", "turns", "wall_s"].filter(k => k in m);
        f.appendChild(el("div", "small muted", keys.map(k => k + " " + fmtValue(m[k])).join(" · ") + (ev.grasp_mode ? " · grasp: " + ev.grasp_mode : "")));
        addChat(f);
        break;
      }
      default: break;
    }
    if (window.ahPlan) window.ahPlan.onEvent(ev);  // static/plan.js: refetch the plan when it can have changed
    if (ev.video_frame !== null && ev.video_frame !== undefined) seekTo(ev, true);
    counters();
    renderVerdicts();
    drawScene();
  }

  // ------------------------------------------------------------------------------------------------ socket
  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const q = S.live ? "&state_from=" + S.stateNext : "&speed=" + S.speed;
    const ws = new WebSocket(proto + "://" + location.host + "/ws?resume_from=" + (S.lastSeq + 1) + q);
    S.ws = ws; S.userClosed = false;
    setConn(S.lastSeq >= 0 ? "resuming" : "connecting");
    ws.onopen = () => { S.retry = 0; setConn("live"); if (S.paused) ws.send(JSON.stringify({ cmd: "pause" })); };
    ws.onmessage = m => {
      if (ws !== S.ws) return;  // a socket of an earlier run
      const msg = JSON.parse(m.data);
      if (msg.type === "hello") S.connectT = nowServer();
      else if (msg.type === "event") {
        if (S.live) showLag(msg.event);
        handle(msg.event);
      } else if (msg.type === "state") {
        S.stateRows.push(...msg.rows); S.stateNext = msg.next; drawScene();
      } else if (msg.type === "end") {
        S.ended = true; setConn("done");
        if (window.ahPlan) window.ahPlan.refresh();
        if (S.live) setTimeout(afterLive, 500);
        if (S.harness) refreshHarness();
      }
    };
    ws.onclose = () => {
      if (ws !== S.ws) return;
      if (S.userClosed || S.ended) { if (!S.ended) setConn("offline"); return; }
      S.retry++;
      setConn("reconnecting");
      setTimeout(connect, Math.min(1000 * S.retry, 5000));
    };
  }
  function send(cmd) { if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(cmd)); }

  // ------------------------------------------------------------------------------------------------ live (M9)
  async function syncClock() {
    let best = null;
    for (let k = 0; k < 5; k++) {
      const t0 = Date.now() / 1000, r = await (await fetch("/api/time")).json(), t1 = Date.now() / 1000;
      if (!best || t1 - t0 < best.rtt) best = { rtt: t1 - t0, off: r.t - (t0 + t1) / 2 };
    }
    S.clockOffset = best.off;
  }
  function showLag(ev) {
    if (S.connectT === null || ev.t_wall < S.connectT) return;
    S.lagMs = Math.round(1000 * (nowServer() - ev.t_wall));
    stats.lags.push({ seq: ev.seq, kind: ev.kind, lag_ms: S.lagMs });
    $("lag-box").classList.remove("hidden"); $("c-lag").textContent = S.lagMs + " ms";
  }
  function setupLiveCameras(cams) {
    const sel = $("camera-select"), img = $("live-img");
    $("video-none").classList.add("hidden");
    if (!cams.length) { $("video-wait").classList.remove("hidden"); return false; }
    $("video-wait").classList.add("hidden");
    sel.textContent = "";
    for (const c of cams) { const o = el("option", null, c.name); o.value = c.url; sel.appendChild(o); }
    sel.hidden = cams.length < 2; img.hidden = false;
    img.src = cams[0].url + "?r=" + Date.now();
    sel.onchange = () => { img.src = sel.value + "?r=" + Date.now(); };
    img.onerror = () => { if (!S.ended) setTimeout(() => { img.src = sel.value + "?r=" + Date.now(); }, 1000); };
    return true;
  }
  async function waitForCameras(runId) {
    while (!S.ended && S.runId === runId) {
      const run = await (await fetch("/api/run")).json();
      if (run.run_id !== null && run.run_dir !== S.runDir) return;  // another run started
      if (run.cameras && run.cameras.length) { setupLiveCameras(run.cameras); return; }
      await new Promise(r => setTimeout(r, 1000));
    }
  }
  async function afterLive() {
    const runDir = S.runDir;
    for (let k = 0; k < 30; k++) {
      const run = await (await fetch("/api/run")).json();
      if (run.run_dir !== runDir) return;
      if (run.videos && run.videos.length) {
        $("live-img").hidden = true; $("live-img").removeAttribute("src"); $("camera-select").hidden = true;
        $("video-wait").classList.add("hidden");
        S.videoFps = run.video_fps; setupVideo(run.videos); return;
      }
      await new Promise(r => setTimeout(r, 2000));
    }
    $("live-img").hidden = true; $("video-wait").classList.add("hidden"); $("video-none").classList.remove("hidden");
  }

  function resetView() {
    Object.assign(S, { lastSeq: -1, ended: false, cards: {}, turnText: {}, turnThinking: {}, objects: {}, frame: null,
      worldState: { holding: null, placed: {} }, perObject: null, nCalls: 0, nFail: 0, turn: 0, tWall: 0, nDetectors: 0,
      stateRows: [], stateNext: 0, prompts: {}, connectT: null, lagMs: null, provider: null, model: null, lastPerceiveSeq: -1 });
    stopThinking();
    S.approvals = {};
    if (S.harness && S.harness.real && $("chat").childNodes.length) {  // real robot: one chat across commands
      $("chat").appendChild(el("div", "chat-sep", "new command"));
    } else $("chat").textContent = "";
    $("detector-chips").textContent = "";
    $("detector-chips").appendChild(el("span", "muted small", "none yet"));
    $("lag-box").classList.add("hidden");
    counters(); renderVerdicts(); drawScene();
  }

  function applyRun(run) {
    S.run = run; S.runId = run.run_id; S.runDir = run.run_dir;
    S.speed = run.config.replay.speed;
    S.videoFps = run.video_fps;
    S.skills = run.config.skills || {};
    $("run-id").textContent = run.run_id || (S.harness ? "no run yet" : "-");
    $("mode-badge").textContent = run.mode;
    S.live = run.mode === "live";
    $("mode-badge").classList.toggle("live", S.live);
    if (window.ahPlan) window.ahPlan.setRun(run.run_dir, S.live);
    setupHeadCamera(run.head_camera);
    setupSceneCamera(run.scene_camera);
    setupLayout(run);
  }

  async function startLive(run) {
    $("btn-play").classList.remove("hidden");
    for (const id of ["speed", "btn-restart"]) $(id).closest("label, button").classList.add("hidden");
    $("video-follow").closest("label").classList.add("hidden");
    $("btn-play").title = "hold / release the live event stream (nothing is lost)";
    if (run.problems && run.problems.length) addChat(el("div", "bubble error", "event file problems: " + run.problems.join("; ")));
    try { await syncClock(); } catch (e) { S.clockOffset = 0; }
    if (!setupLiveCameras(run.cameras || [])) waitForCameras(run.run_id);
    counters(); renderVerdicts(); drawScene();
    connect();
  }

  // ------------------------------------------------------------------------------------------- harness (chat page)
  function jobLine(h) {
    const j = h.job;
    if (!j) return "";
    const t = (j.t_end || nowServer()) - j.t_start;
    return (j.gpu === null || j.gpu === undefined ? (h.real ? (h.real.dry_run ? "dry run" : robotWord(S.run && S.run.robot_kind, true)) : "local") : "GPU " + j.gpu) + " · " + j.run_dir + " · " + j.state + (j.exit_code !== null && j.exit_code !== undefined ? " (exit " + j.exit_code + ")" : "") + " · " + Math.round(t) + " s";
  }
  function showHarness(h) {
    S.harness = h;
    $("composer").classList.remove("hidden");
    $("btn-start").disabled = h.busy;
    $("instruction").disabled = h.busy;
    $("layout").disabled = h.busy;
    $("btn-stop").classList.toggle("hidden", !h.busy);
    $("job-info").textContent = jobLine(h);
    for (const b of $("quick-actions").querySelectorAll("button")) b.disabled = h.busy;
    showApprovalToggle(h);
    showSimGateToggle(h);
    showModeSwitch(h);
    showLlmPicker(h);
  }
  async function refreshHarness() {
    try {
      const run = await (await fetch("/api/run")).json();
      if (run.harness) showHarness(run.harness);
    } catch (e) { /* server restarting: try again on the next tick */ }
  }
  function setupComposer(h) {
    const lay = $("layout");
    lay.textContent = "";
    for (const L of h.layouts) { const o = el("option", null, "layout " + L); o.value = L; if (L === h.default_layout) o.selected = true; lay.appendChild(o); }
    $("instruction").placeholder = h.example + "  (Enter = Start)";
    $("instruction").maxLength = h.max_instruction_chars;
    $("composer-note").textContent = "Claude (" + h.agent + ") gets this text as its task, then calls skills on " + h.task +
      " in Isaac on one of GPUs " + h.gpus.join(", ") + ".";
    if (h.real) {  // the real G1: a chat with the robot (one command per run; the history stays)
      lay.classList.add("hidden");
      $("chat-title").textContent = "Chat with the robot";
      $("chat-sub").textContent = "your commands, Claude's plan and reasoning, every sensor it reads and every step, in order";
      $("btn-start").textContent = "Send";
      $("composer-note").textContent = (h.real.dry_run ? "DRY RUN (no robot): " : robotWord(S.run && S.run.robot_kind, true).replace(/^./, c => c.toUpperCase()) + ": ") + "Claude plans from the head camera and the joint state; " +
        "each motion: perceive -> DreamControl -> checks" + (h.real.sim_gate ? " -> sim check (advisory)" : "") + " -> approval -> robot (" + h.real.execute + "). Approval mode pauses only before a motion goes to the robot.";
      const qa = $("quick-actions");
      qa.textContent = "";
      for (const a of h.real.actions || []) {  // fixed commands: same checks -> approval -> robot path
        const b = el("button", "quick", a.label); b.type = "button"; b.title = a.text;
        b.onclick = () => startAction(a);
        qa.appendChild(b);
      }
      qa.classList.toggle("hidden", !(h.real.actions || []).length);
    }
    $("composer").onsubmit = e => { e.preventDefault(); startRun(); };
    $("instruction").onkeydown = e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); startRun(); } };
    $("btn-stop").onclick = stopRun;
    setInterval(() => { if (S.harness && S.harness.busy) refreshHarness(); }, 2000);
  }
  async function startRun() {
    const text = $("instruction").value.trim() || "";
    $("composer-error").textContent = "";
    if (!text) { $("composer-error").textContent = "Type a task first."; return; }
    $("btn-start").disabled = true;
    const r = await fetch("/api/start", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ instruction: text, layout: Number($("layout").value) }) });
    const body = await r.json();
    if (!r.ok) {
      $("btn-start").disabled = false;
      let msg = body.error || ("start failed (" + r.status + ")");
      if (body.tried && body.tried.length) msg += ": " + body.tried.map(t => "GPU " + t.gpu + " exit " + t.exit_code + " " + (t.message || "")).join("; ");
      $("composer-error").textContent = msg;
      return;
    }
    stats.runs.push(body.job);
    await beginRun();
  }
  async function startAction(a) {
    $("composer-error").textContent = "";
    const r = await fetch("/api/action", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action: a.name }) });
    const body = await r.json();
    if (!r.ok) { $("composer-error").textContent = body.error || ("start failed (" + r.status + ")"); return; }
    stats.runs.push(body.job);
    await beginRun();
  }
  async function stopRun() {
    $("btn-stop").disabled = true;
    const r = await fetch("/api/stop", { method: "POST", headers: { "X-AH-UI": "1" } });
    const body = await r.json();
    $("btn-stop").disabled = false;
    if (!r.ok) addChat(el("div", "bubble error", body.error || "stop failed"));
    refreshHarness();
  }
  async function beginRun() {  // switch the page to the run the server just started (live mode)
    S.userClosed = true;
    if (S.ws) S.ws.close();
    S.ws = null;
    resetView(); resetVideo();
    const run = await (await fetch("/api/run")).json();
    applyRun(run);
    if (run.harness) showHarness(run.harness);
    $("instruction").value = "";
    await startLive(run);
  }

  async function start() {
    const run = await (await fetch("/api/run")).json();
    applyRun(run);
    const sp = $("speed");
    for (const v of run.config.replay.speeds) {
      const o = el("option", null, v === 0 ? "instant" : v + "x"); o.value = v;
      if (v === S.speed) o.selected = true;
      sp.appendChild(o);
    }
    sp.onchange = () => { S.speed = Number(sp.value); send({ cmd: "speed", value: S.speed }); };
    $("btn-play").onclick = () => {
      S.paused = !S.paused;
      send({ cmd: S.paused ? "pause" : "play" });
      $("btn-play").textContent = S.paused ? "play" : "pause";
    };
    if (run.harness) {
      setupComposer(run.harness);
      showHarness(run.harness);
      if (run.mode === "idle") {
        for (const id of ["speed", "btn-restart"]) $(id).closest("label, button").classList.add("hidden");
        $("btn-play").classList.add("hidden");
        setConn("idle"); counters(); renderVerdicts(); drawScene();
        addChat(el("div", "bubble note", run.harness.real ? "Type a command for the robot below (or press a quick action): Claude plans it from the head camera; with approval on, every step waits for you." : "Type a task below and press Start: a sort run starts in Isaac with Claude as the agent."));
        return;
      }
      await startLive(run);  // a page opened (or reloaded) during or after a run shows that run
      return;
    }
    if (S.live) { await startLive(run); return; }
    $("btn-restart").onclick = () => { S.userClosed = true; if (S.ws) S.ws.close(); resetView(); connect(); };
    if (run.problems && run.problems.length) addChat(el("div", "bubble error", "event file problems: " + run.problems.join("; ")));
    setupVideo(run.videos || []);
    if (run.has_state) S.stateRows = (await (await fetch("/api/state")).json()).rows;
    counters(); renderVerdicts(); drawScene();
    connect();
  }
  start();
})();

// Event scene of the 3D view (rebuilt from the UI event stream only, no robot I/O): the perceived objects and every
// movement's target, in robot_base (x forward, y left, z up from the soles, yaw-only, at request time). sim3d.js draws
// it; this file is pure data so node can test it (`node -e "require('./scene_view.js')"`).
//
// Events read (schemas/ui_events.py; the numbers come from taskloop.loop_events.LoopEvents):
//   perception_result  objects[].xyz                       -> an object at its point
//   sensor_call        values.point_rb / extents_m / confidence (request.phrase) -> its size and score
//   tool_call_start    args (walk dx_m / dy_m / dyaw_deg, explore move, dc_motion kind / object / hand)
//   skill_stage        approach / plan / refine start a movement; plan / generate numbers kind, hand, goal_rb,
//                      target_rb, walk_rb; generate summary "goal (x, y, z)" as fallback; verify numbers palm_rb +
//                      target_rb (fallback: summary "palm (x, y, z) vs target (x, y, z)"); execute status
//   tool_call_result   a call that failed before moving greys its movement
// Older runs (before these numbers existed) replay through the summary fallbacks.
(function () {
"use strict";

const SV_NUM = "(-?\\d+(?:\\.\\d+)?)";
const SV_TRIPLE = "\\(\\s*" + SV_NUM + "\\s*,\\s*" + SV_NUM + "\\s*,\\s*" + SV_NUM + "\\s*\\)";

// "palm (0.25, 0.10, 1.13) vs target ..." , "palm" -> [0.25, 0.1, 1.13]; null when absent
function parseTriple(text, label) {
  if (typeof text !== "string") return null;
  const m = new RegExp("\\b" + label + "\\s+" + SV_TRIPLE).exec(text);
  return m ? [+m[1], +m[2], +m[3]] : null;
}

function vec3(v) {
  return Array.isArray(v) && v.length === 3 && v.every(x => typeof x === "number" && isFinite(x)) ? v.slice() : null;
}

function newScene() { return { lastSeq: -1, objects: {}, moves: [], calls: {}, version: 0, nextId: 0 }; }

// explore move {kind, magnitude} -> [dx, dy, dyaw_deg] (null for postures); = LoopEvents.goal_numbers
function exploreWalk(mv) {
  if (!mv || typeof mv.magnitude !== "number") return null;
  const m = mv.magnitude;
  return { back: [-m, 0, 0], forward: [m, 0, 0], walk: [m, 0, 0], sidestep: [0, m, 0], turn: [0, 0, m] }[mv.kind] || null;
}

// the drawing category of a movement: reach | place | retract | walk | ik | posture
function moveCategory(kind, skill) {
  if (skill === "walk" || kind === "walk") return "walk";
  if (skill === "ik_correct" || kind === "ik") return "ik";
  if (kind === "reach" || kind === "place" || kind === "retract") return kind;
  if (kind === "explore") return "walk";
  return "posture";
}

function startMove(S, ev, call) {
  const a = (call && call.args) || {};
  const skill = (call && call.skill) || ev.skill;
  const kind = skill === "walk" ? "walk" : skill === "explore" ? "explore" : skill === "ik_correct" ? "ik" : a.kind || null;
  const mv = {
    id: S.nextId++, call_id: ev.call_id || null, seq: ev.seq, skill, kind, cat: moveCategory(kind, skill),
    hand: a.hand || null, object: a.object || null, target: null, walk: null, palm: null, verify_target: null,
    error_cm: null, verify_ok: null, status: "planned", phase: "new",
  };
  if (skill === "walk") mv.walk = vec3([+a.dx_m || 0, +a.dy_m || 0, +a.dyaw_deg || 0]);
  if (skill === "explore") mv.walk = exploreWalk(a.move);
  if (!mv.walk && mv.object && S.objects[mv.object]) mv.target = S.objects[mv.object].xyz.slice();  // until the plan says
  S.moves.push(mv);
  if (call) call.move = mv;
  return mv;
}

function applyGoal(mv, n, summary) {
  // an IK correction keeps its kind (its spec is the corrected reach's, kind "reach")
  if (n.kind && mv.kind !== "ik") { mv.kind = n.kind; mv.cat = moveCategory(n.kind, mv.skill); }
  if (n.hand) mv.hand = n.hand;
  const goal = vec3(n.goal_rb) || vec3(n.target_rb) || parseTriple(summary, "goal");
  if (goal) mv.target = goal;
  if (vec3(n.walk_rb)) mv.walk = vec3(n.walk_rb);
}

// One event into the scene; returns true when the drawing changed. A seq going backwards = the replay restarted.
function reduceEvent(S, ev, historyMax) {
  if (!ev || typeof ev !== "object") return false;
  if (typeof ev.seq === "number") {
    if (ev.seq < S.lastSeq) { Object.assign(S, newScene(), { version: S.version + 1 }); }
    else if (ev.seq === S.lastSeq) return false;
    S.lastSeq = ev.seq;
  }
  const call = ev.call_id ? S.calls[ev.call_id] : null;
  let changed = false;
  switch (ev.kind) {
    case "perception_result":
      for (const o of ev.objects || []) {
        const xyz = vec3(o.xyz);
        if (!xyz) continue;
        const id = o.id || o.class || "object";
        S.objects[id] = Object.assign(S.objects[id] || {}, { id, xyz, seq: ev.seq, frame: ev.frame || null });
        changed = true;
      }
      break;
    case "sensor_call": {
      const v = ev.values || {}, xyz = vec3(v.point_rb);
      if (ev.status === "failed" || !xyz) break;
      const id = (ev.request && ev.request.phrase) || "object";
      S.objects[id] = Object.assign(S.objects[id] || {}, { id, xyz, seq: ev.seq, extents: vec3(v.extents_m),
        confidence: typeof v.confidence === "number" ? v.confidence : null });
      changed = true;
      break;
    }
    case "tool_call_start":
      if (ev.call_id) S.calls[ev.call_id] = { skill: ev.skill, args: ev.args || {}, move: null };
      break;
    case "skill_stage": {
      const n = ev.numbers || {};
      let mv = call ? call.move : null;
      if (ev.stage === "approach" || ev.stage === "plan" || ev.stage === "refine") {
        if (ev.skill === "plan_graph") break;
        if (!mv || mv.phase !== "new") mv = startMove(S, ev, call || (S.calls[ev.call_id || "_"] = { skill: ev.skill, args: {}, move: null }));
        if (ev.stage === "refine") { mv.kind = "ik"; mv.cat = "ik"; }
        if (ev.stage === "plan") { applyGoal(mv, n, ev.summary); if (ev.status === "failed") mv.status = "refused"; }
        changed = true;
      } else if (ev.stage === "generate") {
        if (!mv) mv = startMove(S, ev, call);
        applyGoal(mv, n, ev.summary);
        if (ev.title === "IK correction") { mv.kind = "ik"; mv.cat = "ik"; }
        if (ev.status === "failed") mv.status = "refused";
        if (ev.status !== "running") mv.phase = "generated";
        changed = true;
      } else if (ev.stage === "execute" && mv) {
        mv.status = { ok: "done", failed: "stopped", skipped: "rejected" }[ev.status] || mv.status;
        if (ev.status !== "running") mv.phase = "executed";
        changed = ev.status !== "running";
      } else if (ev.stage === "verify") {
        if (!mv) mv = startMove(S, ev, call);
        mv.palm = vec3(n.palm_rb) || parseTriple(ev.summary, "palm");
        mv.verify_target = vec3(n.target_rb) || parseTriple(ev.summary, "target");
        if (n.hand) mv.hand = n.hand;
        mv.error_cm = typeof n.error_cm === "number" ? n.error_cm : null;
        mv.verify_ok = ev.status === "ok";
        mv.phase = "verified";
        changed = true;
      }
      break;
    }
    case "tool_call_result":
      if (call && call.move && call.move.status === "planned" && ev.status !== "ok") { call.move.status = "refused"; changed = true; }
      break;
    default:
      break;
  }
  if (S.moves.length > (historyMax || 40)) S.moves.splice(0, S.moves.length - (historyMax || 40));
  if (changed) S.version++;
  return changed;
}

const fmt3 = p => "(" + p.map(x => x.toFixed(2)).join(", ") + ")";

// one line per movement for the caption under the view
function describeMove(mv) {
  const what = mv.cat === "walk"
    ? (mv.skill === "explore" ? "explore" : "walk") + (mv.walk ? " dx " + mv.walk[0].toFixed(2) + " m, dy " + mv.walk[1].toFixed(2)
      + " m, turn " + Math.round(mv.walk[2]) + " deg" : "")
    : (mv.kind === "ik" ? "IK correction" : mv.kind || mv.skill || "motion") + (mv.hand ? " (" + mv.hand + " hand)" : "") + (mv.object ? " -> " + mv.object : "")
      + (mv.target ? " " + fmt3(mv.target) : mv.cat === "retract" || mv.cat === "posture" ? " (no target point)" : "");
  const st = mv.status === "planned" ? "" : " · " + mv.status;
  const ver = mv.palm ? " · verify: palm " + fmt3(mv.palm) + (mv.error_cm !== null ? ", " + mv.error_cm.toFixed(1) + " cm off" : "") : "";
  return what + st + ver;
}

// what the robot is facing after a walk: [x, y, yaw_rad] of the destination (robot_base of the walk request)
function walkDestination(w) { return [w[0], w[1], (w[2] * Math.PI) / 180]; }

const AHSceneView = { parseTriple, newScene, reduceEvent, describeMove, exploreWalk, moveCategory, walkDestination };
if (typeof module !== "undefined" && module.exports) module.exports = AHSceneView;
if (typeof window !== "undefined") window.AHSceneView = AHSceneView;
})();

// 3D simulation view (three.js), next to the chat: the G1 (meshes of the server's MuJoCo model), the table / buckets /
// cubes of the run's scene, animated from state.jsonl rows (body poses come from the server's forward kinematics,
// /api/sim3d/frames). Replay: follows the chat's events (or play / scrub); live: shows the newest row.
// Data contract: src/agentic_humanoids/ui/sim3d.py. Hooks for app.js: window.ahSim3d.follow(ev), .seek(ev).
// Event scene (configs/ui.yaml sim3d.scene_view): every event also goes through scene_view.js (AHSceneView), which keeps
// the perceived objects and every movement's target in robot_base; drawn here in the `overlay` group: objects (box /
// cylinder of their extents, a table slab under each, name + confidence label), per movement a target marker and an
// arrow from the hand (walk / explore: from the pelvis to the destination + heading), after verify the measured palm
// and the error vector palm -> target. The newest movement is highlighted, earlier ones faded; a legend explains it.
// Real runs: the rows are the MEASURED robot (real.measured_state: rt/lowstate q[29] + IMU, pelvis height from the feet,
// Inspire finger angles when the run read them; row `source` = "rt/lowstate"), labelled "measured" with their age.
// Before the first measured row the robot is the standing G1 at the robot_base origin (/api/sim3d `standing`), labelled
// as NOT the robot's pose. The hand model (Inspire on the real page, sim3d.hand_model) and any fallback note are shown.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = id => document.getElementById(id);
const SV = window.AHSceneView;   // static/scene_view.js (classic script, loaded before this module)
const V = {
  cfg: null, live: false, frames: [], next: 0, k: -1, bodies: [], objects: {}, playing: false, followChat: true,
  lastT: 0, pendingT: null, clockOffset: 0, lags: [], meshesLoaded: 0, meshesTotal: 0, fetching: false,
  dirty: true,   // redraw only when a pose, the camera, a mesh or the size changed (a slow GPU / software GL stays responsive)
  sv: SV ? SV.newScene() : null, svDirty: false, overlay: null, standing: null, labels: new Map(),
  notes: [], measuredCam: false, cam: null, ctl: null,
};
window.ahStats = window.ahStats || {};
window.ahStats.sim3d = { lags: [], rows: 0, row_bytes: null, frames_bytes: 0, mesh_bytes: 0, first_frame_ms: null };

// mesh wire format: ui.sim3d.encode_mesh
function decodeMesh(buf) {
  const dv = new DataView(buf);
  if (String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3)) !== "AHM1") throw new Error("bad mesh");
  const nv = dv.getUint32(4, true), nf = dv.getUint32(8, true), isz = dv.getUint32(12, true);
  const le = new Float32Array(buf.slice(16, 40));
  const q = new Uint16Array(buf, 40, nv * 3);
  const pos = new Float32Array(nv * 3);
  for (let i = 0; i < nv * 3; i++) pos[i] = le[i % 3] + (q[i] / 65535) * le[3 + (i % 3)];
  let o = 40 + 6 * nv; o += (4 - (o % 4)) % 4;
  const idx = isz === 2 ? new Uint16Array(buf, o, nf * 3) : new Uint32Array(buf, o, nf * 3);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setIndex(new THREE.BufferAttribute(idx.slice(), 1));
  g.computeVertexNormals();
  return g;
}

const setPose = (obj, p) => { obj.position.set(p[0], p[1], p[2]); obj.quaternion.set(p[4], p[5], p[6], p[3]); }; // wxyz -> xyzw

function primMesh(p) {
  let g;
  if (p.type === "box") g = new THREE.BoxGeometry(2 * p.size[0], 2 * p.size[1], 2 * p.size[2]);
  else if (p.type === "sphere") g = new THREE.SphereGeometry(p.size[0], 24, 16);
  else { g = new THREE.CylinderGeometry(p.size[0], p.size[0], 2 * p.size[1], 24); g.rotateX(Math.PI / 2); }
  const c = new THREE.Color(p.rgba[0], p.rgba[1], p.rgba[2]);
  const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: c, roughness: 0.7 }));
  setPose(m, [...p.pos, ...p.quat]);
  return m;
}

// ------------------------------------------------------------------------------------ event scene (scene_view.js)
const svc = () => (V.cfg && V.cfg.scene_view) || null;
const v3 = p => new THREE.Vector3(p[0], p[1], p[2]);

function mat(color, opacity, basic) {
  const o = { color: new THREE.Color(color), transparent: opacity < 1, opacity, depthWrite: opacity >= 1 };
  return basic ? new THREE.MeshBasicMaterial(o) : new THREE.MeshStandardMaterial(Object.assign(o, { roughness: 0.6 }));
}

function sphere(p, r, color, opacity) {
  const m = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 14), mat(color, opacity));
  m.position.copy(v3(p));
  return m;
}

// a solid arrow a -> b (cylinder shaft + cone head); null when shorter than 5 mm
function arrow(a, b, color, opacity, r) {
  const A = v3(a), d = v3(b).sub(A), len = d.length();
  if (len < 0.005) return null;
  const head = Math.min(0.07, 0.35 * len), g = new THREE.Group(), m = mat(color, opacity);
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(r, r, len - head, 10), m);
  shaft.position.y = (len - head) / 2;
  const cone = new THREE.Mesh(new THREE.ConeGeometry(2.6 * r, head, 14), m);
  cone.position.y = len - head / 2;
  g.add(shaft, cone);
  g.position.copy(A);
  g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
  return g;
}

// a text label (dark on white: light theme) that always faces the camera; textures cached by text
function label(text, p, opacity) {
  let tex = V.labels.get(text);
  if (!tex) {
    const c = document.createElement("canvas"), ctx = c.getContext("2d"), px = 40;
    ctx.font = px + "px sans-serif";
    c.width = Math.ceil(ctx.measureText(text).width) + 24; c.height = px + 18;
    ctx.fillStyle = "rgba(255,255,255,0.88)"; ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = "#d1d5db"; ctx.lineWidth = 2; ctx.strokeRect(1, 1, c.width - 2, c.height - 2);
    ctx.font = px + "px sans-serif"; ctx.fillStyle = "#111827"; ctx.textBaseline = "middle"; ctx.fillText(text, 12, c.height / 2 + 2);
    tex = new THREE.CanvasTexture(c); tex.userData = { aspect: c.width / c.height };
    V.labels.set(text, tex);
  }
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, opacity, depthTest: false }));
  const h = (svc() && svc().label_height_m) || 0.05;
  s.scale.set(h * tex.userData.aspect, h, 1);
  s.position.copy(v3(p));
  s.renderOrder = 10;
  s.userData.cachedMap = true;
  return s;
}

function clearOverlay() {
  for (const c of [...V.overlay.children]) {
    V.overlay.remove(c);
    c.traverse(o => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) o.material.dispose();   // label textures stay cached (V.labels)
    });
  }
}

// the overlay group is robot_base: identity without state rows; with rows, the shown frame's pelvis (x, y, yaw) on the floor
function placeOverlay(f) {
  if (!V.overlay) return;
  const i = V.standing && V.standing.idx ? V.standing.idx.pelvis : undefined;
  if (f && f.b && i !== undefined && f.b[i]) {
    const p = f.b[i], q = new THREE.Quaternion(p[4], p[5], p[6], p[3]);
    const fwd = new THREE.Vector3(1, 0, 0).applyQuaternion(q);
    V.overlay.position.set(p[0], p[1], 0);
    V.overlay.rotation.set(0, 0, Math.atan2(fwd.y, fwd.x));
  } else { V.overlay.position.set(0, 0, 0); V.overlay.rotation.set(0, 0, 0); }
  V.overlay.updateMatrixWorld(true);
  if (V.sv && V.sv.moves.length && V.frames.length) V.svDirty = true;   // arrows start at the hands of the shown frame
}

// hand / pelvis points in robot_base: the shown state row (body pose + palm offset) or the standing G1 / fallback
function anchors() {
  const st = V.standing || { anchors: {}, idx: {} }, out = Object.assign({}, st.anchors);
  const f = V.k >= 0 ? V.frames[V.k] : null, c = svc();
  if (f && f.b && c) {
    for (const key of ["pelvis", "left", "right"]) {
      const i = st.idx[key], p = i !== undefined ? f.b[i] : null;
      if (!p) continue;
      const w = new THREE.Vector3(p[0], p[1], p[2]);
      if (key !== "pelvis") w.add(v3(c.palm_offset_m).applyQuaternion(new THREE.Quaternion(p[4], p[5], p[6], p[3])));
      const l = V.overlay.worldToLocal(w);
      out[key] = [l.x, l.y, l.z];
    }
  }
  return out;
}

function drawObjects(c) {
  for (const id in V.sv.objects) {
    const o = V.sv.objects[id], e = o.extents || c.default_extents_m, [w, d, h] = e;
    const cyl = c.cylinder_words.some(k => id.toLowerCase().includes(k));
    let g;
    if (cyl) { g = new THREE.CylinderGeometry(Math.max(w, d) / 2, Math.max(w, d) / 2, h, 24); g.rotateX(Math.PI / 2); }
    else g = new THREE.BoxGeometry(d, w, h);
    const m = new THREE.Mesh(g, mat(c.colors.object, 0.85));
    m.position.copy(v3(o.xyz));
    V.overlay.add(m);
    const [D, W, T] = c.table_size_m, top = o.xyz[2] - h / 2;
    const slab = new THREE.Mesh(new THREE.BoxGeometry(D, W, T), mat(c.colors.table, 0.55));
    slab.position.set(o.xyz[0] - c.table_front_from_object_m + D / 2, o.xyz[1], top - T / 2);
    V.overlay.add(slab);
    V.overlay.add(label(id + (o.confidence !== null && o.confidence !== undefined ? " " + o.confidence.toFixed(2) : ""),
      [o.xyz[0], o.xyz[1], o.xyz[2] + h / 2 + 0.07], 1));
  }
}

function drawMove(mv, latest, c, an) {
  const op = latest ? 1 : c.history_opacity, r = c.marker_radius_m;
  const grey = mv.status === "refused" || mv.status === "rejected";
  const col = grey ? c.colors.failed : c.colors[mv.cat] || c.colors.retract;
  const add = o => { if (o) V.overlay.add(o); };
  const tag = latest ? (mv.status !== "planned" && mv.status !== "done" ? " (" + mv.status + ")" : "") : "";
  if (mv.cat === "walk" && mv.walk) {
    const p0 = an.pelvis || [0, 0, c.standing_pelvis_height_m], [x, y, yaw] = SV.walkDestination(mv.walk);
    const dst = [x, y, p0[2]];
    add(arrow(p0, dst, col, op, 0.008));
    add(arrow(dst, [x + 0.3 * Math.cos(yaw), y + 0.3 * Math.sin(yaw), p0[2]], col, op, 0.005));   // heading at the destination
    const disc = new THREE.Mesh(new THREE.CircleGeometry(0.12, 32), mat(col, 0.5 * op, true));
    disc.position.set(x, y, 0.004);
    add(disc);
    if (latest) add(label((mv.skill === "explore" ? "explore" : "walk") + tag, [x, y, p0[2] + 0.12], 1));
  }
  if (mv.target) {
    add(sphere(mv.target, r, col, op));
    const from = an[mv.hand] || an.right || an.pelvis;
    if (from) add(arrow(from, mv.target, col, op, 0.006));
    if (latest) add(label((mv.kind === "ik" ? "IK correction" : mv.kind || mv.skill) + (mv.hand ? " " + mv.hand : "") + " target" + tag, [mv.target[0], mv.target[1], mv.target[2] - 0.12], 1));
  }
  if (mv.palm) {
    add(sphere(mv.palm, 0.8 * r, c.colors.palm, op));
    if (mv.verify_target) {
      add(arrow(mv.palm, mv.verify_target, c.colors.error, op, 0.005));
      const t = new THREE.Mesh(new THREE.SphereGeometry(0.6 * r, 12, 8), new THREE.MeshBasicMaterial({ color: c.colors.error, wireframe: true, transparent: op < 1, opacity: op }));
      t.position.copy(v3(mv.verify_target));
      add(t);
      if (latest && mv.error_cm !== null) {
        const mid = mv.palm.map((p, i) => p + 0.3 * (mv.verify_target[i] - p));   // nearer the palm: clear of the object label
        add(label("error " + mv.error_cm.toFixed(1) + " cm", [mid[0], mid[1] - 0.1, mid[2]], 1));
      }
    }
    if (latest) add(label("palm (measured)", [mv.palm[0], mv.palm[1], mv.palm[2] + 0.06], 1));
  }
}

function rebuildOverlay() {
  V.svDirty = false;
  const c = svc();
  if (!V.overlay || !V.sv || !c) return;
  clearOverlay();
  if (!c.enabled) return;
  drawObjects(c);
  const an = anchors();
  V.sv.moves.forEach((mv, i) => drawMove(mv, i === V.sv.moves.length - 1, c, an));
  const cap = $("sim3d-scene");
  if (cap) {
    const objs = Object.values(V.sv.objects).map(o => o.id + " (" + o.xyz.map(x => x.toFixed(2)).join(", ") + ")");
    const lines = V.sv.moves.slice(-3).reverse().map((m, i) => (i === 0 ? "latest: " : "earlier: ") + SV.describeMove(m));
    cap.textContent = (objs.length ? "perceived: " + objs.join("; ") : "no perception yet") + (lines.length ? "\n" + lines.join("\n") : "");
  }
  V.dirty = true;
}

function buildLegend(box, c) {
  const items = [["object", "perceived object"], ["table", "table (approx.)"], ["reach", "reach target"], ["place", "place target"],
    ["retract", "retract / lift"], ["walk", "walk / explore"], ["ik", "IK correction"], ["palm", "measured palm"],
    ["error", "error palm -> target"], ["failed", "refused / rejected"]];
  const d = document.createElement("div");
  d.id = "sim3d-legend";
  for (const [k, t] of items) {
    const s = document.createElement("span"), dot = document.createElement("i");
    dot.style.background = c.colors[k] || "#999";
    s.append(dot, document.createTextNode(t));
    d.appendChild(s);
  }
  const n = document.createElement("span"); n.className = "muted"; n.textContent = "faded = earlier; robot_base, approx.";
  d.appendChild(n);
  box.appendChild(d);
}

async function serverClock() {
  try {
    const t0 = Date.now() / 1000, r = await (await fetch("/api/time")).json(), t1 = Date.now() / 1000;
    V.clockOffset = r.t - (t0 + t1) / 2;
  } catch (e) { V.clockOffset = 0; }
}

function setStatus(t) { $("sim3d-status").textContent = t; }

const isMeasured = f => !!(f && f.src && String(f.src).startsWith("rt/lowstate"));

// the status line: fixed notes (scene, hand model) + what the robot pose is (measured rows / sim rows / standing)
function refreshStatus() {
  const n = V.frames.length, last = n ? V.frames[n - 1] : null;
  let robot;
  if (isMeasured(last)) robot = "robot: MEASURED pose (rt/lowstate joints + IMU), " + n + " rows";
  else if (n) robot = n + " state rows" + (window.ahStats.sim3d.row_bytes ? ", " + Math.round(window.ahStats.sim3d.row_bytes) + " B each" : "");
  else if (V.standing && V.standing.b) robot = "robot: standing G1 at the robot_base origin (no measured rows yet; NOT the robot's pose)";
  else robot = "no state rows (state.jsonl) yet";
  setStatus([...V.notes, robot].join(" · "));
}

// the closer camera of the event scene, once, for a real run's measured rows (sim rows keep the run-video camera)
function measuredCamera() {
  const c = svc();
  if (V.measuredCam || !V.cam || !c || !c.camera_eye_m) return;
  V.measuredCam = true;
  V.cam.position.set(...c.camera_eye_m); V.ctl.target.set(...c.camera_target_m); V.ctl.update();
}

function show(k) {
  if (!V.frames.length) return;
  k = Math.max(0, Math.min(V.frames.length - 1, k));
  V.k = k; V.dirty = true;
  const f = V.frames[k];
  if (f.b) for (let i = 0; i < V.bodies.length && i < f.b.length; i++) setPose(V.bodies[i], f.b[i]);
  for (const id in f.o) if (V.objects[id]) setPose(V.objects[id], f.o[id]);
  placeOverlay(f);
  $("sim3d-slider").max = V.frames.length - 1;
  $("sim3d-slider").value = k;
  timeText();
}

// the line under the view: sim time of the shown row, or for a measured row how old it is and where the fingers came from
function timeText() {
  const k = V.k, f = V.frames[k];
  if (!f) return;
  if (isMeasured(f)) {
    const age = f.tw ? Date.now() / 1000 + V.clockOffset - f.tw : null;
    $("sim3d-time").textContent = "measured " + (age === null ? "" : Math.max(0, age).toFixed(1) + " s ago") + " · row " + (k + 1) + "/" + V.frames.length
      + (f.hs ? " · fingers: " + f.hs : "");
  } else $("sim3d-time").textContent = "t = " + (f.t === null ? "-" : f.t.toFixed(2)) + " s · row " + (k + 1) + "/" + V.frames.length
    + (f.a ? " · holding " + f.a : "");
}

function indexAt(key, value) {      // last frame with frame[key] <= value
  let lo = 0, hi = V.frames.length - 1, ans = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1, v = V.frames[mid][key];
    if (v !== null && v !== undefined && v <= value) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans;
}

// Frames from V.next on. One request at a time: a slow page must not ask twice for the same rows (the live poll timer
// keeps firing while a fetch is in flight), and only the next contiguous row is kept.
async function fetchFrames() {
  if (V.fetching) return 0;
  V.fetching = true;
  try { return await fetchFramesOnce(); } finally { V.fetching = false; }
}

async function fetchFramesOnce() {
  const r = await fetch("/api/sim3d/frames?start=" + V.next);
  if (!r.ok) return 0;
  const txt = await r.text();
  const d = JSON.parse(txt);
  const now = Date.now() / 1000 + V.clockOffset;
  window.ahStats.sim3d.frames_bytes += txt.length;
  if (d.n_rows < V.next) { V.frames = []; V.next = 0; V.k = -1; return 0; }   // state.jsonl rewritten (a rerun): start over
  let added = 0;
  for (const f of d.frames) {
    if (f.k !== V.frames.length) continue;
    V.frames.push(f); added++;
    if (V.live && V.historyDone && f.tw) {  // the rows read at start are history, not latency samples
      // lag_ms: row written -> page has it; server_ms: row written -> server sent it (file poll + FK)
      const lag = Math.round((now - f.tw) * 1000), srv = d.t_send ? Math.round((d.t_send - f.tw) * 1000) : null;
      V.lags.push(lag); window.ahStats.sim3d.lags.push({ k: f.k, lag_ms: lag, server_ms: srv });
    }
  }
  if (d.frames.length && window.ahStats.sim3d.first_frame_ms === null) window.ahStats.sim3d.first_frame_ms = Math.round(performance.now());
  V.next = V.frames.length;
  window.ahStats.sim3d.rows = V.frames.length;
  return added;
}

async function init() {
  let info = null;
  for (let i = 0; i < 600 && !info; i++) {   // harness idle: no run yet (404); wait for one
    const r = await fetch("/api/sim3d").catch(() => null);
    if (r && r.ok) info = await r.json(); else await new Promise(res => setTimeout(res, 2000));
  }
  if (!info) { setStatus("no run"); return; }
  V.cfg = info.config;
  window.ahStats.sim3d.row_bytes = info.row_bytes;
  const run = await (await fetch("/api/run")).json();
  V.live = run.mode === "live";
  await serverClock();

  const box = $("sim3d-view");
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  renderer.setSize(box.clientWidth, box.clientHeight);
  box.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf3f4f6);
  const cam = new THREE.PerspectiveCamera(45, box.clientWidth / box.clientHeight, 0.02, 50);
  cam.up.set(0, 0, 1);
  cam.position.set(...V.cfg.camera_eye_m);
  const ctl = new OrbitControls(cam, renderer.domElement);
  ctl.target.set(...V.cfg.camera_target_m); ctl.update();
  V.cam = cam; V.ctl = ctl;
  ctl.addEventListener("change", () => { V.dirty = true; });
  scene.add(new THREE.HemisphereLight(0xffffff, 0x888899, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(2, -3, 5); scene.add(sun);
  const grid = new THREE.GridHelper(8, 32, 0xbbbbbb, 0xdddddd); grid.rotateX(Math.PI / 2); scene.add(grid);
  scene.add(new THREE.AxesHelper(0.3));
  V.standing = info.standing || null;
  V.overlay = new THREE.Group(); scene.add(V.overlay);
  if (svc() && svc().enabled) buildLegend(box, svc());
  V.svDirty = true;

  const notes = [];
  if (info.scene) {
    for (const p of info.scene.prims) { const m = primMesh(p); scene.add(m); V.objects[p.name] = m; }
    notes.push("scene: " + info.scene.source);
  } else notes.push("no scene for this run");
  if (info.robot && info.robot.bodies) {
    notes.push("hands: " + (info.robot.hand_model === "inspire" ? "Inspire RH56DFTP" : "Dex3 (SONIC stock G1)"));
    if (info.robot.note) notes.push(info.robot.note);
    V.bodies = info.robot.bodies.map(() => { const g = new THREE.Group(); scene.add(g); return g; });
    const byMesh = {};
    for (const g of info.robot.geoms) (byMesh[g.mesh] = byMesh[g.mesh] || []).push(g);
    V.meshesTotal = Object.keys(byMesh).length;
    const loads = Object.keys(byMesh).map(async id => {
      const buf = await (await fetch("/api/sim3d/mesh/" + id)).arrayBuffer();
      window.ahStats.sim3d.mesh_bytes += buf.byteLength;
      const geo = decodeMesh(buf);
      for (const g of byMesh[id]) {
        const c = g.rgba[0] + g.rgba[1] + g.rgba[2] < 0.3 ? new THREE.Color(0.18, 0.18, 0.2) : new THREE.Color(g.rgba[0], g.rgba[1], g.rgba[2]);
        const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: c, roughness: 0.55, metalness: 0.1 }));
        setPose(m, [...g.pos, ...g.quat]);
        V.bodies[g.body].add(m);
      }
      V.meshesLoaded++; V.dirty = true;
    });
    Promise.all(loads).then(() => { window.ahStats.sim3d.meshes_ready_ms = Math.round(performance.now()); });
  } else notes.push("robot not drawn: " + ((info.robot && info.robot.error) || "no model"));

  while ((await fetchFrames()) > 0 && V.next < info.n_rows) { /* history */ }
  V.historyDone = true;
  if (!V.frames.length && V.standing && V.standing.b) {   // real run before its first measured row: the standing G1
    for (let i = 0; i < V.bodies.length && i < V.standing.b.length; i++) setPose(V.bodies[i], V.standing.b[i]);
    measuredCamera();
  } else if (isMeasured(V.frames[V.frames.length - 1])) measuredCamera();
  V.notes = notes;
  refreshStatus();
  // live: the newest row; replay: where the chat is (its events may have arrived before the rows did)
  show(V.live ? V.frames.length - 1 : V.pendingT !== null ? indexAt("t", V.pendingT) : 0);

  $("sim3d-slider").oninput = e => { V.followChat = false; $("sim3d-follow").checked = false; V.playing = false; $("sim3d-play").textContent = "play"; show(+e.target.value); };
  $("sim3d-follow").onchange = e => { V.followChat = e.target.checked; if (V.followChat && V.live) show(V.frames.length - 1); };
  $("sim3d-follow").checked = V.followChat;
  $("sim3d-play").onclick = () => {
    V.playing = !V.playing; $("sim3d-play").textContent = V.playing ? "pause" : "play";
    if (V.playing) { V.followChat = false; $("sim3d-follow").checked = false; if (V.k >= V.frames.length - 1) show(0); V.lastT = performance.now(); }
  };
  if (V.live) setInterval(async () => {
    const before = V.frames.length, n = await fetchFrames().catch(() => 0);
    if (n && isMeasured(V.frames[V.frames.length - 1])) measuredCamera();
    if (n && V.followChat) show(V.frames.length - 1);
    else if (V.k >= 0 && isMeasured(V.frames[V.k])) timeText();   // keeps "measured N s ago" current (no redraw)
    if (V.frames.length !== before) refreshStatus();
    if (V.lags.length) $("sim3d-lag").textContent = "lag " + V.lags[V.lags.length - 1] + " ms";
  }, 1000 * V.cfg.poll_s);

  new ResizeObserver(() => {
    renderer.setSize(box.clientWidth, box.clientHeight); cam.aspect = box.clientWidth / box.clientHeight; cam.updateProjectionMatrix(); V.dirty = true;
  }).observe(box);
  (function loop(now) {
    if (V.playing && V.frames.length) {   // play at sim time: advance to the row at t + elapsed
      const f = V.frames[V.k], dt = (now - V.lastT) / 1000;
      if (f && f.t !== null) {
        const k2 = indexAt("t", f.t + dt);
        if (k2 !== V.k) { show(k2); V.lastT = now; }
        if (V.k >= V.frames.length - 1) { V.playing = false; $("sim3d-play").textContent = "play"; }
      }
    }
    if (V.svDirty) rebuildOverlay();
    if (V.dirty) { V.dirty = false; renderer.render(scene, cam); window.ahStats.sim3d.renders = (window.ahStats.sim3d.renders || 0) + 1; }
    requestAnimationFrame(loop);
  })(performance.now());
}

window.ahSim3d = {
  // every event the chat handles: the view follows its sim time (replay; live follows the newest row)
  follow(ev) {
    // the event scene takes every event, live or replay (perception, movement targets, verify)
    if (V.sv && SV.reduceEvent(V.sv, ev, svc() ? svc().history_max : 40)) { V.svDirty = true; V.dirty = true; }
    if (V.live || !V.followChat || ev.t_sim === null || ev.t_sim === undefined) return;
    V.pendingT = ev.t_sim;
    if (V.historyDone && V.frames.length) show(indexAt("t", ev.t_sim));
  },
  // a card / stage click: jump there (sim time, else the video frame)
  seek(ev) {
    if (!V.frames.length) return;
    V.followChat = false; $("sim3d-follow").checked = false;
    if (ev.t_sim !== null && ev.t_sim !== undefined) show(indexAt("t", ev.t_sim));
    else if (ev.video_frame !== null && ev.video_frame !== undefined) show(indexAt("vf", ev.video_frame));
  },
  state: () => ({ k: V.k, rows: V.frames.length, live: V.live, bodies: V.bodies.length, meshes: V.meshesLoaded + "/" + V.meshesTotal,
    objects: V.sv ? Object.keys(V.sv.objects).length : 0, moves: V.sv ? V.sv.moves.length : 0 }),
};
// events app.js handled before this module loaded (three.js comes from a CDN: it can be late)
for (const ev of window.ahSim3dQueue || []) window.ahSim3d.follow(ev);
window.ahSim3dQueue = null;
init().catch(e => setStatus("3D view error: " + e.message));

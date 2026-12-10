// 3D simulation view (three.js), next to the chat: the G1 (meshes of the server's MuJoCo model), the table / buckets /
// cubes of the run's scene, animated from state.jsonl rows (body poses come from the server's forward kinematics,
// /api/sim3d/frames). Replay: follows the chat's events (or play / scrub); live: shows the newest row.
// Data contract: src/agentic_humanoids/ui/sim3d.py. Hooks for app.js: window.ahSim3d.follow(ev), .seek(ev).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = id => document.getElementById(id);
const V = {
  cfg: null, live: false, frames: [], next: 0, k: -1, bodies: [], objects: {}, playing: false, followChat: true,
  lastT: 0, pendingT: null, clockOffset: 0, lags: [], meshesLoaded: 0, meshesTotal: 0, fetching: false,
  dirty: true,   // redraw only when a pose, the camera, a mesh or the size changed (a slow GPU / software GL stays responsive)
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

async function serverClock() {
  try {
    const t0 = Date.now() / 1000, r = await (await fetch("/api/time")).json(), t1 = Date.now() / 1000;
    V.clockOffset = r.t - (t0 + t1) / 2;
  } catch (e) { V.clockOffset = 0; }
}

function setStatus(t) { $("sim3d-status").textContent = t; }

function show(k) {
  if (!V.frames.length) return;
  k = Math.max(0, Math.min(V.frames.length - 1, k));
  V.k = k; V.dirty = true;
  const f = V.frames[k];
  if (f.b) for (let i = 0; i < V.bodies.length && i < f.b.length; i++) setPose(V.bodies[i], f.b[i]);
  for (const id in f.o) if (V.objects[id]) setPose(V.objects[id], f.o[id]);
  $("sim3d-slider").max = V.frames.length - 1;
  $("sim3d-slider").value = k;
  $("sim3d-time").textContent = "t = " + (f.t === null ? "-" : f.t.toFixed(2)) + " s · row " + (k + 1) + "/" + V.frames.length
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
  ctl.addEventListener("change", () => { V.dirty = true; });
  scene.add(new THREE.HemisphereLight(0xffffff, 0x888899, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(2, -3, 5); scene.add(sun);
  const grid = new THREE.GridHelper(8, 32, 0xbbbbbb, 0xdddddd); grid.rotateX(Math.PI / 2); scene.add(grid);
  scene.add(new THREE.AxesHelper(0.3));

  const notes = [];
  if (info.scene) {
    for (const p of info.scene.prims) { const m = primMesh(p); scene.add(m); V.objects[p.name] = m; }
    notes.push("scene: " + info.scene.source);
  } else notes.push("no scene for this run");
  if (info.robot && info.robot.bodies) {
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
  if (!V.frames.length) notes.push("no state rows (state.jsonl) yet");
  else notes.push(V.frames.length + " state rows" + (info.row_bytes ? ", " + Math.round(info.row_bytes) + " B each" : ""));
  setStatus(notes.join(" · "));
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
    const n = await fetchFrames().catch(() => 0);
    if (n && V.followChat) show(V.frames.length - 1);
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
    if (V.dirty) { V.dirty = false; renderer.render(scene, cam); window.ahStats.sim3d.renders = (window.ahStats.sim3d.renders || 0) + 1; }
    requestAnimationFrame(loop);
  })(performance.now());
}

window.ahSim3d = {
  // every event the chat handles: the view follows its sim time (replay; live follows the newest row)
  follow(ev) {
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
  state: () => ({ k: V.k, rows: V.frames.length, live: V.live, bodies: V.bodies.length, meshes: V.meshesLoaded + "/" + V.meshesTotal }),
};
init().catch(e => setStatus("3D view error: " + e.message));

"""Contact check (CPU): who pushes the button cap in the recorded Isaac run, and why the MuJoCo replay looks short.

Read-only analysis of one recorded API-2 press (``telemetry.npz`` + ``result.json``); writes
``<out>/analysis.json`` and prints a compact summary. Nothing in the pipeline imports this file.

Evidence it computes:
  1. button travel / spring force time series around the press;
  2. hand geometry in the ``right_wrist_yaw_link`` frame: SONIC's Isaac asset hand (``main.urdf`` Dex3 palm + fixed
     fingers; visual and collision use the same STL) vs the MuJoCo render model's hand (``g1_29dof_rev_1_0.xml``:
     ``right_rubber_hand.STL``), per-link front-most point along the fingers (+x);
  3. per step, for every robot body (MuJoCo FK of the recorded ``q``/root, Isaac wrist pose for the Dex3 hand): how far
     past the cap's rest face its geometry reaches inside the cap's footprint (the body that pushes the cap must reach
     ``travel``), plus the detector's distance inputs (body origins + ``PRESS_TIP_LOCAL`` marker);
  4. MuJoCo-FK vs Isaac wrist position (is the replay kinematically the same robot pose?).

Run (sonic env, CPU, ~1 min):
  .envs/sonic/bin/python scripts/demo_e2e/contact_check_analyze.py \
      --step-dir runs/demo/e2e/20261123T193008Z/attempt0_seed0/step0_press_button --out runs/demo/contact_check

Example output (last line):
  CONTACT_CHECK pusher=right_wrist_yaw_link(dex3) dex3_depth_mm=10.0 rubber_hand_gap_mm=-... json=runs/demo/contact_check/analysis.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))
ASSETS = REPO / "submodules/GR00T-WholeBodyControl/gear_sonic/data/assets/robot_description"
URDF = ASSETS / "urdf/g1/main.urdf"
MJCF = ASSETS / "mjcf/g1_29dof_rev_1_0.xml"
MESHES = ASSETS / "meshes/g1"


def quat_mat(q: np.ndarray) -> np.ndarray:
    """wxyz quaternion -> 3x3 rotation.

    Example:
        >>> quat_mat(np.array([1.0, 0, 0, 0])).tolist()[0]
        [1.0, 0.0, 0.0]
    """
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def dex3_links(side: str = "right") -> dict[str, np.ndarray]:
    """Per-link vertices (wrist_yaw frame) of the Isaac asset's merged hand from ``main.urdf`` (fixed joints, rpy = 0).

    Example:
        >>> sorted(dex3_links())[:2]          # doctest: +SKIP
        ['right_hand_index_0_link', 'right_hand_index_1_link']
    """
    import trimesh

    root = ET.parse(URDF).getroot()
    parent = {j.find("child").get("link"): (j.find("parent").get("link"), j.find("origin")) for j in root.findall("joint")}
    wrist = f"{side}_wrist_yaw_link"
    out = {}
    for link in root.findall("link"):
        name = link.get("name")
        if not (name == wrist or (name.startswith(f"{side}_hand_"))):
            continue
        off, cur = np.zeros(3), name
        while cur != wrist:
            p, o = parent[cur]
            assert o.get("rpy", "0 0 0").split() == ["0", "0", "0"], "hand joints are pure translations"
            off, cur = off + np.array([float(v) for v in o.get("xyz").split()]), p
        col = link.find("collision/geometry/mesh")
        mesh = trimesh.load(str(MESHES / col.get("filename").split("/")[-1]), force="mesh")
        out[name] = np.asarray(mesh.vertices, float) + off
    return out


def rubber_hand(side: str = "right") -> np.ndarray:
    """Vertices (wrist_yaw frame) of the MuJoCo render model's hand geom (``<side>_rubber_hand.STL`` at pos 0.0415,±0.003,0).

    Example:
        >>> rubber_hand().shape[1]          # doctest: +SKIP
        3
    """
    import trimesh

    root = ET.parse(MJCF).getroot()
    body = [b for b in root.iter("body") if b.get("name") == f"{side}_wrist_yaw_link"][0]
    g = [g for g in body.findall("geom") if g.get("mesh") == f"{side}_rubber_hand"][0]
    assert g.get("quat", "1 0 0 0").split() == ["1", "0", "0", "0"]
    mesh = trimesh.load(str(MESHES / f"{side}_rubber_hand.STL"), force="mesh")
    return np.asarray(mesh.vertices, float) + np.array([float(v) for v in g.get("pos").split()])


def cap_stats(pts_w: np.ndarray, face: np.ndarray, d: np.ndarray, radius: float) -> dict:
    """Depth of points past the cap's rest face along the press axis, restricted to the cap footprint.

    Returns ``depth_in_footprint_m`` (max depth of points within ``radius`` of the axis; -inf if none), ``front_depth_m``
    (max depth of all points), ``min_dist_to_face_centre_m``.

    Example:
        >>> s = cap_stats(np.array([[0.01, 0.0, 0.0], [0.05, 0.2, 0.0]]), np.zeros(3), np.array([1.0, 0, 0]), 0.04)
        >>> round(s["depth_in_footprint_m"], 3), round(s["front_depth_m"], 3)
        (0.01, 0.05)
    """
    rel = pts_w - face
    depth = rel @ d
    rad = np.linalg.norm(rel - depth[:, None] * d, axis=1)
    inside = rad <= radius
    return {"depth_in_footprint_m": float(depth[inside].max()) if inside.any() else float("-inf"),
            "front_depth_m": float(depth.max()), "min_dist_to_face_centre_m": float(np.linalg.norm(rel, axis=1).min()),
            "n_in_footprint_past_face": int((inside & (depth > 0)).sum())}  # fmt: skip


def mujoco_body_clouds(q, root_pos, root_quat, ks):
    """Per step ``k`` in ``ks``: {body: world vertices of its mesh geoms} from MuJoCo FK of the render MJCF.

    Example:
        >>> # mujoco_body_clouds(z["q"], z["root_pos"], z["root_quat"], [1484])[1484]["right_wrist_yaw_link"].shape
    """
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(MJCF))
    dd = mujoco.MjData(m)
    out, wrist = {}, {}
    for k in ks:
        dd.qpos[:3], dd.qpos[3:7], dd.qpos[7:36] = root_pos[k], root_quat[k], q[k]
        mujoco.mj_kinematics(m, dd)
        bodies: dict[str, list] = {}
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:  # visual + collision mesh geoms (same STLs)
                continue
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            v = m.mesh_vert[a:a + n].astype(float)
            w = dd.geom_xpos[g] + v @ dd.geom_xmat[g].reshape(3, 3).T
            bodies.setdefault(m.body(m.geom_bodyid[g]).name, []).append(w)
        out[k] = {b: np.concatenate(v) for b, v in bodies.items()}
        wrist[k] = dd.xpos[m.body("right_wrist_yaw_link").id].copy()
    return out, wrist


def main() -> int:
    """Run the analysis and write ``analysis.json`` (see module docstring).

    Example:
        >>> # main() -> 0, prints "CONTACT_CHECK pusher=..."
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step-dir", required=True)
    ap.add_argument("--out", default="runs/demo/contact_check")
    ap.add_argument("--window", type=int, default=150, help="steps before the first travel > 0.5 mm to include")
    a = ap.parse_args()
    os.chdir(REPO)
    from agentic_humanoids.orchestrator.isaac_runtime import PRESS_TIP_LOCAL
    from agentic_humanoids.sim.config import ButtonSceneConfig

    sd, out = Path(a.step_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(sd / "telemetry.npz", allow_pickle=False)
    res = json.loads((sd / "result.json").read_text())
    bc = ButtonSceneConfig.from_yaml()
    R, L = float(bc.button.radius_m), float(bc.button.cap_length_m)
    face, yaw = np.asarray(z["button_pos"], float), float(z["button_yaw"])
    d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    trav, force, steps = np.asarray(z["button_travel"]), np.asarray(z["button_force"]), np.asarray(z["step"])
    q, rp, rq = np.asarray(z["q"], float), np.asarray(z["root_pos"], float), np.asarray(z["root_quat"], float)
    wp, wq, tip = np.asarray(z["wrist_pos"], float), np.asarray(z["wrist_quat"], float), np.asarray(z["hand_tip"], float)

    # --- 1. travel time series
    moving = np.where(trav > 5e-4)[0]
    k_first, k_5 = int(moving[0]), int(np.where(trav >= 5e-3)[0][0])
    k_max = int(np.argmax(trav))
    k_full = int(np.where(trav >= trav.max() - 2e-4)[0][0])
    ext = res["provenance"]["extra"]
    contact = int(res["metrics"].get("contact_step", k_full))
    ts = {"first_travel_gt_0p5mm_idx": k_first, "first_travel_ge_5mm_idx": k_5, "first_full_travel_idx": k_full,
          "max_travel_mm": round(1e3 * float(trav.max()), 2), "max_force_n": round(float(force.max()), 2),
          "steps_travel_ge_5mm": int((trav >= 5e-3).sum()), "metrics_contact_step": contact,
          "detector": ext.get("detector"), "telemetry_step_of_idx0": int(steps[0])}  # fmt: skip
    sub = list(range(max(0, k_first - 10), min(len(trav), k_full + 40), 2))
    ts["series"] = [{"idx": k, "t_s": round(float(z["time_s"][k]), 2), "travel_mm": round(1e3 * float(trav[k]), 2),
                     "force_n": round(float(force[k]), 2)} for k in sub]  # fmt: skip

    # --- 2. hand geometry (wrist_yaw frame)
    links = dex3_links("right")
    dex = np.concatenate(list(links.values()))
    rub = rubber_hand("right")
    cache = np.load(REPO / "configs/sim/hand_collision_vertices.npz")["right"].astype(float)
    geo = {"dex3_front_x_m": round(float(dex[:, 0].max()), 4), "rubber_front_x_m": round(float(rub[:, 0].max()), 4),
           "cache_front_x_m": round(float(cache[:, 0].max()), 4),
           "dex3_minus_rubber_front_mm": round(1e3 * float(dex[:, 0].max() - rub[:, 0].max()), 1),
           "press_tip_local": list(PRESS_TIP_LOCAL["right"]),
           "dex3_bbox": [dex.min(0).round(4).tolist(), dex.max(0).round(4).tolist()],
           "rubber_bbox": [rub.min(0).round(4).tolist(), rub.max(0).round(4).tolist()],
           "per_link_front_x_m": {n: round(float(v[:, 0].max()), 4) for n, v in links.items()},
           "visual_equals_collision": "main.urdf: every right hand link's <visual> and <collision> name the same STL with identity origin"}  # fmt: skip
    # convex hulls (Isaac Lab's URDF importer default collision approximation) per link
    import trimesh
    hull = np.concatenate([trimesh.convex.convex_hull(v).vertices for v in links.values()])
    geo["dex3_convex_hull_front_x_m"] = round(float(hull[:, 0].max()), 4)
    geo["dex3_convex_hull_bbox"] = [hull.min(0).round(4).tolist(), hull.max(0).round(4).tolist()]

    # --- 3. per-step contact stats
    ks = sorted(set(list(range(max(0, k_first - a.window), min(len(trav), k_full + 60), 5)) + [k_first, k_5, k_full, contact, k_max]))
    ks = [k for k in ks if 0 <= k < len(trav)]
    clouds, mj_wrist = mujoco_body_clouds(q, rp, rq, ks)
    rows = []
    for k in ks:
        Rw = quat_mat(wq[k, 1])
        dex_w = wp[k, 1] + dex @ Rw.T
        rub_w = wp[k, 1] + rub @ Rw.T
        row = {"idx": k, "travel_mm": round(1e3 * float(trav[k]), 2), "force_n": round(float(force[k]), 2)}
        sd3, sr = cap_stats(dex_w, face, d, R), cap_stats(rub_w, face, d, R)
        row["dex3_depth_in_footprint_mm"] = round(1e3 * sd3["depth_in_footprint_m"], 1)
        row["dex3_n_pts_past_face"] = sd3["n_in_footprint_past_face"]
        row["rubber_depth_in_footprint_mm"] = round(1e3 * sr["depth_in_footprint_m"], 1) if np.isfinite(sr["depth_in_footprint_m"]) else None
        row["rubber_front_depth_mm"] = round(1e3 * sr["front_depth_m"], 1)
        tp = tip[k, 1]
        row["tip_marker_depth_mm"] = round(1e3 * float((tp - face) @ d), 1)
        row["tip_marker_dist_mm"] = round(1e3 * float(np.linalg.norm(tp - face)), 1)
        row["wrist_origin_dist_mm"] = round(1e3 * float(np.linalg.norm(wp[k, 1] - face)), 1)
        row["mj_vs_isaac_wrist_mm"] = round(1e3 * float(np.linalg.norm(mj_wrist[k] - wp[k, 1])), 2)
        others = {}
        for b, pts in clouds[k].items():
            s = cap_stats(pts, face, d, R)
            if np.isfinite(s["depth_in_footprint_m"]) and s["depth_in_footprint_m"] > -0.05:
                others[b] = round(1e3 * s["depth_in_footprint_m"], 1)
        row["mujoco_bodies_depth_in_footprint_mm"] = dict(sorted(others.items(), key=lambda kv: -kv[1])[:4])
        # finger links individually (Dex3 in Isaac pose)
        fl = {}
        for n, v in links.items():
            s = cap_stats(wp[k, 1] + v @ Rw.T, face, d, R)
            if np.isfinite(s["depth_in_footprint_m"]) and s["depth_in_footprint_m"] > -0.02:
                fl[n.replace("right_hand_", "")] = round(1e3 * s["depth_in_footprint_m"], 1)
        row["dex3_links_depth_mm"] = fl
        rows.append(row)

    # cap face moves to travel; the pusher must reach depth ~= travel. Summaries at full travel
    rk = [r for r in rows if r["idx"] == k_full][0]
    res_out = {"step_dir": str(sd), "face_world": face.round(5).tolist(), "yaw_rad": yaw, "cap_radius_m": R,
               "cap_length_m": L, "time_series": ts, "geometry": geo, "rows": rows, "at_full_travel": rk}  # fmt: skip
    (out / "analysis.json").write_text(json.dumps(res_out, indent=1))
    print(json.dumps({"ts": {k: v for k, v in ts.items() if k != "series"}, "geo": geo}, indent=None)[:3000])
    for r in rows:
        if r["idx"] >= k_first - 30:
            print({k: r[k] for k in ("idx", "travel_mm", "force_n", "dex3_depth_in_footprint_mm", "rubber_depth_in_footprint_mm",
                                     "rubber_front_depth_mm", "tip_marker_depth_mm", "mj_vs_isaac_wrist_mm",
                                     "mujoco_bodies_depth_in_footprint_mm", "dex3_links_depth_mm")})  # fmt: skip
    print(f"CONTACT_CHECK full_travel_idx={k_full} dex3_depth_mm={rk['dex3_depth_in_footprint_mm']} "
          f"rubber_front_depth_mm={rk['rubber_front_depth_mm']} json={out / 'analysis.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

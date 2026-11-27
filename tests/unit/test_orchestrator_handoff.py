"""Segment hand-off (``execution.lead_in_from``) and the arm lead-in length (``execution.reach_arm_blend_fit``). CPU only.

* Hand-off: the tracker lead-in of every hot-swap starts at the robot's *measured* joints, so the reference SONIC
  tracks steps by SONIC's tracking error in one control step (stand-in-place runs: 0.17-0.24 rad at a knee, while
  holding the straight-knee standing pose). ``lead_in_from: reference`` starts the lead-in at the reference frame
  tracked last instead. The measured-mode reference is built here with the tracker's own CPU functions
  (``tracking.reference.resample_reference`` + ``blend_in``), which reproduce recorded telemetry exactly.
* Arm lead-in: a DreamControl clip's pre-reach hold (press frame - ``press.ik_ramp_frames``) can be shorter than
  ``reach_arm_blend_s``; ``cut`` ends the blend there (8-19 frames instead of 20), ``pad`` holds frame 0 first.

The recorded-run test reads ``runs/E3_m4r5`` (git-ignored) and skips when it is absent."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.frames import quat_from_yaw, quat_mul, quat_yaw
from agentic_humanoids.orchestrator.config import ExecutionCfg, load_orchestrator_config
from agentic_humanoids.orchestrator.execute_skill import _lead_origin, _reach_body_lead_in, execute_skill
from agentic_humanoids.orchestrator.fakes import TIP_LOCAL, KinematicRuntime, StraightWalkBank, make_fake_runtime, synthetic_press_clip
from agentic_humanoids.orchestrator.motion_ops import (
    ARM_IDX, blend_arms_from, handoff_reference, pelvis_pitch_deg, phase_range, prepend_frames, reference_lead_in,
    reference_lead_steps,
)  # fmt: skip
from agentic_humanoids.orchestrator.press_clip import insert_press_stroke
from agentic_humanoids.schemas import CanonicalMotion, Phase, SkillRequest
from agentic_humanoids.tracking.reference import blend_in, resample_reference

REPO = Path(__file__).resolve().parents[2]
E3 = REPO / "runs/E3_m4r5"
RUNS = ("B__z0.90_y-0.20_d0.30__g0__dron", "G__z0.90_y-0.20_d0.30__g0__dron")
needs_e3 = pytest.mark.skipif(not all((E3 / r / "orchestrator/telemetry.npz").is_file() for r in RUNS),
                              reason="recorded E3 runs not present")  # fmt: skip

KNEES = (3, 9)
#: DreamControl clips' standing legs (hip pitch, knee, ankle pitch per leg) vs the all-zero hold pose
DC_LEGS = {0: -0.2, 3: 0.42, 4: -0.23, 6: -0.2, 9: 0.42, 10: -0.23}
#: what SONIC holds for the all-zero standing reference (E3 medians: knees +0.17/+0.18 rad, ankles, arms 0.1-0.2 rad;
#: only the non-pressing left arm here, so the fake's press is unaffected)
SONIC_BIAS = {3: 0.165, 9: 0.18, 4: -0.12, 10: -0.145, 15: 0.1, 18: 0.1}
REF = {"q": np.zeros(29), "root_pos": np.array([0.0, 0.0, 0.793]), "root_quat": np.array([1.0, 0.0, 0.0, 0.0])}


def _dc_clip() -> CanonicalMotion:
    """Synthetic press clip standing on DreamControl's bent-knee legs (frame 0 differs from the hold pose)."""
    m = synthetic_press_clip()
    q = np.array(m.q, dtype=np.float32)
    for j, v in DC_LEGS.items():
        q[:, j] = v
    return m.copy(q=q)


def _measured() -> np.ndarray:
    q = np.zeros(29)
    for j, v in SONIC_BIAS.items():
        q[j] = v
    return q


def _pitch(rad: float) -> np.ndarray:
    return np.array([np.cos(rad / 2), 0.0, np.sin(rad / 2), 0.0])


# ----------------------------------------------------------------------------- defaults
def test_defaults_keep_the_m4_behaviour():
    cfg = load_orchestrator_config()
    assert (cfg.execution.lead_in_from, cfg.execution.reach_arm_blend_fit) == ("measured", "cut")
    assert (ExecutionCfg().lead_in_from, ExecutionCfg().reach_arm_blend_fit) == ("measured", "cut")
    m = _dc_clip()
    out, lead, n = handoff_reference(m, 0.5, ref_frame=REF)  # measured: the motion and the tracker lead-in as before
    assert out is m and (lead, n) == (0.5, 0)
    now = np.asarray(m.q[0, ARM_IDX], dtype=np.float64) + 0.3
    a, b = blend_arms_from(m, now, 1.0), blend_arms_from(m, now, 1.0, fit="cut")
    assert np.array_equal(a.q, b.q) and a.provenance["arm_lead_in"] == {"frames": 10, "seconds": 0.5, "max_offset_rad": 0.3}
    assert make_fake_runtime().sim.lead_in_from == "measured"
    with pytest.raises(ValueError):
        handoff_reference(m, 0.5, lead_from="robot")
    with pytest.raises(ValueError):
        blend_arms_from(m, now, 1.0, fit="stretch")


# ----------------------------------------------------------------------------- hand-off (lead_in_from)
def test_reference_lead_in_starts_at_the_reference_and_lands_on_frame0():
    m = _dc_clip()
    yaw0 = 0.4
    m = m.copy(root_quat=np.tile(quat_from_yaw(yaw0), (m.num_frames, 1)).astype(np.float32))
    ref_quat = quat_mul(quat_from_yaw(-1.0), _pitch(np.radians(2.0)))  # other yaw, 2 deg pitch
    m2, _ = insert_press_stroke(m, "right", TIP_LOCAL, [0.53, -0.17, 0.19], [1, 0, 0])
    n = 10
    r = reference_lead_in(m2, REF["q"], [0.3, -0.2, 0.793], ref_quat, n)  # re-grounded (align=True): xy and yaw are frame 0's
    assert r.num_frames == m2.num_frames + n and r.contact_frame == m2.contact_frame + n
    assert np.array_equal(r.q[0], REF["q"]) and abs(float(r.root_pos[0, 2]) - 0.793) < 1e-6
    assert np.allclose(r.root_pos[:n, :2], m2.root_pos[0, :2]) and r.provenance["reference_lead_in"]["align"] is True
    assert abs(pelvis_pitch_deg(r.root_quat[0]) - 2.0) < 1e-3 and abs(float(quat_yaw(r.root_quat[0])) - yaw0) < 1e-6
    assert np.array_equal(r.q[n:], m2.q) and np.allclose(r.root_pos[n:], m2.root_pos) and np.allclose(r.root_quat[n:], m2.root_quat)
    step = np.abs(np.diff(r.q[: n + 1].astype(np.float64), axis=0)).max()
    assert step <= 1.875 * 0.42 / n * 1.01  # quintic smoothstep: peak slope 1.875 x the 0.42 rad knee change over n frames
    assert [(p.name, p.start, p.end) for p in r.phases][:2] == [("blend", 0, n), ("hold", n, n + 10)]
    ps0, ps1 = m2.provenance["press_stroke"], r.provenance["press_stroke"]
    assert (ps1["pre_press_frame"], ps1["contact_frame"]) == (ps0["pre_press_frame"] + n, ps0["contact_frame"] + n)
    assert ps1["stroke_frames"] == ps0["stroke_frames"] and r.provenance["reference_lead_in"]["frames"] == n


def _open_loop_clip(xy=(0.62, 0.21), yaw: float = -3.1, dx: float = 0.0) -> CanonicalMotion:
    """``_dc_clip`` placed at an open-loop plan pose (env-local xy, yaw), optionally moving ``dx`` along x."""
    m = _dc_clip()
    rp = np.array(m.root_pos, dtype=np.float32)
    rp[:, :2] = xy
    rp[:, 0] += np.linspace(0.0, dx, m.num_frames, dtype=np.float32)
    return m.copy(root_pos=rp, root_quat=np.tile(quat_from_yaw(yaw), (m.num_frames, 1)).astype(np.float32))


def test_reference_lead_in_open_loop_blends_pelvis_xy_and_yaw_from_the_reference():
    """align=False (open loop: installed as is, no re-grounding): the lead-in starts at the whole tracked pelvis pose.
    Recorded E1 arm A reaches put frame 0 a median 0.60 m (max 0.92) and 3.4 deg (max 8.5) from the last reference."""
    yaw0, yaw_ref = -3.1, 3.1  # across +-pi: the short way is +0.083 rad
    m = _open_loop_clip(yaw=yaw0)
    p_ref, q_ref = np.array([0.02, 0.0, 0.776]), quat_mul(quat_from_yaw(yaw_ref), _pitch(np.radians(2.0)))
    n = 10
    r = reference_lead_in(m, REF["q"], p_ref, q_ref, n, align=False)
    assert np.allclose(r.root_pos[0], p_ref, atol=1e-6) and abs(pelvis_pitch_deg(r.root_quat[0]) - 2.0) < 1e-3
    yaws = np.unwrap([float(quat_yaw(q)) for q in r.root_quat[: n + 1]])
    short = 2 * np.pi - 6.2
    assert abs(yaws[0] - yaw_ref) < 1e-6 and yaws[-1] - yaws[0] == pytest.approx(short, abs=1e-5)
    assert np.allclose(r.root_pos[n:], m.root_pos) and np.allclose(r.root_quat[n:], m.root_quat) and np.array_equal(r.q[n:], m.q)
    gap = float(np.linalg.norm(m.root_pos[0, :2] - p_ref[:2]))
    dxy = np.linalg.norm(np.diff(r.root_pos[: n + 1, :2].astype(np.float64), axis=0), axis=1)
    assert dxy.max() <= 1.875 * gap / n * 1.01 and np.abs(np.diff(yaws)).max() <= 1.875 * short / n * 1.01  # no jump
    lin = r.provenance["reference_lead_in"]
    assert lin["align"] is False and lin["root_dxy_m"] == pytest.approx(gap, abs=1e-4) and lin["dyaw_deg"] == pytest.approx(np.degrees(short), abs=1e-3)
    a = reference_lead_in(m, REF["q"], p_ref, q_ref, n)  # re-grounded: xy and yaw are frame 0's (the tracker moves them)
    assert np.allclose(a.root_pos[:n, :2], m.root_pos[0, :2]) and np.allclose([float(quat_yaw(q)) for q in a.root_quat[:n]], yaw0, atol=1e-6)
    inst, lead, n_head = handoff_reference(m, 0.5, ref_frame={"q": REF["q"], "root_pos": p_ref, "root_quat": q_ref},
                                           lead_from="reference", align=False)  # fmt: skip
    assert (lead, n_head) == (0.0, 25) and np.allclose(inst.root_pos[0], p_ref, atol=1e-6)


def test_handoff_step_measured_vs_reference_through_the_tracker_resampler():
    """The reference SONIC gets at the reach hand-off: hold of the all-zero pose, SONIC standing with its knees bent."""
    m, q_meas = _dc_clip(), _measured()
    root_meas, quat_meas = np.array([0.0, 0.0, 0.76]), np.array([1.0, 0.0, 0.0, 0.0])
    # measured (M4): the motion as is + the tracker's lead-in from the measured state
    inst, lead_s, n_head = handoff_reference(m, 0.5, ref_frame=REF, lead_from="measured")
    r = blend_in(resample_reference(inst.q, inst.root_pos, inst.root_quat, inst.fps), q_meas, root_meas, quat_meas, lead_s)
    # reference: the lead-in inside the installed motion, no tracker lead-in
    inst2, lead_s2, n_head2 = handoff_reference(m, 0.5, ref_frame=REF, lead_from="reference")
    r2 = resample_reference(inst2.q, inst2.root_pos, inst2.root_quat, inst2.fps)
    assert (lead_s2, n_head2, r.n_lead_in) == (0.0, 25, 25)
    first = 1  # the tracker's cursor after the first control step (recorded telemetry, see the recorded-run test)
    step_meas = np.abs(r.q[first] - REF["q"])
    step_ref = np.abs(r2.q[first] - REF["q"])
    assert int(step_meas.argmax()) in KNEES and step_meas.max() > 0.17  # one-step jump to the measured knee
    assert step_ref.max() < 1e-3
    lead_meas = np.abs(np.diff(np.vstack([REF["q"][None], r.q[first : first + 30]]), axis=0)).max()
    lead_ref = np.abs(np.diff(np.vstack([REF["q"][None], r2.q[first : first + 30]]), axis=0)).max()
    assert lead_meas > 0.17 and lead_ref < 0.035  # 0.42 rad knee change spread over 25 steps instead
    # the clip's frame 0 is reached at the same control step in both modes (timing downstream is unchanged)
    assert np.allclose(r.q[25], m.q[0], atol=1e-6) and np.allclose(r2.q[n_head2], m.q[0], atol=1e-6)
    assert r2.num_frames == r.num_frames


@needs_e3
@pytest.mark.parametrize("run", RUNS)
def test_recorded_reach_handoff_is_the_measured_state_and_reference_mode_removes_it(run):
    o = E3 / run / "orchestrator"
    t = np.load(o / "telemetry.npz", allow_pickle=False)
    seg, q, qr = t["segment"].astype(int), t["q"].astype(np.float64), t["q_ref"].astype(np.float64)
    s = int(np.argmax(seg == seg.max()))  # first step of the reach segment
    c = np.load(o / "motion_reach.npz", allow_pickle=False)
    meta = json.loads(str(c["meta_json"]))
    m = CanonicalMotion(q=c["q"], root_pos=c["root_pos"], root_quat=c["root_quat"], fps=float(c["fps"]),
                        phases=[Phase(*p) for p in meta["phases"]], contact_frame=meta["contact_frame"])  # fmt: skip
    r = blend_in(resample_reference(m.q, m.root_pos, m.root_quat, m.fps), q[s - 1], t["root_pos"][s - 1], t["root_quat"][s - 1], 0.5)
    assert np.abs(r.q[1:41] - qr[s : s + 40]).max() < 1e-5  # the tracker's lead-in from the measured state, exactly
    step = np.abs(qr[s] - qr[s - 1])
    assert int(step.argmax()) in KNEES and 0.17 < step.max() < 0.25
    ref = {"q": qr[s - 1], "root_pos": [0.0, 0.0, float(CanonicalMotion.standing(2).root_pos[0, 2])], "root_quat": [1.0, 0.0, 0.0, 0.0]}
    inst, lead_s, n_head = handoff_reference(m, 0.5, ref_frame=ref, lead_from="reference")
    r2 = resample_reference(inst.q, inst.root_pos, inst.root_quat, inst.fps)
    assert np.abs(r2.q[1] - qr[s - 1]).max() < 1e-3 and np.abs(np.diff(r2.q[:30], axis=0)).max() < 0.05
    assert n_head == 25 and np.allclose(r2.q[25], r.q[25], atol=1e-6)


def test_fake_runtime_reference_mode_keeps_the_reference_continuous():
    bias = _measured()
    rt = KinematicRuntime(q_bias=bias, lead_in_from="reference")
    rt.execute(CanonicalMotion.standing(10), name="stand", lead_in_s=0.0)  # tracked reference: the all-zero pose
    assert np.allclose(rt.reference_frame()["q"], 0.0) and np.allclose(rt.robot_state()["q"], bias)
    m = _dc_clip()
    seg = rt.execute(m, name="reach", lead_in_s=0.5, extra_hold_s=0.0)
    a = rt.recorder.arrays()
    k = int(np.argmax(a["segment"] == 1))
    assert seg.n_lead_in == 25 and seg.contact_step == seg.start_step + 25 + int(round(m.contact_frame * 2.5))
    assert np.abs(a["q_ref"][k] - a["q_ref"][k - 1]).max() < 1e-6  # no step at the swap (measured would be 0.18 rad)
    assert np.abs(np.diff(a["q_ref"][k - 1 : k + 30], axis=0)).max() <= 1.875 * 0.42 / 10 * 1.01  # the fake samples 20 fps frames
    assert np.allclose(a["q_ref"][k + 25], m.q[0], atol=1e-6)


def test_fake_open_loop_reference_lead_in_turns_but_does_not_walk():
    """align=False on the fake: the pelvis follows the lead-in's yaw blend (SONIC tracks pelvis orientation) but does not
    walk its xy blend (SONIC does not track root position); from the clip's frame 0 on it walks as in measured mode."""
    res = {}
    for mode in ("measured", "reference"):
        rt = KinematicRuntime(lead_in_from=mode)
        rt.hold(0.2)
        p0 = rt.pelvis_pose()
        seg = rt.execute(_open_loop_clip(xy=(0.3, 0.1), yaw=0.2, dx=0.4), name="walk", align=False, lead_in_s=0.5, extra_hold_s=0.0)
        a = rt.recorder.arrays()
        sel = a["segment"] == a["segment"].max()
        res[mode] = (a["root_pos"][sel], [0.0] + [float(quat_yaw(q)) for q in a["root_quat"][sel]], seg)
        assert np.allclose(p0.pos[:2], 0.0) and abs(float(quat_yaw(p0.quat))) < 1e-12 and seg.n_lead_in == 25
    (pm, ym, _), (pr, yr, _) = res["measured"], res["reference"]
    assert np.allclose(pr[:25, :2], 0.0, atol=1e-9)  # the lead-in's 0.32 m xy blend is not walked
    assert np.abs(np.diff(yr)).max() <= 0.2 * 1.875 / 10 * 1.01  # yaw turns smoothly from the tracked 0 to the clip's 0.2
    assert np.abs(np.diff(ym)).max() == pytest.approx(0.2, abs=1e-6)  # this fake's measured lead-in jumps to frame 0's yaw
    assert np.allclose(pm[-1, :2], [0.4, 0.0], atol=1e-6) and np.allclose(pr[-1, :2], pm[-1, :2], atol=1e-9)  # same walk after it


def test_execute_skill_reference_mode_presses_from_the_reference():
    bias = _measured()
    res = {}
    for mode in ("measured", "reference"):
        rt = make_fake_runtime(load_orchestrator_config([f"execution.lead_in_from={mode}"]), q_bias=bias)
        rt.sim.execute(CanonicalMotion.standing(10), name="stand", lead_in_s=0.0)
        req = SkillRequest(skill_id="press_button_stand", target={"position": [0.47, -0.17, 0.97], "frame": "robot_base",
                           "frame_pose_world": {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}, seed=0)  # fmt: skip
        res[mode] = execute_skill(req, rt)
    for mode, r in res.items():
        assert r.status.value == "SUCCEEDED", mode
        assert r.provenance.extra["segment"]["n_lead_in"] == 25
    li_m, li_r = res["measured"].provenance.extra["reach_arm_lead_in"], res["reference"].provenance.extra["reach_arm_lead_in"]
    assert li_m["applied"] and li_m["max_offset_rad"] == pytest.approx(0.1, abs=1e-3) and "from" not in li_m
    assert not li_r["applied"] and li_r["from"] == "reference"  # the tracked reference's arms already are the clip's frame 0


def _offset_reference(sim, dz: float = 0.012, dpitch: float = 0.02):
    """Patch ``sim.reference_frame`` so the tracked pelvis differs from the measured one in height and pitch (the fake
    tracks both exactly), as SONIC's does."""
    real = sim.reference_frame

    def ref_frame():
        f = real()
        if f is not None:
            f["root_pos"] = f["root_pos"] + np.array([0.0, 0.0, dz])
            f["root_quat"] = quat_mul(f["root_quat"], _pitch(dpitch))
        return f

    sim.reference_frame = ref_frame
    return ref_frame


def test_whole_body_prepose_starts_at_the_tracked_reference():
    """Walk-up (whole-body lead-in, reference mode): the pre-pose segment's frame 0 is the tracked reference's joints,
    pelvis height and tilt, with the measured pelvis xy and yaw (the segment is re-grounded)."""
    rt = make_fake_runtime(load_orchestrator_config(["execution.lead_in_from=reference"]), q_bias=_measured())
    rt.walk_bank = StraightWalkBank(end_pitch_rad=-0.056)
    ref_frame, real_exec, seen = _offset_reference(rt.sim), rt.sim.execute, {}

    def spy(motion, *, name, **kw):
        if name == "reach_leadin":
            seen.update(ref=ref_frame(), last=rt.sim.recorder.last(), pre=motion, lead_in_s=kw.get("lead_in_s"))
        return real_exec(motion, name=name, **kw)

    rt.sim.execute = spy
    req = SkillRequest(skill_id="press_button", target={"position": [1.4, -0.2, 0.97], "frame": "world", "approach_normal": [-1, 0, 0]},
                       seed=0)  # fmt: skip
    r = execute_skill(req, rt)
    assert r.status.value == "SUCCEEDED" and r.provenance.extra["reach_leadin"] == "whole_body"
    pre, ref, last = seen["pre"], seen["ref"], seen["last"]
    assert seen["lead_in_s"] == 0.0 and np.allclose(pre.q[0], ref["q"], atol=1e-6)
    assert np.abs(pre.q[0] - last["q"]).max() > 0.15  # not the measured joints (SONIC's standing offsets)
    assert pre.root_pos[0, 2] == pytest.approx(ref["root_pos"][2], abs=1e-6) and abs(pre.root_pos[0, 2] - last["root_pos"][2]) > 0.01
    assert pelvis_pitch_deg(pre.root_quat[0]) == pytest.approx(pelvis_pitch_deg(ref["root_quat"]), abs=1e-3)
    assert np.allclose(pre.root_pos[0, :2], last["root_pos"][:2], atol=1e-6)
    assert float(quat_yaw(pre.root_quat[0])) == pytest.approx(float(quat_yaw(last["root_quat"])), abs=1e-6)


def test_whole_body_in_clip_blend_starts_at_the_tracked_reference():
    clip = synthetic_press_clip()
    out = {}
    for mode in ("measured", "reference"):
        sim = KinematicRuntime(q_bias=_measured(), lead_in_from=mode)
        sim.execute(CanonicalMotion.standing(10), name="stand", lead_in_s=0.0)  # tracked: all-zero pose; measured: SONIC's offsets
        ref = _offset_reference(sim)()
        m, info = _reach_body_lead_in(sim, clip, load_orchestrator_config([f"execution.lead_in_from={mode}"]))
        out[mode] = (m, info, ref, sim.recorder.last())
    m, info, ref, last = out["reference"]
    assert info["applied"] and info["from"] == "reference" and np.allclose(m.q[0], ref["q"], atol=1e-6)
    assert m.root_pos[0, 2] == pytest.approx(ref["root_pos"][2], abs=1e-6)
    assert pelvis_pitch_deg(m.root_quat[0]) == pytest.approx(pelvis_pitch_deg(ref["root_quat"]), abs=1e-3)
    m, info, ref, last = out["measured"]
    assert info["applied"] and "from" not in info and np.allclose(m.q[0], last["q"], atol=1e-6)
    assert m.root_pos[0, 2] == pytest.approx(last["root_pos"][2], abs=1e-6)


def test_the_ground_fix_is_removed_once_from_the_tracked_reference():
    """The tracker adds ``execution.ground_fix_m`` to every installed pelvis height, so lead-ins built from a tracked
    reference frame subtract it (segment hand-off, pre-pose / in-clip lead-in origin)."""
    tracked = {"q": np.zeros(29), "root_pos": np.array([0.1, 0.0, 0.828]), "root_quat": np.array([1.0, 0.0, 0.0, 0.0])}
    for align in (True, False):
        inst, _, _ = handoff_reference(_dc_clip(), 0.5, ref_frame=tracked, lead_from="reference", ground_fix_m=0.035, align=align)
        assert inst.root_pos[0, 2] == pytest.approx(0.793, abs=1e-6)  # + 0.035 in the tracker = the tracked 0.828
    sim = KinematicRuntime(lead_in_from="reference")
    sim.hold(0.2)
    sim.reference_frame = lambda: {k: np.array(v) for k, v in tracked.items()}
    for gf, z in ((0.0, 0.828), (0.035, 0.793)):
        last = _lead_origin(sim, load_orchestrator_config(["execution.lead_in_from=reference", f"execution.ground_fix_m={gf}"]))
        assert last["lead_from"] == "reference" and last["root_pos"][2] == pytest.approx(z, abs=1e-9)


def test_online_corrector_step_map_matches_the_runtime_lead_in_when_slowed_down(monkeypatch):
    """slow_down_factor 1/0.65: the reference lead-in is 6 whole clip frames = 23 control steps (the tracker's own lead-in:
    25); ArmServo must map steps to clip frames with the runtime's count."""
    import agentic_humanoids.orchestrator.execute_skill as es

    seen = []

    class SpyServo(es.ArmServo):
        def __init__(self, *a, **kw):
            seen.append(kw["n_lead"])
            super().__init__(*a, **kw)

    monkeypatch.setattr(es, "ArmServo", SpyServo)
    n_lead = {}
    for mode in ("measured", "reference"):
        rt = make_fake_runtime(load_orchestrator_config([f"execution.lead_in_from={mode}"]))
        rt.sim.hold(0.2)
        req = SkillRequest(skill_id="press_button_stand", target={"position": [0.47, -0.17, 0.97], "frame": "robot_base",
                           "frame_pose_world": {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}, seed=0, slow_down_factor=1 / 0.65)  # fmt: skip
        n_seen = len(seen)
        r = execute_skill(req, rt)
        assert r.status.value == "SUCCEEDED" and len(seen) == n_seen + 1  # one ArmServo for the reach
        n_lead[mode] = r.provenance.extra["segment"]["n_lead_in"]
        assert seen[-1] == n_lead[mode], mode
    assert n_lead == {"measured": 25, "reference": 23} and reference_lead_steps(0.5, 20.0, 0.65) == 23


# ----------------------------------------------------------------------------- arm lead-in length (reach_arm_blend_fit)
def _short_hold_clip(n_hold: int = 10) -> CanonicalMotion:
    """Press clip with a stroke (pre-press frame 30) whose pre-reach hold is ``n_hold`` frames (synthetic: 10)."""
    m, _ = insert_press_stroke(synthetic_press_clip((0.40, -0.18, 0.15)), "right", TIP_LOCAL, [0.46, -0.18, 0.15], [1, 0, 0])
    if n_hold != 10:
        m = prepend_frames(m, np.repeat(m.q[:1], n_hold - 10, 0), np.repeat(m.root_pos[:1], n_hold - 10, 0),
                           np.repeat(m.root_quat[:1], n_hold - 10, 0))  # fmt: skip
    return m


def test_pad_keeps_the_full_arm_lead_in_on_a_short_hold():
    m = _short_hold_clip()
    off = np.zeros(14)
    off[[3, 10]] = -0.88  # both elbows 0.88 rad off (E3 median max offset)
    now = np.asarray(m.q[0, ARM_IDX], dtype=np.float64) + off
    cut, pad = blend_arms_from(m, now, 1.0), blend_arms_from(m, now, 1.0, fit="pad")
    assert cut.provenance["arm_lead_in"]["frames"] == 10
    assert (pad.provenance["arm_lead_in"]["frames"], pad.provenance["arm_lead_in"]["pad_frames"]) == (20, 10)
    peak = lambda x, n: float(np.abs(np.diff(np.asarray(x.q[: n + 1, ARM_IDX], dtype=np.float64), axis=0)).max() * x.fps)  # noqa: E731
    assert peak(cut, 10) == pytest.approx(0.88 * np.pi / 2 / 0.5, rel=0.02)  # cosine over 0.5 s: 2.76 rad/s
    assert peak(pad, 20) == pytest.approx(0.88 * np.pi / 2 / 1.0, rel=0.02)  # over 1.0 s: 1.38 rad/s
    # the clip is unchanged from the end of the blend on, only later by the pad; every frame index moved with it
    assert np.array_equal(pad.q[20:], cut.q[10:]) and pad.num_frames == m.num_frames + 10
    assert pad.contact_frame == m.contact_frame + 10 and phase_range(pad, "reach")[0] == phase_range(m, "reach")[0] + 10
    p0, p1 = m.provenance["press_stroke"], pad.provenance["press_stroke"]
    assert (p1["pre_press_frame"], p1["contact_frame"]) == (p0["pre_press_frame"] + 10, p0["contact_frame"] + 10)
    assert np.array_equal(pad.q[p1["contact_frame"]], m.q[p0["contact_frame"]])


def test_pad_is_a_noop_when_the_hold_is_long_enough():
    m = _short_hold_clip(25)
    now = np.asarray(m.q[0, ARM_IDX], dtype=np.float64) + 0.5
    cut, pad = blend_arms_from(m, now, 1.0), blend_arms_from(m, now, 1.0, fit="pad")
    assert np.array_equal(cut.q, pad.q) and pad.provenance["arm_lead_in"]["pad_frames"] == 0
    assert pad.contact_frame == m.contact_frame and pad.provenance["arm_lead_in"]["frames"] == 20


def test_execute_skill_pad_runs_the_full_lead_in_and_presses():
    bias = np.zeros(29)
    bias[[15, 18]] = [0.2, -0.3]  # the non-pressing (left) arm measured off its reference
    res = {}
    for fit in ("cut", "pad"):
        rt = make_fake_runtime(load_orchestrator_config([f"execution.reach_arm_blend_fit={fit}"]), q_bias=bias)
        rt.sim.execute(CanonicalMotion.standing(10), name="stand", lead_in_s=0.0)
        req = SkillRequest(skill_id="press_button_stand", target={"position": [0.47, -0.17, 0.97], "frame": "robot_base",
                           "frame_pose_world": {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}, seed=0)  # fmt: skip
        res[fit] = execute_skill(req, rt)
    li_c, li_p = res["cut"].provenance.extra["reach_arm_lead_in"], res["pad"].provenance.extra["reach_arm_lead_in"]
    assert li_c["frames"] == 10 and "pad_frames" not in li_c  # synthetic clip: 10 hold frames before the reach
    assert (li_p["frames"], li_p["pad_frames"]) == (20, 10)
    sc, sp = res["cut"].provenance.extra["segment"], res["pad"].provenance.extra["segment"]
    shift = (sp["contact_step"] - sp["start_step"]) - (sc["contact_step"] - sc["start_step"])
    assert abs(shift - 25) <= 1  # 10 frames = 25 steps later (+-1: the nearest 50 Hz step of an odd 20 fps frame)
    for fit, r in res.items():
        assert r.status.value == "SUCCEEDED", fit


class _StubTracker:
    """Records ``set_reference`` calls; every ``step`` reports the reference row through the step callbacks."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.callbacks: list = []
        self.row = {"ref_q": np.zeros(29), "ref_root_pos": np.array([0.1, 0.0, 0.793]), "ref_root_quat": np.array([1.0, 0.0, 0.0, 0.0])}

    def add_step_callback(self, fn) -> None:
        self.callbacks.append(fn)

    def set_reference(self, **kw) -> dict:
        self.calls.append(kw)
        return {"n_lead_in": int(round(kw["lead_in_s"] * 50))}

    def step(self, n: int = 1) -> dict:
        for fn in self.callbacks:
            fn(self, dict(self.row))
        return {"status": "running", "ref_done": True, "terminated": False}


def _stub_isaac(*over: str):
    """IsaacButtonRuntime on CPU (no Isaac: a stub tracker, the per-step recording skipped), config ``over``rides."""
    from agentic_humanoids.orchestrator.isaac_runtime import IsaacButtonRuntime

    rt = object.__new__(IsaacButtonRuntime)
    rt.cfg = load_orchestrator_config(list(over))
    rt.tr, rt._ref_frame, rt._seg, rt._step, rt._last_motion = _StubTracker(), None, -1, 0, None
    rt._after_step = lambda s, seg: None
    rt.tr.add_step_callback(rt._track_reference)  # as __init__ does
    return rt


@pytest.mark.parametrize("mode", ["measured", "reference"])
def test_isaac_runtime_installs_the_lead_in_per_mode(mode):
    """IsaacButtonRuntime.execute wiring, re-grounded segments (align=True)."""
    rt = _stub_isaac(f"execution.lead_in_from={mode}")
    first = rt.execute(CanonicalMotion.standing(10), name="settle", lead_in_s=0.3, extra_hold_s=0.0)
    assert rt.tr.calls[0]["lead_in_s"] == 0.3 and first.n_lead_in == 15  # no tracked reference yet: tracker lead-in
    assert np.allclose(rt.reference_frame()["q"], 0.0)
    m = _dc_clip()
    seg = rt.execute(m, name="reach", lead_in_s=0.5, extra_hold_s=0.0)
    call = rt.tr.calls[1]
    if mode == "measured":
        assert call["lead_in_s"] == 0.5 and np.array_equal(call["q"], np.asarray(m.q, dtype=np.float64))
    else:
        assert call["lead_in_s"] == 0.0 and len(call["q"]) == m.num_frames + 10 and np.allclose(call["q"][0], 0.0)
        assert np.allclose(call["q"][10], m.q[0]) and abs(call["root_pos"][0, 2] - 0.793) < 1e-6
    assert seg.n_lead_in == 25 and seg.contact_step == seg.start_step + 25 + int(round(m.contact_frame * 2.5))
    assert rt._last_motion is m  # later holds keep the clip's own last frame


@pytest.mark.parametrize("mode", ["measured", "reference"])
def test_isaac_runtime_open_loop_segment_starts_at_the_last_tracked_pose(mode):
    """align=False (open loop, no re-grounding): in reference mode the installed reference's first frame is the last
    tracked joints and pelvis pose, xy and yaw included (z without the ground fix the tracker adds again); measured mode
    installs the motion as is (the tracker blends from the robot's measured pose)."""
    rt = _stub_isaac(f"execution.lead_in_from={mode}", "execution.ground_fix_m=0.035")
    tilt = quat_mul(quat_from_yaw(-0.05), _pitch(np.radians(1.0)))
    rt.tr.row |= {"ref_root_pos": np.array([0.1, 0.0, 0.828]), "ref_root_quat": tilt}
    rt.execute(CanonicalMotion.standing(10), name="settle", lead_in_s=0.3, extra_hold_s=0.0)
    m = _open_loop_clip(xy=(0.7, 0.2), yaw=0.1)  # planned 0.63 m and 8.6 deg from the tracked pelvis
    seg = rt.execute(m, name="reach", align=False, lead_in_s=0.5, extra_hold_s=0.0)
    call = rt.tr.calls[1]
    assert call["align"] is False and call["ground_fix_m"] == 0.035 and seg.n_lead_in == 25
    if mode == "measured":
        assert call["lead_in_s"] == 0.5 and np.array_equal(call["root_pos"], np.asarray(m.root_pos, dtype=np.float64))
        return
    assert call["lead_in_s"] == 0.0 and np.allclose(call["q"][0], 0.0) and np.allclose(call["q"][10], m.q[0])
    assert np.allclose(call["root_pos"][0], [0.1, 0.0, 0.793], atol=1e-6)
    assert float(quat_yaw(call["root_quat"][0])) == pytest.approx(-0.05, abs=1e-6)
    assert pelvis_pitch_deg(call["root_quat"][0]) == pytest.approx(1.0, abs=1e-3)
    assert np.allclose(call["root_pos"][10], m.root_pos[0], atol=1e-6) and np.allclose(call["root_quat"][10], m.root_quat[0], atol=1e-6)
    dxy = np.linalg.norm(np.diff(call["root_pos"][:11, :2], axis=0), axis=1).max()
    assert dxy <= 1.875 * float(np.linalg.norm([0.6, 0.2])) / 10 * 1.01  # spread over the lead-in, no one-step jump

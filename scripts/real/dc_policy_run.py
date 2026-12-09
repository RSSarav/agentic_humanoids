#!/usr/bin/env python3
"""DreamControl task policies as skills: describe one, run it in MuJoCo, or PRINT the operator's robot command.

Nothing here talks to the robot. `real` only prints: the policy is started by a person on the robot's computer with
scripts/real/robot/dc_policy_launch.py. Policies, their requirements and what was measured: docs/dc_policy_skills.md.

  export AH_DC_DIR=<DreamControl checkout>            # or --dc-dir; needed by `sim` only
  <python> scripts/real/dc_policy_run.py list
  <python> scripts/real/dc_policy_run.py step --skill dc_pick_side_ub --object-xy 0.405 -0.135 --support-top 0.90 \
      --pelvis-height 0.753 --out step.json           # the record a planner emits (our motion frame -> policy frame)
  <python> scripts/real/dc_policy_run.py sim --skill dc_pick_side_ub --target 0.39 -0.15 0.293 --hand fake
  <python> scripts/real/dc_policy_run.py real --step step.json --iface <interface> --hand right=tcp:<ip>

`sim` needs torch and mujoco (3.2 or newer), headless. `--hand fake` runs the loop in real time with our hand adapter
on an in-process fake Inspire hand and reports when the adapter's grasp fires relative to the reach; `--hand ramp`
closes the simulated fingers over --hand-close-s from the debounced command; default: the simulated (Dex3) fingers
follow the policy output directly, as in DreamControl's MuJoCo scripts.
Sample output of the `sim --hand fake` line above (fake hand empty: its close runs to the end):
  dc_pick_side_ub Pick_UB.pt  scene training  27-DoF  target [0.39, -0.15, 0.293]  11.0 s at 50 Hz
  robot: fixed base (upper-body policy)
  reach: first hand contact 5.10 s, closest 0.039 m at 5.24 s
  hand command (policy output < 0.5): grasp at 4.76 s
  object: off the support at 5.50 s, lift max 0.064 m, at the end 0.064 m, held at the end: True
  adapter: grasp request 4.76 s, commit 4.84 s, start 4.84 s, done 13.19 s (after the run ended), held False, took 8.349 s
  adapter calls: 1103, slowest 0.34 ms; loop late by at most 31.6 ms
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1].parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "real" / "robot"))

from agentic_humanoids.real.dc_policy import (  # noqa: E402
    PolicyStep,
    dc_dir,
    load_dc_policies,
    make_policy_step,
    object_to_motion_target,
    real_blockers,
    real_command,
)

TOOLS = ("dc_policy_launch.py", "dc_hand_adapter.py", "inspire_hand.py", "inspire_hand_sim.py")


def step_from_args(cfg, a) -> PolicyStep:
    """--step FILE, or --skill with --target (policy frame), --target-motion or --object-xy/--support-top."""
    if getattr(a, "step", None):
        return PolicyStep.model_validate_json(Path(a.step).read_text())
    if not a.skill or a.skill not in cfg.policies:
        raise SystemExit(f"--skill must be one of: {', '.join(cfg.policies)}")
    policy = cfg.policies[a.skill]
    h = a.pelvis_height if a.pelvis_height is not None else policy.target.base_height_m
    if a.target is not None:                              # already in the policy's frame
        x, y, z = a.target
        motion = (x, y, z + (h if policy.target.frame == "pelvis_start" else 0.0))
        return make_policy_step(cfg, a.skill, motion, pelvis_height_m=h)
    if a.object_xy is not None:
        if a.support_top is None:
            raise SystemExit("--object-xy needs --support-top")
        motion = object_to_motion_target(policy, tuple(a.object_xy), a.support_top)
    elif a.target_motion is not None:
        motion = tuple(a.target_motion)
    else:
        raise SystemExit("give --target, --target-motion or --object-xy with --support-top")
    if a.pelvis_height is None:
        raise SystemExit("a motion-frame target needs --pelvis-height (measured pelvis height above the soles)")
    return make_policy_step(cfg, a.skill, motion, pelvis_height_m=h, pelvis_xy_m=tuple(a.pelvis_xy),
                            pelvis_yaw_rad=a.pelvis_yaw)


def cmd_list(cfg, a) -> int:
    for sid, p in cfg.policies.items():
        t = p.target
        print(f"{sid:<18} {p.checkpoint:<18} {p.body:<5} obs {p.num_obs} act {p.num_actions}  target {t.frame} "
              f"x {list(t.x_range_m)} y {list(t.y_range_m)} z {t.z_fixed_m if t.z_fixed_m is not None else list(t.z_range_m)}")
        print(f"{'':<18} sim: {p.status.sim} - {' '.join(p.status.sim_note.split())}")
        print(f"{'':<18} real: {p.status.real}" + "".join(f"\n{'':<18}   blocker: {' '.join(b.split())}"
                                                             for b in p.status.real_blockers))
    return 0


def cmd_step(cfg, a) -> int:
    step = step_from_args(cfg, a)
    text = step.model_dump_json(indent=2)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0 if step.ok else 1


def cmd_sim(cfg, a) -> int:
    from agentic_humanoids.real.dc_policy_sim import SimOptions, run_policy_sim

    step = step_from_args(cfg, a)
    policy = cfg.policies[step.skill_id]
    for p in step.problems:
        print(f"note: {p}")
    opts = SimOptions(duration_s=a.seconds, robot_dof=a.dof, hand_source="ramp" if a.hand == "ramp" else "policy",
                      hand_close_s=a.hand_close_s, realtime=a.hand == "fake",
                      object_xy=tuple(a.sim_object_xy) if a.sim_object_xy else None)
    hands = stop = None
    if a.hand == "fake":
        import dc_hand_adapter as dha
        import inspire_hand_sim as fake

        h = cfg.hand_adapter
        block = dict(enumerate(a.fake_block)) if a.fake_block else None
        port, stop = fake.serve_tcp(fake.FakeHand(block=block))
        hands = dha.InspireHandAdapter(
            {s: dha.ih.Hand(f"{s}=tcp:127.0.0.1:{port}") for s in policy.hands.policy},
            settings=dict(speed=h.speed, force=h.force, contact_force=h.contact_force, fingers=h.fingers,
                          thumb_rot=h.thumb_rot, thumb_bend=h.thumb_bend, poll=h.poll_s, tol=h.tol, timeout=h.timeout_s),
            debounce_ticks=h.debounce_ticks)
    try:
        res = run_policy_sim(cfg, step.skill_id, dc_dir(a.dc_dir), tuple(step.target_policy_m), scene_name=a.scene,
                             opts=opts, hands=hands)
    finally:
        if hands is not None:
            hands.close()
            stop()
    s, m = res["summary"], res["meta"]
    sec = lambda v: "never" if v is None else f"{v:.2f} s"  # noqa: E731
    print(f"{step.skill_id} {policy.checkpoint}  scene {a.scene}  {m['robot_dof']}-DoF  target {step.target_policy_m}  "
          f"{m['duration_s']} s at {1 / m['control_dt_s']:.0f} Hz")
    if m["fixed_base"]:
        print("robot: fixed base (upper-body policy)")
    else:
        print(f"robot: stays up {s['stays_up']}, pelvis z min {s['pelvis_z_min']} m, tilt max "
              f"{s['pelvis_tilt_max_deg']} deg, xy drift {s['pelvis_xy_drift_end_m']} m")
    print(f"reach: first hand contact {sec(s['t_first_hand_contact'])}, closest {s['grip_obj_min_dist_m']} m at "
          f"{sec(s['t_min_dist'])}")
    print(f"hand command (policy output < {cfg.dreamcontrol.grasp_below}): grasp at {sec(s['t_grasp_cmd'])}"
          + (f", {len(s['hand_cmd_changes'])} changes" if len(s["hand_cmd_changes"]) > 1 else ""))
    print(f"object: off the support at {sec(s['t_off_platform'])}, lift max {s['lift_max_m']} m, at the end "
          f"{s['lift_end_m']} m, held at the end: {s['held_at_end']}")
    if hands is not None:
        g = lambda k: sec(s.get(f"t_adapter_grasp_{k}"))  # noqa: E731
        done = s.get("t_adapter_grasp_done")
        print(f"adapter: grasp request {g('request')}, commit {g('commit')}, start {g('start')}, done {g('done')}"
              f"{' (after the run ended)' if done is not None and done > m['duration_s'] else ''}, held "
              f"{s.get('adapter_grasp_held')}, took {s.get('adapter_grasp_took_s')} s")
        print(f"adapter calls: {hands.calls}, slowest {hands.slowest_call_s * 1e3:.2f} ms; loop late by at most "
              f"{m['loop_late_max_s'] * 1e3:.1f} ms")
    if a.out:
        Path(a.out).write_text(json.dumps(res))
        print(f"wrote {a.out}")
    return 0


def cmd_real(cfg, a) -> int:
    step = step_from_args(cfg, a)
    policy = cfg.policies[step.skill_id]
    blockers = real_blockers(step)
    print(f"{step.skill_id} ({policy.checkpoint}), target {step.target_policy_m} in the policy's frame "
          f"({step.target_frame}). THIS COMMAND ONLY PRINTS; nothing is sent to the robot.")
    if blockers:
        print("NO ROBOT COMMAND for this step:")
        for b in blockers:
            print(f"  - {' '.join(b.split())}")
        return 1
    hands = dict(h.split("=", 1) for h in a.hand) or {"right": "tcp:<right hand ip>"}
    t, o = policy.target, policy.object
    kw = dict(hands=hands, tools_dir=a.tools_dir)
    print(f"""
CHECKLIST (for the operator; none of this has been run on the robot)
 1. Copy {', '.join(TOOLS)} from scripts/real/robot/ into one folder on the robot's computer
    ({a.tools_dir}); AH_DC_DIR there = the DreamControl checkout with its deploy environment (torch, unitree_sdk2py).
 2. Robot standing under Unitree's own controller, NOT in debug mode and with no other deploy running: this policy
    sends waist and arm targets on rt/arm_sdk only; that controller keeps the legs and the balance.
 3. Object: {o.shape}, about {' x '.join(str(v) for v in o.size_m)} m, {o.mass_kg[0]}-{o.mass_kg[1]} kg in training
    (1.0 kg was not lifted in simulation). Its centre at target + {list(t.object_offset_m)} m (x forward, y left
    from the pelvis). Support top {t.above_support_m} m below the target height: {t.z_fixed_m - t.above_support_m:.3f} m
    above the pelvis origin, within {t.z_tolerance_m} m. The policy gets the fixed height {t.z_fixed_m} m, never a
    measured one.
 4. Hands: `inspire_hand.py status` answers for each hand below; the left hand closes and the right hand opens at start.
 5. Dry run first (no DDS, the robot does not move, the hands DO):
      {real_command(cfg, step, dry_run=True, **kw)}
 6. The run. It asks for a typed confirmation, moves the arms to the default pose, waits for button A, runs the policy
    for {step.policy_time_s} s; select or Ctrl-C ends it early. The ending turns the waist 1.3 rad and OPENS the right
    hand (DreamControl's own ending); add `--after hold` to keep the pose and the grasp instead:
      {real_command(cfg, step, iface=a.iface, **kw)}
 Measured in simulation only: {' '.join(policy.status.sim_note.split())}
 Not verified: anything on the robot; the Inspire hand in place of the simulated Dex3 hand; the hand's closing time
 against the policy's lift (the object leaves the support 0.74-0.80 s after the grasp command in simulation).""")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policies", default=None, help="default configs/real/dc_policies.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="the policies and what was verified")

    def target_args(p, with_step):
        if with_step:
            p.add_argument("--step", help="a step record written by `step --out`")
        p.add_argument("--skill")
        p.add_argument("--target", type=float, nargs=3, metavar=("X", "Y", "Z"), help="in the policy's frame")
        p.add_argument("--target-motion", type=float, nargs=3, metavar=("X", "Y", "Z"), help="in our motion frame")
        p.add_argument("--object-xy", type=float, nargs=2, metavar=("X", "Y"), help="object centre, our motion frame")
        p.add_argument("--support-top", type=float, help="height of the surface the object stands on")
        p.add_argument("--pelvis-height", type=float, help="pelvis origin above the soles (motion-frame targets)")
        p.add_argument("--pelvis-xy", type=float, nargs=2, default=(0.0, 0.0))
        p.add_argument("--pelvis-yaw", type=float, default=0.0, help="rad")

    p = sub.add_parser("step", help="print the policy-step record (JSON)")
    target_args(p, False)
    p.add_argument("--out")
    p = sub.add_parser("sim", help="run the policy in MuJoCo (headless)")
    target_args(p, True)
    p.add_argument("--dc-dir", help="DreamControl checkout (default AH_DC_DIR)")
    p.add_argument("--scene", default="training", choices=("training", "shipped"))
    p.add_argument("--dof", type=int, default=27, choices=(27, 29))
    p.add_argument("--hand", default="policy", choices=("policy", "fake", "ramp"))
    p.add_argument("--hand-close-s", type=float, default=2.0, help="with --hand ramp")
    p.add_argument("--fake-block", type=int, nargs=6, help="with --hand fake: angle at which an object stops each joint "
                   "(pinky ring middle index thumb_bend thumb_rot)")
    p.add_argument("--sim-object-xy", type=float, nargs=2, help="put the object here instead of at the target")
    p.add_argument("--seconds", type=float, help="default: the policy's policy_time_s")
    p.add_argument("--out", help="write rows + summary as JSON")
    p = sub.add_parser("real", help="PRINT the operator command and checklist; starts nothing")
    target_args(p, True)
    p.add_argument("--iface", default="<robot network interface>")
    p.add_argument("--hand", action="append", default=[], metavar="side=spec", help="e.g. right=tcp:IP[:PORT]")
    p.add_argument("--tools-dir", default="<tools folder>")
    a = ap.parse_args(argv)
    cfg = load_dc_policies(a.policies)
    return {"list": cmd_list, "step": cmd_step, "sim": cmd_sim, "real": cmd_real}[a.cmd](cfg, a)


if __name__ == "__main__":
    sys.exit(main())

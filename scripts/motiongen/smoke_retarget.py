"""Smoke/regression helper: retarget + refine the upstream reference samples (no diffusion). Usage:
  python scripts/motiongen/smoke_retarget.py RESULTS_NPY VARIANT [N]"""
import sys, time, json
import numpy as np
from agentic_humanoids.motiongen.config import load_config
from agentic_humanoids.motiongen.hints import denormalize_hint
from agentic_humanoids.motiongen.upstream_adapted.button_retarget import ButtonRetargeter, right_hand_fk
from agentic_humanoids.motiongen.upstream_adapted.button_refine import refine_approach, refine_stand

path, variant = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 2
cfg = load_config()
d = np.load(path, allow_pickle=True).item()
motion, hint = d["motion"][:n], d["hint"][:n]
t = time.time(); rt = ButtonRetargeter(cfg); print("init_s", round(time.time() - t, 1), flush=True)
for rep in range(2):
    t = time.time(); outs = rt.retarget(motion, hint, variant); print("retarget rep", rep, round(time.time() - t, 1), "s", flush=True)
for i, o in enumerate(outs):
    t = time.time()
    if o.reject_reason: print(i, "retarget reject", o.reject_reason, o.hit_pos); continue
    r = (refine_approach(rt.chain, o.global_position, o.global_orientation, o.joints, o.grab_idx, cfg) if variant == "approach"
         else refine_stand(rt.chain, o.joints, o.grab_idx, cfg))
    if "reject" in r: print(i, "refine reject", r["reject"]); continue
    h = right_hand_fk(rt.chain, r["joints"], r["root_pos"], r["root_quat"])[r["grab_idx"]]
    print(i, "grab", o.grab_idx, "->", r["grab_idx"], "T", r["joints"].shape, "hit", o.hit_pos.round(3), "fk_hand", h.round(3),
          "refine_s", round(time.time() - t, 1), {k: r[k] for k in ("n_iters", "final_cost") if k in r}, flush=True)

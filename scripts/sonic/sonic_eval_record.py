#!/usr/bin/env python3
"""Run SONIC's ``gear_sonic/eval_agent_trl.py`` unmodified, recording per-step trajectories to an ``.npz``.

The recorder is installed as a runtime monkeypatch right after Isaac Lab's ``AppLauncher`` starts (Isaac modules
cannot be imported earlier), so nothing under ``submodules/`` is changed. When ``SONIC_EVAL_RECORD`` names a file, each
evaluation step appends:

- ``robot_q`` / ``ref_q``: robot and reference joint positions, Isaac Lab joint order, shape ``(steps, envs, 29)``;
- ``robot_body`` / ``ref_body``: world positions of SONIC's 14 tracked bodies, ``(steps, envs, 14, 3)``;
- ``motion_ids``, ``frame`` (motion start step + time step) and ``terminated`` per env;
- metadata ``joint_names``, ``body_names``, ``motion_keys``.

The file is written when the ``im_eval`` callback saves its metrics. ``agentic_humanoids.eval.telemetry.load_compat_traj``
reads this layout. Launch through ``scripts/sonic/run_sonic_eval_record.sh``, which sets the GPU, environment and
Hydra flags exactly like ``scripts/sonic/run_sonic_eval.sh``.

Example (command line; needs one idle GPU and the ``sonic`` env)::

    scripts/sonic/run_sonic_eval_record.sh "$PWD/runs/ik/radius_sonic_c/motions.pkl" runs/ik/radius_sonic_c/eval 38 \\
        '++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file=dummy' '++use_encoder=g1'
    # -> runs/ik/radius_sonic_c/eval/{metrics_eval.json, traj.npz, eval.log}

The pure helper is testable without Isaac:

>>> import numpy as np
>>> stack_buffers({"robot_q": [np.zeros((2, 29)), np.ones((2, 29))], "frame": []})["robot_q"].shape
(2, 2, 29)
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
SONIC = REPO / "submodules" / "GR00T-WholeBodyControl"
RECORD = os.environ.get("SONIC_EVAL_RECORD")


def log(msg: str) -> None:
    """Print a tagged, flushed log line.

    >>> log("hello")
    [sonic_eval_record] hello
    """
    print(f"[sonic_eval_record] {msg}", flush=True)


def stack_buffers(buf: dict) -> dict:
    """Stack the per-step lists of a recording buffer into arrays, skipping empty channels.

    >>> import numpy as np
    >>> out = stack_buffers({"terminated": [np.array([False]), np.array([True])], "ref_q": []})
    >>> sorted(out), out["terminated"].tolist()
    (['terminated'], [[False], [True]])
    """
    import numpy as np

    return {k: np.stack(v) for k, v in buf.items() if v}


def install_recorder(path: str) -> None:
    """Wrap SONIC's ``ImEvalCallback`` so every eval step is buffered and saved to ``path`` with the metrics.

    Needs a running Isaac Sim app (called from the ``AppLauncher`` hook in :func:`main`); not runnable standalone.
    """
    import numpy as np
    from gear_sonic.trl.callbacks import im_eval_callback as imc

    buf: dict = {"robot_q": [], "ref_q": [], "robot_body": [], "ref_body": [], "motion_ids": [], "frame": [],
                 "terminated": []}
    meta: dict = {}
    orig_post = imc.ImEvalCallback._post_eval_env_step
    orig_save = imc.ImEvalCallback.save_metrics_eval

    def post(self, actor_state):
        mc = self.env.motion_command
        if not meta:
            meta["joint_names"] = np.array(list(mc.robot.data.joint_names))
            meta["body_names"] = np.array(list(mc.cmd_body_names))
            ml = self.env._motion_lib
            keys = getattr(ml, "_motion_data_keys", None)
            if keys is None:
                keys = getattr(ml, "curr_motion_keys", [])
            meta["motion_keys"] = np.array([str(x) for x in list(keys)])
        buf["robot_q"].append(mc.robot_joint_pos.detach().cpu().numpy().astype(np.float32))
        buf["ref_q"].append(mc.joint_pos.detach().cpu().numpy().astype(np.float32))
        buf["robot_body"].append(mc.robot_body_pos_w.detach().cpu().numpy().astype(np.float32))
        buf["ref_body"].append(mc.body_pos_w.detach().cpu().numpy().astype(np.float32))
        buf["motion_ids"].append(mc.motion_ids.detach().cpu().numpy())
        buf["frame"].append((mc.motion_start_time_steps + mc.time_steps).detach().cpu().numpy())
        out = orig_post(self, actor_state)
        buf["terminated"].append(self.terminate_state.detach().cpu().numpy().astype(bool))
        return out

    def save(self, metrics_eval):
        orig_save(self, metrics_eval)
        arrs = stack_buffers(buf)
        arrs.update(meta)
        np.savez_compressed(path, **arrs)
        log(f"saved {path} ({ {k: v.shape for k, v in arrs.items()} })")

    imc.ImEvalCallback._post_eval_env_step = post
    imc.ImEvalCallback.save_metrics_eval = save
    log(f"will write {path}")


def main() -> None:
    """Run ``eval_agent_trl.py`` with the recorder hooked into ``AppLauncher`` (arguments are Hydra overrides)."""
    os.chdir(SONIC)
    sys.path.insert(0, str(SONIC))
    import isaaclab  # noqa: F401  (sets up the lazy isaaclab.* namespace, as the eval script does)
    from isaaclab.app import AppLauncher

    orig = AppLauncher.__init__

    def patched(self, *a, **k):
        orig(self, *a, **k)
        if RECORD:
            install_recorder(RECORD)

    AppLauncher.__init__ = patched  # the same class object the eval script imports later
    log(f"RECORD={RECORD}")
    script = str(SONIC / "gear_sonic" / "eval_agent_trl.py")
    sys.argv = [script] + sys.argv[1:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()

"""Isaac/SONIC launch helpers for :class:`~agentic_humanoids.tracking.sonic_tracker.SonicTracker`.

* :func:`hydra_overrides` - the Hydra overrides that turn SONIC's ``eval_agent_trl.py`` into a single-env,
  DR/corruption-configurable runtime with a placeholder motion file (pure python, unit-tested).
* :func:`gpu_env` - which ``CUDA_VISIBLE_DEVICES`` to export (pure python).
* :func:`install_app_hooks` - wrap ``AppLauncher.__init__`` so that, once Kit is up, we can patch SONIC's env cfg
  (PhysX enhanced determinism) and inject the ``sim`` task scene, all from outside the submodule.
* :func:`fds_to_file` - send C++-level stdout/stderr (Kit) to a log file.

Example:
    >>> from agentic_humanoids.tracking.config import TrackerConfig
    >>> ov = hydra_overrides(TrackerConfig(), "/tmp/p.pkl", "/tmp/w")
    >>> "++num_envs=1" in ov, "++use_encoder=g1" in ov
    (True, True)
"""

from __future__ import annotations

import contextlib
import os
import sys

from agentic_humanoids.tracking.config import TrackerConfig

APP_LAUNCHER_LOCK = "/tmp/isaaclab_app_launcher.lock"

#: SONIC termination terms other than the library ``time_out`` (``gear_sonic/envs/manager_env/mdp/terminations.py``
#: ``TerminationsCfg``).  ``sonic_terminations: false`` pops them through SONIC's own ``train_only_terminations`` list
#: (``eval_agent_trl.py`` removes every listed term before building the env; absent names are ignored).
SONIC_TERMINATION_TERMS = (
    "anchor_pos", "anchor_ori", "anchor_ori_full", "ee_body_pos", "anchor_pos_xy", "foot_pos_xyz",
    "cumm_body_pos_error", "cumm_body_ori_error", "cumm_body_pos_error_local", "cumm_body_ori_error_local",
)

_DR_KEYS = {
    "friction_static": "physics_material.params.static_friction_range",
    "friction_dynamic": "physics_material.params.dynamic_friction_range",
    "mass_scale": "randomize_rigid_body_mass.params.mass_distribution_params",
    "joint_default_pos": "add_joint_default_pos.params.pos_distribution_params",
}


def hydra_overrides(c: TrackerConfig, placeholder: str, work: str, smpl_placeholder: str | None = None) -> list[str]:
    """Hydra overrides for SONIC's eval entry point.

    Every robustness feature is a switch: startup DR (``domain_randomization``), observation corruption
    (``observation_corruption``), push events (``push_events``) and SONIC's eval terminations (``sonic_terminations``;
    off = only the library ``time_out`` term is kept, falls are then caught by our fall guard).

    Args:
        c: tracker config (DR, corruption, push events, terminations, encoder, seed, num_envs, checkpoint).
        placeholder: motion-lib PKL used to build the env (a standing clip).
        work: scratch directory for SONIC's eval outputs / hydra run dir.
        smpl_placeholder: SMPL PKL for the placeholder (``{"stand": record}``); required by SONIC when ``use_encoder``
            is ``smpl`` (its encoder sampling divides by zero for a motion without SMPL data). ``None`` = SONIC's zero
            ``dummy`` data (g1 / teleop encoders).

    Example:
        >>> ov = hydra_overrides(TrackerConfig(domain_randomization=True, dr={"mass_scale": [0.9, 1.1]}), "p.pkl", "w")
        >>> [o for o in ov if "mass_distribution" in o]
        ['++manager_env.events.randomize_rigid_body_mass.params.mass_distribution_params=[0.9,1.1]']
        >>> [o for o in hydra_overrides(TrackerConfig(sonic_terminations=False), "p", "w") if "terminations" in o][1][:62]
        '++manager_env.config.train_only_terminations=[anchor_pos,ancho'
        >>> [o.split("=")[1] for o in hydra_overrides(TrackerConfig(use_encoder="smpl"), "p", "w", "s.pkl") if "smpl_motion_file" in o]
        ['s.pkl']
    """
    removed = ["compliance_force_push"]
    if not c.push_events:
        removed.append("push_robot")
    if not c.domain_randomization:
        removed += ["physics_material", "add_joint_default_pos", "base_com", "randomize_rigid_body_mass"]
    ov = [
        f"+checkpoint={c.path(c.checkpoint)}",
        "+headless=True",
        "++eval_callbacks=im_eval",
        "++run_eval_loop=False",
        f"++num_envs={int(c.num_envs)}",
        f"++seed={c.seed}",
        f"++use_encoder={c.use_encoder}",
        f"++manager_env.observations.policy.enable_corruption={c.observation_corruption}",
        f"++manager_env.observations.tokenizer.enable_corruption={c.observation_corruption}",
        "+manager_env/terminations=tracking/eval",
        f"++manager_env.commands.motion.motion_lib_cfg.motion_file={placeholder}",
        f"++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file={smpl_placeholder or 'dummy'}",
        "++manager_env.commands.motion.motion_lib_cfg.adaptive_sampling.enable=False",
        f"++eval_output_dir={work}/launch",
        f"hydra.run.dir={work}/launch/hydra",
        "++manager_env.config.train_only_events=[" + ",".join(removed) + "]",
    ]
    if not c.sonic_terminations:
        ov.append("++manager_env.config.train_only_terminations=[" + ",".join(SONIC_TERMINATION_TERMS) + "]")
    if c.enable_cameras:
        ov.append("++manager_env.config.enable_cameras=True")
    if c.domain_randomization:
        for k, v in (c.dr or {}).items():
            if k not in _DR_KEYS:
                raise ValueError(f"unknown dr key {k}; valid: {sorted(_DR_KEYS)}")
            ov.append(f"++manager_env.events.{_DR_KEYS[k]}=[{float(v[0])},{float(v[1])}]")
    return ov


def gpu_env(cfg_gpu: int | None, environ: dict | None = None) -> str | None:
    """Value to export as ``CUDA_VISIBLE_DEVICES`` (``None`` = leave the environment alone).

    Leaves it alone when the caller already set it (``run_job.sh`` does) or runs in a bwrap GPU namespace
    (``AH_ISOLATE=bwrap``: the one visible GPU is ordinal 0).  Otherwise ``cfg.gpu``, else ``$AH_GPU``.

    Raises:
        ValueError: no GPU chosen anywhere (refuse to grab an arbitrary, possibly busy, GPU).

    Example:
        >>> gpu_env(None, {"CUDA_VISIBLE_DEVICES": "1"}) is None, gpu_env(3, {}), gpu_env(None, {"AH_GPU": "2"})
        (True, '3', '2')
    """
    env = os.environ if environ is None else environ
    if "CUDA_VISIBLE_DEVICES" in env or env.get("AH_ISOLATE") == "bwrap":
        return None
    if cfg_gpu is not None:
        return str(cfg_gpu)
    if env.get("AH_GPU"):
        return str(env["AH_GPU"])
    raise ValueError("no GPU chosen: launch through scripts/remote/clifford/run_job.sh, or set "
                     "CUDA_VISIBLE_DEVICES / AH_GPU / tracking.gpu")


def install_app_hooks(deterministic: bool, scene_yaml: str | None, props: list | None,
                      extra: list | None = None) -> None:
    """Wrap ``AppLauncher.__init__``: after Kit starts, enable PhysX enhanced determinism and/or inject the
    ``sim`` task scene and props (``sim.scene_builder.install_scene_patch``; props alone also work without a scene
    YAML) into SONIC's scene cfg, then call each ``extra`` hook (no arguments; e.g. perception wrapping
    ``MySceneCfg`` to add a camera).

    Needs the sonic env (Isaac Lab); call before SONIC's script creates the ``AppLauncher``.

    Example (sonic env, before launch)::

        install_app_hooks(True, "configs/scenes/button.yaml", [], extra=[add_torso_camera])   # -> None
        # once SONIC creates its AppLauncher: PhysX enhanced determinism is on, MySceneCfg gains `button_scene`,
        # and the Kit log shows "[sim.scene_builder] added ['button_scene']"
    """
    from isaaclab.app import AppLauncher

    orig_init = AppLauncher.__init__

    def patched(self_, *a, **k):
        orig_init(self_, *a, **k)
        if deterministic:
            from gear_sonic.envs.manager_env import modular_tracking_env_cfg as mod

            orig_os = mod.ModularTrackingEnvCfg.override_settings

            def override_settings(cfg):
                orig_os(cfg)
                cfg.sim.physx.enable_enhanced_determinism = True

            mod.ModularTrackingEnvCfg.override_settings = override_settings
        if scene_yaml or props:
            from agentic_humanoids.sim.config import ButtonSceneConfig
            from agentic_humanoids.sim.scene_builder import PropSpec, install_scene_patch

            install_scene_patch(ButtonSceneConfig.from_yaml(scene_yaml) if scene_yaml else None,
                                [PropSpec(**p) for p in (props or [])])
        for fn in extra or []:
            fn()

    AppLauncher.__init__ = patched


@contextlib.contextmanager
def fds_to_file(path: str):
    """Redirect OS-level stdout/stderr (Isaac Sim/Kit print from C++) to ``path`` for a block.

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "x.log")
        >>> with fds_to_file(p):
        ...     _ = os.write(1, b"hidden\\n")
        >>> open(p).read()
        'hidden\\n'
    """
    sys.stdout.flush()
    sys.stderr.flush()
    f = open(path, "ab")
    saved = (os.dup(1), os.dup(2))
    try:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        os.close(saved[0])
        os.close(saved[1])
        f.close()


def fix_lock_mode() -> None:
    """Make sure ``/tmp/isaaclab_app_launcher.lock`` exists with mode 0666 (shared-host trap).  Returns ``None``.

    Example:
        >>> fix_lock_mode() is None
        True
    """
    try:
        if not os.path.exists(APP_LAUNCHER_LOCK):
            open(APP_LAUNCHER_LOCK, "a").close()
        os.chmod(APP_LAUNCHER_LOCK, 0o666)
    except OSError:
        pass


def verify_checkpoint(path: str, expected_sha256: str | None) -> str:
    """SHA-256 of the checkpoint; raises ``ValueError`` if ``expected_sha256`` is given and differs (issue 054).

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "c.pt"); _ = open(p, "wb").write(b"abc")
        >>> verify_checkpoint(p, None)[:12]
        'ba7816bf8f01'
    """
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    got = h.hexdigest()
    if expected_sha256 and got != expected_sha256:
        raise ValueError(f"checkpoint {path} sha256 {got} != expected {expected_sha256}")
    return got



def git_revision(path: str) -> dict:
    """Read-only git provenance of the checkout at ``path``: ``{"sha": str | None, "dirty": bool | None}``.

    Uses ``git rev-parse HEAD`` and ``git diff --quiet HEAD`` (neither changes repository state); ``None`` when git
    or the repository is unavailable.  Recorded in telemetry metadata (issue 056).

    Example:
        >>> r = git_revision(".")
        >>> sorted(r), (r["sha"] is None or len(r["sha"]) == 40)
        (['dirty', 'sha'], True)
    """
    import subprocess

    out: dict = {"sha": None, "dirty": None}
    try:
        r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            out["sha"] = r.stdout.strip()
            d = subprocess.run(["git", "-C", str(path), "diff", "--quiet", "HEAD", "--"], capture_output=True,
                               timeout=30)
            out["dirty"] = d.returncode != 0
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def config_hash(cfg: dict) -> str:
    """Short SHA-256 of a config dict (sorted-key JSON); identical configs give identical hashes (issue 056 meta).

    Example:
        >>> config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1}), len(config_hash({}))
        (True, 16)
    """
    import hashlib
    import json

    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]

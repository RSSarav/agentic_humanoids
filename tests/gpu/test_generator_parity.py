"""M2 GPU parity gate: the profile-driven ``generic`` DreamControlGenerator reproduces the pre-refactor engines exactly
(marker ``gpu``; trajgen env, one GPU, deterministic XLA; ~1 h with the grid).

The gate for switching ``configs/motiongen/profiles.yaml generator_impl`` to ``generic`` (and for deleting
``pipelines/button.ButtonEngine`` and ``pick/pipeline.PickEngine``, plan_generalist_mvp section 2):

* ``test_candidates_bit_identical``: press_button (walk-up), press_button_stand, pick_side_table (stand + approach) and
  pick_ground at K = 8, seeds 0 and 1: every candidate of ``impl="generic"`` equals ``impl="legacy"`` (the engines)
  with max |dq| = 0 on q27, root position and root quaternion, and identical contact frames and reject reasons, and
  both equal the capture made BEFORE the refactor (``AH_M2_PARITY_REF=<npz>``, see below). "legacy" alone is not
  pre-refactor code (ButtonEngine / PickEngine now call the M2 contact rules through shims), so the test FAILS when
  the capture is missing; ``AH_M2_PARITY_ALLOW_NO_REF=1`` runs the generic-vs-legacy check alone (not the gate).
* ``test_press_grid_accepted_count``: the 049 press benchmark grid (``configs/motiongen/bench.yaml``, the reachable
  cells x its seeds = 81 requests, asserted) through ``generate_motion`` with each impl: the same SUCCEEDED count, the
  same selected candidate and the same number of valid candidates per request. With ``AH_M2_PARITY_GRID_REF=<json>``
  (a pre-refactor grid capture, ``--capture-grid`` below) both are also compared with it row by row; without it the
  test prints that the pre-refactor comparison was not made.

Pre-refactor capture (run from a checkout of the M2 base commit, copying this file there; capture mode only uses the
engine APIs that existed before M2, ``pipelines.button.get_engine`` and ``pick.pipeline.PickEngine``)::

    scripts/remote/clifford/run_job.sh <gpu> logs/m2_parity_capture.log env XLA_FLAGS=--xla_gpu_deterministic_ops=true \\
        PYTHONPATH=src .envs/trajgen/bin/python tests/gpu/test_generator_parity.py --capture runs/motiongen/m2_parity_ref.npz

The pre-refactor grid rows (same base checkout; about as long as the grid test itself)::

    scripts/remote/clifford/run_job.sh <gpu> logs/m2_parity_grid_capture.log env XLA_FLAGS=--xla_gpu_deterministic_ops=true \\
        PYTHONPATH=src .envs/trajgen/bin/python tests/gpu/test_generator_parity.py --capture-grid runs/motiongen/m2_grid_ref.json

Run the gate (on the M2 branch)::

    scripts/remote/clifford/run_job.sh <gpu> logs/m2_parity.log env AH_M2_PARITY_REF=runs/motiongen/m2_parity_ref.npz \\
        AH_M2_PARITY_GRID_REF=runs/motiongen/m2_grid_ref.json \\
        PYTHONPATH=src .envs/trajgen/bin/python -m pytest -p no:cacheprovider -m gpu tests/gpu/test_generator_parity.py -s
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

K = 8
SEEDS = (0, 1)
#: (skill, catalogue variant, bundle, right-handed robot_base generation target)
CASES = [
    ("press_button", "approach", "press_approach", (1.60, -0.15, 1.00)),
    ("press_button_stand", "stand", "press_stand", (0.30, -0.15, 1.00)),
    ("pick_side_table", "stand", "pick_side_stand", (0.30, -0.15, 0.92)),
    ("pick_side_table", "approach", "pick_side_approach", (0.90, -0.15, 0.92)),
    ("pick_ground", "approach", "pick_ground", (0.80, -0.15, 0.30)),
]
ARRAYS = ("q27", "root_pos", "root_quat_wxyz")
#: reachable requests of the 049 press grid (plan_generalist_mvp M2 acceptance: "the 81-request press grid")
GRID_REQUESTS = 81
DET = {"generation": {"deterministic": {"xla": True}}}


def _key(case, seed: int, i: int, name: str) -> str:
    return f"{case[2]}/s{seed}/c{i}/{name}"


def _sampling(skill: str, variant: str, bundle: str) -> dict:
    """The sampling options generate_motion would use (the bundle's sampling profile, no request overrides)."""
    from agentic_humanoids.motiongen.config import load_config
    from agentic_humanoids.motiongen.profiles import load_profiles, resolve
    from agentic_humanoids.schemas.api import MotionRequest

    b = load_profiles().bundles[bundle]
    cfg = resolve("config", b.config)(load_config())
    req = MotionRequest(skill_id=skill, target={"position": [0.3, -0.15, 1.0]}, options={"variant": variant})
    return resolve("sampling", b.sampling)(req, cfg, skill, b)


@pytest.fixture(scope="module")
def models():
    pytest.importorskip("torch")
    pytest.importorskip("jax")
    from agentic_humanoids.motiongen.api import load_models

    m = load_models(DET)
    assert "xla" in m.determinism["applied"], m.determinism
    return m


def _run(models, impl: str, case, seed: int) -> dict:
    from agentic_humanoids.motiongen.generators import GenerationJob
    from agentic_humanoids.motiongen.generators.dreamcontrol import DreamControlGenerator

    skill, variant, bundle, tgt = case
    job = GenerationJob(skill_id=skill, variant=variant, bundle=bundle, seed=seed, k=K, target_gen_rb=tgt,
                        sampling=_sampling(skill, variant, bundle))
    return DreamControlGenerator(models=models, impl=impl).generate(job)


def _max_dq(a: dict, b: dict) -> float:
    return max(float(np.max(np.abs(np.asarray(a[n], np.float64) - np.asarray(b[n], np.float64)))) for n in ARRAYS)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("case", CASES, ids=[c[2] for c in CASES])
def test_candidates_bit_identical(models, case, seed):
    leg, gen = _run(models, "legacy", case, seed), _run(models, "generic", case, seed)
    assert len(leg["candidates"]) == len(gen["candidates"]) == K
    ref_path = os.environ.get("AH_M2_PARITY_REF")
    if not ref_path and os.environ.get("AH_M2_PARITY_ALLOW_NO_REF") != "1":
        pytest.fail("AH_M2_PARITY_REF is not set: the gate needs the pre-refactor capture (module docs, --capture); "
                    "AH_M2_PARITY_ALLOW_NO_REF=1 runs the generic-vs-legacy check alone")
    ref = np.load(ref_path, allow_pickle=False) if ref_path else None
    worst = 0.0
    for a, b in zip(leg["candidates"], gen["candidates"]):
        assert a["candidate_index"] == b["candidate_index"]
        assert a["contact_frame"] == b["contact_frame"] and list(a["reject_reasons"]) == list(b["reject_reasons"])
        worst = max(worst, _max_dq(a, b))
        if ref is not None:
            for n in ARRAYS:
                r = ref[_key(case, seed, a["candidate_index"], n)]
                assert float(np.max(np.abs(np.asarray(a[n], np.float64) - r))) == 0.0, (case[2], seed, n, "legacy")
                assert float(np.max(np.abs(np.asarray(b[n], np.float64) - r))) == 0.0, (case[2], seed, n, "generic")
    print(f"{case[2]} seed {seed}: max |dq| generic vs legacy = {worst:.3e}, ref={'yes' if ref is not None else 'no'}")
    assert worst == 0.0


def _grid_requests() -> list[dict]:
    """The reachable requests of the 049 press grid (functions that exist before and after M2)."""
    from agentic_humanoids.motiongen.api import request_reachability
    from agentic_humanoids.motiongen.bench import build_cells, load_bench_config
    from agentic_humanoids.schemas.api import MotionRequest

    bc = load_bench_config()
    reqs = []
    for cell in build_cells(bc):
        for seed in bc["seeds"]:
            r = {"request_id": f"{cell.cell_id}_s{seed}", "skill_id": cell.skill_id, "seed": int(seed),
                 "num_candidates": int(bc["k"]),
                 "target": {"position": list(cell.target), "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}
            if request_reachability(MotionRequest.model_validate(r))["reachable"]:
                reqs.append(r)
    return reqs


def _grid_row(res) -> list:
    return [res.state.value, res.selected_index, sum(c.valid for c in res.candidates)]


def test_press_grid_accepted_count(models, tmp_path):
    from agentic_humanoids.motiongen.api import LoadedModels, generate_motion
    from agentic_humanoids.motiongen.generators.dreamcontrol import DreamControlGenerator

    reqs = _grid_requests()
    assert len(reqs) == GRID_REQUESTS, f"press grid has {len(reqs)} reachable requests, the M2 gate is {GRID_REQUESTS}"
    out = {}
    for impl in ("legacy", "generic"):
        lm = LoadedModels(engine=models.engine, determinism=models.determinism,
                          generators={"dreamcontrol": DreamControlGenerator(models=models, impl=impl)})
        rows = []
        for r in reqs:
            res = generate_motion({**r, "options": {"out_dir": str(tmp_path / impl)}}, models=lm, cfg=DET)
            rows.append(_grid_row(res))
        out[impl] = rows
    grid_ref = os.environ.get("AH_M2_PARITY_GRID_REF")
    if grid_ref:
        ref = json.loads(Path(grid_ref).read_text())
        assert [r["request_id"] for r in reqs] == list(ref), "grid requests differ from the capture"
        out["pre_m2"] = [ref[r["request_id"]] for r in reqs]
    n_ok = {k: sum(s == "SUCCEEDED" for s, _, _ in v) for k, v in out.items()}
    print(f"press grid: {len(reqs)} requests, SUCCEEDED {n_ok}"
          + ("" if grid_ref else " (pre-refactor comparison NOT made: AH_M2_PARITY_GRID_REF unset)"))
    assert out["legacy"] == out["generic"], n_ok
    if grid_ref:
        assert out["generic"] == out["pre_m2"], n_ok


# ------------------------------------------------------------------------------------------- pre-refactor capture
#: the pre-M2 engine arguments of the CASES bundles (the capture cannot read profiles.yaml on the base commit)
PRESS_VARIANT = {"press_approach": "approach", "press_stand": "stand"}
PICK_PROFILE = {"pick_side_stand": "side_stand", "pick_side_approach": "side_approach", "pick_ground": "ground"}


def _sampling_pre_m2(skill: str, bundle: str) -> dict:
    """Sampling options the way pre-M2 API-1 built them (functions that exist before and after M2)."""
    from agentic_humanoids.motiongen.api import _sampling_params
    from agentic_humanoids.motiongen.config import load_config
    from agentic_humanoids.motiongen.pick.api import pick_sampling_params
    from agentic_humanoids.motiongen.pick.config import load_pick_config
    from agentic_humanoids.schemas.api import MotionRequest

    req = MotionRequest(skill_id=skill, target={"position": [0.3, -0.15, 1.0]})
    if bundle in PRESS_VARIANT:
        return _sampling_params(req, load_config(), skill)
    return pick_sampling_params(req, load_config(), PICK_PROFILE[bundle], load_pick_config())


def test_sampling_profiles_match_the_pre_m2_layering():
    for skill, variant, bundle, _ in CASES:
        assert _sampling(skill, variant, bundle) == _sampling_pre_m2(skill, bundle), bundle


def capture(path: str) -> None:
    """Write every candidate's arrays of CASES x SEEDS with the pre-M2 engine APIs (runs on the base commit too)."""
    from agentic_humanoids.motiongen.determinism import determinism_plan, enable_determinism
    from agentic_humanoids.motiongen.config import load_config

    enable_determinism(**determinism_plan(load_config(DET)))
    from agentic_humanoids.motiongen.pick.pipeline import PickEngine
    from agentic_humanoids.motiongen.pipelines.button import get_engine

    eng = get_engine()
    peng = PickEngine(base=eng)
    arrays = {}
    for case in CASES:
        skill, variant, bundle, tgt = case
        for seed in SEEDS:
            params = _sampling_pre_m2(skill, bundle)
            if bundle in PRESS_VARIANT:
                run = eng.run(tgt, "robot_base", PRESS_VARIANT[bundle], seed, K, params=params)
            else:
                run = peng.run(tgt, skill, seed, K, profile=PICK_PROFILE[bundle], params=params)
            for c in run["candidates"]:
                for n in ARRAYS:
                    arrays[_key(case, seed, c["candidate_index"], n)] = np.asarray(c[n], np.float64)
            print(bundle, seed, len(run["candidates"]), flush=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    print("wrote", path, len(arrays), "arrays")


def capture_grid(path: str) -> None:
    """Write ``{request_id: [state, selected_index, n_valid]}`` of the press grid with the checkout's own
    ``generate_motion`` (run on the M2 base commit for the pre-refactor rows)."""
    import tempfile

    from agentic_humanoids.motiongen.api import generate_motion, load_models

    models = load_models(DET)
    rows = {}
    with tempfile.TemporaryDirectory() as tmp:
        for r in _grid_requests():
            res = generate_motion({**r, "options": {"out_dir": tmp}}, models=models, cfg=DET)
            rows[r["request_id"]] = _grid_row(res)
            print(r["request_id"], rows[r["request_id"]], flush=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rows, indent=1))
    print("wrote", path, len(rows), "requests,", sum(v[0] == "SUCCEEDED" for v in rows.values()), "SUCCEEDED")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--capture":
        capture(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "--capture-grid":
        capture_grid(sys.argv[2])
    else:
        sys.exit("usage: test_generator_parity.py --capture <out.npz> | --capture-grid <out.json>")

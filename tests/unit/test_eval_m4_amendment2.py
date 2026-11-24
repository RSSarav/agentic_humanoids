"""Protocol amendment 2 + GPU packing: fan_out slots per GPU, packed run_job launches, grid v2 = API-2's workspace query,
E2 precomputed API-1 candidate sets, the launch plan and the API-2 tracking figure (CPU only, no GPU)."""

from __future__ import annotations

import json
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.eval.expand import ALL_PRESENT, expand
from agentic_humanoids.eval.launcher import GpuJob, LaunchResult, fan_out
from agentic_humanoids.eval.protocol import amendment_files_hash, bundle_hash, load_cells, load_protocol, protocol_files
from agentic_humanoids.eval.sweep_config import SweepConfig, load_sweep_config

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- 1. packing: fan_out slots ------------------------------
class SlotFake:
    """Fake launcher: jobs run for ``steps`` polls; GPUs in ``foreign`` always refuse (a process that is not ours)."""

    def __init__(self, foreign=(), steps=3, cap=None):
        self.foreign, self.steps, self.cap = set(foreign), steps, cap
        self.live: dict[str, tuple[int, int]] = {}
        self.peak: dict[int, int] = {}
        self.order: list[int] = []
        self.n = 0

    def launch(self, gpu, log, cmd):
        on_gpu = sum(1 for g, _ in self.live.values() if g == gpu)
        if gpu in self.foreign or (self.cap is not None and on_gpu >= self.cap):
            return LaunchResult("busy", None, f"GPU {gpu} refused")
        self.n += 1
        h = f"h{self.n}"
        self.live[h] = (gpu, 0)
        self.order.append(gpu)
        self.peak[gpu] = max(self.peak.get(gpu, 0), on_gpu + 1)
        return LaunchResult("started", h, "")

    def poll(self, h):
        g, k = self.live[h]
        if k + 1 >= self.steps:
            del self.live[h]
            return 0
        self.live[h] = (g, k + 1)
        return None


def _jobs(n):
    return [GpuJob(f"j{i}", ["w", f"j{i}"], f"logs/x{i}.log") for i in range(n)]


def test_fan_out_packs_up_to_jobs_per_gpu_and_fills_slot0_first():
    L = SlotFake()
    out = fan_out(_jobs(6), [4, 5], L, max_procs=10, jobs_per_gpu=2, sleep=lambda s: None)
    assert all(o.ok for o in out)
    assert L.peak == {4: 2, 5: 2}                       # two of our jobs per GPU, never three
    assert L.order[:2] == [4, 5]                        # slot 0 of every GPU before a second job on any GPU
    assert {(o.gpu, o.slot) for o in out} == {(4, 0), (5, 0), (4, 1), (5, 1)}


def test_fan_out_max_procs_counts_processes_and_one_per_gpu_default():
    L = SlotFake()
    fan_out(_jobs(6), [4, 5], L, max_procs=3, jobs_per_gpu=2, sleep=lambda s: None)
    assert sum(L.peak.values()) <= 4 and max(L.peak.values()) == 2
    L1 = SlotFake()
    fan_out(_jobs(4), [4, 5], L1, max_procs=10, sleep=lambda s: None)        # jobs_per_gpu = 1 (default)
    assert L1.peak == {4: 1, 5: 1}


def test_fan_out_never_starts_on_a_refused_gpu_and_backs_it_off():
    L = SlotFake(foreign={8})
    out = fan_out(_jobs(4), [8, 6], L, max_procs=4, jobs_per_gpu=2, busy_retry_s=1e9, sleep=lambda s: None)
    assert all(o.ok and o.gpu == 6 for o in out) and 8 not in L.peak
    assert any("GPU 8 refused" in m for o in out for m in o.messages)
    L2 = SlotFake(cap=1)                                # run_job.sh cap/memory floor answers exit 3 for the 2nd slot
    out2 = fan_out(_jobs(3), [6], L2, max_procs=4, jobs_per_gpu=2, busy_retry_s=0.0, sleep=lambda s: None)
    assert all(o.ok for o in out2) and L2.peak == {6: 1}


def test_share_env_and_sweep_config_defaults():
    c = load_sweep_config()
    assert c.jobs_per_gpu == 2 and c.max_procs == len(c.gpus) * c.jobs_per_gpu
    assert not {0, 8} & set(c.gpus)
    assert c.share_env() == {"AH_GPU_SHARE": "2", "AH_GPU_MIN_FREE_MIB": str(c.gpu_min_free_mib)}
    assert SweepConfig(config_version=1, jobs_per_gpu=1).share_env() == {"AH_GPU_SHARE": ""}   # idle-only, even if exported


# Test double of run_job.sh with the AH_GPU_SHARE contract: our jobs are registered per GPU; a GPU listed in
# $FAKE_FOREIGN (another project's process) or at the cap is refused with exit 3; records the peak co-tenancy.
FAKE_SHARED_RUN_JOB = textwrap.dedent("""\
    #!/usr/bin/env bash
    set -euo pipefail
    gpu="$1"; log="$2"; shift 2
    reg="${FAKE_REG}/gpu${gpu}"; mkdir -p "$reg"
    cap="${AH_GPU_SHARE:-}"; [[ -z "$cap" ]] && cap=1
    if [[ " ${FAKE_FOREIGN:-} " == *" ${gpu} "* ]]; then echo "GPU ${gpu} has a process that is not ours" >&2; exit 3; fi
    n=0; for f in "$reg"/*; do [[ -e "$f" ]] || continue; p=$(basename "$f"); if kill -0 "$p" 2>/dev/null; then n=$((n+1)); else rm -f "$f"; fi; done
    if (( n >= cap )); then echo "GPU ${gpu} already has ${n} of our jobs" >&2; exit 3; fi
    mkdir -p "$(dirname "$log")"
    nohup setsid bash -c '"$@"; rc=$?; echo "[run_job] EXIT_CODE=${rc}"; exit "${rc}"' _ "$@" >>"$log" 2>&1 </dev/null &
    pid=$!; echo "$pid" >"$log.pid"; touch "$reg/$pid"
    echo "$gpu $((n+1)) ${AH_GPU_SHARE:-unset}" >>"${FAKE_REG}/starts.txt"
    echo "log: $log"
""")


def test_packed_sweep_end_to_end_with_run_job_contract(tmp_path, monkeypatch):
    from agentic_humanoids.eval.sweep import run_sweep

    script = tmp_path / "run_job.sh"
    script.write_text(FAKE_SHARED_RUN_JOB)
    script.chmod(0o755)
    monkeypatch.setenv("FAKE_REG", str(tmp_path / "reg"))
    monkeypatch.setenv("FAKE_FOREIGN", "5")
    monkeypatch.setenv("AH_GPU_SHARE", "7")             # an exported value must not leak into the sweep's own setting
    st = run_sweep("E6", "tiny", backend="stub", launcher="runjob", exp_dir=tmp_path / "exp", gpus=[3, 5], max_procs=4, quiet=True,
                   sweep_overrides=[f"run_job={script}", "runs_per_job=2", "poll_s=0.1", "busy_retry_s=0", "jobs_per_gpu=2",
                                    f"log_dir={tmp_path / 'logs'}", f"python={sys.executable}", "backends.stub.sleep_s=0.4"])  # fmt: skip
    assert st["counts"]["ok"] == 8 and not st["jobs_failed"] and st["jobs_per_gpu"] == 2
    starts = [ln.split() for ln in (tmp_path / "reg" / "starts.txt").read_text().splitlines()]
    assert {s[0] for s in starts} == {"3"} and {s[2] for s in starts} == {"2"}        # never on the foreign GPU 5
    assert max(int(s[1]) for s in starts) == 2                                        # two of our jobs shared GPU 3


# ---------------------------------------------------------------- 2. grid v2 / amendment 2 -------------------------------
def test_grid_v2_cells_pass_api2_workspace_query_with_margin():
    from agentic_humanoids.eval.grid import STANCE_MARGIN_M, api2_queries

    cf = load_cells(profile="m4a3")
    fs = load_protocol().fixed_settings
    assert cf.grid_id == "button_v2" and cf.counts["reachable"] == 22 and cf.counts["reachable_right"] == 14
    for c in cf.cells:
        q = api2_queries(c.z, c.y, c.depth, fs)
        ok = q["stand"]["reachable"] and q["stand"]["margin_m"] >= STANCE_MARGIN_M and q["walkup"]["reachable"]
        assert ok == c.reachable, c.id
        assert q["stand"]["tip_robot_base"] == pytest.approx(c.target_robot_base(), abs=1e-4)   # API-2's query point = the cell
    refused_in_pilot = ["z1.20_y-0.40_d0.30", "z1.20_y+0.40_d0.30", "z1.00_y-0.40_d0.30", "z1.00_y+0.40_d0.30", "z1.10_y+0.40_d0.30"]
    assert not any(cf.cell(i).reachable for i in refused_in_pilot)
    sel = cf.selections
    assert all(cf.cell(i).hand == "right" for k in ("reachable_right", "smoke_right", "smoke5", "tiny") for i in sel[k])
    assert set(sel["smoke_right"]) <= set(sel["reachable_right"]) and len(sel["smoke"]) == len(sel["smoke_right"]) == 10


def test_amendment2_profiles_counts_and_hash():
    p = load_protocol()
    a = next(x for x in p.amendments if x["number"] == 2)
    assert a["version"] == "1.2" and "pilot data were seen" in a["when"]
    assert a["files_hash"] == "f573026c9bbdcd2b"          # historical: the bundle as amendment 2 recorded it (amendment 3 holds the current one)
    assert any(f.name == "cells_button_v2.yaml" for f in protocol_files())
    n = {(e, pr): expand(e, pr, features=ALL_PRESENT, include_optional=False).counts for e in ("E1", "E2") for pr in ("m4a3", "m4r5", "m4hr")}
    assert n["E1", "m4a3"]["claim_n_min"] == 66 and n["E1", "m4r5"]["claim_n_min"] == 70 and n["E1", "m4a3"]["required"] == 528
    assert n["E2", "m4hr"]["required"] == 400
    assert load_cells(profile="smoke").grid_id == "button_v1"          # the pre-registered profiles keep grid v1
    e2 = expand("E2", "m4ha", features=ALL_PRESENT)
    assert {load_cells(profile="m4ha").cell(r.cell).hand for r in e2.runs} == {"right"}   # API-1's stand generator is right-handed


def test_documented_bundle_hash_is_current():
    """The bundle hash the docs give as current is the one the bundle has (an edit to any bundle file changes it)."""
    h = bundle_hash()
    readme = (ROOT / "src/agentic_humanoids/eval/README.md").read_text()
    assert re.findall(r"bundle hash\s+`([0-9a-f]{16})`,\s+`files_hash`", readme) == [h]
    doc = ROOT / "internal/results/phase4_M4_protocol.md"          # not part of every checkout
    if doc.exists():
        assert re.findall(r"Protocol bundle hash \(\d+ files\) \| \*\*`([0-9a-f]{16})`\*\*", doc.read_text()) == [h]


def test_headline_success_is_the_live_detector():
    from agentic_humanoids.eval.backends.execute_skill_backend import api2_fields
    from agentic_humanoids.eval.press_verify import load_press_verify_config

    assert load_press_verify_config().headline_success == "detector"
    assert "contact rule" in load_protocol().success["button"]
    f = api2_fields({"provenance": {"extra": {"detector": {"success": True, "success_legacy": True}}}})
    assert f["detector_rule"] == "legacy"


# ---------------------------------------------------------------- 3. E2 precomputed API-1 candidates ---------------------
def _store_entry(root: Path, cell: str, g: int, k: int = 8) -> None:
    from agentic_humanoids.schemas import CanonicalMotion
    from agentic_humanoids.schemas.api import MotionResult
    from agentic_humanoids.schemas.motion import save_npz

    d = root / f"{cell}__g{g}" / "req"
    d.mkdir(parents=True)
    for i in range(k):
        save_npz(CanonicalMotion.standing(3), d / f"cand_{i}.npz")
    save_npz(CanonicalMotion.standing(3), d / "motion.npz")
    cands = [{"index": i, "valid": True, "score": 0.1 * i, "metrics": {"score_s1": -0.1 * i, "score_s2": -0.01, "cand_feasible": True}}
             for i in range(k)]  # fmt: skip
    res = MotionResult(request_id="req", state="SUCCEEDED", motion_path=str(d / "motion.npz"), candidates=cands, selected_index=0)
    (d.parent / "result.json").write_text(res.model_dump_json())
    (d.parent / "entry.json").write_text(json.dumps({"request": {"target": {"position": [0.3, -0.2, 1.0]}}}))


def test_cached_candidates_replay_through_api1_source(tmp_path):
    from agentic_humanoids.eval.candidate_cache import CachedApi1Client, entry_status
    from agentic_humanoids.orchestrator.sources import Api1Source

    _store_entry(tmp_path, "z1.00_y-0.20_d0.30", 0)
    assert entry_status(tmp_path, "z1.00_y-0.20_d0.30", 0)["state"] == "succeeded"
    c = CachedApi1Client(tmp_path)
    c.select("z1.00_y-0.20_d0.30", 0)
    src = Api1Source(c, num_candidates=8, palm_to_patch_m=0.172)
    out = src.candidates(np.array([0.472, -0.2, 0.222]), "right", 8, seed=0, all_candidates=True)
    assert len(out) == 8 and [m.provenance["api1_candidate"]["score_s1"] for m, _ in out][:2] == [0.0, -0.1]
    assert c.last_info["request_offset_mm"] == pytest.approx(0.0, abs=1.0)
    c.select("z1.10_y-0.20_d0.30", 1)                                    # nothing stored -> no silent fallback
    assert src.candidates(np.zeros(3), "right", 8, all_candidates=True) == [] and src.last_error.code.value == "SERVICE_UNAVAILABLE"


def test_backend_preflight_and_source_swap(tmp_path):
    from agentic_humanoids.eval.arms import load_arms
    from agentic_humanoids.eval.backends.execute_skill_backend import ExecuteSkillBackend

    arms = load_arms()
    assert arms["H"].motion_source == "api1" and arms["H"].candidate_set == "precomputed"
    spec = next(r for r in expand("E2", "m4hr", features=ALL_PRESENT).runs if r.generation_seed == 0)
    b = ExecuteSkillBackend({"adapter": "orchestrator", "candidate_cache": str(tmp_path)})
    assert "precomputed API-1 candidate set" in b.preflight(spec, arms["H"])
    _store_entry(tmp_path, spec.cell, 0)
    b2 = ExecuteSkillBackend({"adapter": "orchestrator", "candidate_cache": str(tmp_path)})
    assert b2.preflight(spec, arms["H"]) is None and b2.preflight(spec, arms["B"]) is None   # amendment 3: B replays the same set
    own = object()
    b2.runtime = type("RT", (), {"api1_source": own})()
    client = b2._use_candidate_set(spec, arms["H"])
    assert client.key == (spec.cell, 0, "press_button_stand") and b2.runtime.api1_source is not own
    assert b2._use_candidate_set(spec, arms["B"]) is client                  # same stored set, same replay source
    for bank_or_ik in ("J", "G"):                                             # bank / IK arms keep API-2's own source
        assert b2._use_candidate_set(spec, arms[bank_or_ik]) is None and b2.runtime.api1_source is own


# ---------------------------------------------------------------- 4. launch plan + figure --------------------------------
def test_m4_plan_matches_launch_script_and_counts():
    from agentic_humanoids.eval.m4_plan import estimate, stages

    sh = (ROOT / "scripts" / "eval" / "run_m4_benchmarks.sh").read_text()
    assert 'P="m4${VARIANT:0:1}${SEEDS}"' in sh and 'PH="m4h${VARIANT:0:1}"' in sh
    shell = {"CAND": 'precompute_candidates.py launch --variant "${VARIANT}" --seeds "${SEEDS}"', "E1": 'sweep E1 "${P}" --arms A,Ab,B,BS',
             "E3": 'sweep E3 "${P}" --reuse-from "runs/E1_${P}"', "E2": 'sweep E2 "${PH}"', "E4": 'sweep E4 "${PH}" --arms A,B',
             "ABL": 'sweep ABL "${P}" --arms B,D'}  # fmt: skip
    assert [s.name for s in stages()] == list(shell) and all(v in sh for v in shell.values())
    assert "STAGES=(CAND E1 E3 E2 E4 ABL)" in sh                            # amendment 3: the candidate sets exist before E1
    assert re.search(r"--set \"jobs_per_gpu=\$\{SHARE\}\"", sh)
    e = {(v, s): estimate(v, s, gpus=[4, 5, 6, 7, 9], jobs_per_gpu=2)["totals"]["executed"] for v in ("all", "right") for s in (3, 5)}
    assert e == {("all", 3): 1748, ("all", 5): 2280, ("right", 3): 1484, ("right", 5): 1840}   # CAND requests + runs
    one = estimate("all", 3, gpus=[4, 5, 6, 7, 9], jobs_per_gpu=1)["totals"]
    two = estimate("all", 3, gpus=[4, 5, 6, 7, 9], jobs_per_gpu=2)["totals"]
    assert one["gpu_h"] == two["gpu_h"] and two["wall_h"] < one["wall_h"]


def test_tracking_example_reads_api2_telemetry(tmp_path):
    from agentic_humanoids.eval.figures.plots import fig_tracking_example

    run = tmp_path / "E1_x" / "B__z1.00_y-0.20_d0.30__g0__dron" / "orchestrator"
    run.mkdir(parents=True)
    t = np.linspace(0, 2, 101)
    q = np.zeros((101, 29))
    np.savez(run / "telemetry.npz", time_s=t, root_pos=np.c_[0.01 * t, 0 * t, 0.78 + 0 * t], q=q, q_ref=q + 0.01,
             button_travel=np.where((t > 1) & (t < 1.3), 0.008, 0.0))
    got = fig_tracking_example(tmp_path / "E1_x" / "_analysis", tmp_path / "figs")
    assert isinstance(got, list) and (tmp_path / "figs" / "tracking_example.png").exists()

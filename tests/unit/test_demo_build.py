"""Tests of the demo-video storyboard and builder (issue 120, ``scripts/demo/build_demo.py``, ``configs/demo_v1.yaml``).

CPU only. The smoke test encodes a 2-segment video from a synthetic ffmpeg test pattern (a few seconds) and is skipped when no
ffmpeg binary is available. Run:
    .envs/sonic/bin/python -m pytest tests/unit/test_demo_build.py -q -p no:cacheprovider
"""

from __future__ import annotations

import copy
import doctest
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
CFG = REPO / "configs/demo_v1.yaml"


def _load_module():
    spec = importlib.util.spec_from_file_location("build_demo", REPO / "scripts/demo/build_demo.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_demo"] = mod
    spec.loader.exec_module(mod)
    return mod


bd = _load_module()


@pytest.fixture()
def sb() -> dict:
    return bd.load_storyboard(CFG)


def _local_inputs(storyboard) -> list[str]:
    """Repo-relative input paths the storyboard reads from git-ignored, host-local folders (``internal/``, ``runs/``)."""
    out: list[str] = []

    def walk(x, key=""):
        if key == "output":
            return
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, str) and x.startswith(("internal/", "runs/")):
            out.append(x)

    walk(storyboard)
    return sorted(set(out))


def _missing_inputs(storyboard) -> list[str]:
    return [p for p in _local_inputs(storyboard) if not (REPO / p).exists()]


def _skip_without_inputs(storyboard) -> None:
    """These tests check provenance against clips and result notes that exist only on the host that produced them
    (``internal/`` and ``runs/`` are git-ignored), so they skip cleanly elsewhere instead of failing."""
    miss = _missing_inputs(storyboard)
    if miss:
        pytest.skip(f"{len(miss)} host-local demo input(s) absent (e.g. {miss[0]}); run on the host with the results")


def _ffmpeg() -> str | None:
    try:
        return bd.find_ffmpeg()
    except Exception:  # noqa: BLE001 - no binary and no imageio-ffmpeg
        return None


# ------------------------------------------------------------------------------------------------------ storyboard config
def test_storyboard_validates_and_meets_output_limits(sb):
    out = sb["output"]
    assert bd.validate_storyboard(sb) == []
    assert out["width"] <= 1280 and out["height"] <= 720 and out["max_mb"] <= 40
    assert out["video"] == "internal/results/demo_v1.mp4"
    assert sb["segments"][0]["kind"] == "card" and sb["segments"][-1]["kind"] == "card"


def test_storyboard_has_the_required_story(sb):
    clips = {s["id"]: s["clip"] for s in sb["segments"] if s["kind"] == "clip"}
    used = " ".join(c["path"] + " " + c.get("fallback", "") for c in clips.values())
    for need in ("phase2_M2E_completed.mp4", "phase3_M3D_completed.mp4", "phase3_M3B_completed.mp4",
                 "phase2_M2D_completed.mp4", "phase3_M3A_completed.mp4"):  # fmt: skip
        assert need in used, need
    m2e = next(s for s in sb["segments"] if s["id"] == "m2e_open_vs_closed")
    srcs = [lab["source"] for lab in m2e["labels"]]
    assert any("open_" in s for s in srcs) and any("closed_" in s for s in srcs)  # open vs closed on the same target/seed
    assert srcs[0].replace("open_", "closed_") == srcs[1]


def test_disclosure_present_on_every_segment(sb):
    assert "MuJoCo" in sb["disclosure"] and "Isaac Lab" in sb["disclosure"] and "no live LLM" in sb["disclosure"]
    texts = [bd._segment_texts(s, sb["disclosure"], REPO) for s in sb["segments"] if s["kind"] == "card"]
    assert all(sb["disclosure"] in t for t in texts)
    m3a = next(s for s in sb["segments"] if s["id"] == "m3a_scenes")
    assert "attachment" in m3a["disclosure_extra"]  # the pick footage must disclose the attachment grasp


def test_every_clip_segment_cites_sources_relative_to_root(sb):
    _skip_without_inputs(sb)
    for s in sb["segments"]:
        sourced = [e for e in s.get("numbers", []) if isinstance(e, dict)]
        if s["kind"] == "clip":
            assert sourced, s["id"]
        for _, e in bd.iter_sourced({"segments": [s]}):
            assert not Path(e["source"]).is_absolute()
            assert e["source"].startswith(("internal/results/", "runs/")), e["source"]
            if e["source"].startswith("internal/results/"):
                assert (REPO / e["source"]).is_file(), e["source"]


def test_number_provenance_of_the_storyboard(sb):
    _skip_without_inputs(sb)
    assert bd.verify_numbers(sb, REPO, skip_missing_runs=True) == []


def test_invented_number_is_caught(sb):
    _skip_without_inputs(sb)
    bad = copy.deepcopy(sb)
    seg = next(s for s in bad["segments"] if s["id"] == "m2e_open_vs_closed")
    seg["numbers"][0]["text"] = seg["numbers"][0]["text"].replace("15/18", "17/18")
    problems = bd.verify_numbers(bad, REPO, skip_missing_runs=True)
    assert len(problems) == 1 and "'17/18'" in problems[0]


@pytest.mark.parametrize(
    "mutate, expect",
    [
        (lambda d: d["segments"].append(copy.deepcopy(d["segments"][0])), "duplicate segment ids"),
        (lambda d: d["output"].update(width=1920), "output larger than 1280x720"),
        (lambda d: d["output"].update(max_mb=80), "output.max_mb above 40"),
        (lambda d: d.update(disclosure=" "), "disclosure text is empty"),
        (lambda d: d["segments"][1]["clip"].update(cuts=[[5.0, 2.0]]), "bad cut"),
        (lambda d: d["segments"][1].update(numbers=["no source here"]), "needs at least one sourced number line"),
        (lambda d: d["segments"][1]["numbers"][0].pop("source"), "needs text and source"),
    ],
)
def test_validation_rejects_bad_storyboards(mutate, expect, tmp_path):
    d = yaml.safe_load(CFG.read_text())
    mutate(d)
    errs = bd.validate_storyboard(d)
    assert any(expect in e for e in errs), errs
    p = tmp_path / "bad_storyboard.yaml"
    p.write_text(yaml.safe_dump(d, allow_unicode=True))
    with pytest.raises(ValueError):
        bd.load_storyboard(p)


def test_plan_durations_and_fallback(sb):
    _skip_without_inputs(sb)
    fake = {"duration": 10.0, "width": 640, "height": 480, "fps": 20.0}
    d = copy.deepcopy(sb)
    for s in d["segments"]:
        if s["kind"] == "clip" and s["clip"].get("fallback"):
            s["clip"]["path"] = "runs/demo/does_not_exist.mp4"
    rows = bd.plan(d, REPO, probe=lambda p: fake)
    assert [r["id"] for r in rows] == [s["id"] for s in d["segments"]]
    assert all(r.get("clip_used", "fallback") in ("path", "fallback") for r in rows)
    assert all(r["clip_used"] == "fallback" for r, s in zip(rows, d["segments"]) if s["kind"] == "clip" and s["clip"].get("fallback"))
    for r, s in zip(rows, d["segments"]):
        assert r["duration_s"] > 0
        if s["kind"] == "clip":
            assert r["duration_s"] == bd.clip_duration(s["clip"], 10.0)
    assert rows[1]["start_s"] == rows[0]["duration_s"]


def test_helpers():
    assert bd.numeric_tokens("C3+S2 16/18 (M2E, bp_10) 0.4-0.7 m, 18 / 18") == ["16/18", "0.4", "0.7", "18", "18"]
    assert bd.fit_box(1200, 450, 1240, 440) == (1172, 440)
    assert bd.clip_duration({"cuts": [[0.0, None]], "speed": 2.0}, 12.0) == 6.0
    g = bd.clip_filter([[0.0, None]], 1.0, 25, 640, 480, 320, 100, 1.5, 13.5, 0.3)
    assert "[1:v]null[s0]" in g and "tpad=stop_mode=clone:stop_duration=1.5" in g and "format=yuv420p[out]" in g


def test_doctests_pass():
    _skip_without_inputs(bd.load_storyboard(CFG))  # the module's examples read the host-local demo inputs
    res = doctest.testmod(bd, optionflags=doctest.ELLIPSIS)
    assert res.failed == 0 and res.attempted >= 20


# ------------------------------------------------------------------------------------------------------------- smoke build
@pytest.mark.skipif(_ffmpeg() is None, reason="no ffmpeg binary")
def test_smoke_build_from_synthetic_clip(tmp_path):
    ff = _ffmpeg()
    clip = tmp_path / "clip.mp4"
    subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=20:duration=3",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)  # fmt: skip
    (tmp_path / "r.md").write_text("| arm | pressed |\n| C3 | 15/18 |\n")
    sb = {"schema": "demo/1", "name": "smoke", "disclosure": "Simulation only (test).",
          "output": {"video": "out/demo.mp4", "manifest": "out/demo.manifest.json", "work_dir": "work",
                     "width": 640, "height": 360, "fps": 25, "crf": 30, "preset": "ultrafast", "max_mb": 40},
          "segments": [{"id": "t", "kind": "card", "title": "Smoke", "duration_s": 1.0, "lines": ["hello"]},
                       {"id": "c", "kind": "clip", "title": "Clip", "clip": {"path": "clip.mp4", "cuts": [[0.5, 2.5]], "speed": 2.0,
                        "hold_s": 0.5}, "numbers": [{"text": "C3 pressed 15/18", "source": "r.md"}]}]}  # fmt: skip
    assert bd.validate_storyboard(sb) == []
    res = bd.build(sb, tmp_path, stills=True)
    assert all(res["checks"].values()), res
    got = bd.probe_video(tmp_path / "out/demo.mp4", ff)
    assert (got["codec"], got["pix_fmt"], got["width"], got["height"]) == ("h264", "yuv420p", 640, 360)
    assert abs(got["duration"] - 2.5) <= 0.5  # 1.0 card + 2.0 s / 2 + 0.5 hold
    assert (tmp_path / "out/demo.manifest.json").is_file() and (tmp_path / "work/stills.png").is_file()

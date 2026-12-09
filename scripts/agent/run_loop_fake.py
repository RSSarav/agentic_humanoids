#!/usr/bin/env python
"""Run the closed agent tool loop (agent.loop.AgentLoop) on the pure-Python colour-sort world (ticket M0f).

Providers: ``mock_loop`` (deterministic test double), ``claude_cli`` (live, local ``claude -p``; no API key),
``replay`` (a by-hash cassette written earlier with ``--record``). ``--inject-place-failure <bucket_id>`` makes the
first place into that bucket fail (the cube stays in the hand), so the run shows the model's recovery.

Examples:
    python scripts/agent/run_loop_fake.py --provider mock_loop
    python scripts/agent/run_loop_fake.py --provider claude_cli --inject-place-failure bucket_green \\
        --record tests/fixtures/agent/loop_sort_claude_cli.jsonl --out logs/m0f_live.json
    python scripts/agent/run_loop_fake.py --provider replay --cassette tests/fixtures/agent/loop_sort_claude_cli.jsonl \\
        --inject-place-failure bucket_green

Prints one summary line: ``status=<s> stop=<r> calls=<n> failures=<n> n_sorted=<k>/3 wall_s=<t>``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agentic_humanoids.agent.fake_sort import FakeSortExecutor, InjectedFailure  # noqa: E402
from agentic_humanoids.agent.llm.registry import make_provider  # noqa: E402
from agentic_humanoids.agent.llm.replay import RecordingProvider, ReplayProvider, write_cassette  # noqa: E402
from agentic_humanoids.agent.loop import AgentLoop  # noqa: E402
from agentic_humanoids.agent.loop_config import load_loop_config  # noqa: E402

DEFAULT_INSTRUCTION = "Sort the cubes into the buckets by colour."


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run one loop, print the summary line; exit 0 when the sort succeeded."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", default="mock_loop", choices=["mock_loop", "claude_cli", "replay"])
    ap.add_argument("--cassette", help="by-hash cassette for --provider replay")
    ap.add_argument("--record", help="write the run as a by-hash cassette (JSONL) to this path")
    ap.add_argument("--inject-place-failure", default=None, help="bucket id whose first place fails")
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    ap.add_argument("--model", default=None, help="claude_cli --model (default: loop.yaml / the CLI default)")
    ap.add_argument("--out", help="write the LoopResult + verdict JSON here")
    ap.add_argument("--set", nargs="*", default=[], help="loop.yaml overrides a.b=value")
    a = ap.parse_args(argv)

    cfg = load_loop_config(a.set)
    if a.provider == "replay":
        if not a.cassette:
            ap.error("--provider replay needs --cassette")
        provider = ReplayProvider(cassette=a.cassette, mode="by_hash", model=cfg.request_model)
    elif a.provider == "claude_cli":
        provider = make_provider("claude_cli", **({"model": a.model} if a.model else {}))
    else:
        provider = make_provider("mock_loop")
    rec = RecordingProvider(provider) if a.record else None
    fails = [InjectedFailure("place", a.inject_place_failure)] if a.inject_place_failure else []
    env = FakeSortExecutor(cfg.fake_sort, failures=fails)
    res = AgentLoop(rec or provider, cfg=cfg, observer=_print_event).run(a.instruction, env)
    verdict = env.verdict()
    calls = getattr(provider, "calls", [])
    cost = sum(c.get("cost_usd") or 0.0 for c in calls if isinstance(c, dict))
    models = sorted({c.get("model") for c in calls if isinstance(c, dict) and c.get("model")})
    if rec is not None:
        write_cassette(a.record, rec.records)
        meta = {"instruction": a.instruction, "inject_place_failure": a.inject_place_failure,
                "provider": a.provider, "models": models, "request_model": cfg.request_model,
                "status": res.status, "stop_reason": res.stop_reason, "n_tool_calls": res.n_tool_calls,
                "n_failures": res.n_failures, "n_sorted": verdict["n_sorted"], "wall_s": res.wall_s,
                "cost_usd": round(cost, 4), "overrides": a.set}  # fmt: skip
        Path(a.record).with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"wrote cassette {a.record} ({len(rec.records)} turns) + {Path(a.record).with_suffix('.meta.json')}")
    print(f"status={res.status} stop={res.stop_reason} calls={res.n_tool_calls} failures={res.n_failures} "
          f"turns={res.turns} n_sorted={verdict['n_sorted']}/{verdict['n_cubes']} wall_s={res.wall_s} "
          f"tokens_in={res.usage.input_tokens} tokens_out={res.usage.output_tokens} cost_usd={cost:.4f} "
          f"models={models or [getattr(provider, 'model', provider.name)]}")
    print(f"received_ids={env.received}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"result": res.model_dump(mode="json", exclude={"messages"}),
                                           "verdict": verdict, "provider_calls": calls}, indent=1, default=str))
    return 0 if verdict["success"] and res.status == "done" else 1


def _print_event(kind: str, payload: dict) -> None:
    if kind == "tool_call_start":
        print(f"  turn {payload['turn']}: {payload['name']}({json.dumps(payload['arguments'])})")
    elif kind == "tool_call_result":
        print(f"    -> ok={payload['ok']} {payload.get('error_code') or ''} {payload['message'][:100]}")
    elif kind == "agent_text":
        print(f"  [model] {payload['text'][:160]}")


if __name__ == "__main__":
    sys.exit(main())

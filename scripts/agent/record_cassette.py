#!/usr/bin/env python
"""Record the sha256-keyed cassette used by the provider-contract test (issue 073).

Run: .envs/sonic/bin/python scripts/agent/record_cassette.py
Runs every non-fault golden case through the driver with ReplayProvider(mode=by_case, record=True) and writes
tests/data/agent_golden/cassettes/provider_contract.jsonl. Regenerate after a prompt/registry/tool change
(the provider-contract test fails on purpose when the request bytes change).
"""

from __future__ import annotations

from agentic_humanoids.agent.fixtures import GoldenSet, default_golden_dir
from agentic_humanoids.agent.llm.replay import ReplayProvider, write_cassette
from agentic_humanoids.agent.pipeline import run_case


def main() -> None:
    gs = GoldenSet.load()
    rp = ReplayProvider(store=gs, record=True)
    for c in gs.cases.values():
        if (
            c.category != "fault"
        ):  # fault cases deliberately share requests with positives (same prompt, bad reply)
            run_case(c, gs, provider=rp)
    uniq: dict[str, object] = {}
    for k, raw in rp.recorded:
        if k in uniq and uniq[k] != raw:
            raise SystemExit(
                f"two cases send the same request but expect different replies (key {k[:12]})"
            )
        uniq[k] = raw
    out = default_golden_dir() / "cassettes" / "provider_contract.jsonl"
    write_cassette(out, sorted(uniq.items()))
    print(f"{len(rp.recorded)} calls, {len(uniq)} unique requests -> {out}")


if __name__ == "__main__":
    main()

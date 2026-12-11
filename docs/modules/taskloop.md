# taskloop

Generic task loop for any typed task on the real G1: Claude declares a plan graph (statically checked), then calls a
fixed tool catalogue (`locate`, `explore`, `dc_motion`, `ik_correct`, `hand`, `walk`, `ask_user`, `done`,
`report_infeasible`); code enforces limits, retries and approvals. Every robot motion is generated live by
DreamControl (small errors: own IK at the Inspire palm point), shows an always-asked approval card, then streams to
SONIC.

- Code, interfaces, research patterns (R1-R13) and decision rules:
  [`src/agentic_humanoids/taskloop/README.md`](../../src/agentic_humanoids/taskloop/README.md).
- Settings: [`configs/taskloop.yaml`](../../configs/taskloop.yaml).

Example:
```python
from agentic_humanoids.taskloop.interfaces import hero_decision
from agentic_humanoids.taskloop.config import load_taskloop_config
hero_decision(0.05, load_taskloop_config())   # 'ik_correct'
```

Live UI: the Plan panel (`ui/plan_view.py`) draws every step, retry and stage of a run from the events the loop
already emits (tool calls, `skill_stage`, approvals, `detector_status`) and `gate_verdicts.jsonl`; `taskloop.trace`
(`emit_plan` / `emit_stage`) adds detail. See "What the loop tells the UI" in the module README.

# taskloop

Generic task loop for any typed task on the real G1: Claude declares a plan graph (statically checked), then calls a
fixed tool catalogue (`locate`, `explore`, `dc_motion`, `ik_correct`, `hand`, `walk`, `ask_user`, `done`,
`report_infeasible`); code enforces limits, retries and approvals. Every robot motion is generated live by
DreamControl (small errors: own IK at the Inspire palm point), shows an always-asked approval card, then streams to
SONIC.

- Code, interfaces, research patterns (R1-R13) and decision rules:
  [`src/agentic_humanoids/taskloop/README.md`](../../src/agentic_humanoids/taskloop/README.md).
- The loop (`loop.py`, `steps.py`, `brain.py`): Claude declares the plan graph, advances it node by node; code runs
  each tool with authored local recovery, HERO verify + IK / regenerate correction, gate log. Typed actions from the
  live UI (`scripts/real/ui_run.py`) run it; `ask_user` is a question on the approval card.
- Settings: [`configs/taskloop.yaml`](../../configs/taskloop.yaml) (shared numbers) and
  [`configs/taskloop_loop.yaml`](../../configs/taskloop_loop.yaml) (the loop's turn budgets, tactile gate thresholds,
  walk bounds, texts of code-built motions).

Example:
```python
from agentic_humanoids.taskloop.interfaces import hero_decision
from agentic_humanoids.taskloop.config import load_taskloop_config
hero_decision(0.05, load_taskloop_config())   # 'ik_correct'
```

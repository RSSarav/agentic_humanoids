# taskloop

Generic task loop for any typed task on the real G1: Claude declares a plan graph (statically checked), then calls a
fixed tool catalogue (`plan_graph`, `locate`, `explore`, `grasp_plan`, `ground_reach`, `rise`, `dc_motion`,
`ik_correct`, `hand`, `walk`, `lidar`, `reflect`, `done`); code enforces limits, retries and approvals. The agent is
autonomous: it never asks the user (`ask_user` exists only behind `autonomy.ask_user: true`) and never stops on a
failure (a spent budget starts a new strategy); a run ends as `done`, `rejected`, `safety_stop` or `error`. Every robot motion is generated live by
DreamControl (small errors: own IK at the Inspire palm point), shows an always-asked approval card, then streams to
SONIC.

- Code, interfaces, research patterns (R1-R13) and decision rules:
  [`src/agentic_humanoids/taskloop/README.md`](../../src/agentic_humanoids/taskloop/README.md).
- Track P (perception in `robot_base`, state with FK palms, C0 / C1 / C2 gates, explore executor):
  [`src/agentic_humanoids/taskloop/perceive/README.md`](../../src/agentic_humanoids/taskloop/perceive/README.md),
  settings [`configs/taskloop_perceive.yaml`](../../configs/taskloop_perceive.yaml).
- Motion track (live DreamControl through API-1, own IK at the Inspire palm, export checks, approval-then-SONIC
  streaming, runtime monitors): [`src/agentic_humanoids/taskloop/motion/README.md`](../../src/agentic_humanoids/taskloop/motion/README.md),
  settings [`configs/taskloop_motion.yaml`](../../configs/taskloop_motion.yaml), one-motion check
  `scripts/taskloop/gen_motion.py` (generates + exports, no robot).
- Interface additions by the motion track (backward compatible): `DCMotionSpec.grasp_type` (optional; picks the
  API-1 skill and the approach direction of the standoff) and `GeneratedMotion.source = "sonic_planner"` (a planner
  walk; `npz_path` is then its walk plan JSON).
- The loop (`loop.py`, `steps.py`, `brain.py`): Claude declares the plan graph, advances it node by node; code runs
  each tool with authored local recovery, HERO verify + IK / regenerate correction, gate log. Typed actions from the
  live UI (`scripts/real/ui_run.py`) run it. A plan has a main path and recovery branches (run only through their
  recovery edge); doubt about a detection is settled by sensing; module README sections "The loop" and "Autonomy".
- Settings: [`configs/taskloop.yaml`](../../configs/taskloop.yaml) (shared numbers) and
  [`configs/taskloop_loop.yaml`](../../configs/taskloop_loop.yaml) (the loop's turn budgets, tactile gate thresholds,
  walk bounds, texts of code-built motions).

Example:
```python
from agentic_humanoids.taskloop.interfaces import hero_decision
from agentic_humanoids.taskloop.config import load_taskloop_config
hero_decision(0.05, load_taskloop_config())   # 'ik_correct'
```

Live UI: the Plan panel (`ui/plan_view.py`) draws every step, retry and stage of a run from the events the loop
already emits (tool calls, `skill_stage`, approvals, `detector_status`) and `gate_verdicts.jsonl`; `taskloop.trace`
(`emit_plan` / `emit_stage`) adds detail. See "What the loop tells the UI" in the module README.

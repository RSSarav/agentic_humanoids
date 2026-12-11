# Skill library

`library/` is the catalogue of everything Claude can call on the robot: one YAML file per category. The code that
runs an entry (its **backend**, one for `sim` and one for `real`) lives in the module that owns it and registers itself
with `@register(entry_id, backend=...)` (`src/agentic_humanoids/library/registry.py`). The YAML says what exists and
what Claude may set; the registry says what is built.

| file | category | entries | status |
|---|---|---|---|
| `sensors.yaml` | `sensor` | camera, lidar, imu, joint_encoders, odometry, hand_force, hand_angles, battery, speaker (tools `read_<name>`; `speaker` keeps its name) | real: camera, imu, joint_encoders, odometry, hands (offered to the planner only with `agent_real.connect_hands`); lidar / battery / speaker real backends `new` (never offered) |
| `perception.yaml` | `perception` | capture_frame, camera_extrinsics, detect, segment, colour_mask, colour_of, depth, deproject, fit_plane, estimate_pose, inside, reach_check, locate, inspect, query_scene | real: capture_frame, detect, segment, deproject, colour_of, locate; the rest `new` |

Migration status (spec steps): **step 1 is partial**: sensors moved here, `library/registry.py`, `odometry` registered
(real `real.leg_odometry.LegOdometry`, sim root pose), sensors callable through `call_entry`; still open:
`connect_hands: false` and `iface: null` (not turned on), the lowstate battery (real backend `new`), and
`subtasks/sensors.py` is not on this branch to delete. **Step 2a/2b** are done for the real backend; 2c (`inspect`)
is open. **Parity tests**: sensors that have both backends (imu, joint_encoders, camera, odometry) run through both on
one synthetic capture (`test_sensor_parity_sim_vs_real_on_one_capture`; the only difference allowed is the sim's
nominal motor temperature). Perception parity is **blocked**: every perception entry's sim backend is `new`.

Planned files (migration steps 5-8): `motion.yaml`, `hand.yaml`, `checks.yaml`, `composites.yaml`, `meta.yaml`, `objects.yaml`.

## Entry schema

Every entry (`agentic_humanoids.library.schema.LibraryEntry`; `sensors.yaml` keeps its own schema,
`perception.sensors.config.SensorsConfig`, and is viewed as entries by the loader):

| field | meaning |
|---|---|
| `id` | the key; unique across all files. The tool name is the id (sensors: `read_<id>`) |
| `category`, `version` | category of the file; entry version (bump it when behaviour changes) |
| `description` | the tool text Claude sees, verbatim |
| `parameters` | per parameter: JSON-schema `type` / `enum` / `items` / `minLength`, plus `unit`, `frame` (`camera`, `robot_base`, `world`), `default`, `minimum` / `maximum` (bounds). `default_from: "<config>:<dotted key>"` (`perception` = `configs/perception.yaml`, `perception/interop` = `configs/perception/interop.yaml`) and `enum_from: "<module>:<ATTR>"` take the value from its one source at load time (a copied value that differs is refused) |
| `agent_parameters` | the subset Claude may set; the rest is fixed by the entry's defaults or the caller's config |
| `required` | agent parameters Claude must give |
| `returns` | what the result holds |
| `requires` / `effects` / `pre_checks` / `post_checks` | symbolic predicates and check ids (used from migration step 6) |
| `sensors` | sensors the entry reads |
| `backends` | `{sim: {...}, real: {...}}`: `impl` = the registered function (`module.function`), or `status: new` + `reason` (declared, not built) |
| `ui_card` | the UI card (`sensor_call`, `none`, ...) |
| `status` | `exists` / `hard-wired` / `new` / `guess`. `new` = no registered backend yet: never a tool |
| `calibration_status` | `{constant: measured | guess}` for physical constants |

A file also carries `category` and `library_version`. `perception.yaml` has an `ask` block: the tools the live real
UI's perception questions offer (`real.ask`) and `max_steps`.

## How an entry becomes a tool

`agentic_humanoids.library.derive_tools(library, backend, enabled)` makes one Claude tool per entry from its
`description` and `agent_parameters` (JSON-schema; unit and frame go into the parameter description). An entry is a
tool on backend B only when its `status` is not `new`, `backends.B` is not `new`, and a function is registered for
(id, B). `enabled` picks and orders entries (ids or tool names).

Calls go through `library.registry.call_entry(entry_id, backend, ctx, args, overrides=...)`:

1. `resolve_params`: the entry's defaults <- Claude's arguments (only `agent_parameters`; other names are ignored and
   recorded) <- `overrides`. **Threshold overrides** (decision b): Claude may override any parameter that declares
   both `minimum` and `maximum`, within them; out-of-bounds values are refused with a message, never clamped; a
   parameter without bounds cannot be overridden.
2. the backend gets the resolved parameters its signature accepts; an override of a parameter the backend does not
   take is refused (never silently dropped). The real perception thresholds Claude may override: `detect.min_score`
   (THE detector score threshold), `segment.min_mask_box_frac`, `deproject.mad_k`. In the live UI's questions Claude
   sends them as `"overrides": {...}` in its step (`real.ask.STEP_SCHEMA`; the tool list shows each bound).
   Sensor entries are read through `SensorSuite` (`ctx` = a `SensorContext` of the same mode); tool names
   (`read_imu`) are accepted as ids;
3. the result carries `_provenance`: `library_version`, `entry_id`, `entry_version`, `backend`, `params_hash`
   (`common.config.config_hash` of the resolved parameters), `git_sha`, `model` (the model ids that ran: a backend
   may report them under `_models`, e.g. `locate` on a colour / mono-depth retry). The live UI moves it out of what
   Claude sees into the call record and the `tool_call_result` data.

Errors are returned as `{"error": ...}`, never raised: bad arguments, and also model / device failures (missing
weights, CUDA OOM), so Claude gets a PERCEPTION_FAILED tool result it can retry on.

## Perception retries (decision d)

After a `locate` that found nothing or had no depth, Claude may retry with `method` (`auto` = the service's
grounder, `detect_segment` = open-vocabulary detector + SAM 2.1, `colour` = colour masks with the real robot's
thresholds and object colours, `configs/real/g1_real.yaml` `interop_overrides` / `objects` (`real.ask.real_colour_grounder`):
the phrase must name a colour or a configured class) and `depth_source` (`sensor` = D435i aligned depth, `mono` = Depth Anything V2,
`configs/perception.yaml` `learned.depth_model`).

## Adding an entry

1. Add the entry to the category file with every field above; `status: new` and `backends.*.status: new` until code
   exists. Every `agent_parameters` name must be in `parameters`, every `required` name in `agent_parameters`.
2. Write the backend in the module that owns the code (real robot: `src/agentic_humanoids/real/library_backends.py`;
   sensors: `perception/sensors/{sim,real}.py`): a function `fn(ctx, **params) -> dict` decorated with
   `@register("<id>", backend="real")`. Wrap existing code; do not copy it. If it lives in a new module, add the module
   to `library.registry.BACKEND_MODULES`.
3. Set `backends.<b>.impl` to `<module>.<function>` and `status: exists`.
4. `tests/unit/test_library_registry.py` checks that the file loads, the parameters are consistent, every enabled
   entry has its registered backend (and that `impl` names it), and how tools are derived. Add a test for the
   backend's behaviour.

Example:
```python
from agentic_humanoids.library import default_library, derive_tools
[t.name for t in derive_tools(default_library(), "real", ["locate", "read_imu"])]   # ['locate', 'read_imu']
```

## Gate policy (decision e, 2026-12-10)

No entry here has a gate: sensors, perception and planning run without approval. The only blocking step on the real
robot is the operator's approval of a motion before it is sent (`real.approval`, the live UI's approval mode). A step
that moves the robot (`--execute stream`, the Stand quick action) always waits for an explicit Approve, even with
approval mode off; Stand starts the controller only with `--execute stream`. The
MuJoCo sim check (`configs/real/g1_real.yaml` `sim_gate`) is off by default, opt-in per run, and advisory. The instant
joint-limit / speed export checks (`real.executor.export_checked`, `adapter/validate`) still refuse a motion.

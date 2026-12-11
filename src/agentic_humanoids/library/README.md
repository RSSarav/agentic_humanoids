# library

The skill library's code: load and validate `library/*.yaml`, hold the registered backends, derive Claude's tools,
stamp provenance. The catalogue itself, its schema and how to add an entry: `library/README.md` at the repo root.

| file | contents |
|---|---|
| `paths.py` | `library_root()` (`$AH_LIBRARY_DIR` or `<repo>/library`), `CATEGORY_FILES` |
| `schema.py` | `resolve_ref` (`default_from` / `enum_from`: one source per number), `ParamSpec` (type, unit, frame, default, bounds), `BackendDecl`, `LibraryEntry` (common entry schema; validates that `agent_parameters` are parameters and `required` are agent parameters), `AskBlock`, `PerceptionFile`, `Library`, `load_library(root)`, `default_library()` (cached) |
| `registry.py` | `REGISTRY` (`entry_id -> {backend: fn}`), `@register(entry_id, backend="sim"|"real")`, `get_backend`, `ensure_loaded` (imports `BACKEND_MODULES`), `resolve_params` (defaults <- agent args <- bounded overrides), `call_entry` (resolve, call by id or tool name, sensors through `SensorSuite`, refuses an override the backend does not take, `_provenance` with the models that ran; never raises, model failures included) |
| `tools.py` | `is_tool(entry, backend)`, `derive_tools(library, backend, enabled) -> [agent.tools.ToolSpec]`, `ask_tool_specs()` (the live real UI's question tools, the shape `real.ask` uses, with each tool's overridable thresholds and bounds) |
| `provenance.py` | `stamp(...)`: library version, entry id / version, backend, resolved-parameter hash, git sha, model ids |

Who registers backends: `perception/sensors/{sim,real}.py` (the sensor registry's `@register(name, mode)` also
registers here) and `real/library_backends.py` (real perception primitives wrapping `real.ask.Primitives`).

Who uses it: `real.ask` (the live UI's perception questions: tool list from `ask_tool_specs`, calls through
`call_entry`). The sim loop (`agent/loop.py`) and the real planner (`real/claude_agent.py`) still build their tools
themselves; moving them to `derive_tools` is migration step 8.

## Interface

```python
from agentic_humanoids.library import default_library, derive_tools, call_entry
lib = default_library()
tools = derive_tools(lib, "real", ["detect", "locate"])          # [ToolSpec(name="detect", ...), ToolSpec(name="locate", ...)]
r = call_entry("locate", "real", primitives, {"phrase": "bottle", "method": "colour"})
r["_provenance"]["entry_id"]                                      # 'locate'
```

## Extending this module

New category file: add it to `paths.CATEGORY_FILES` and to `schema.load_library` (entries in the common schema, like
`perception.yaml`). New backend module: add it to `registry.BACKEND_MODULES`. Tests: `tests/unit/test_library_registry.py`.

## Not done yet (spec migration steps 3-10)

Sim backends for perception, `motion` / `hand` / `checks` / `composites` / `meta` files, `run_check` as a tool, the
full provenance block (config hash, seed, weight sha256, determinism state, cache hit, capture id, extrinsics).
Sensors are entries here and `call_entry` reads them through `perception.sensors.SensorSuite` (it passes the sensor
spec); the real planner still offers them through its own `read_sensor` loop (`SensorsConfig.real_agent_sensors`).

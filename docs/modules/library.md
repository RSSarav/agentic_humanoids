# library

The skill library: `library/*.yaml` (one file per category: `sensors.yaml`, `perception.yaml`) declares every entry
Claude can call (description, parameters with units / frames / bounds, the parameters Claude may set, backends,
status); `src/agentic_humanoids/library/` loads it, holds the backends registered with
`@register(entry_id, backend="sim"|"real")`, derives Claude's tools (`derive_tools`) and stamps provenance on results.

- Catalogue, entry schema, how to add an entry, gate policy: [`library/README.md`](../../library/README.md).
- Code: [`src/agentic_humanoids/library/README.md`](../../src/agentic_humanoids/library/README.md).
- Used by: the live real UI's perception questions (`real.ask`, [real_robot.md](../real_robot.md)).

Example:
```python
from agentic_humanoids.library import default_library, derive_tools
[t.name for t in derive_tools(default_library(), "real", ["locate", "read_imu"])]   # ['locate', 'read_imu']
```

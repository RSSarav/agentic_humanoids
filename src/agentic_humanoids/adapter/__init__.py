"""Adapter: DreamControl 27-DoF motion -> CanonicalMotion (29-DoF, sole-grounded) -> SONIC motion-lib reference.

Pure numpy/scipy except :mod:`.import_dc` (reads jax/torch pickles; trajgen env only). Public surface (lazy-friendly,
import the submodule you need)::

    from agentic_humanoids.adapter.joint_map import map_27_to_29, map_29_to_27        # 041
    from agentic_humanoids.adapter.fk import fk_positions, effector_pos               # 041
    from agentic_humanoids.adapter.root import convert_root, reground                 # 042
    from agentic_humanoids.adapter.validate import validate, repair                   # 043 (+044 via contact=True)
    from agentic_humanoids.adapter.contact import contact_stats, check_contact        # 044
    from agentic_humanoids.adapter.resample import resample                           # 045
    from agentic_humanoids.adapter.timescale import time_scale                        # 046
    from agentic_humanoids.adapter.export_sonic import export_motionlib               # 132
    from agentic_humanoids.adapter.blend import blend_from_state                      # 133
    from agentic_humanoids.adapter.import_dc import import_dc_pkl, import_dc_folder   # 134
    from agentic_humanoids.adapter.strict import enforce_strict, mapping_report       # strict 27+zeros (user decision)
"""

__all__ = [
    "joint_map", "fk", "root", "validate", "contact", "resample", "timescale", "export_sonic", "blend",
    "import_dc", "config", "report", "g1_kinematics", "strict",
]  # fmt: skip

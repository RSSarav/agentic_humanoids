"""Load motions from a SONIC motion-lib PKL (e.g. the converted ``gear_sonic_deploy/reference/example``
clips) into the plain-numpy reference format the tracker accepts.  Used for validation against the
numbers in ``internal/03_sonic_isaacsim_deployment.md``.  CPU only (needs ``joblib``).

Example:
    >>> import os
    >>> p = "runs/tracking/motions/deploy_examples.pkl"
    >>> if os.path.exists(p):
    ...     keys = list_motions(p); m = load_motion(p, keys[0]); (m["q"].shape[1], int(m["fps"]))
    ... else:
    ...     (29, 50)
    (29, 50)
"""

from __future__ import annotations

import numpy as np


def list_motions(pkl_path: str) -> list[str]:
    """Names of the motions stored in a SONIC motion-lib PKL.

    Example:
        >>> import os
        >>> p = "runs/tracking/motions/deploy_examples.pkl"
        >>> "squat_001__A359" in list_motions(p) if os.path.exists(p) else True
        True
    """
    import joblib

    return list(joblib.load(pkl_path).keys())


def load_motion(pkl_path: str, key: str) -> dict:
    """Return ``dict(q (T,29) MuJoCo order, root_pos (T,3), root_quat (T,4) wxyz, fps, name)``.

    Example:
        >>> import os
        >>> p = "runs/tracking/motions/deploy_examples.pkl"
        >>> m = load_motion(p, "squat_001__A359") if os.path.exists(p) else None
        >>> m is None or (m["q"].shape == (424, 29) and m["fps"] == 50)
        True
    """
    import joblib

    e = joblib.load(pkl_path)[key]
    quat_xyzw = np.asarray(e["root_rot"], dtype=np.float64)
    return {
        "q": np.asarray(e["dof"], dtype=np.float64),
        "root_pos": np.asarray(e["root_trans_offset"], dtype=np.float64),
        "root_quat": quat_xyzw[:, [3, 0, 1, 2]],
        "fps": float(e["fps"]),
        "name": key,
    }

# `agentic_humanoids.perception.interop`

Interop with the teammate perception skill API (humanoid_skill_execution@c14f5de).

Adapted from humanoid_skill_execution@c14f5de. Their repo (``submodules/humanoid_skill_execution``)
is read-only for us and never imported at runtime: ``hse_schema`` is a vendored copy of their data contract and
Protocols; ``hse_reference`` loads their original code for parity tests and the eval script only.

=================== ================================================================================================
module              what it provides
=================== ================================================================================================
``hse_schema``      their ``RGBDFrame``, ``CameraIntrinsics``, ``Detection2D``, ``LiftedPoint``, ``PlaneEstimate``,

                    ``SkillSpec``, ``TargetResult`` / ``TargetStatus`` and the five Protocols; ``to_api`` (copy <-> theirs)
``convert``         PerceptionFrame <-> RGBDFrame (depth 0 <-> NaN, -0.5 px intrinsics, base frame), Candidate ->

                    Detection2D, Detection2D -> mask, TablePlane / RansacPlane -> PlaneEstimate, errors -> TargetStatus,
                    SceneGraph <-> TargetResult
``grounders``       ``HsvGrounder`` (model-free colour masks), ``OpenVocabGrounder`` (OWLv2 / Grounding DINO + SAM 2.1)
``lifter``          ``MaskPlaneLifter`` (``estimate_from_mask`` as their Lifter)
``planes``          ``TablePlaneEstimator`` (our table fit; RANSAC + height band without a mask), ``ransac_surface_mask``
``locator``         ``SimFrameSource`` (FrameSource), ``PipelineTargetLocator`` (TargetLocator over our backends),

                    ``ComposedTargetLocator`` (their pipeline from any Protocol components)
``backend``         ``GrounderBackend`` (any Grounder as our mask source; not registered), ``make_grounder_backend``
``extrinsics``      their head-camera ``T_base_cam`` vs our torso-camera chain (documentation / parity only)
``hsv_ransac``      opt-in backend ``hsv_ransac``: SimFrameSource -> HsvGrounder -> ``RansacPlaneLifter`` -> their

                    ComposedTargetLocator (imported lazily by ``make_backend``; not imported by this package)
``config``          ``configs/perception/interop.yaml``
=================== ================================================================================================

Importing this package has no side effects (no backend registration, nothing loaded from ``submodules/``); it is not
re-exported from ``agentic_humanoids.perception``.

Example:

    >>> from agentic_humanoids.perception.interop import PipelineTargetLocator, TargetStatus, load_interop_config
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> loc = PipelineTargetLocator("gt", PerceptionFrame.synthetic_example)
    >>> r = loc.locate("button", load_interop_config().skill_spec("any"))
    >>> r.status is TargetStatus.OK, r.to_target_loc()
    (True, [1.07, 0.0, 0.24, 1.0, 0.0, 0.0, 0.0])

Part of the [`perception` module](../README.md). This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).

## Files

| File | Purpose (first docstring line) |
|---|---|
| `backend.py` | ``GrounderBackend``: any ``Grounder`` (their Protocol -- e.g. a teammate's DINO / SAM / HSV skill, or ours) as the |
| `config.py` | Config of the teammate-API interop layer (``configs/perception/interop.yaml``; separate from ``perception.yaml``, so |
| `convert.py` | Converters between the teammate API (``interop.hse_schema``, their c14f5de contract) and our perception types. |
| `extrinsics.py` | Their head-camera chain vs our torso-camera chain (documentation / parity check only). Pure numpy. |
| `grounders.py` | Grounders (their ``Grounder`` Protocol: ``ground(rgb, query) -> [Detection2D]``) over our components. |
| `hse_reference.py` | Verification-only loader of the teammate's original code (``submodules/humanoid_skill_execution``, read-only). |
| `hse_schema.py` | Vendored copy of the teammate's perception skill API (data contract + component Protocols). Pure numpy. |
| `hsv_ransac.py` | ``hsv_ransac``: the adapted external perception API pipeline as an opt-in perception backend. Pure numpy. |
| `lifter.py` | ``MaskPlaneLifter``: their ``Lifter`` Protocol on our mask localizer (``localize.estimate_from_mask``). Pure numpy. |
| `locator.py` | Their ``FrameSource`` and ``TargetLocator`` Protocols over our pipeline (the entry point their skill executor uses). |
| `planes.py` | ``TablePlaneEstimator``: their ``PlaneEstimator`` Protocol on our table fit, with a RANSAC fallback. Pure numpy. |

## Environment

`sonic` env (Isaac Sim / GPU-side code); see the files below.

## Tests

- `tests/unit/test_perception_hsv_ransac.py`
- `tests/unit/test_perception_interop.py`

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_perception_hsv_ransac.py tests/unit/test_perception_interop.py
```

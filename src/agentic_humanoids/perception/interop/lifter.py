"""``MaskPlaneLifter``: their ``Lifter`` Protocol on our mask localizer (``localize.estimate_from_mask``). Pure numpy.

Adapted from humanoid_skill_execution@c14f5de (``perception/api/interfaces.py: Lifter``). Their
contract lifts one pixel; ours lifts the whole mask: MAD depth-outlier rejection, a plane fit on the eroded mask, the
centroid of the full-mask plane inliers (unbiased for off-axis faces). The lift runs in the camera frame (identity
extrinsics), so the result is their camera-frame ``LiftedPoint``; ``last_estimate`` keeps our full estimate (normal,
visibility, truncation) for debugging.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> from agentic_humanoids.perception.interop.convert import to_rgbd_frame
    >>> from agentic_humanoids.perception.interop.hse_schema import Detection2D
    >>> f = PerceptionFrame.synthetic_example()
    >>> m = f.obs.instance_ids == 1
    >>> p = MaskPlaneLifter(min_pixels=10).lift(to_rgbd_frame(f, "world"), Detection2D((31.5, 23.5), 1.0, mask=m))
    >>> (np.round(p.p_cam, 3) + 0.0).tolist(), p.num_valid_px
    ([0.0, 0.0, 0.99], 36)
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.frames import Pose
from agentic_humanoids.perception.config import LocalizeConfig
from agentic_humanoids.perception.interop.convert import K_from_intrinsics, detection2d_to_mask
from agentic_humanoids.perception.interop.hse_schema import LiftedPoint
from agentic_humanoids.perception.localize import TargetEstimate, estimate_from_mask


class MaskPlaneLifter:
    """Lift a ``Detection2D`` (its mask; else the inner box crop or a disc around ``uv``) to a camera-frame point.

    Args:
        localize: ``LocalizeConfig`` (MAD, plane tolerance, erosion); default = ``configs/perception.yaml`` defaults.
        min_pixels: overrides ``localize.min_pixels`` when given.
        mask_fallback / inner_crop / disc_radius_px: see ``convert.detection2d_to_mask``.

    Returns None (their "no depth") when fewer than ``min_pixels`` valid depth pixels or no plane inliers remain.

    Example:
        >>> from agentic_humanoids.perception.interop.hse_schema import CameraIntrinsics, Detection2D, RGBDFrame
        >>> k = CameraIntrinsics(100.0, 100.0, 15.5, 15.5, 32, 32)
        >>> f = RGBDFrame(np.zeros((32, 32, 3), np.uint8), np.full((32, 32), np.nan, np.float32), k, np.eye(4), 0.0)
        >>> MaskPlaneLifter().lift(f, Detection2D((15.5, 15.5), 0.9)) is None    # no valid depth
        True
    """

    def __init__(self, localize: LocalizeConfig | None = None, min_pixels: int | None = None,
                 mask_fallback: str = "box_inner", inner_crop: float = 0.5, disc_radius_px: int = 6) -> None:
        lc = localize or LocalizeConfig()
        if min_pixels is not None:
            lc = lc.model_copy(update={"min_pixels": int(min_pixels)})
        self.localize = lc
        self.mask_fallback, self.inner_crop, self.disc_radius_px = mask_fallback, inner_crop, disc_radius_px
        self.last_estimate: TargetEstimate | None = None
        self.last_mask_kind: str | None = None

    def lift(self, frame, detection) -> LiftedPoint | None:
        """Camera-frame ``LiftedPoint`` of the detection, or None without enough valid depth.

        Example:
            >>> from agentic_humanoids.perception.interop.hse_schema import CameraIntrinsics, Detection2D, RGBDFrame
            >>> k = CameraIntrinsics(100.0, 100.0, 15.5, 15.5, 32, 32)
            >>> f = RGBDFrame(np.zeros((32, 32, 3), np.uint8), np.full((32, 32), 2.0, np.float32), k, np.eye(4), 0.0)
            >>> p = MaskPlaneLifter().lift(f, Detection2D((15.5, 15.5), 0.9, box=np.array([5.5, 5.5, 25.5, 25.5])))
            >>> (np.round(p.p_cam, 4) + 0.0).tolist(), p.depth_m, p.num_valid_px, p.depth_std_m
            ([0.0, 0.0, 2.0], 2.0, 100, 0.0)
        """
        depth = np.asarray(frame.depth_m, np.float64)
        mask, kind = detection2d_to_mask(detection, depth.shape, self.mask_fallback, self.inner_crop,
                                         self.disc_radius_px)
        self.last_mask_kind = kind
        try:
            est = estimate_from_mask(mask, depth, K_from_intrinsics(frame.intrinsics), Pose(), self.localize,
                                     object_id=detection.label or "obj_1", class_name=detection.label or "object")
        except AHError:
            self.last_estimate = None
            return None
        self.last_estimate = est
        p = np.asarray(est.position_w, np.float64)
        return LiftedPoint(p_cam=p, depth_m=float(p[2]), num_valid_px=int(est.n_points),
                           depth_std_m=float(est.depth_std_m))

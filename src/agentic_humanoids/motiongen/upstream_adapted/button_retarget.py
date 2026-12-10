"""Compatibility shim (M2): the retargeter moved to :mod:`agentic_humanoids.motiongen.retarget`.

:class:`ButtonRetargeter` is the neutral :class:`~agentic_humanoids.motiongen.retarget.Retargeter` with the old
``retarget(motion_xyz, hint_abs, variant, postprocess=None)`` signature: ``variant`` (``approach`` | ``stand``) names the
weight set, and without ``postprocess`` the press contact rule ``max_forward_reach`` is used with the numbers of the
``profiles.yaml`` press bundle of that variant (``press_approach`` / ``press_stand``), which is exactly the old
``_postprocess``. Kept for the pre-M2 engines and scripts; new code uses ``Retargeter`` + ``make_postprocess``.

Runs only in ``.envs/trajgen`` (jax, pyroki, torch, pytorch_kinematics).

Example (trajgen env, GPU)::

    rt = ButtonRetargeter()
    outs = rt.retarget(motion_xyz, hint_abs, variant="approach")   # (K,22,3,196), (K,196,22,3)
    outs[0].joints.shape, outs[0].reject_reason                     # (195, 27), None
"""

from __future__ import annotations

import numpy as onp

from ..retarget import JOINT_NAMES_27, Postprocess, Retargeter, RetargetOut, make_postprocess, right_hand_fk

__all__ = ["ButtonRetargeter", "RetargetOut", "JOINT_NAMES_27", "right_hand_fk"]


class ButtonRetargeter(Retargeter):
    """:class:`Retargeter` with the pre-M2 variant-based ``retarget`` (see module docs).

    Example (trajgen env)::

        rt = ButtonRetargeter(); rt.press_postprocess("stand")      # the press_stand bundle's max_forward_reach rule
    """

    def press_postprocess(self, variant: str) -> Postprocess:
        """The ``max_forward_reach`` post-process of the press bundle whose adapter variant is ``variant``.

        Example (trajgen env)::

            post = ButtonRetargeter().press_postprocess("approach"); out = post(0, gp, go, jt)
        """
        from ..profiles import load_profiles, rule_params

        b = next(b for b in load_profiles().bundles.values()
                 if b.contact_rule == "max_forward_reach" and b.variant == variant)
        return make_postprocess("max_forward_reach", chain=self.chain, effector_joint=int(self.rc["right_hand_joint_index"]),
                                wrist_index=int(self.rc["right_hand_index"]), **rule_params(b, self.cfg))  # fmt: skip

    def retarget(self, motion_xyz: onp.ndarray, hint_abs: onp.ndarray | None, variant: str,  # type: ignore[override]
                 postprocess: Postprocess | None = None) -> list[RetargetOut]:  # fmt: skip
        """Retarget K motions with the ``variant`` weights; ``postprocess`` defaults to :meth:`press_postprocess`.

        Example (trajgen env, GPU)::

            outs = rt.retarget(motion, denormalize_hint(hints), "stand")
            [(o.joints.shape, o.grab_idx, o.reject_reason) for o in outs]   # [((195, 27), 41, None), ...]
        """
        if variant not in ("approach", "stand"):
            raise ValueError(f"variant must be approach|stand, got {variant}")
        post = postprocess if postprocess is not None else self.press_postprocess(variant)
        return super().retarget(motion_xyz, hint_abs, variant, post)

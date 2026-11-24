"""Monocular metric depth (Depth Anything V2 Metric-Indoor) via ``transformers`` (sonic env, lazy, offline).

The network sees only the RGB image (no intrinsics, no simulator depth); its output is treated as z-depth in
metres at the input resolution. This is the "depth withheld" cell of the R5 factorial.

Example (needs the cached weights)::

    md = MonoDepth("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
    d = md.depth(rgb)            # (480, 640) float32 metres
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.perception.models.hub import cached, hf_env, load_or_fail, resolve_device


class MonoDepth:
    """Lazy Depth-Anything wrapper (``AHError(PERCEPTION_FAILED)`` if the weights are not in the local cache).

    Args:
        model_id: Hugging Face id (``depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf``).
        device: ``cuda`` | ``cpu``.
        offline: set ``HF_HUB_OFFLINE=1``.

    Example (sonic env, cached weights)::

        md = MonoDepth("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
        md.device                                        # 'cuda'
    """

    def __init__(self, model_id: str, device: str = "cuda", offline: bool = True) -> None:
        self.model_id = model_id
        hf_env(offline)
        self.device = resolve_device(device)
        self.processor, self.model = cached(f"depth:{model_id}:{self.device}", self._load)

    def _load(self):
        def go():
            import transformers as tf

            proc = tf.AutoImageProcessor.from_pretrained(self.model_id)
            model = tf.AutoModelForDepthEstimation.from_pretrained(self.model_id).to(self.device).eval()
            return proc, model

        return load_or_fail(self.model_id, go)

    def depth(self, rgb: np.ndarray) -> np.ndarray:
        """Metric depth map (H, W) float32 for an RGB uint8 image.

        Example (sonic env, GPU; RTX frame f004 of one M3B capture, values vary slightly between runs)::

            d = md.depth(frame.obs.rgb)
            d.shape, d.dtype                             # ((480, 640), dtype('float32'))
            float(np.median(d[button_mask]))             # 0.943 (renderer z-depth there: 0.922)
        """
        import torch
        from PIL import Image

        img = Image.fromarray(np.asarray(rgb, np.uint8))
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        post = self.processor.post_process_depth_estimation(out, target_sizes=[(img.height, img.width)])
        return post[0]["predicted_depth"].detach().float().cpu().numpy().astype(np.float32)

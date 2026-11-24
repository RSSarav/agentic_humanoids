"""Box-prompted segmentation with SAM 2.1 via ``transformers`` (sonic env, lazy, offline).

Example (needs the cached weights)::

    seg = BoxSegmenter("facebook/sam2.1-hiera-small")
    mask, score = seg.segment(rgb, [301.2, 180.4, 352.9, 231.0])    # (480, 640) bool, 0.97
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.perception.models.hub import cached, hf_env, load_or_fail, resolve_device


class BoxSegmenter:
    """SAM 2.1 mask for one box prompt (single-mask output by default; ``multimask=True`` = best of three by
    predicted IoU). ``AHError(PERCEPTION_FAILED)`` if the weights are not in the local cache.

    Args:
        model_id: Hugging Face id (``facebook/sam2.1-hiera-small``).
        device: ``cuda`` | ``cpu``.
        offline: set ``HF_HUB_OFFLINE=1``.

    Example (sonic env, cached weights)::

        seg = BoxSegmenter("facebook/sam2.1-hiera-small")
        seg.device                                       # 'cuda'
    """

    def __init__(self, model_id: str, device: str = "cuda", offline: bool = True) -> None:
        self.model_id = model_id
        hf_env(offline)
        self.device = resolve_device(device)
        self.processor, self.model = cached(f"sam:{model_id}:{self.device}", self._load)

    def _load(self):
        def go():
            import transformers as tf

            proc = tf.Sam2Processor.from_pretrained(self.model_id)
            model = tf.Sam2Model.from_pretrained(self.model_id).to(self.device).eval()
            return proc, model

        return load_or_fail(self.model_id, go)

    def segment(self, rgb: np.ndarray, box: list[float], multimask: bool = False) -> tuple[np.ndarray, float]:
        """Boolean mask (H, W) and its predicted IoU score for ``box`` = (x0, y0, x1, y1) pixels.

        ``multimask=False`` (default, recommended for box prompts) returns SAM's single mask; ``True`` returns the best
        of three by predicted IoU.

        Example (sonic env, GPU; RTX frame f004 of one M3B capture, OWLv2 box)::

            mask, score = seg.segment(frame.obs.rgb, [277.4, 228.8, 327.6, 283.1])
            mask.shape, mask.dtype, int(mask.sum()), round(score, 3)   # ((480, 640), dtype('bool'), 2280, 0.967)
        """
        import torch
        from PIL import Image

        img = Image.fromarray(np.asarray(rgb, np.uint8))
        inputs = self.processor(images=img, input_boxes=[[[float(v) for v in box]]], return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inputs, multimask_output=bool(multimask))
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
        masks = np.asarray(masks[0].numpy() if hasattr(masks[0], "numpy") else masks[0])  # (num_masks, H, W)
        scores = out.iou_scores[0, 0].detach().float().cpu().numpy()
        k = int(np.argmax(scores))
        return masks[k].astype(bool), float(scores[k])

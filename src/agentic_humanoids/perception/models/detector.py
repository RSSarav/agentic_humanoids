"""Open-vocabulary 2D detectors (OWLv2, Grounding DINO) via ``transformers`` (sonic env, lazy, offline).

``detect(rgb, prompts)`` returns boxes in pixel coordinates (x0, y0, x1, y1) of the original image, sorted by
score. OWLv2 pads the image to a square at the bottom/right, so its boxes are scaled with the padded size.

Example (GPU or CPU, needs the cached weights)::

    det = OpenVocabDetector("owlv2", "google/owlv2-base-patch16-ensemble")
    det.detect(rgb, ["a red round button"], threshold=0.1)[0]
    # Detection(box=[301.2, 180.4, 352.9, 231.0], score=0.62, prompt='a red round button')
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from agentic_humanoids.perception.models.hub import cached, hf_env, load_or_fail, resolve_device


@dataclass
class Detection:
    """One 2D detection.

    Example:
        >>> Detection([0.0, 0.0, 10.0, 20.0], 0.5, "button").area
        200.0
    """

    box: list[float]
    score: float
    prompt: str

    @property
    def area(self) -> float:
        """Box area in pixels^2.

        Example:
            >>> Detection([10.0, 10.0, 20.0, 15.0], 0.9, "a red button").area
            50.0
        """
        return float(max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1]))


class OpenVocabDetector:
    """Lazy wrapper around OWLv2 or Grounding DINO.

    Args:
        kind: ``owlv2`` | ``grounding_dino``.
        model_id: Hugging Face id (must be in the local cache).
        device: ``cuda`` | ``cpu``.
        offline: set ``HF_HUB_OFFLINE=1`` (user decision: models come only from ``HF_HOME``).

    A model that cannot be loaded raises ``AHError(PERCEPTION_FAILED)``.

    Example (sonic env, cached weights)::

        det = OpenVocabDetector("owlv2", "google/owlv2-base-patch16-ensemble", device="cuda")
        det.kind, det.device                             # ('owlv2', 'cuda')
    """

    def __init__(self, kind: str, model_id: str, device: str = "cuda", offline: bool = True) -> None:
        self.kind, self.model_id = kind, model_id
        hf_env(offline)
        self.device = resolve_device(device)
        self.processor, self.model = cached(f"det:{kind}:{model_id}:{self.device}", self._load)

    def _load(self):
        def go():
            import transformers as tf

            if self.kind == "owlv2":
                proc = tf.Owlv2Processor.from_pretrained(self.model_id)
                model = tf.Owlv2ForObjectDetection.from_pretrained(self.model_id)
            elif self.kind == "grounding_dino":
                proc = tf.AutoProcessor.from_pretrained(self.model_id)
                model = tf.GroundingDinoForObjectDetection.from_pretrained(self.model_id)
            else:
                raise ValueError(f"unknown detector {self.kind}")
            return proc, model.to(self.device).eval()

        return load_or_fail(self.model_id, go)

    def detect(self, rgb: np.ndarray, prompts: list[str], threshold: float = 0.1) -> list[Detection]:
        """Boxes for any of ``prompts`` above ``threshold``, best first.

        Example (sonic env, GPU; RTX frame f004 of one M3B capture, values vary slightly between runs)::

            dets = det.detect(frame.obs.rgb, ["a red round button", "a red button on a wall"], threshold=0.1)
            len(dets), [round(v, 1) for v in dets[0].box], round(dets[0].score, 2), dets[0].prompt
            # (1, [277.4, 228.8, 327.6, 283.1], 0.29, 'a red round button')
        """
        import torch
        from PIL import Image

        img = Image.fromarray(np.asarray(rgb, np.uint8))
        H, W = img.height, img.width
        with torch.no_grad():
            if self.kind == "owlv2":
                inputs = self.processor(text=[list(prompts)], images=img, return_tensors="pt").to(self.device)
                out = self.model(**inputs)
                S = max(H, W)
                res = self.processor.post_process_grounded_object_detection(
                    outputs=out, threshold=threshold, target_sizes=torch.tensor([[S, S]], device=self.device))[0]
                labels = [prompts[int(i)] for i in res["labels"]]
            else:
                text = " ".join(p.lower().rstrip(".") + "." for p in prompts)
                inputs = self.processor(images=img, text=text, return_tensors="pt").to(self.device)
                out = self.model(**inputs)
                res = self.processor.post_process_grounded_object_detection(
                    out, inputs.input_ids, threshold=threshold, text_threshold=threshold,
                    target_sizes=[(H, W)])[0]
                labels = [str(x) for x in res.get("text_labels", res.get("labels", []))]
        dets = []
        for box, score, lab in zip(res["boxes"].detach().cpu().numpy(), res["scores"].detach().cpu().numpy(), labels):
            x0, y0, x1, y1 = (float(v) for v in box)
            dets.append(Detection([max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)], float(score), lab))
        return sorted(dets, key=lambda d: -d.score)

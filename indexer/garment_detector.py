"""
indexer/garment_detector.py
Open-vocabulary garment detection using Grounding DINO.
Returns bounding boxes for each detected clothing item.
"""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image

from utils import get_logger

logger = get_logger("indexer.garment_detector")


class GarmentDetector:
    """
    Detect clothing items in an image using Grounding DINO.

    Parameters
    ----------
    model_id        : HuggingFace model id for Grounding DINO.
    box_threshold   : Confidence threshold for bounding boxes.
    text_threshold  : Confidence threshold for text labels.
    garment_classes : List of clothing category strings to detect.
    device          : 'cuda', 'cpu', or 'auto'.
    """

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        garment_classes: list[str] | None = None,
        device: str = "auto",
    ):
        self.model_id = model_id
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.garment_classes = garment_classes or [
            "shirt", "t-shirt", "jacket", "coat", "dress",
            "pants", "skirt", "shorts", "shoes", "bag",
            "hat", "scarf", "tie", "sweater", "hoodie",
            "blouse", "suit",
        ]
        self.device = self._resolve_device(device)
        self._model = None
        self._processor = None

    # ── Lazy loading ──────────────────────────────────────────────────────────

    def _ensure_loaded(self):
        if self._model is not None:
            return

        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

        logger.info(f"Loading Grounding DINO: {self.model_id}")
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_id
        ).to(self.device)
        self._model.eval()
        logger.info("Grounding DINO loaded.")

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, image: Image.Image) -> list[dict[str, Any]]:
        """
        Detect garments in a PIL image.

        Returns
        -------
        List of dicts, each with keys:
            label  : str   – garment type
            score  : float – confidence
            box    : list  – [x_min, y_min, x_max, y_max] normalised [0,1]
            region : PIL.Image – cropped region
        """
        self._ensure_loaded()

        # Build a single text prompt: "shirt . pants . jacket . ..."
        text_prompt = " . ".join(self.garment_classes) + " ."

        try:
            inputs = self._processor(
                images=image,
                text=text_prompt,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self._model(**inputs)

            results = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[image.size[::-1]],  # (height, width)
            )[0]

            detections = []
            w, h = image.size
            for score, label, box in zip(
                results["scores"], results["labels"], results["boxes"]
            ):
                x0, y0, x1, y1 = box.tolist()
                # Clamp to image bounds
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(w, x1), min(h, y1)

                region = image.crop((x0, y0, x1, y1))
                detections.append(
                    {
                        "label": label,
                        "score": round(float(score), 4),
                        "box": [x0 / w, y0 / h, x1 / w, y1 / h],   # normalised
                        "box_abs": [x0, y0, x1, y1],                 # absolute px
                        "region": region,
                    }
                )

            return detections

        except Exception as exc:
            logger.error(f"Grounding DINO inference failed: {exc}")
            return []

    def unload(self):
        if self._model is not None:
            del self._model
            del self._processor
            self._model = None
            self._processor = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

"""
indexer/metadata_builder.py
Merge VLM output + Grounding DINO detections + OpenCV colours
into one unified metadata dict per image.
"""

from __future__ import annotations

from typing import Any

from utils import get_logger, normalise_field

logger = get_logger("indexer.metadata_builder")

# Body-area keywords for upper / lower body classification
_UPPER_KEYWORDS = {
    "shirt", "t-shirt", "blouse", "top", "jacket", "coat",
    "sweater", "hoodie", "vest", "cardigan", "blazer",
    "suit", "uniform", "tie", "scarf", "turtleneck",
}
_LOWER_KEYWORDS = {
    "pants", "trousers", "jeans", "shorts", "skirt",
    "leggings", "joggers",
}
_FOOTWEAR_KEYWORDS = {"shoes", "boots", "sneakers", "sandals", "heels", "loafers"}
_ACCESSORY_KEYWORDS = {"bag", "handbag", "backpack", "hat", "cap", "belt", "watch",
                        "necklace", "bracelet", "glasses", "sunglasses", "scarf",
                        "gloves", "wallet"}


def _classify_garment(label: str) -> str:
    """Return 'upper' | 'lower' | 'footwear' | 'accessory' | 'other'."""
    label_lower = label.lower()
    if any(kw in label_lower for kw in _UPPER_KEYWORDS):
        return "upper"
    if any(kw in label_lower for kw in _LOWER_KEYWORDS):
        return "lower"
    if any(kw in label_lower for kw in _FOOTWEAR_KEYWORDS):
        return "footwear"
    if any(kw in label_lower for kw in _ACCESSORY_KEYWORDS):
        return "accessory"
    return "other"


class MetadataBuilder:
    """
    Combines three data sources into a single metadata record:

    1. vlm_meta    – structured JSON from Qwen2.5-VL
    2. detections  – list of dicts from GarmentDetector (with colors added)
    3. image_id    – string identifier (filename stem)
    4. image_path  – relative or absolute path string
    """

    def build(
        self,
        image_id: str,
        image_path: str,
        vlm_meta: dict[str, Any],
        detections: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Return a merged metadata dict.

        The VLM output is the primary source for garment type / scene / style.
        Detected garments with OpenCV colours override colour fields when
        confidence is high enough.
        """
        meta = dict(vlm_meta)        # copy to avoid mutating the original
        meta["image_id"] = image_id
        meta["image_path"] = str(image_path)

        # ── Enrich with detection colours ─────────────────────────────────────
        for det in detections:
            category = _classify_garment(det.get("label", ""))
            color = det.get("color", "")

            if not color or color == "unknown":
                continue

            if category == "upper" and not meta.get("upper_color"):
                meta["upper_color"] = color
                if not meta.get("upper_garment"):
                    meta["upper_garment"] = det["label"]

            elif category == "lower" and not meta.get("lower_color"):
                meta["lower_color"] = color
                if not meta.get("lower_garment"):
                    meta["lower_garment"] = det["label"]

            elif category == "footwear" and not meta.get("footwear"):
                meta["footwear"] = f"{color} {det['label']}"

        # ── Build detected garments summary ───────────────────────────────────
        meta["detected_garments"] = [
            {
                "label": d.get("label"),
                "score": d.get("score"),
                "color": d.get("color"),
                "colors": d.get("colors", []),
                "box": d.get("box", []),
            }
            for d in detections
            if d.get("score", 0) > 0.3
        ]

        # ── Normalise all text fields ──────────────────────────────────────────
        for key in [
            "upper_garment", "upper_color", "upper_pattern",
            "lower_garment", "lower_color", "lower_pattern",
            "outerwear", "footwear", "scene", "occasion",
            "style", "gender_presentation", "season", "description",
        ]:
            if meta.get(key):
                meta[key] = normalise_field(meta[key])

        # List fields
        for key in ["accessories", "dominant_colors", "environment_features"]:
            val = meta.get(key)
            if val is None:
                meta[key] = []
            elif isinstance(val, str):
                meta[key] = [v.strip().lower() for v in val.split(",") if v.strip()]
            else:
                meta[key] = [normalise_field(v) for v in val if v]

        return meta

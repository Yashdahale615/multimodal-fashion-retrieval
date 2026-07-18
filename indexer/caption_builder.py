"""
indexer/caption_builder.py
Convert structured metadata dicts into rich text captions
for embedding generation.
"""

from __future__ import annotations

from utils import get_logger, metadata_to_caption, normalise_field

logger = get_logger("indexer.caption_builder")

# Fallback template (used when prompts.yaml is unavailable)
_DEFAULT_TEMPLATE = (
    "Upper: {upper_color} {upper_garment} ({upper_pattern}). "
    "Lower: {lower_color} {lower_garment} ({lower_pattern}). "
    "Outerwear: {outerwear}. Footwear: {footwear}. "
    "Accessories: {accessories}. "
    "Scene: {scene}. Occasion: {occasion}. Style: {style} ({dress_style}). Fit: {garment_fit}. "
    "Season: {season}. Gender: {gender_presentation}. "
    "Garment Colors: {dominant_colors}. Background: {background_color}. "
    "Environment: {environment_features}. Lighting: {lighting_quality}. "
    "Description: {description}"
)


class CaptionBuilder:
    """
    Converts a metadata dict into a structured natural-language caption.

    The caption is the text that will be embedded and stored in FAISS.
    It encodes all fashion attributes in a consistent, query-friendly format.

    Parameters
    ----------
    template : Caption template string with {field} placeholders.
    """

    def __init__(self, template: str = _DEFAULT_TEMPLATE):
        self.template = template

    def build(self, meta: dict) -> str:
        """Build and return the caption string for one image."""
        caption = metadata_to_caption(meta, self.template)
        # Clean up repeated "unknown" entries and extra whitespace
        caption = " ".join(
            token for token in caption.split()
            if token.lower() not in ("unknown.", "unknown,", "unknown")
            or caption.count("unknown") <= 2   # keep a couple so embedding isn't empty
        )
        return caption.strip()

    def build_batch(self, metas: list[dict]) -> list[str]:
        """Build captions for a list of metadata dicts."""
        return [self.build(m) for m in metas]

    @staticmethod
    def build_query_caption(query_meta: dict) -> str:
        """Build a rich caption from parsed query dict — matches index caption format."""
        parts: list[str] = []

        uc = query_meta.get("upper_color")
        ug = query_meta.get("upper_garment")
        lc = query_meta.get("lower_color")
        lg = query_meta.get("lower_garment")
        ow = query_meta.get("outerwear")
        fw = query_meta.get("footwear")
        sc = query_meta.get("scene")
        oc = query_meta.get("occasion")
        st = query_meta.get("style")
        dc = query_meta.get("dominant_colors") or []
        desc = query_meta.get("description", "")
        acc  = query_meta.get("accessories", [])
        ds = query_meta.get("dress_style")
        gf = query_meta.get("garment_fit")
        bg = query_meta.get("background_color")
        ef = query_meta.get("environment_features") or []
        lq = query_meta.get("lighting_quality")

        def _v(x): return x and str(x).lower() not in ("none","null","unknown","")

        if _v(uc) and _v(ug):
            parts.append(f"Upper garment: {uc} {ug}.")
        elif _v(uc):
            parts.append(f"Upper garment: {uc} top.")
        elif _v(ug):
            parts.append(f"Upper garment: {ug}.")

        if _v(lc) and _v(lg):
            parts.append(f"Lower garment: {lc} {lg}.")
        elif _v(lc):
            parts.append(f"Lower garment: {lc} bottom.")
        elif _v(lg):
            parts.append(f"Lower garment: {lg}.")

        if _v(ow):
            parts.append(f"Outerwear: {ow}.")
        if _v(fw):
            parts.append(f"Footwear: {fw}.")
        if acc:
            parts.append(f"Accessories: {', '.join(str(a) for a in acc)}.")

        if _v(sc):
            parts.append(f"Scene: {sc}.")
        if _v(oc):
            parts.append(f"Occasion: {oc}.")
        if _v(st):
            parts.append(f"Vibe: {st}.")
        if _v(ds):
            parts.append(f"Dress style: {ds}.")
        if _v(gf):
            parts.append(f"Fit: {gf}.")
        if _v(bg):
            parts.append(f"Background: {bg}.")
        if ef:
            valid_ef = [e for e in ef if e and e.lower() not in ("none","unknown","")]
            if valid_ef:
                parts.append(f"Environment: {', '.join(valid_ef)}.")
        if _v(lq):
            parts.append(f"Lighting: {lq}.")

        if dc:
            valid_dc = [c for c in dc if c and c.lower() not in ("none","unknown","")]
            if valid_dc:
                parts.append(f"Dominant colours: {', '.join(valid_dc)}.")

        if desc:
            parts.append(f"Description: {desc}")

        if not parts:
            return desc or "fashion clothing"

        return " ".join(parts)

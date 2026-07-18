"""
retriever/metadata_filter.py
Composite re-scoring of FAISS candidates using structured metadata.
Solves the compositionality problem: exact colour-garment binding.
"""

from __future__ import annotations
from typing import Any
from utils import get_logger, normalise_field
logger = get_logger("retriever.metadata_filter")

# ── Colour family groups for soft matching ────────────────────────────────────
_COLOUR_FAMILIES: list[set[str]] = [
    {"white","cream","ivory","off-white","light grey","silver"},
    {"black","dark grey","charcoal"},
    {"red","dark red","maroon","crimson","wine","burgundy","rust","coral"},
    {"blue","navy","denim","light blue","sky blue","cobalt","royal blue",
     "navy blue","dark blue","electric blue"},
    {"green","dark green","olive","teal","mint","lime","forest green",
     "olive green","mint green"},
    {"yellow","gold","mustard","light yellow","bright yellow"},
    {"pink","light pink","rose","blush","hot pink","baby pink","magenta"},
    {"purple","violet","lavender","indigo","lilac"},
    {"brown","tan","beige","khaki","camel","rust","cream"},
    {"orange","peach","coral","burnt orange"},
    {"grey","gray","light grey","dark grey","charcoal","silver"},
]

def _colour_score(query_col: str | None, doc_col: str | None) -> float:
    """1.0 exact, 0.6 same family, 0.0 different."""
    if not query_col or not doc_col:
        return 0.0
    qc = normalise_field(query_col)
    dc = normalise_field(doc_col)
    if qc == dc:
        return 1.0
    # Partial match: "blue" ↔ "light blue" etc.
    if qc in dc or dc in qc:
        return 0.75
    for fam in _COLOUR_FAMILIES:
        if qc in fam and dc in fam:
            return 0.60
    return 0.0

def _field_match(q: str | None, d: str | None) -> float:
    if not q or not d:
        return 0.0
    qn, dn = normalise_field(q), normalise_field(d)
    if qn == dn: return 1.0
    if qn in dn or dn in qn: return 0.6
    return 0.0

def _scene_match(q: str | None, d: str | None) -> float:
    if not q or not d: return 0.0
    # Broader scene groupings
    _OUTDOOR = {"park","beach","street","outdoor","garden","nature"}
    _INDOOR  = {"indoor","office","studio","gym","event"}
    qn, dn = normalise_field(q), normalise_field(d)
    if qn == dn: return 1.0
    if qn in dn or dn in qn: return 0.8
    if qn in _OUTDOOR and dn in _OUTDOOR: return 0.6
    if qn in _INDOOR  and dn in _INDOOR:  return 0.5
    return 0.0


class MetadataFilter:
    """
    Re-score FAISS candidates using structured metadata.

    Composite score:
        60% semantic (FAISS cosine)
      + 20% upper colour match
      + 10% lower colour match
      + 5%  scene match
      + 5%  vibe/style match
    """

    def __init__(self, metadata_store: dict[str, dict], top_k: int = 20,
                 weights: dict | None = None):
        self.meta   = metadata_store
        self.top_k  = top_k
        
        # Handle both old and new weight formats
        default_weights = {
            "semantic":    0.60,
            "upper_color": 0.20,
            "lower_color": 0.10,
            "scene":       0.05,
            "style":       0.05,
        }
        
        if weights:
            # If weights has 'color' instead of 'upper_color' and 'lower_color',
            # split it 2:1 ratio (upper is more important)
            if "color" in weights and "upper_color" not in weights:
                color_weight = weights.get("color", 0.20)
                weights["upper_color"] = color_weight * 0.67  # 2/3 to upper
                weights["lower_color"] = color_weight * 0.33  # 1/3 to lower
                weights.pop("color", None)
            self.w = {**default_weights, **weights}
        else:
            self.w = default_weights

    def filter_and_score(self, query_meta: dict[str, Any],
                         candidates: list[dict]) -> list[dict]:
        scored = []
        for cand in candidates:
            iid = cand["image_id"]
            doc = self.meta.get(iid, {})
            semantic = max(0.0, min(1.0, cand.get("score", 0.0)))

            uc_score = _colour_score(query_meta.get("upper_color"),
                                     doc.get("upper_color"))
            lc_score = _colour_score(query_meta.get("lower_color"),
                                     doc.get("lower_color"))
            sc_score = _scene_match(query_meta.get("scene"),
                                    doc.get("scene"))
            st_score = _field_match(query_meta.get("style") or
                                    query_meta.get("occasion"),
                                    doc.get("vibe") or doc.get("occasion"))

            combined = (
                self.w["semantic"]    * semantic  +
                self.w["upper_color"] * uc_score  +
                self.w["lower_color"] * lc_score  +
                self.w["scene"]       * sc_score  +
                self.w["style"]       * st_score
            )

            # BONUS: if both upper AND lower colour match → reward compositionality
            if uc_score >= 0.75 and lc_score >= 0.75:
                combined = min(1.0, combined + 0.08)

            scored.append({
                **cand,
                "combined_score": combined,
                "color_score_upper": uc_score,
                "color_score_lower": lc_score,
                "scene_score": sc_score,
                "metadata": doc,
            })

        scored.sort(key=lambda x: x["combined_score"], reverse=True)
        return scored[:self.top_k]

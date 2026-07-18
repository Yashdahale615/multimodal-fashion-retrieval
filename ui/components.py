"""
ui/components.py
Reusable UI helper functions for the Gradio interface.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def load_result_image(image_path: str, size: tuple[int, int] = (300, 400)) -> Image.Image | None:
    """Load and resize an image for display."""
    try:
        img = Image.open(image_path).convert("RGB")
        img.thumbnail(size, Image.LANCZOS)
        return img
    except Exception:
        return None


def format_score(score: float | None) -> str:
    """Format a float score for display."""
    if score is None:
        return "N/A"
    return f"{score:.3f}"


def format_metadata_html(meta: dict) -> str:
    """Convert metadata dict to a clean HTML card."""
    if not meta:
        return "<p><em>No metadata available.</em></p>"

    fields = [
        ("Upper", f"{meta.get('upper_color', '')} {meta.get('upper_garment', '')}".strip()),
        ("Lower", f"{meta.get('lower_color', '')} {meta.get('lower_garment', '')}".strip()),
        ("Outerwear", meta.get("outerwear")),
        ("Footwear", meta.get("footwear")),
        ("Scene", meta.get("scene")),
        ("Occasion", meta.get("occasion")),
        ("Style", meta.get("style")),
        ("Season", meta.get("season")),
        ("Description", meta.get("description")),
    ]

    rows = ""
    for label, value in fields:
        if value and value.lower() not in ("none", "null", "unknown", ""):
            rows += (
                f"<tr>"
                f"<td style='padding:4px 8px;font-weight:600;color:#555;'>{label}</td>"
                f"<td style='padding:4px 8px;'>{value}</td>"
                f"</tr>"
            )

    if not rows:
        return "<p><em>No structured metadata.</em></p>"

    return (
        "<table style='width:100%;border-collapse:collapse;font-size:13px;'>"
        + rows
        + "</table>"
    )


def build_result_caption(result: dict, rank: int) -> str:
    """Build a short caption string for a gallery image."""
    meta = result.get("metadata", {})
    upper = f"{meta.get('upper_color','')} {meta.get('upper_garment','')}".strip()
    lower = f"{meta.get('lower_color','')} {meta.get('lower_garment','')}".strip()
    scene = meta.get("scene", "")
    score = result.get("final_score", 0)
    parts = [f"#{rank}"]
    if upper:
        parts.append(upper)
    if lower:
        parts.append(lower)
    if scene:
        parts.append(scene)
    parts.append(f"({score:.2f})")
    return " | ".join(parts)


EXAMPLE_QUERIES = [
    "A person wearing a bright yellow raincoat",
    "Professional business attire inside a modern office",
    "Someone wearing a blue shirt sitting on a park bench",
    "A red tie and a white shirt in a formal setting",
    "Black leather jacket with ripped jeans street style",
    "Floral summer dress at the beach",
    "Grey hoodie and black sweatpants athleisure",
    "White blouse with navy skirt professional look",
    "Pink dress with heels party outfit",
    "Green cargo pants casual outdoor look",
]

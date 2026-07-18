"""
indexer/color_extractor.py
Extract dominant colours from garment regions using OpenCV + KMeans.
Maps RGB clusters to human-readable colour names.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils import get_logger

logger = get_logger("indexer.color_extractor")

# ── Colour reference table ────────────────────────────────────────────────────
# Each entry: (name, R, G, B)
COLOR_TABLE: list[tuple[str, int, int, int]] = [
    ("black",        10,  10,  10),
    ("white",       245, 245, 245),
    ("grey",        128, 128, 128),
    ("light grey",  200, 200, 200),
    ("dark grey",    64,  64,  64),
    ("red",         200,  30,  30),
    ("dark red",    139,   0,   0),
    ("pink",        255, 105, 180),
    ("light pink",  255, 182, 193),
    ("orange",      255, 140,   0),
    ("yellow",      255, 220,  50),
    ("light yellow",255, 255, 153),
    ("green",        50, 150,  50),
    ("dark green",   0, 100,   0),
    ("olive",       128, 128,   0),
    ("teal",          0, 128, 128),
    ("cyan",          0, 200, 200),
    ("blue",         30,  80, 200),
    ("navy",          0,   0, 128),
    ("light blue",  135, 206, 235),
    ("sky blue",     87, 160, 211),
    ("purple",      128,   0, 128),
    ("violet",      138,  43, 226),
    ("lavender",    230, 190, 255),
    ("brown",       139,  69,  19),
    ("tan",         210, 180, 140),
    ("beige",       245, 245, 220),
    ("cream",       255, 253, 208),
    ("maroon",      128,   0,   0),
    ("gold",        255, 215,   0),
    ("silver",      192, 192, 192),
    ("khaki",       195, 176, 145),
    ("coral",       255, 127,  80),
    ("turquoise",    64, 224, 208),
    ("indigo",       75,   0, 130),
    ("lime",        191, 255,   0),
    ("magenta",     255,   0, 255),
    ("mint",        152, 255, 152),
    ("peach",       255, 218, 185),
]


def _rgb_to_color_name(r: float, g: float, b: float) -> str:
    """Find the closest named colour using Euclidean distance in RGB space."""
    best_name = "unknown"
    best_dist = float("inf")
    for name, cr, cg, cb in COLOR_TABLE:
        dist = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


class ColorExtractor:
    """
    Extract dominant colour names from an image or image region.

    Parameters
    ----------
    n_clusters : Number of dominant colours to find (KMeans k).
    resize_to  : Resize region to this size before clustering (performance).
    """

    def __init__(self, n_clusters: int = 3, resize_to: int = 64):
        self.n_clusters = n_clusters
        self.resize_to = resize_to

    def extract(self, image: Image.Image) -> list[str]:
        """
        Return a list of dominant colour names for the image/region.
        Sorted by prevalence (most dominant first).
        """
        try:
            # Downsample for speed
            img = image.convert("RGB").resize(
                (self.resize_to, self.resize_to), Image.LANCZOS
            )
            pixels = np.array(img, dtype=np.float32).reshape(-1, 3)

            # Remove near-white background pixels (common in studio shots)
            mask = ~(
                (pixels[:, 0] > 230) & (pixels[:, 1] > 230) & (pixels[:, 2] > 230)
            )
            pixels = pixels[mask]
            if len(pixels) < self.n_clusters:
                pixels = np.array(img, dtype=np.float32).reshape(-1, 3)

            from sklearn.cluster import KMeans

            k = min(self.n_clusters, len(pixels))
            km = KMeans(n_clusters=k, n_init=5, random_state=42)
            km.fit(pixels)

            # Sort clusters by size (descending)
            counts = np.bincount(km.labels_, minlength=k)
            sorted_idx = np.argsort(-counts)
            centers = km.cluster_centers_[sorted_idx]

            colors = [
                _rgb_to_color_name(c[0], c[1], c[2]) for c in centers
            ]
            # Deduplicate while preserving order
            seen: set[str] = set()
            unique_colors: list[str] = []
            for c in colors:
                if c not in seen:
                    seen.add(c)
                    unique_colors.append(c)

            return unique_colors

        except Exception as exc:
            logger.warning(f"Color extraction failed: {exc}")
            return ["unknown"]

    def extract_dominant(self, image: Image.Image) -> str:
        """Return only the single most dominant colour name."""
        colors = self.extract(image)
        return colors[0] if colors else "unknown"

    def enrich_detections(
        self, detections: list[dict], full_image: Image.Image
    ) -> list[dict]:
        """
        Add a 'color' and 'colors' key to each detection dict in-place.

        If the detection has a 'region' (cropped PIL image), use that;
        otherwise fall back to the full image.
        """
        for det in detections:
            region = det.get("region") or full_image
            colors = self.extract(region)
            det["color"] = colors[0] if colors else "unknown"
            det["colors"] = colors
        return detections

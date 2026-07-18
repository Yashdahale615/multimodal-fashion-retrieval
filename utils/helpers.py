"""
utils/helpers.py
Miscellaneous utility functions shared across the pipeline.
"""

import json
import re
import time
from pathlib import Path
from typing import Any

import yaml


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load YAML config and return as a plain dict."""
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_prompts(prompts_path: str = "configs/prompts.yaml") -> dict:
    """Load YAML prompts file."""
    with open(prompts_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ── JSON helpers ──────────────────────────────────────────────────────────────

def extract_json_from_text(text: str) -> dict | None:
    """
    Robustly extract the first valid JSON object from a string.
    Handles cases where the model wraps JSON in markdown fences.
    """
    # Remove markdown code fences
    text = re.sub(r"```(?:json)?", "", text).strip()

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find the first {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None


def safe_json_load(path: str) -> Any:
    """Load a JSON file; return empty dict on any error."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def safe_json_dump(obj: Any, path: str, indent: int = 2) -> None:
    """Dump object to JSON, creating parent directories as needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=indent, ensure_ascii=False)


# ── Image helpers ─────────────────────────────────────────────────────────────

def get_image_paths(image_dir: str, extensions: list[str] | None = None,
                    max_images: int | None = None) -> list[Path]:
    """
    Recursively collect image paths from a directory.

    Parameters
    ----------
    image_dir  : Root directory to search.
    extensions : Allowed extensions (lower-case, with dot). Defaults to common image types.
    max_images : Truncate list to this length if provided.
    """
    if extensions is None:
        extensions = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]

    root = Path(image_dir)
    paths = [p for p in sorted(root.rglob("*")) if p.suffix.lower() in extensions]

    if max_images:
        paths = paths[:max_images]

    return paths


# ── Timing ────────────────────────────────────────────────────────────────────

class Timer:
    """Simple context-manager timer."""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start

    def __str__(self):
        return f"{self.elapsed:.3f}s"


# ── Text normalisation ────────────────────────────────────────────────────────

def normalise_field(value: Any) -> str:
    """Convert a metadata field to a clean lower-case string."""
    if value is None:
        return "unknown"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value if v)
    return str(value).strip().lower()


def metadata_to_caption(meta: dict, template: str) -> str:
    """
    Fill the caption template with metadata values.
    Missing keys are replaced with 'unknown'.
    """
    fields = {
        "upper_garment":       normalise_field(meta.get("upper_garment")),
        "upper_color":         normalise_field(meta.get("upper_color")),
        "upper_pattern":       normalise_field(meta.get("upper_pattern")),
        "lower_garment":       normalise_field(meta.get("lower_garment")),
        "lower_color":         normalise_field(meta.get("lower_color")),
        "lower_pattern":       normalise_field(meta.get("lower_pattern")),
        "outerwear":           normalise_field(meta.get("outerwear")),
        "footwear":            normalise_field(meta.get("footwear")),
        "accessories":         normalise_field(meta.get("accessories")),
        "scene":               normalise_field(meta.get("scene")),
        "occasion":            normalise_field(meta.get("occasion")),
        "style":               normalise_field(meta.get("style")),
        "season":              normalise_field(meta.get("season")),
        "gender_presentation": normalise_field(meta.get("gender_presentation")),
        "dominant_colors":     normalise_field(meta.get("dominant_colors")),
        "description":         normalise_field(meta.get("description")),
    }
    try:
        return template.format(**fields)
    except KeyError:
        # Fallback: just concatenate non-null values
        return " ".join(v for v in fields.values() if v and v != "unknown")

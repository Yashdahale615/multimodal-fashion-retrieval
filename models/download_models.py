"""
models/download_models.py
Pre-download all required model weights to the HuggingFace cache.
Run once before starting the indexing pipeline.

Usage:
    python models/download_models.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import load_config, get_logger

logger = get_logger("models.download")


def download_all(config_path: str = "configs/config.yaml"):
    cfg = load_config(config_path)

    models_to_download = [
        cfg["models"]["vlm"]["name"],
        cfg["models"]["embedder"]["name"],
        cfg["models"]["grounding_dino"]["model_id"],
    ]

    logger.info("Downloading model weights…")

    for model_name in models_to_download:
        logger.info(f"  → {model_name}")
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=model_name, ignore_patterns=["*.msgpack", "*.h5"])
            logger.info(f"  ✓ {model_name} downloaded.")
        except Exception as exc:
            logger.error(f"  ✗ Failed to download {model_name}: {exc}")

    logger.info("All model downloads complete.")


if __name__ == "__main__":
    download_all()

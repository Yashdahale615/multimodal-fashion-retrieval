"""
indexer/image_loader.py
Load and pre-process images for the VLM and detection stages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Generator

from PIL import Image, ImageOps

from utils import get_logger, get_image_paths

logger = get_logger("indexer.image_loader")


class ImageLoader:
    """
    Yields (image_id, PIL.Image) pairs from a directory.

    Parameters
    ----------
    image_dir   : Path to directory containing images.
    extensions  : Allowed file extensions.
    max_images  : Optional hard cap on the number of images.
    max_size    : Resize largest dimension to this value before processing.
    """

    def __init__(
        self,
        image_dir: str,
        extensions: list[str] | None = None,
        max_images: int | None = None,
        max_size: int = 1024,
    ):
        self.image_dir = image_dir
        self.extensions = extensions or [".jpg", ".jpeg", ".png", ".webp"]
        self.max_images = max_images
        self.max_size = max_size

        self.paths = get_image_paths(image_dir, self.extensions, max_images)
        logger.info(f"ImageLoader: found {len(self.paths)} images in '{image_dir}'")

    def __len__(self) -> int:
        return len(self.paths)

    def __iter__(self) -> Generator[tuple[str, Image.Image], None, None]:
        for path in self.paths:
            img = self._load(path)
            if img is not None:
                yield path.stem, img

    def _load(self, path: Path) -> Image.Image | None:
        try:
            img = Image.open(path).convert("RGB")
            img = ImageOps.exif_transpose(img)          # correct EXIF rotation
            img = self._resize(img)
            return img
        except Exception as exc:
            logger.warning(f"Could not load '{path.name}': {exc}")
            return None

    def _resize(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if max(w, h) > self.max_size:
            scale = self.max_size / max(w, h)
            new_size = (int(w * scale), int(h * scale))
            img = img.resize(new_size, Image.LANCZOS)
        return img

    def get_path(self, image_id: str) -> Path | None:
        """Return full Path for a given image stem."""
        for p in self.paths:
            if p.stem == image_id:
                return p
        return None

    def batches(self, batch_size: int) -> Generator[list[tuple[str, Image.Image]], None, None]:
        """Yield batches of (image_id, PIL.Image) tuples."""
        batch: list[tuple[str, Image.Image]] = []
        for item in self:
            batch.append(item)
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

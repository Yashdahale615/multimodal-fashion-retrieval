"""
indexer/build_index.py
Orchestrates the full offline indexing pipeline:

  Image → VLM → Grounding DINO → Color → Metadata → Caption → Embed → FAISS
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from utils import get_logger, load_config, load_prompts, safe_json_dump, Timer
from indexer.image_loader import ImageLoader
from indexer.vlm_parser import VLMParser
from indexer.garment_detector import GarmentDetector
from indexer.color_extractor import ColorExtractor
from indexer.metadata_builder import MetadataBuilder
from indexer.caption_builder import CaptionBuilder
from indexer.embedder import TextEmbedder
from indexer.faiss_builder import FAISSBuilder

logger = get_logger("indexer.build_index")


# ── SQLite helpers ────────────────────────────────────────────────────────────

def _init_db(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS images (
            image_id        TEXT PRIMARY KEY,
            image_path      TEXT,
            caption         TEXT,
            upper_garment   TEXT,
            upper_color     TEXT,
            upper_pattern   TEXT,
            lower_garment   TEXT,
            lower_color     TEXT,
            lower_pattern   TEXT,
            outerwear       TEXT,
            footwear        TEXT,
            accessories     TEXT,
            scene           TEXT,
            occasion        TEXT,
            style           TEXT,
            gender          TEXT,
            season          TEXT,
            dominant_colors TEXT,
            description     TEXT,
            full_metadata   TEXT,
            indexed_at      REAL
        )
    """)
    conn.commit()
    return conn


def _insert_row(conn: sqlite3.Connection, meta: dict, caption: str) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO images VALUES (
            ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
        )
        """,
        (
            meta.get("image_id"),
            meta.get("image_path"),
            caption,
            meta.get("upper_garment"),
            meta.get("upper_color"),
            meta.get("upper_pattern"),
            meta.get("lower_garment"),
            meta.get("lower_color"),
            meta.get("lower_pattern"),
            meta.get("outerwear"),
            meta.get("footwear"),
            json.dumps(meta.get("accessories", [])),
            meta.get("scene"),
            meta.get("occasion"),
            meta.get("style"),
            meta.get("gender_presentation"),
            meta.get("season"),
            json.dumps(meta.get("dominant_colors", [])),
            meta.get("description"),
            json.dumps(meta),
            time.time(),
        ),
    )


def _already_indexed(conn: sqlite3.Connection, image_id: str) -> bool:
    cur = conn.execute(
        "SELECT 1 FROM images WHERE image_id = ?", (image_id,)
    )
    return cur.fetchone() is not None


# ── Main pipeline ─────────────────────────────────────────────────────────────

def build_index(config_path: str = "configs/config.yaml") -> None:
    cfg = load_config(config_path)
    prompts = load_prompts()

    logger.info("=" * 60)
    logger.info("  Fashion Retrieval — Offline Indexing Pipeline")
    logger.info("=" * 60)

    # ── Paths ──────────────────────────────────────────────────────────────
    image_dir = cfg["dataset"]["image_dir"]
    faiss_path = cfg["database"]["faiss_index_path"]
    db_path = cfg["database"]["metadata_db_path"]
    json_path = cfg["database"]["metadata_json_path"]
    embed_dir = cfg["database"]["embeddings_dir"]
    Path(embed_dir).mkdir(parents=True, exist_ok=True)

    overwrite = cfg["indexer"]["overwrite_existing"]
    save_interval = cfg["indexer"]["save_interval"]
    batch_size = cfg["indexer"]["batch_size"]
    max_images = cfg["dataset"].get("max_images")

    # ── Initialise components ──────────────────────────────────────────────
    loader = ImageLoader(
        image_dir=image_dir,
        extensions=cfg["dataset"]["supported_extensions"],
        max_images=max_images,
    )
    vlm = VLMParser(
        model_name=cfg["models"]["vlm"]["name"],
        device=cfg["models"]["vlm"]["device"],
        torch_dtype=cfg["models"]["vlm"]["torch_dtype"],
        max_new_tokens=cfg["models"]["vlm"]["max_new_tokens"],
        prompt=prompts["image_understanding"],
    )
    dino_cfg = cfg["models"]["grounding_dino"]
    detector = GarmentDetector(
        model_id=dino_cfg["model_id"],
        box_threshold=dino_cfg["box_threshold"],
        text_threshold=dino_cfg["text_threshold"],
        garment_classes=dino_cfg["garment_classes"],
    ) if dino_cfg["enabled"] else None

    color_extractor = ColorExtractor(
        n_clusters=cfg["indexer"]["color_clusters"]
    )
    meta_builder = MetadataBuilder()
    caption_builder = CaptionBuilder(template=prompts["caption_template"])
    embedder = TextEmbedder(
        model_name=cfg["models"]["embedder"]["name"],
        device=cfg["models"]["embedder"]["device"],
        batch_size=cfg["models"]["embedder"]["batch_size"],
        normalize=cfg["models"]["embedder"]["normalize"],
        max_length=cfg["models"]["embedder"]["max_length"],
    )

    # ── SQLite ─────────────────────────────────────────────────────────────
    conn = _init_db(db_path)

    # ── Pass 1 — Process images: VLM + detection + colour ─────────────────
    all_metadata: dict[str, dict] = {}   # image_id → meta
    all_captions: dict[str, str] = {}    # image_id → caption

    # Load previously indexed metadata (incremental mode)
    if not overwrite and Path(json_path).exists():
        with open(json_path, "r", encoding="utf-8") as fh:
            all_metadata = json.load(fh)
        logger.info(f"Loaded {len(all_metadata)} existing metadata records.")

    total = len(loader)
    processed = 0

    for image_id, pil_img in loader:
        if not overwrite and image_id in all_metadata:
            logger.debug(f"Skipping already-indexed: {image_id}")
            continue

        with Timer() as t:
            # 1. VLM understanding
            vlm_meta = vlm.parse_image(pil_img)

            # 2. Garment detection
            detections = []
            if detector:
                detections = detector.detect(pil_img)
                detections = color_extractor.enrich_detections(detections, pil_img)
            else:
                # Fallback: extract dominant colour from full image
                dom_color = color_extractor.extract_dominant(pil_img)
                if not vlm_meta.get("dominant_colors"):
                    vlm_meta["dominant_colors"] = [dom_color]

            # 3. Merge metadata
            img_path = loader.get_path(image_id) or ""
            meta = meta_builder.build(image_id, str(img_path), vlm_meta, detections)

            # 4. Build caption
            caption = caption_builder.build(meta)
            meta["caption"] = caption

        all_metadata[image_id] = meta
        all_captions[image_id] = caption

        # Write to SQLite
        _insert_row(conn, meta, caption)
        conn.commit()

        processed += 1
        logger.info(
            f"[{processed}/{total - len(all_metadata) + processed}] "
            f"{image_id} → {t}"
        )

        # Checkpoint
        if processed % save_interval == 0:
            safe_json_dump(all_metadata, json_path)
            logger.info(f"  ✓ Checkpoint saved at {processed} images.")

    # Final save of metadata JSON
    safe_json_dump(all_metadata, json_path)
    logger.info(f"Metadata saved → {json_path}  ({len(all_metadata)} records)")

    # Unload VLM/DINO to free memory for embedding
    vlm.unload()
    if detector:
        detector.unload()

    # ── Pass 2 — Generate embeddings & build FAISS ─────────────────────────
    logger.info("Generating embeddings…")

    image_ids = list(all_metadata.keys())
    captions = [all_metadata[iid].get("caption", "") for iid in image_ids]

    embeddings = embedder.encode(captions)

    # Save raw embeddings for inspection / reuse
    np.save(Path(embed_dir) / "embeddings.npy", embeddings)
    with open(Path(embed_dir) / "image_ids.json", "w", encoding="utf-8") as fh:
        json.dump(image_ids, fh)
    logger.info(f"Embeddings saved → {embed_dir}  shape={embeddings.shape}")

    # ── Build FAISS index ──────────────────────────────────────────────────
    logger.info("Building FAISS index…")
    faiss_builder = FAISSBuilder(
        index_type=cfg["database"]["faiss_index_type"],
        nlist=cfg["database"]["faiss_nlist"],
        nprobe=cfg["database"]["faiss_nprobe"],
    )
    faiss_builder.build(embeddings, image_ids)
    faiss_builder.save(faiss_path)

    conn.close()

    logger.info("=" * 60)
    logger.info("  Indexing complete!")
    logger.info(f"  Images indexed : {len(image_ids)}")
    logger.info(f"  FAISS index    : {faiss_path}")
    logger.info(f"  Metadata DB    : {db_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    build_index()

"""
VLM Offline Indexer
This script uses the Vision-Language Model to extract rich metadata for EVERY image
during the offline indexing phase, enabling instant search by removing the online VLM reranker.
"""
import os
import sys
import json
import sqlite3
import time
import argparse
import warnings
import numpy as np
import tqdm
from pathlib import Path
from PIL import Image

warnings.filterwarnings("ignore")
os.environ["TORCH_HOME"] = "D:/torch_cache"
os.environ["HF_HOME"] = "D:/hf_cache"
os.environ["TEMP"] = "D:/temp"
os.environ["TMP"] = "D:/temp"

sys.path.insert(0, ".")

from utils import get_logger, load_config, get_image_paths, safe_json_dump
from indexer.vlm_parser import VLMParser
from indexer.embedder import TextEmbedder
from indexer.faiss_builder import FAISSBuilder
import yaml

logger = get_logger("vlm_offline_reindex")


def safe_format_caption(template: str, meta: dict) -> str:
    """Safely format the caption template, converting lists to strings and handling None."""
    safe_meta = {}
    for k, v in meta.items():
        if isinstance(v, list):
            safe_meta[k] = ", ".join(v) if v else "none"
        elif v is None:
            safe_meta[k] = "none"
        else:
            safe_meta[k] = str(v)
    
    # Simple replacement to avoid KeyError from strict formatting
    caption = template
    for k, v in safe_meta.items():
        caption = caption.replace("{" + k + "}", v)
    
    # Clean up empty placeholders if any were missed
    import re
    caption = re.sub(r"{[^}]+}", "none", caption)
    # Clean up multiple spaces and newlines
    caption = " ".join(caption.split())
    return caption


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Limit number of images to index (for testing)")
    args = parser.parse_args()

    cfg = load_config("configs/config.yaml")
    
    # Load prompts
    with open("configs/prompts.yaml", "r", encoding="utf-8") as f:
        prompts = yaml.safe_load(f)
    
    image_dir = cfg["dataset"]["image_dir"]
    faiss_p = cfg["database"]["faiss_index_path"]
    db_p = cfg["database"]["metadata_db_path"]
    json_p = cfg["database"]["metadata_json_path"]
    embed_dir = cfg["database"]["embeddings_dir"]
    
    Path(embed_dir).mkdir(parents=True, exist_ok=True)
    Path("database").mkdir(parents=True, exist_ok=True)
    
    SAVE_EVERY = 50
    
    logger.info("=" * 70)
    logger.info("  VLM OFFLINE REINDEX (Option 1)")
    logger.info("  Processing images through Qwen2.5-VL to build perfect metadata.")
    if args.limit:
        logger.info(f"  LIMIT SET: Processing only {args.limit} images for testing.")
    logger.info("=" * 70)
    
    paths = get_image_paths(image_dir, [".jpg", ".jpeg", ".png", ".webp"])
    if args.limit:
        paths = paths[:args.limit]
    
    logger.info(f"Found {len(paths)} images to process")
    
    # Initialize VLM
    vlm_cfg = cfg["models"]["vlm"]
    vlm_parser = VLMParser(
        model_name=vlm_cfg["name"],
        device=vlm_cfg["device"],
        torch_dtype=vlm_cfg.get("torch_dtype", "bfloat16"),
        max_new_tokens=512,
        prompt=prompts["image_understanding"]
    )
    
    # Force VLM to load now
    vlm_parser._ensure_loaded()
    
    all_meta = {}
    
    # Initialize DB
    conn = sqlite3.connect(db_p)
    conn.execute("DROP TABLE IF EXISTS images")
    conn.execute("""
        CREATE TABLE images (
            image_id TEXT PRIMARY KEY, image_path TEXT, caption TEXT,
            upper_garment TEXT, upper_color TEXT, lower_garment TEXT, lower_color TEXT,
            dominant_colors TEXT, scene TEXT, vibe TEXT, occasion TEXT,
            person_detected INTEGER, dress_style TEXT, garment_fit TEXT,
            background_color TEXT, environment_features TEXT, lighting_quality TEXT,
            description TEXT, full_metadata TEXT, indexed_at REAL
        )""")
    conn.commit()
    
    pbar = tqdm.tqdm(total=len(paths), desc="VLM Indexing (Sequential)", unit="img", dynamic_ncols=True)
    
    for img_path in paths:
        iid = img_path.stem
        try:
            pil_img = Image.open(str(img_path)).convert("RGB")
            
            # Extract metadata using VLM (heavy lifting done here)
            meta = vlm_parser.parse_image(pil_img)
            
            # Determine vibe/person_detected for legacy compatibility
            meta["vibe"] = meta.get("style", "casual")
            meta["person_detected"] = True if meta.get("upper_garment") or meta.get("lower_garment") else False
            
            # Generate caption
            cap = safe_format_caption(prompts["caption_template"], meta)
            
            meta["image_id"] = iid
            meta["image_path"] = str(img_path)
            meta["caption"] = cap
            
            all_meta[iid] = meta
            
            # Insert to DB
            conn.execute(
                "INSERT OR REPLACE INTO images VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    iid, str(img_path), cap,
                    meta.get("upper_garment"), meta.get("upper_color"),
                    meta.get("lower_garment"), meta.get("lower_color"),
                    json.dumps(meta.get("dominant_colors", [])),
                    meta.get("scene"), meta.get("vibe"), meta.get("occasion"),
                    int(meta.get("person_detected", False)),
                    meta.get("dress_style"), meta.get("garment_fit"),
                    meta.get("background_color"),
                    json.dumps(meta.get("environment_features", [])),
                    meta.get("lighting_quality"),
                    meta.get("description"), json.dumps(meta), time.time()
                )
            )
            
            if len(all_meta) % SAVE_EVERY == 0:
                conn.commit()
                safe_json_dump(all_meta, json_p)
                pbar.set_postfix(saved=len(all_meta))
                
        except Exception as e:
            logger.warning(f"Error processing {img_path.name}: {e}")
        
        pbar.update(1)
    
    pbar.close()
    conn.commit()
    safe_json_dump(all_meta, json_p)
    
    # Unload VLM to free GPU for embedder/search
    vlm_parser.unload()
    
    logger.info(f"VLM metadata extraction complete: {len(all_meta)} images")
    
    # Embeddings
    logger.info("Generating embeddings...")
    ecfg = cfg["models"]["embedder"]
    embedder = TextEmbedder(
        model_name=ecfg["name"], device="cpu", batch_size=ecfg["batch_size"],
        normalize=ecfg["normalize"], max_length=ecfg["max_length"]
    )
    
    image_ids = list(all_meta.keys())
    captions = [all_meta[iid]["caption"] for iid in image_ids]
    embeddings = embedder.encode(captions)
    
    np.save(str(Path(embed_dir) / "embeddings.npy"), embeddings)
    with open(Path(embed_dir) / "image_ids.json", "w") as f:
        json.dump(image_ids, f)
    
    logger.info(f"Embeddings: shape={embeddings.shape}")
    
    # FAISS
    logger.info("Building FAISS index...")
    idx = FAISSBuilder(index_type="Flat")
    idx.build(embeddings, image_ids)
    idx.save(faiss_p)
    
    conn.close()
    
    logger.info("=" * 70)
    logger.info("  VLM REINDEX COMPLETE!")
    logger.info("  Search is now VLM-free and lightning fast!")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()

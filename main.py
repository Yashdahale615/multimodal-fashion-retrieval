"""
main.py
Single entry point for the Fashion Retrieval System.

Modes:
  --mode index   Run the offline indexing pipeline
  --mode ui      Launch the Gradio UI
  --mode search  Run a one-shot search from the command line
  --mode download Download all model weights

Examples:
  python main.py --mode download
  python main.py --mode index
  python main.py --mode ui
  python main.py --mode search --query "white shirt in office"
"""

import argparse
import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent))

from utils import get_logger, load_config

logger = get_logger("main")


def main():
    parser = argparse.ArgumentParser(
        description="Multimodal Fashion & Context Retrieval System",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["index", "ui", "search", "download"],
        default="ui",
        help=(
            "index    : Build the offline index (VLM + DINO + FAISS)\n"
            "ui       : Launch the Gradio web interface  [default]\n"
            "search   : One-shot command-line search\n"
            "download : Pre-download all model weights"
        ),
    )
    parser.add_argument(
        "--query",
        type=str,
        default="",
        help="Search query string (used with --mode search)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to config.yaml (default: configs/config.yaml)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to return (used with --mode search)",
    )

    args = parser.parse_args()

    # ── Download ──────────────────────────────────────────────────────────────
    if args.mode == "download":
        from models.download_models import download_all
        download_all(args.config)

    # ── Index ─────────────────────────────────────────────────────────────────
    elif args.mode == "index":
        logger.info("Starting offline indexing pipeline…")
        from indexer.build_index import build_index
        build_index(args.config)

    # ── UI ────────────────────────────────────────────────────────────────────
    elif args.mode == "ui":
        logger.info("Launching Gradio UI…")
        from ui.app import build_ui
        cfg = load_config(args.config)
        ui_cfg = cfg.get("ui", {})
        demo = build_ui()
        demo.launch(
            server_name=ui_cfg.get("host", "0.0.0.0"),
            server_port=ui_cfg.get("port", 7860),
            share=ui_cfg.get("share", False),
            show_error=True,
        )

    # ── Search ────────────────────────────────────────────────────────────────
    elif args.mode == "search":
        if not args.query:
            logger.error("Please provide --query for search mode.")
            sys.exit(1)

        from retriever.retrieve import RetrievalPipeline
        pipeline = RetrievalPipeline(config_path=args.config)
        results = pipeline.search(args.query)

        print(f"\n{'='*60}")
        print(f"Query: {args.query}")
        print(f"{'='*60}")

        for r in results[: args.top_k]:
            print(f"\nRank #{r['rank']}  |  Score: {r.get('final_score', 0):.4f}")
            print(f"  Image  : {r['image_id']}")
            print(f"  Path   : {r['image_path']}")
            meta = r.get("metadata", {})
            print(f"  Upper  : {meta.get('upper_color','')} {meta.get('upper_garment','')}")
            print(f"  Lower  : {meta.get('lower_color','')} {meta.get('lower_garment','')}")
            print(f"  Scene  : {meta.get('scene','')}")
            print(f"  Caption: {r.get('caption','')[:100]}…")

        print(f"\n{'='*60}\n")


if __name__ == "__main__":
    main()

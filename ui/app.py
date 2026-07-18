"""
ui/app.py
Gradio web interface for the Fashion Retrieval System.

Run:
    python ui/app.py
or via main.py with --mode ui
"""

from __future__ import annotations

import os
import sys
import json
from pathlib import Path

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

import gradio as gr
from PIL import Image

from utils import load_config, get_logger
from ui.components import (
    load_result_image, format_score, format_metadata_html,
    build_result_caption, EXAMPLE_QUERIES,
)

logger = get_logger("ui.app")

# ── Global pipeline (lazy-loaded) ─────────────────────────────────────────────
_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from retriever.retrieve import RetrievalPipeline
        _pipeline = RetrievalPipeline()
    return _pipeline


# ── Search function ───────────────────────────────────────────────────────────

def search(query: str, num_results: int = 5):
    """Run the retrieval pipeline and return images + metadata for the UI."""
    if not query or not query.strip():
        return [], "<p>Please enter a search query.</p>", ""

    try:
        pipeline = _get_pipeline()
        results = pipeline.search(query.strip())
        results = results[:num_results]
    except Exception as exc:
        logger.error(f"Search failed: {exc}", exc_info=True)
        return [], f"<p style='color:red;'>Search error: {exc}</p>", ""

    if not results:
        return [], "<p>No results found. Make sure the index is built first.</p>", ""

    # ── Build gallery images ───────────────────────────────────────────────
    gallery_items: list[tuple[Image.Image | str, str]] = []
    for r in results:
        img_path = r.get("image_path", "")
        caption = build_result_caption(r, r["rank"])

        if img_path and Path(img_path).exists():
            gallery_items.append((img_path, caption))
        else:
            # Placeholder
            placeholder = Image.new("RGB", (300, 400), color=(220, 220, 220))
            gallery_items.append((placeholder, f"#{r['rank']} — image not found"))

    # ── Build metadata HTML table ──────────────────────────────────────────
    metadata_html = ""
    for r in results:
        rank = r["rank"]
        meta = r.get("metadata", {})
        scores_line = (
            f"Semantic: {format_score(r.get('semantic_score'))}  |  "
            f"Color: {format_score(r.get('color_score'))}  |  "
            f"VLM: {format_score(r.get('vlm_score'))}  |  "
            f"Final: {format_score(r.get('final_score'))}"
        )
        metadata_html += (
            f"<div style='margin-bottom:16px;border:1px solid #ddd;"
            f"border-radius:8px;padding:12px;'>"
            f"<h4 style='margin:0 0 8px;'>Result #{rank} — {r['image_id']}</h4>"
            f"<p style='font-size:12px;color:#888;margin:0 0 8px;'>{scores_line}</p>"
            + format_metadata_html(meta)
            + "</div>"
        )

    # ── Build JSON debug view ──────────────────────────────────────────────
    debug_json = json.dumps(
        [
            {
                "rank": r["rank"],
                "image_id": r["image_id"],
                "final_score": r.get("final_score"),
                "caption": r.get("caption", "")[:200],
            }
            for r in results
        ],
        indent=2,
    )

    return gallery_items, metadata_html, debug_json


# ── CSS ───────────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
body { font-family: 'Segoe UI', Arial, sans-serif; }
.gradio-container { max-width: 1200px !important; margin: 0 auto; }
#title { text-align: center; margin-bottom: 8px; }
#subtitle { text-align: center; color: #666; margin-bottom: 24px; font-size: 15px; }
#search-btn { background: #2563eb !important; color: white !important; }
.metadata-panel { max-height: 600px; overflow-y: auto; }
.example-btn { font-size: 12px !important; }
"""

# ── Build UI ──────────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    with gr.Blocks(css=CUSTOM_CSS, title="Fashion Retrieval") as demo:

        # ── Header ────────────────────────────────────────────────────────
        gr.HTML("""
            <div id="title">
                <h1>👗 Multimodal Fashion Retrieval</h1>
            </div>
            <div id="subtitle">
                Hybrid semantic search using Qwen2.5-VL · BGE Embeddings · FAISS · Grounding DINO
            </div>
        """)

        # ── Search bar ────────────────────────────────────────────────────
        with gr.Row():
            with gr.Column(scale=5):
                query_input = gr.Textbox(
                    label="Search Query",
                    placeholder="e.g. A person wearing a bright yellow raincoat",
                    lines=1,
                    autofocus=True,
                )
            with gr.Column(scale=1):
                num_results = gr.Slider(
                    minimum=1, maximum=10, value=5, step=1,
                    label="Results"
                )

        with gr.Row():
            search_btn = gr.Button("🔍  Search", variant="primary", elem_id="search-btn")
            clear_btn = gr.Button("✕  Clear")

        # ── Example queries ───────────────────────────────────────────────
        gr.HTML("<p style='margin:8px 0 4px;font-weight:600;color:#444;'>Example Queries:</p>")
        with gr.Row(equal_height=True):
            for eq in EXAMPLE_QUERIES[:5]:
                gr.Button(eq, size="sm", elem_classes="example-btn").click(
                    fn=lambda q=eq: q,
                    outputs=query_input,
                )
        with gr.Row(equal_height=True):
            for eq in EXAMPLE_QUERIES[5:]:
                gr.Button(eq, size="sm", elem_classes="example-btn").click(
                    fn=lambda q=eq: q,
                    outputs=query_input,
                )

        gr.HTML("<hr style='margin:20px 0;'>")

        # ── Results ───────────────────────────────────────────────────────
        with gr.Row():
            with gr.Column(scale=3):
                gr.HTML("<h3>🖼️ Retrieved Images</h3>")
                gallery = gr.Gallery(
                    label="Results",
                    columns=5,
                    rows=1,
                    height=420,
                    object_fit="cover",
                    show_label=False,
                    allow_preview=True,
                )

        with gr.Row():
            with gr.Column(scale=2):
                gr.HTML("<h3>📋 Metadata</h3>")
                metadata_out = gr.HTML(
                    value="<p style='color:#aaa;'>Results will appear here.</p>",
                    elem_classes="metadata-panel",
                )
            with gr.Column(scale=1):
                gr.HTML("<h3>🔧 Debug (JSON)</h3>")
                debug_out = gr.Code(
                    language="json",
                    label="Top results",
                    lines=15,
                )

        # ── How it works ──────────────────────────────────────────────────
        with gr.Accordion("ℹ️ How it works", open=False):
            gr.Markdown("""
### Retrieval Pipeline

| Step | Component | Purpose |
|------|-----------|---------|
| 1 | **Query Parser** (Qwen2.5-VL + Regex) | Parse natural language → structured JSON |
| 2 | **Text Encoder** (BGE-large) | Query caption → dense vector |
| 3 | **FAISS Search** | Top-100 candidates via inner-product ANN |
| 4 | **Metadata Filter** | Re-score with colour, scene, style matching |
| 5 | **VLM Reranker** (Qwen2.5-VL) | Visual relevance scoring → Final Top-5 |

### Why not vanilla CLIP?
CLIP encodes the *whole image* as one vector — it cannot distinguish
`white shirt + black pants` from `black shirt + white pants` because
both images contain the same tokens. This system separates garment
understanding from retrieval, solving the **compositionality problem**.
            """)

        # ── Status ────────────────────────────────────────────────────────
        status_bar = gr.HTML("<div id='status'></div>")

        # ── Event handlers ────────────────────────────────────────────────
        def run_search(q, n):
            imgs, meta_html, dbg = search(q, int(n))
            return imgs, meta_html, dbg

        search_btn.click(
            fn=run_search,
            inputs=[query_input, num_results],
            outputs=[gallery, metadata_out, debug_out],
        )
        query_input.submit(
            fn=run_search,
            inputs=[query_input, num_results],
            outputs=[gallery, metadata_out, debug_out],
        )
        clear_btn.click(
            fn=lambda: ("", [], "<p style='color:#aaa;'>Results cleared.</p>", ""),
            outputs=[query_input, gallery, metadata_out, debug_out],
        )

    return demo


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = load_config("configs/config.yaml")
    ui_cfg = cfg.get("ui", {})

    demo = build_ui()
    demo.launch(
        server_name=ui_cfg.get("host", "0.0.0.0"),
        server_port=ui_cfg.get("port", 7860),
        share=ui_cfg.get("share", False),
        show_error=True,
    )

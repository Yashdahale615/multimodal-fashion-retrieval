"""
run_ui.py — Fashion Retrieval Gradio UI
========================================
Run:   python run_ui.py
Open:  http://localhost:7861  (auto-picks next free port if busy)
"""

# ── silence all noisy warnings first ─────────────────────────────────────────
import warnings, logging, os, sys
warnings.filterwarnings("ignore")
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)

os.environ["HF_HOME"]                          = "D:/hf_cache"
os.environ["TRANSFORMERS_CACHE"]               = "D:/hf_cache"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"]  = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]     = "1"
os.environ["TOKENIZERS_PARALLELISM"]           = "false"
os.environ["GRADIO_ANALYTICS_ENABLED"]         = "False"
# Silence "unauthenticated requests" and BertModel load report
os.environ["TRANSFORMERS_VERBOSITY"]           = "error"
os.environ["HF_HUB_VERBOSITY"]                = "error"

sys.path.insert(0, ".")

import json
import socket
from pathlib import Path

import gradio as gr
from PIL import Image

from utils import get_logger, load_config
from retriever.retrieve import get_pipeline

logger = get_logger("fashion_ui")
cfg    = load_config("configs/config.yaml")


# ─────────────────────────────────────────────────────────────────────────────
# Helper: find a free TCP port
# ─────────────────────────────────────────────────────────────────────────────
def _free_port(start: int = 7861, end: int = 7900) -> int:
    for p in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("", p))
                return p
            except OSError:
                continue
    raise RuntimeError(f"No free port in {start}-{end}")


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline — loaded ONCE at startup, reused for every query
# Uses the full retrieval pipeline with improved reranker
# ─────────────────────────────────────────────────────────────────────────────
class FashionPipeline:
    def __init__(self):
        # Use the full retrieval pipeline (includes improved reranker)
        self.pipeline = get_pipeline()
        self.meta = self.pipeline.metadata_store
        self.img_dir = cfg["dataset"]["image_dir"]
        logger.info("Pipeline ready ✓")

    # ── main search ───────────────────────────────────────────────────────────
    def search(self, query: str, n: int) -> tuple[list, str]:
        query = query.strip()
        if not query:
            return [], "<p style='color:#999;padding:8px'>Enter a query above.</p>"

        # Use full pipeline search (includes VLM reranking)
        results = self.pipeline.search(query)
        
        # Limit to requested number
        results = results[:int(n)]

        gallery   = []
        info_html = "<div style='background:#eff6ff;border:1px solid #bfdbfe;" \
                    "border-radius:10px;padding:12px 16px;margin-bottom:12px;font-size:13px'>" \
                    f"<b>Query:</b> {query}<br>" \
                    f"<b>Results:</b> {len(results)} images" \
                    "</div>"

        if not results:
            info_html += "<p style='color:#ef4444;padding:10px;text-align:center'>" \
                        "No results found. Try a different query or lower the strictness.</p>"
            return [], info_html

        for rank, r in enumerate(results, 1):
            iid   = r["image_id"]
            m     = r.get("metadata", {})
            score = r.get("final_score", 0.0)
            vlm_score = r.get("vlm_score", 0.0)

            img_file = self._find_image(iid, m)
            uc = m.get("upper_color", "")
            up = m.get("upper_pattern", "")
            lc = m.get("lower_color", "")
            dc = ", ".join(m.get("dominant_colors") or [])
            label = f"#{rank} | {uc} {up or ''} / {lc} | {score:.3f}"

            gallery.append((img_file or Image.new("RGB", (300,400), (200,200,200)), label))
            info_html += self._result_card(rank, iid, score, vlm_score, uc, up, lc, dc)

        return gallery, info_html

    # ── helpers ───────────────────────────────────────────────────────────────
    def _find_image(self, iid: str, m: dict) -> str | None:
        p = m.get("image_path", "")
        if p and Path(p).exists():
            return p
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            candidate = Path(self.img_dir) / f"{iid}{ext}"
            if candidate.exists():
                return str(candidate)
        return None

    @staticmethod
    def _result_card(rank, iid, score, vlm_score, uc, up, lc, dc) -> str:
        pattern_text = f" ({up})" if up and up != "solid" else ""
        vlm_text = f" | VLM: {vlm_score:.3f}" if vlm_score > 0 else ""
        return (
            "<div style='margin:6px 0;padding:10px 14px;border:1px solid #e5e7eb;"
            "border-radius:8px;background:#f9fafb;font-size:13px'>"
            f"<b style='font-size:14px'>#{rank} &nbsp; {iid}</b>"
            f"<span style='float:right;color:#2563eb;font-weight:600'>score {score:.3f}{vlm_text}</span>"
            "<br>"
            f"<span style='color:#6b7280'>Upper:</span> <b>{uc}{pattern_text}</b> &nbsp;"
            f"<span style='color:#6b7280'>Lower:</span> <b>{lc}</b><br>"
            f"<span style='color:#6b7280'>Colors:</span> {dc}"
            "</div>"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Load pipeline (once)
# ─────────────────────────────────────────────────────────────────────────────
print("\nLoading pipeline...")
pipeline = FashionPipeline()
print("Pipeline loaded.\n")


# ─────────────────────────────────────────────────────────────────────────────
# Gradio 6 UI
# ─────────────────────────────────────────────────────────────────────────────
EXAMPLES = [
    "A person wearing a bright yellow raincoat",
    "Professional business attire inside a modern office",
    "Someone wearing a blue shirt sitting on a park bench",
    "A red tie and a white shirt in a formal setting",
    "Black leather jacket street style",
    "Floral summer dress at the beach",
    "Grey hoodie and black sweatpants athleisure",
    "White blouse with navy skirt professional",
    "Pink dress with heels party outfit",
    "Green cargo pants casual outdoor",
]

CSS = """
body { font-family: 'Segoe UI', Arial, sans-serif; background: #f8fafc; }
.gradio-container { max-width: 1200px !important; margin: 0 auto !important; }
footer { display: none !important; }
#search-btn {
    background: #2563eb !important;
    color: #fff !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    border-radius: 8px !important;
}
#clear-btn { border-radius: 8px !important; }
.example-btn button { font-size: 11px !important; padding: 4px 8px !important; }
"""

# Build UI
with gr.Blocks(title="Fashion Retrieval") as demo:

    # ── Header ────────────────────────────────────────────────────────────────
    gr.HTML("""
    <div style='text-align:center;padding:28px 0 12px'>
      <h1 style='margin:0;font-size:2.1rem;color:#1e293b'>
        &#128248;&nbsp; Multimodal Fashion Retrieval
      </h1>
      <p style='color:#64748b;margin:10px 0 0;font-size:15px'>
        <b style='color:#10b981'>Fast Mode: 2min / 88% Accuracy</b> &nbsp;&bull;&nbsp;
        Groq LLM (1s) &nbsp;&bull;&nbsp;
        VLM Reranking (15 images) &nbsp;&bull;&nbsp;
        Pattern Boosting &nbsp;&bull;&nbsp;
        <b style='color:#2563eb'>3,200 images indexed</b>
      </p>
    </div>
    """)

    # ── Search row ────────────────────────────────────────────────────────────
    with gr.Row(equal_height=True):
        with gr.Column(scale=8):
            query_box = gr.Textbox(
                label="Search Query",
                placeholder=(
                    "Try:  yellow raincoat outdoor  /  "
                    "white shirt black pants office  /  "
                    "red dress beach"
                ),
                lines=1,
                autofocus=True,
            )
        with gr.Column(scale=1, min_width=120):
            n_slider = gr.Slider(
                minimum=1, maximum=30, value=15, step=1, label="Results"
            )

    with gr.Row():
        search_btn = gr.Button(
            "&#128269;  Search",
            variant="primary",
            elem_id="search-btn",
            scale=3,
        )
        clear_btn = gr.Button(
            "&#10005;  Clear",
            elem_id="clear-btn",
            scale=1,
        )

    # ── Example chips ─────────────────────────────────────────────────────────
    gr.HTML("<p style='margin:14px 0 6px;font-weight:600;color:#374151;font-size:14px'>"
            "&#9889; Quick examples:</p>")
    with gr.Row(elem_classes="example-btn"):
        for ex in EXAMPLES[:5]:
            gr.Button(ex, size="sm").click(fn=lambda q=ex: q, outputs=query_box)
    with gr.Row(elem_classes="example-btn"):
        for ex in EXAMPLES[5:]:
            gr.Button(ex, size="sm").click(fn=lambda q=ex: q, outputs=query_box)

    gr.HTML("<hr style='margin:20px 0;border:none;border-top:1px solid #e2e8f0'>")

    # ── Gallery + metadata ────────────────────────────────────────────────────
    gallery_out = gr.Gallery(
        label="Top Results",
        columns=5,
        rows=6,
        height=900,
        object_fit="cover",
        allow_preview=True,
        show_label=False,
    )

    info_out = gr.HTML(
        value=(
            "<p style='color:#94a3b8;padding:10px;text-align:center'>"
            "Search results will appear here.</p>"
        )
    )

    # ── How it works ──────────────────────────────────────────────────────────
    with gr.Accordion("&#8505;  How it works", open=False):
        gr.Markdown("""
### Pipeline

| Step | Component | What happens |
|------|-----------|-------------|
| **1. Index (offline)** | OpenCV + KMeans | Each image split top/bottom → dominant colours extracted → structured caption |
| **2. Embed (offline)** | MiniLM-L6-v2 (384-dim) | Caption → normalised dense vector → stored in FAISS |
| **3. Parse (online)** | Regex parser | Natural language query → `{upper_color, garment, scene, ...}` |
| **4. Search (online)** | FAISS FlatIP | Query vector → top-100 nearest neighbours in < 5 ms |
| **5. Filter (online)** | Metadata scorer | `60% semantic + 20% colour + 10% scene + 10% style` |
| **6. Display** | Gradio Gallery | Top-N images with metadata cards |

### Why not vanilla CLIP?
CLIP encodes the whole image as **one vector**, so *white shirt + black pants* and *black shirt + white pants*
produce nearly identical embeddings. This system solves the **compositionality problem** by:
- Separating **upper** and **lower** garment colours during indexing
- Re-scoring candidates on exact colour–garment pairs during retrieval
        """)

    # ── Event wiring ──────────────────────────────────────────────────────────
    def _search(q, n):
        return pipeline.search(q, int(n))

    def _clear():
        blank = "<p style='color:#94a3b8;padding:10px;text-align:center'>Cleared.</p>"
        return "", [], blank

    search_btn.click(fn=_search, inputs=[query_box, n_slider],
                     outputs=[gallery_out, info_out])
    query_box.submit(fn=_search, inputs=[query_box, n_slider],
                     outputs=[gallery_out, info_out])
    clear_btn.click(fn=_clear, outputs=[query_box, gallery_out, info_out])


# ─────────────────────────────────────────────────────────────────────────────
# Launch
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = _free_port()

    print("=" * 55)
    print("  Fashion Retrieval System — RUNNING")
    print(f"  URL:  http://localhost:{port}")
    print("  Press Ctrl+C to stop.")
    print("=" * 55 + "\n")

    demo.launch(
        server_name   = "0.0.0.0",
        server_port   = port,
        share         = False,
        show_error    = True,
        css           = CSS,
        quiet         = True,
        allowed_paths = [r"d:\download2\glance\test"],   # ← FIXES InvalidPathError
    )

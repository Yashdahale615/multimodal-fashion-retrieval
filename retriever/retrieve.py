"""
retriever/retrieve.py
Online retrieval pipeline orchestrator.
Ties together: QueryParser → TextEncoder → FAISS → MetadataFilter → Reranker
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from utils import get_logger, load_config, load_prompts, safe_json_load, Timer
from indexer.embedder import TextEmbedder
from indexer.faiss_builder import FAISSBuilder
from retriever.query_parser import QueryParser
from retriever.online_query_parser import OnlineLLMQueryParser
from retriever.text_encoder import QueryEncoder
from retriever.search import SemanticSearch
from retriever.metadata_filter import MetadataFilter
from retriever.reranker import VLMReranker
from retriever.improved_reranker import ImprovedReranker

logger = get_logger("retriever.retrieve")


class RetrievalPipeline:
    """
    Full online retrieval pipeline (lazy-loaded at first query).

    Usage:
        pipeline = RetrievalPipeline()
        results = pipeline.search("white shirt in an office")
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config_path = config_path
        self._loaded = False

        # Components (set during _load)
        self.cfg: dict = {}
        self.prompts: dict = {}
        self.metadata_store: dict[str, dict] = {}
        self.query_parser: QueryParser | None = None
        self.query_encoder: QueryEncoder | None = None
        self.semantic_search: SemanticSearch | None = None
        self.metadata_filter: MetadataFilter | None = None
        self.reranker: VLMReranker | None = None

    # ── Loading ───────────────────────────────────────────────────────────────

    def _load(self):
        if self._loaded:
            return

        logger.info("Initialising retrieval pipeline…")
        self.cfg = load_config(self.config_path)
        self.prompts = load_prompts()
        rcfg = self.cfg["retriever"]

        # 1. Metadata store
        json_path = self.cfg["database"]["metadata_json_path"]
        if Path(json_path).exists():
            with open(json_path, "r", encoding="utf-8") as fh:
                self.metadata_store = json.load(fh)
            logger.info(f"Metadata loaded: {len(self.metadata_store)} records.")
        else:
            logger.error(
                f"Metadata not found at '{json_path}'. "
                "Run build_index.py first."
            )

        # 2. Embedder
        ecfg = self.cfg["models"]["embedder"]
        embedder = TextEmbedder(
            model_name=ecfg["name"],
            device=ecfg["device"],
            batch_size=ecfg["batch_size"],
            normalize=ecfg["normalize"],
            max_length=ecfg["max_length"],
        )

        # 3. FAISS
        faiss_path = self.cfg["database"]["faiss_index_path"]
        faiss_builder = FAISSBuilder(
            index_type=self.cfg["database"]["faiss_index_type"],
            nprobe=self.cfg["database"]["faiss_nprobe"],
        )
        if Path(faiss_path).exists():
            faiss_builder.load(faiss_path)
        else:
            logger.error(f"FAISS index not found at '{faiss_path}'.")

        # 4. VLM (ALWAYS load for reranking, even if not used for query parsing)
        vlm = None
        if rcfg["rerank_enabled"]:
            try:
                from indexer.vlm_parser import VLMParser
                vcfg = self.cfg["models"]["vlm"]
                logger.info(f"Loading VLM for image reranking: {vcfg['name']}")
                vlm = VLMParser(
                    model_name=vcfg["name"],
                    device=vcfg["device"],
                    torch_dtype=vcfg["torch_dtype"],
                    max_new_tokens=vcfg["max_new_tokens"],
                    prompt=self.prompts["image_understanding"],
                )
                # Force load the model
                vlm._ensure_loaded()
                logger.info("VLM loaded successfully for reranking")
            except Exception as exc:
                logger.error(f"Failed to load VLM for reranking: {exc}")
                import traceback
                traceback.print_exc()
                rcfg["rerank_enabled"] = False

        # 5. Wire up components - Choose query parser based on config
        query_parser_mode = rcfg.get("query_parser", "regex")
        
        if query_parser_mode == "online":
            # Use fast online LLM API
            self.query_parser = OnlineLLMQueryParser(
                provider=rcfg.get("online_llm_provider", "groq"),
                model=rcfg.get("online_llm_model"),
            )
            logger.info(f"Using online LLM query parser: {rcfg.get('online_llm_provider', 'groq')}")
        elif query_parser_mode == "vlm":
            # Use local VLM (slow on CPU)
            self.query_parser = QueryParser(
                vlm_parser=vlm,
                query_prompt=self.prompts.get("query_parsing", ""),
                use_vlm=True,
            )
            logger.info("Using local VLM query parser")
        else:
            # Use fast regex parser (default)
            self.query_parser = QueryParser(
                vlm_parser=None,
                query_prompt=self.prompts.get("query_parsing", ""),
                use_vlm=False,
            )
            logger.info("Using regex query parser")
        self.query_encoder = QueryEncoder(embedder)
        self.semantic_search = SemanticSearch(faiss_builder, top_k=rcfg["top_k_faiss"])
        self.metadata_filter = MetadataFilter(
            metadata_store=self.metadata_store,
            top_k=rcfg["top_k_filter"],
            weights=rcfg["score_weights"],
        )
        # Use improved reranker with hallucination prevention
        self.reranker = ImprovedReranker(
            vlm_parser=vlm,
            rerank_prompt=self.prompts.get("reranking", ""),
            top_k=rcfg["top_k_rerank"],
            image_dir=self.cfg["dataset"]["image_dir"],
            enabled=rcfg["rerank_enabled"],
            min_relevance_threshold=rcfg.get("min_relevance_threshold", 0.35),
        )

        self._loaded = True
        logger.info("Retrieval pipeline ready.")

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, query: str) -> list[dict[str, Any]]:
        """
        End-to-end search for a natural language query.

        Steps:
          1. Parse query → structured dict (online LLM / local VLM / regex)
          2. Build query caption → embedding
          3. FAISS top-100 search
          4. Metadata filter → top-6
          5. VLM reranker → top-5

        Returns
        -------
        List of result dicts, each containing:
          - image_id      : str
          - image_path    : str  (full path to the image)
          - final_score   : float
          - metadata      : dict  (full structured metadata)
          - caption       : str   (indexed caption)
        """
        self._load()

        with Timer() as t:
            # Step 1 – Query parsing (online LLM if configured)
            if isinstance(self.query_parser, OnlineLLMQueryParser):
                query_meta = self.query_parser.parse(
                    query, 
                    self.prompts.get("query_parsing", "")
                )
            else:
                query_meta = self.query_parser.parse(query)
            
            logger.info(f"Parsed query: {query_meta}")

            # Step 2 – Query embedding
            query_vec = self.query_encoder.encode_query(query_meta)

            # Step 3 – FAISS search
            candidates = self.semantic_search.search(query_vec)

            # Step 4 – Metadata filter
            filtered = self.metadata_filter.filter_and_score(query_meta, candidates)

            # Step 5 – VLM reranker (now passes query_meta for better filtering)
            final_results = self.reranker.rerank(query, filtered, query_meta)

        logger.info(f"Search completed in {t}. Returning {len(final_results)} results.")

        # Build clean output dicts
        output = []
        for r in final_results:
            meta = r.get("metadata", {})
            image_id = r["image_id"]

            # Resolve image path
            img_path = meta.get("image_path", "")
            if not img_path or not Path(img_path).exists():
                img_dir = self.cfg["dataset"]["image_dir"]
                for ext in [".jpg", ".jpeg", ".png", ".webp"]:
                    candidate = Path(img_dir) / f"{image_id}{ext}"
                    if candidate.exists():
                        img_path = str(candidate)
                        break

            output.append(
                {
                    "image_id": image_id,
                    "image_path": img_path,
                    "final_score": r.get("final_score", r.get("combined_score", 0)),
                    "vlm_score": r.get("vlm_score"),
                    "semantic_score": r.get("score"),
                    "color_score": r.get("color_score"),
                    "metadata": meta,
                    "caption": meta.get("caption", ""),
                    "rank": len(output) + 1,
                }
            )

        return output


# ── Convenience function ──────────────────────────────────────────────────────

_pipeline: RetrievalPipeline | None = None


def get_pipeline(config_path: str = "configs/config.yaml") -> RetrievalPipeline:
    """Return (or create) the global RetrievalPipeline singleton."""
    global _pipeline
    if _pipeline is None:
        _pipeline = RetrievalPipeline(config_path)
    return _pipeline

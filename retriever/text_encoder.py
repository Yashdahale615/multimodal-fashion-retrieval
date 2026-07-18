"""
retriever/text_encoder.py
Thin wrapper around the embedder for online query encoding.
Reuses the same TextEmbedder so the index and query live in the same space.
"""

from __future__ import annotations

import numpy as np

from indexer.embedder import TextEmbedder
from indexer.caption_builder import CaptionBuilder
from utils import get_logger

logger = get_logger("retriever.text_encoder")


class QueryEncoder:
    """
    Encode a structured query dict into a FAISS-compatible embedding.

    Parameters
    ----------
    embedder : A loaded (or lazy-loading) TextEmbedder instance.
    """

    def __init__(self, embedder: TextEmbedder):
        self.embedder = embedder

    def encode_query(self, query_meta: dict) -> np.ndarray:
        """
        Convert a structured query dict → caption → embedding.
        Returns shape (D,) float32 array.
        """
        caption = CaptionBuilder.build_query_caption(query_meta)
        logger.debug(f"Query caption: {caption}")
        vec = self.embedder.encode_single(caption)
        return vec

    def encode_raw_text(self, text: str) -> np.ndarray:
        """Directly encode a raw text string (bypasses caption builder)."""
        return self.embedder.encode_single(text)

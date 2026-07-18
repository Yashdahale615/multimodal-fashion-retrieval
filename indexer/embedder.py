"""
indexer/embedder.py
Generate dense text embeddings using BGE-large-en-v1.5 (or any MTEB model).
"""

from __future__ import annotations

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from utils import get_logger

logger = get_logger("indexer.embedder")


class TextEmbedder:
    """
    Wraps sentence-transformers to produce L2-normalised embeddings.

    Parameters
    ----------
    model_name : HuggingFace model id, e.g. 'BAAI/bge-large-en-v1.5'.
    device     : 'cuda', 'cpu', or 'auto'.
    batch_size : Encoding batch size.
    normalize  : Whether to L2-normalise output vectors.
    max_length : Truncation length in tokens.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en-v1.5",
        device: str = "auto",
        batch_size: int = 64,
        normalize: bool = True,
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.device = self._resolve_device(device)
        self.batch_size = batch_size
        self.normalize = normalize
        self.max_length = max_length
        self._model: SentenceTransformer | None = None

    # ── Lazy loading ──────────────────────────────────────────────────────────

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import os
        cache_dir = os.environ.get('HF_HOME', None)
        logger.info(f"Loading embedder: {self.model_name} on {self.device}")
        self._model = SentenceTransformer(
            self.model_name,
            device=self.device,
            cache_folder=cache_dir,
        )
        self._model.max_seq_length = self.max_length
        logger.info(
            f"Embedder loaded. Dimension = {self._model.get_sentence_embedding_dimension()}"
        )

    # ── Public API ────────────────────────────────────────────────────────────

    @property
    def dimension(self) -> int:
        self._ensure_loaded()
        return self._model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        """
        Encode a list of strings into a (N, D) float32 numpy array.
        Vectors are L2-normalised when self.normalize is True.
        """
        self._ensure_loaded()

        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        # BGE models benefit from a prefix for retrieval tasks
        prefix = "Represent this sentence for searching relevant passages: "
        if "bge" in self.model_name.lower():
            texts = [prefix + t for t in texts]

        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 100,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single string; returns shape (D,) float32 vector."""
        result = self.encode([text])
        return result[0]

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def unload(self):
        if self._model is not None:
            del self._model
            self._model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

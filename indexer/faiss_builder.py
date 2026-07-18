"""
indexer/faiss_builder.py
Build, persist, and load an index for fast nearest-neighbour search.

Uses FAISS when available; falls back to a pure-numpy brute-force index
(cosine similarity via dot product on L2-normalised vectors) so the pipeline
runs even when faiss-cpu is compiled against a different numpy ABI.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from utils import get_logger

logger = get_logger("indexer.faiss_builder")


# ── Pure-numpy fallback index ─────────────────────────────────────────────────

class _NumpyIndex:
    """Brute-force inner-product index backed by numpy."""

    def __init__(self):
        self._vectors: np.ndarray | None = None     # (N, D) float32
        self.ntotal: int = 0

    def add(self, vectors: np.ndarray) -> None:
        vectors = vectors.astype(np.float32)
        if self._vectors is None:
            self._vectors = vectors
        else:
            self._vectors = np.concatenate([self._vectors, vectors], axis=0)
        self.ntotal = len(self._vectors)

    def search(self, query: np.ndarray, k: int):
        """Return (scores, indices) like FAISS does."""
        q = query.astype(np.float32).reshape(1, -1)          # (1, D)
        scores = (self._vectors @ q.T).reshape(-1)           # (N,)
        k = min(k, self.ntotal)
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        top_scores = scores[top_idx]
        # Return same shape as faiss: (1, k)
        return top_scores.reshape(1, -1), top_idx.reshape(1, -1)


def _try_faiss():
    """Return faiss module or None if import fails."""
    try:
        import faiss as _f
        # Quick sanity check — faiss compiled against wrong numpy raises here
        _f.IndexFlatIP(4)
        return _f
    except Exception:
        return None


# ── FAISSBuilder ─────────────────────────────────────────────────────────────

class FAISSBuilder:
    """
    Manages a vector index alongside an ordered list of image IDs.

    Tries to use FAISS; silently falls back to the numpy brute-force index
    if FAISS is unavailable or ABI-incompatible.

    Parameters
    ----------
    index_type : 'Flat' | 'IVFFlat' | 'HNSW'  (only Flat used in fallback)
    nlist      : IVF cluster count (FAISS only)
    nprobe     : IVF probe count   (FAISS only)
    """

    def __init__(self, index_type: str = "Flat", nlist: int = 100, nprobe: int = 10):
        self.index_type = index_type
        self.nlist = nlist
        self.nprobe = nprobe
        self._faiss = _try_faiss()
        self._index = None
        self._image_ids: list[str] = []

        if self._faiss is None:
            logger.warning(
                "faiss-cpu not importable (ABI mismatch with numpy 2.x). "
                "Using pure-numpy brute-force index — correct results, slower at scale."
            )
        else:
            logger.info("FAISS backend available.")

    # ── Building ──────────────────────────────────────────────────────────────

    def build(self, embeddings: np.ndarray, image_ids: list[str]) -> None:
        assert len(embeddings) == len(image_ids)
        embeddings = embeddings.astype(np.float32)
        dim = embeddings.shape[1]
        self._image_ids = list(image_ids)

        if self._faiss:
            faiss = self._faiss
            if self.index_type == "Flat":
                self._index = faiss.IndexFlatIP(dim)
            elif self.index_type == "IVFFlat":
                q = faiss.IndexFlatIP(dim)
                self._index = faiss.IndexIVFFlat(q, dim, min(self.nlist, len(image_ids) // 4))
                self._index.train(embeddings)
                self._index.nprobe = self.nprobe
            elif self.index_type == "HNSW":
                self._index = faiss.IndexHNSWFlat(dim, 32)
            else:
                self._index = faiss.IndexFlatIP(dim)
            self._index.add(embeddings)
            logger.info(f"FAISS index built: {self._index.ntotal} vectors, dim={dim}")
        else:
            self._index = _NumpyIndex()
            self._index.add(embeddings)
            logger.info(f"Numpy index built: {self._index.ntotal} vectors, dim={dim}")

    def add(self, embeddings: np.ndarray, image_ids: list[str]) -> None:
        self._index.add(embeddings.astype(np.float32))
        self._image_ids.extend(image_ids)

    # ── Searching ─────────────────────────────────────────────────────────────

    def search(self, query_vector: np.ndarray, top_k: int = 100) -> list[dict]:
        assert self._index is not None, "Call build() or load() first."
        qv = query_vector.reshape(1, -1).astype(np.float32)
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(qv, k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if int(idx) < 0:
                continue
            results.append({
                "image_id": self._image_ids[int(idx)],
                "score": float(score),
                "rank": rank + 1,
            })
        return results

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, index_path: str) -> None:
        index_path = Path(index_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)

        ids_path = index_path.with_suffix(".ids.json")
        with open(ids_path, "w", encoding="utf-8") as fh:
            json.dump(self._image_ids, fh)

        if self._faiss and hasattr(self._index, 'ntotal'):
            self._faiss.write_index(self._index, str(index_path))
            logger.info(f"FAISS index saved → {index_path}")
        else:
            # Save numpy vectors
            npy_path = index_path.with_suffix(".npy")
            np.save(str(npy_path), self._index._vectors)
            logger.info(f"Numpy index saved → {npy_path}")

    def load(self, index_path: str) -> None:
        index_path = Path(index_path)
        ids_path = index_path.with_suffix(".ids.json")
        with open(ids_path, "r", encoding="utf-8") as fh:
            self._image_ids = json.load(fh)

        npy_path = index_path.with_suffix(".npy")

        if self._faiss and index_path.exists():
            self._index = self._faiss.read_index(str(index_path))
            if hasattr(self._index, 'nprobe'):
                self._index.nprobe = self.nprobe
            logger.info(f"FAISS index loaded ← {index_path} ({self._index.ntotal} vectors)")
        elif npy_path.exists():
            self._index = _NumpyIndex()
            self._index.add(np.load(str(npy_path)))
            logger.info(f"Numpy index loaded ← {npy_path} ({self._index.ntotal} vectors)")
        else:
            raise FileNotFoundError(f"No index file found at {index_path} or {npy_path}")

    @property
    def size(self) -> int:
        return self._index.ntotal if self._index else 0

    @property
    def image_ids(self) -> list[str]:
        return list(self._image_ids)

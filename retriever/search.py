"""
retriever/search.py
FAISS-based semantic search for the online retrieval pipeline.
"""

from __future__ import annotations

import numpy as np

from indexer.faiss_builder import FAISSBuilder
from utils import get_logger

logger = get_logger("retriever.search")


class SemanticSearch:
    """
    Wraps FAISSBuilder for query-time nearest-neighbour retrieval.

    Parameters
    ----------
    faiss_builder : A loaded FAISSBuilder instance.
    top_k         : Number of candidates to retrieve from FAISS.
    """

    def __init__(self, faiss_builder: FAISSBuilder, top_k: int = 100):
        self.faiss_builder = faiss_builder
        self.top_k = top_k

    def search(self, query_vector: np.ndarray) -> list[dict]:
        """
        Retrieve top-k candidates.

        Returns
        -------
        List of dicts: {image_id, score, rank}
        Sorted by score descending.
        """
        results = self.faiss_builder.search(query_vector, top_k=self.top_k)
        logger.debug(f"FAISS returned {len(results)} candidates.")
        return results

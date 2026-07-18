"""
retriever/reranker.py
VLM-based reranker: scores each candidate image against the query
using Qwen2.5-VL to produce a final relevance ranking.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from utils import get_logger

logger = get_logger("retriever.reranker")


class VLMReranker:
    """
    Re-rank the top-K candidates using the VLM as a visual judge.

    Parameters
    ----------
    vlm_parser      : VLMParser instance (lazy-loaded).
    rerank_prompt   : Reranking prompt template (with {query} placeholder).
    top_k           : Number of final results to return.
    image_dir       : Root directory where images are stored.
    enabled         : If False, return candidates as-is.
    """

    def __init__(
        self,
        vlm_parser=None,
        rerank_prompt: str = "",
        top_k: int = 5,
        image_dir: str = "",
        enabled: bool = True,
    ):
        self.vlm_parser = vlm_parser
        self.rerank_prompt = rerank_prompt
        self.top_k = top_k
        self.image_dir = image_dir
        self.enabled = enabled and vlm_parser is not None

    def rerank(
        self,
        query: str,
        candidates: list[dict],
    ) -> list[dict]:
        """
        Re-rank candidates using VLM scoring.

        Parameters
        ----------
        query      : Original user query string.
        candidates : List from MetadataFilter, each with 'image_id' and 'metadata'.

        Returns
        -------
        Top-k re-ranked results.
        """
        if not self.enabled or not candidates:
            logger.info("Reranker disabled or no candidates — returning as-is.")
            return candidates[: self.top_k]

        logger.info(f"Reranking {len(candidates)} candidates with VLM…")
        reranked = []

        for cand in candidates:
            image_id = cand["image_id"]
            image_path = self._find_image(cand)

            if image_path is None:
                vlm_score = 0.5
            else:
                try:
                    img = Image.open(image_path).convert("RGB")
                    vlm_score = self.vlm_parser.score_image_query(
                        img, query, self.rerank_prompt
                    )
                except Exception as exc:
                    logger.warning(f"VLM scoring failed for {image_id}: {exc}")
                    vlm_score = 0.5

            # Blend VLM score with metadata filter score
            combined_score = cand.get("combined_score", 0.5)
            final_score = 0.6 * vlm_score + 0.4 * combined_score

            reranked.append({
                **cand,
                "vlm_score": vlm_score,
                "final_score": final_score,
            })

        reranked.sort(key=lambda x: x["final_score"], reverse=True)
        top_results = reranked[: self.top_k]

        logger.info(
            "Top reranked results: "
            + ", ".join(
                f"{r['image_id']}({r['final_score']:.3f})" for r in top_results
            )
        )
        return top_results

    def _find_image(self, cand: dict) -> Path | None:
        """Locate the image file from metadata or image_dir."""
        meta = cand.get("metadata", {})

        # Try stored path first
        stored_path = meta.get("image_path", "")
        if stored_path and Path(stored_path).exists():
            return Path(stored_path)

        # Search in image_dir
        if self.image_dir:
            image_id = cand["image_id"]
            for ext in [".jpg", ".jpeg", ".png", ".webp"]:
                candidate = Path(self.image_dir) / f"{image_id}{ext}"
                if candidate.exists():
                    return candidate

        return None

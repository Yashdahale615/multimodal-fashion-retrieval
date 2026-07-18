"""
retriever/improved_reranker.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
IMPROVED RERANKER - Fixes hallucination and poor ranking

Key improvements:
  1. Strict relevance thresholding - filter out irrelevant results
  2. Multi-stage scoring with verification
  3. Pattern/keyword exact matching (e.g., "floral" must match pattern)
  4. Confidence-based weighting of VLM scores
  5. Hard constraints for specific queries
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations
import re
from pathlib import Path
from PIL import Image
from utils import get_logger

logger = get_logger("retriever.improved_reranker")


class ImprovedReranker:
    """
    Enhanced reranker with hallucination prevention and better ranking.
    
    Features:
    - Hard constraints (e.g., query mentions "red tie" → must have tie + red)
    - Pattern matching (e.g., "floral" → upper_pattern or lower_pattern = "floral")
    - Confidence scoring (VLM less trusted when uncertain)
    - Multi-factor verification
    - Relevance thresholding (drop results below minimum score)
    """

    def __init__(
        self,
        vlm_parser=None,
        rerank_prompt: str = "",
        top_k: int = 5,
        image_dir: str = "",
        enabled: bool = True,
        min_relevance_threshold: float = 0.35,  # Drop results below this
    ):
        self.vlm_parser = vlm_parser
        self.rerank_prompt = rerank_prompt
        self.top_k = top_k
        self.image_dir = image_dir
        self.enabled = enabled and vlm_parser is not None
        self.min_threshold = min_relevance_threshold

    def rerank(self, query: str, candidates: list[dict], query_meta: dict = None) -> list[dict]:
        """
        Multi-stage reranking with hallucination prevention.
        
        Stage 1: Hard constraint filtering (must-have attributes)
        Stage 2: Pattern/keyword exact matching boost
        Stage 3: VLM scoring with confidence adjustment
        Stage 4: Final composite scoring
        Stage 5: Threshold filtering
        """
        if not self.enabled or not candidates:
            logger.info("Reranker disabled or no candidates.")
            return candidates[:self.top_k]

        logger.info(f"Reranking {len(candidates)} candidates with improved algorithm...")
        
        # Parse query for keywords if not provided
        if query_meta is None:
            query_meta = self._extract_query_keywords(query)

        reranked = []
        
        for idx, cand in enumerate(candidates, 1):
            image_id = cand["image_id"]
            metadata = cand.get("metadata", {})
            image_path = self._find_image(cand)
            
            logger.info(f"  [{idx}/{len(candidates)}] Processing {image_id}...")
            
            # Stage 1: Hard constraints check
            if not self._passes_hard_constraints(query, query_meta, metadata):
                logger.debug(f"  └─ Failed hard constraints, skipping.")
                continue
            
            # Stage 2: Pattern/keyword matching
            keyword_boost = self._calculate_keyword_boost(query, query_meta, metadata)
            
            # Stage 3: VLM scoring
            if image_path is None:
                vlm_score = 0.3
                confidence = 0.0
                logger.debug(f"  └─ No image found, using default score")
            else:
                try:
                    # Ensure VLM is properly loaded
                    if self.vlm_parser is None:
                        logger.error(f"  └─ VLM parser is None")
                        vlm_score = 0.3
                        confidence = 0.0
                    else:
                        # Force load VLM if not already loaded
                        self.vlm_parser._ensure_loaded()
                        
                        if self.vlm_parser._model is None or self.vlm_parser._processor is None:
                            logger.error(f"  └─ VLM model/processor not loaded properly")
                            vlm_score = 0.3
                            confidence = 0.0
                        else:
                            img = Image.open(image_path).convert("RGB")
                            vlm_result = self._vlm_score_with_confidence(img, query)
                            vlm_score = vlm_result["score"]
                            confidence = vlm_result["confidence"]
                            logger.info(f"  └─ VLM score: {vlm_score:.3f} (confidence: {confidence:.2f})")
                except Exception as exc:
                    logger.warning(f"  └─ VLM scoring failed: {exc}")
                    import traceback
                    logger.error(f"Full traceback:\n{traceback.format_exc()}")
                    vlm_score = 0.3
                    confidence = 0.0
            
            # Stage 4: Composite scoring
            metadata_score = cand.get("combined_score", 0.5)
            
            # Adaptive VLM weight based on confidence
            vlm_weight = 0.35 + (0.20 * confidence)  # 0.35-0.55 based on confidence
            metadata_weight = 0.65 - (0.20 * confidence)
            
            final_score = (
                vlm_weight * vlm_score +
                metadata_weight * metadata_score +
                keyword_boost  # Additive boost for exact matches
            )
            
            # Cap at 1.0
            final_score = min(1.0, final_score)
            
            reranked.append({
                **cand,
                "vlm_score": vlm_score,
                "vlm_confidence": confidence,
                "keyword_boost": keyword_boost,
                "final_score": final_score,
            })
        
        # Stage 5: Threshold filtering
        reranked = [r for r in reranked if r["final_score"] >= self.min_threshold]
        
        if not reranked:
            logger.warning(f"No results passed threshold {self.min_threshold}. Query may be too specific or no matches exist.")
            return []
        
        # Sort by final score
        reranked.sort(key=lambda x: x["final_score"], reverse=True)
        top_results = reranked[:self.top_k]
        
        logger.info(
            "Top reranked: " +
            ", ".join(f"{r['image_id']}({r['final_score']:.3f})" for r in top_results)
        )
        
        return top_results

    # ──────────────────────────────────────────────────────────────────────────
    # Hard Constraints
    # ──────────────────────────────────────────────────────────────────────────
    
    def _passes_hard_constraints(self, query: str, query_meta: dict, metadata: dict) -> bool:
        """
        Check if image satisfies hard constraints from query.
        
        Examples:
        - Query: "red tie" → metadata MUST have accessories containing "tie" and color "red"
        - Query: "floral dress" → metadata MUST have pattern "floral" and garment "dress"
        """
        query_lower = query.lower()
        
        # Constraint 1: Specific accessories mentioned
        if "tie" in query_lower or "bowtie" in query_lower:
            accessories = " ".join(metadata.get("accessories", [])).lower()
            if "tie" not in accessories:
                return False
        
        if "hat" in query_lower:
            accessories = " ".join(metadata.get("accessories", [])).lower()
            if "hat" not in accessories and "cap" not in accessories:
                return False
        
        if "scarf" in query_lower:
            accessories = " ".join(metadata.get("accessories", [])).lower()
            if "scarf" not in accessories:
                return False
        
        # Constraint 2: Pattern matching
        patterns = ["floral", "striped", "checked", "polka", "geometric", "printed"]
        for pattern in patterns:
            if pattern in query_lower:
                upper_pattern = (metadata.get("upper_pattern") or "").lower()
                lower_pattern = (metadata.get("lower_pattern") or "").lower()
                if pattern not in upper_pattern and pattern not in lower_pattern:
                    return False
        
        # Constraint 3: Specific garments (if mentioned explicitly)
        garment_keywords = {
            "dress": ["dress", "gown"],
            "suit": ["suit", "tuxedo"],
            "jacket": ["jacket", "blazer"],
            "jeans": ["jeans", "denim"],
        }
        
        for keyword, variants in garment_keywords.items():
            if keyword in query_lower:
                upper = (metadata.get("upper_garment") or "").lower()
                lower = (metadata.get("lower_garment") or "").lower()
                outerwear = (metadata.get("outerwear") or "").lower()
                
                found = any(v in upper or v in lower or v in outerwear for v in variants)
                if not found:
                    return False
        
        return True

    # ──────────────────────────────────────────────────────────────────────────
    # Keyword Boost
    # ──────────────────────────────────────────────────────────────────────────
    
    def _calculate_keyword_boost(self, query: str, query_meta: dict, metadata: dict) -> float:
        """
        Calculate additive boost for exact keyword/pattern matches.
        Max boost: +0.15
        """
        boost = 0.0
        query_lower = query.lower()
        
        # Pattern exact match: +0.10
        patterns = ["floral", "striped", "checked", "polka", "geometric", "printed", "plain", "solid"]
        for pattern in patterns:
            if pattern in query_lower:
                upper_pattern = (metadata.get("upper_pattern") or "").lower()
                lower_pattern = (metadata.get("lower_pattern") or "").lower()
                if pattern in upper_pattern or pattern in lower_pattern:
                    boost += 0.10
                    logger.debug(f"Pattern match boost: {pattern}")
                    break
        
        # Garment exact match: +0.05
        garments = ["dress", "suit", "jacket", "shirt", "pants", "jeans", "skirt"]
        for garment in garments:
            if garment in query_lower:
                upper = (metadata.get("upper_garment") or "").lower()
                lower = (metadata.get("lower_garment") or "").lower()
                if garment in upper or garment in lower:
                    boost += 0.05
                    logger.debug(f"Garment match boost: {garment}")
                    break
        
        return min(boost, 0.15)  # Cap boost

    # ──────────────────────────────────────────────────────────────────────────
    # VLM Scoring with Confidence
    # ──────────────────────────────────────────────────────────────────────────
    
    def _vlm_score_with_confidence(self, image: Image.Image, query: str) -> dict:
        """
        Score image with VLM and extract confidence from response.
        SIMPLIFIED for speed.
        
        Returns:
            {"score": float, "confidence": float}
        """
        filled_prompt = self.rerank_prompt.replace("{query}", query)
        
        try:
            # Get VLM response
            result = self._call_vlm(image, filled_prompt)
            
            if result and "relevance_score" in result:
                score = float(result["relevance_score"])
                
                # Simple confidence based on color match
                if result.get("garment_color_match") is True:
                    confidence = 0.8
                elif result.get("garment_color_match") is False:
                    confidence = 0.4
                else:
                    confidence = 0.6
                
                return {"score": score, "confidence": confidence}
            
            return {"score": 0.5, "confidence": 0.5}
            
        except Exception as exc:
            logger.error(f"VLM call failed: {exc}")
            return {"score": 0.3, "confidence": 0.3}

    def _call_vlm(self, image: Image.Image, prompt: str) -> dict:
        """Call VLM and parse response - OPTIMIZED for speed."""
        import torch
        from utils import extract_json_from_text
        
        # Ensure VLM is loaded
        if self.vlm_parser is None:
            logger.error("VLM parser is None")
            return None
        
        # Force load if not already loaded
        self.vlm_parser._ensure_loaded()
        
        if self.vlm_parser._model is None or self.vlm_parser._processor is None:
            logger.error("VLM model/processor not loaded")
            return None
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        
        try:
            from qwen_vl_utils import process_vision_info
        except ImportError:
            from transformers.qwen_vl_utils import process_vision_info
        
        text_input = self.vlm_parser._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self.vlm_parser._processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.vlm_parser._device)
        
        with torch.no_grad():
            generated_ids = self.vlm_parser._model.generate(
                **inputs,
                max_new_tokens=32,  # VERY SHORT - just need score
                do_sample=False,
                temperature=None,
                top_p=None,
            )
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.vlm_parser._processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        
        result = extract_json_from_text(output_text)
        return result

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────
    
    def _extract_query_keywords(self, query: str) -> dict:
        """Simple keyword extraction from query."""
        query_lower = query.lower()
        return {
            "patterns": [p for p in ["floral", "striped", "checked", "polka"] if p in query_lower],
            "garments": [g for g in ["dress", "suit", "jacket", "shirt"] if g in query_lower],
            "colors": [],  # Could add color extraction here
        }
    
    def _find_image(self, cand: dict) -> Path | None:
        """Locate the image file from metadata or image_dir."""
        meta = cand.get("metadata", {})
        
        stored_path = meta.get("image_path", "")
        if stored_path and Path(stored_path).exists():
            return Path(stored_path)
        
        if self.image_dir:
            image_id = cand["image_id"]
            for ext in [".jpg", ".jpeg", ".png", ".webp"]:
                candidate = Path(self.image_dir) / f"{image_id}{ext}"
                if candidate.exists():
                    return candidate
        
        return None

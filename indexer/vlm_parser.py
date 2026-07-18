"""
indexer/vlm_parser.py
Use Qwen2.5-VL to extract structured fashion metadata from images.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from utils import get_logger, extract_json_from_text

logger = get_logger("indexer.vlm_parser")

# Default empty metadata returned on parse failure
_EMPTY_META: dict[str, Any] = {
    "upper_garment": None,
    "upper_color": None,
    "upper_pattern": None,
    "lower_garment": None,
    "lower_color": None,
    "lower_pattern": None,
    "footwear": None,
    "accessories": [],
    "outerwear": None,
    "dress_style": None,
    "garment_fit": None,
    "scene": None,
    "occasion": None,
    "style": None,
    "gender_presentation": "unknown",
    "season": None,
    "dominant_colors": [],
    "background_color": None,
    "environment_features": [],
    "lighting_quality": None,
    "description": "",
}


class VLMParser:
    """
    Wraps Qwen2.5-VL for single-image and batch fashion understanding.

    Parameters
    ----------
    model_name    : HuggingFace model id.
    device        : 'cuda', 'cpu', or 'auto'.
    torch_dtype   : 'bfloat16', 'float16', or 'float32'.
    max_new_tokens: Token budget for generated text.
    prompt        : System / instruction prompt.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "auto",
        torch_dtype: str = "bfloat16",
        max_new_tokens: int = 512,
        prompt: str = "",
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.prompt = prompt
        self._model = None
        self._processor = None
        self._device = self._resolve_device(device)
        self._dtype = self._resolve_dtype(torch_dtype)

    # ── Lazy loading ──────────────────────────────────────────────────────────

    def _ensure_loaded(self):
        if self._model is not None:
            return

        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        logger.info(f"Loading VLM: {self.model_name} on {self._device} ({self._dtype})")
        self._processor = AutoProcessor.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=self._dtype,
            device_map=self._device,
            trust_remote_code=True,
        )
        self._model.eval()
        logger.info("VLM loaded successfully.")

    # ── Public API ────────────────────────────────────────────────────────────

    def parse_image(self, image: Image.Image) -> dict[str, Any]:
        """
        Run the VLM on a single PIL image.
        Returns a dict matching the fashion metadata schema.
        """
        self._ensure_loaded()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]

        try:
            try:
                from qwen_vl_utils import process_vision_info
            except ImportError:
                # Fallback for older transformers versions
                from transformers.qwen_vl_utils import process_vision_info

            text_input = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self._processor(
                text=[text_input],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self._device)

            with torch.no_grad():
                generated_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )

            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self._processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            meta = extract_json_from_text(output_text)
            if meta is None:
                logger.warning("VLM returned non-JSON output; using empty metadata.")
                return dict(_EMPTY_META)

            # Merge with defaults to guarantee all keys exist
            result = dict(_EMPTY_META)
            result.update(meta)
            return result

        except Exception as exc:
            logger.error(f"VLM inference failed: {exc}")
            return dict(_EMPTY_META)

    def parse_text_query(self, query: str, query_prompt_template: str) -> dict[str, Any]:
        """
        Parse a natural-language search query into structured JSON using the VLM
        in text-only mode. OPTIMIZED for speed.
        """
        self._ensure_loaded()

        filled_prompt = query_prompt_template.replace("{query}", query)
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": filled_prompt}],
            }
        ]

        try:
            text_input = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[text_input],
                padding=True,
                return_tensors="pt",
            ).to(self._device)

            with torch.no_grad():
                generated_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=128,  # OPTIMIZED: Less than config default
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )

            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self._processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            parsed = extract_json_from_text(output_text)
            if parsed is None:
                return dict(_EMPTY_META)
            result = dict(_EMPTY_META)
            result.update(parsed)
            return result

        except Exception as exc:
            logger.error(f"Query parsing failed: {exc}")
            return dict(_EMPTY_META)

    def score_image_query(self, image: Image.Image, query: str,
                          rerank_prompt_template: str) -> float:
        """
        Ask the VLM to score relevance of an image to a query.
        Returns a float in [0, 1].
        """
        self._ensure_loaded()

        filled_prompt = rerank_prompt_template.replace("{query}", query)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": filled_prompt},
                ],
            }
        ]

        try:
            from qwen_vl_utils import process_vision_info

            text_input = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self._processor(
                text=[text_input],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self._device)

            with torch.no_grad():
                generated_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )

            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self._processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            result = extract_json_from_text(output_text)
            if result and "relevance_score" in result:
                return float(result["relevance_score"])
            return 0.5

        except Exception as exc:
            logger.error(f"Reranking failed: {exc}")
            return 0.5

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    @staticmethod
    def _resolve_dtype(dtype_str: str):
        mapping = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        return mapping.get(dtype_str, torch.bfloat16)

    def unload(self):
        """Free GPU memory after indexing is complete."""
        if self._model is not None:
            del self._model
            del self._processor
            self._model = None
            self._processor = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("VLM unloaded from memory.")

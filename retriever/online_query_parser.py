"""
retriever/online_query_parser.py
Fast query parsing using online LLM API (OpenAI, Groq, etc.)
Much faster than local VLM for text processing.
"""

from __future__ import annotations
import json
import os
from typing import Any

from utils import get_logger

logger = get_logger("retriever.online_query_parser")


class OnlineLLMQueryParser:
    """
    Parse fashion queries using fast online LLM APIs.
    
    Supported providers:
    - OpenAI (GPT-3.5-turbo, GPT-4o-mini) - ~1-2s
    - Groq (Llama-3.1, Mixtral) - ~0.5-1s (FASTEST)
    - Anthropic (Claude) - ~1-2s
    """
    
    def __init__(self, provider: str = "groq", model: str = None, api_key: str = None):
        """
        Initialize online LLM parser.
        
        Parameters
        ----------
        provider : str
            "openai", "groq", or "anthropic"
        model : str, optional
            Model name (auto-selected if None)
        api_key : str, optional
            API key (reads from env if None)
        """
        self.provider = provider.lower()
        self.model = model or self._default_model()
        self.api_key = api_key or self._get_api_key()
        
        if not self.api_key:
            logger.warning(f"No API key found for {self.provider}. Set {self._env_var_name()} environment variable.")
        
        logger.info(f"Online LLM parser: {self.provider} ({self.model})")
    
    def parse(self, query: str, prompt_template: str) -> dict[str, Any]:
        """
        Parse fashion query using online LLM.
        
        Parameters
        ----------
        query : str
            User's natural language query
        prompt_template : str
            Prompt with {query} placeholder
        
        Returns
        -------
        dict
            Structured fashion metadata
        """
        if not self.api_key:
            logger.error(f"Cannot parse query: No API key for {self.provider}")
            return self._empty_result()
        
        filled_prompt = prompt_template.replace("{query}", query)
        
        try:
            if self.provider == "openai":
                return self._parse_openai(filled_prompt)
            elif self.provider == "groq":
                return self._parse_groq(filled_prompt)
            elif self.provider == "anthropic":
                return self._parse_anthropic(filled_prompt)
            else:
                logger.error(f"Unknown provider: {self.provider}")
                return self._empty_result()
        except Exception as exc:
            logger.error(f"Online LLM parsing failed: {exc}")
            return self._empty_result()
    
    # ── Provider implementations ──────────────────────────────────────────────
    
    def _parse_openai(self, prompt: str) -> dict:
        """Parse using OpenAI API."""
        try:
            import openai
        except ImportError:
            logger.error("openai package not installed. Run: pip install openai")
            return self._empty_result()
        
        client = openai.OpenAI(api_key=self.api_key)
        
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a fashion query parser. Return only valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_tokens=300,
        )
        
        result_text = response.choices[0].message.content
        return self._extract_json(result_text)
    
    def _parse_groq(self, prompt: str) -> dict:
        """Parse using Groq API (FASTEST - 0.5-1s)."""
        try:
            from groq import Groq
        except ImportError:
            logger.error("groq package not installed. Run: pip install groq")
            return self._empty_result()
        
        client = Groq(api_key=self.api_key)
        
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a fashion query parser. Return only valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_tokens=300,
        )
        
        result_text = response.choices[0].message.content
        return self._extract_json(result_text)
    
    def _parse_anthropic(self, prompt: str) -> dict:
        """Parse using Anthropic Claude API."""
        try:
            import anthropic
        except ImportError:
            logger.error("anthropic package not installed. Run: pip install anthropic")
            return self._empty_result()
        
        client = anthropic.Anthropic(api_key=self.api_key)
        
        response = client.messages.create(
            model=self.model,
            max_tokens=300,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0,
        )
        
        result_text = response.content[0].text
        return self._extract_json(result_text)
    
    # ── Helpers ───────────────────────────────────────────────────────────────
    
    def _default_model(self) -> str:
        """Get default model for provider."""
        defaults = {
            "openai": "gpt-3.5-turbo",  # Fast and cheap
            "groq": "llama-3.1-8b-instant",  # Fastest (0.5s)
            "anthropic": "claude-3-haiku-20240307",  # Fast and cheap
        }
        return defaults.get(self.provider, "gpt-3.5-turbo")
    
    def _get_api_key(self) -> str | None:
        """Get API key from environment."""
        env_var = self._env_var_name()
        return os.environ.get(env_var)
    
    def _env_var_name(self) -> str:
        """Get environment variable name for provider."""
        names = {
            "openai": "OPENAI_API_KEY",
            "groq": "GROQ_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }
        return names.get(self.provider, "API_KEY")
    
    def _extract_json(self, text: str) -> dict:
        """Extract JSON from LLM response."""
        from utils import extract_json_from_text
        
        result = extract_json_from_text(text)
        if result is None:
            logger.warning("Could not extract JSON from LLM response")
            return self._empty_result()
        return result
    
    def _empty_result(self) -> dict:
        """Return empty metadata structure."""
        return {
            "upper_garment": None,
            "upper_color": None,
            "upper_pattern": None,
            "lower_garment": None,
            "lower_color": None,
            "lower_pattern": None,
            "footwear": None,
            "accessories": [],
            "outerwear": None,
            "scene": None,
            "occasion": None,
            "style": None,
            "dominant_colors": [],
            "description": "",
        }

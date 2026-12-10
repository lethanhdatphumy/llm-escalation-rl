"""Model clients. Each call returns a Reply: the text plus token counts."""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
import os
from functools import lru_cache
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_API_KEY from the project's .env file, if there is one
OLLAMA_URL = "http://localhost:11434/api/generate"


@dataclass(frozen=True)
class Reply:
    text: str
    n_in: int  # input (prompt) tokens
    n_out: int  # output tokens


def generate_ollama(model: str, prompt: str, temperature: float,
                    max_tokens: int, timeout: float = 300.0) -> Reply:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,  # Gemma 4 thinks by default; hidden thinking eats num_predict
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read())
    return Reply(body["response"], body["prompt_eval_count"], body["eval_count"])


@lru_cache(maxsize=1)
def _gemini_client():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY in .env or the environment first.")
    return genai.Client(api_key=key)


def generate_gemini(model: str, prompt: str, temperature: float,
                    max_tokens: int) -> Reply:
    resp = _gemini_client().models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=temperature, max_output_tokens=max_tokens,
            # Gemma 4 accepts only MINIMAL, which turns thinking off.
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL")),
    )
    usage = resp.usage_metadata
    n_in = usage.prompt_token_count or 0
    # Thinking tokens, if a model produces any, are billed as output.
    n_out = (usage.candidates_token_count or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
    return Reply(resp.text or "", n_in, n_out)

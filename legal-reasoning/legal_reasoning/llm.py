"""Minimal Anthropic client. Reads ANTHROPIC_API_KEY (and optional
ANTHROPIC_MODEL) from .env. Only used for the zero-shot baseline arm and for
optional rejection sampling with a frontier model; training never calls it."""
from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")


@lru_cache(maxsize=1)
def get_llm(model: str = DEFAULT_MODEL, max_tokens: int = 1200):
    from langchain_anthropic import ChatAnthropic
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set - copy .env.example to .env and fill it in")
    # Recent Claude models reject `temperature`; do not pass it.
    return ChatAnthropic(model=model, max_tokens=max_tokens,
                         default_headers={"Accept-Encoding": "identity"})

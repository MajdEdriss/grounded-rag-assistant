"""Shared provider clients (created once, reused everywhere).

Both embedding and generation use the same OpenAI client, so it lives here
instead of being duplicated. The client is built lazily and cached, and the
API key is validated with a clear message (see docs/concepts.md H1).
"""

from __future__ import annotations

from functools import lru_cache

from .config import settings


@lru_cache(maxsize=1)
def openai_client():
    """Return a shared OpenAI client, creating it on first use."""
    if not settings.openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY is not set. Add it to your .env file "
            "(PROVIDER=cloud requires it). See docs/concepts.md H1."
        )
    from openai import OpenAI  # lazy import: only needed for the cloud provider

    return OpenAI(api_key=settings.openai_api_key)

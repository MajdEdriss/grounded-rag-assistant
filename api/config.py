"""Central configuration, loaded once from environment variables (.env).

Learning note (see docs/concepts.md B3): the embedding MODEL is a commitment.
Vectors produced by different models are not comparable, and different models
produce vectors of different lengths (dimensions). That is why we DERIVE the
dimension from the configured model here instead of hard-coding it, and why
db.py stores it in `index_meta` to detect a later mismatch.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Load variables from a local .env file into the environment (no-op in prod
# where real environment variables are set directly).
load_dotenv()


# Known embedding models -> vector dimension.
# Extend this map when you add a model. Source of truth for the schema size.
EMBEDDING_DIMENSIONS: dict[str, int] = {
    # OpenAI (PROVIDER=cloud)
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    # Local via Ollama / sentence-transformers (PROVIDER=local)
    "nomic-embed-text": 768,
    "all-MiniLM-L6-v2": 384,
}


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of the app configuration for one process."""

    provider: str  # "cloud" or "local"
    embedding_model: str
    chat_model: str
    top_k: int
    chunk_tokens: int
    chunk_overlap: int
    min_similarity: float  # drop retrieval hits weaker than this (0 = keep all)
    faithfulness_enabled: bool
    max_upload_bytes: int
    database_url: str
    openai_api_key: str | None
    ollama_base_url: str

    @property
    def embedding_dimension(self) -> int:
        """Vector length for the configured embedding model.

        Raises a clear error for unknown models so a typo fails loudly at
        startup instead of silently creating a wrong-sized table.
        """
        try:
            return EMBEDDING_DIMENSIONS[self.embedding_model]
        except KeyError as exc:
            known = ", ".join(sorted(EMBEDDING_DIMENSIONS))
            raise ValueError(
                f"Unknown embedding model '{self.embedding_model}'. "
                f"Add it to EMBEDDING_DIMENSIONS in api/config.py. "
                f"Known models: {known}."
            ) from exc


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw else default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw else default


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def load_settings() -> Settings:
    """Read the environment once and return a validated Settings object."""
    return Settings(
        provider=os.getenv("PROVIDER", "cloud").strip().lower(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        chat_model=os.getenv("CHAT_MODEL", "gpt-4o-mini"),
        # Clamp to sane ranges so a bad .env value degrades gracefully instead of
        # producing weird behavior (e.g. a negative or >1 similarity threshold).
        top_k=max(1, _int_env("TOP_K", 8)),
        chunk_tokens=max(1, _int_env("CHUNK_TOKENS", 350)),
        chunk_overlap=max(0, _int_env("CHUNK_OVERLAP", 60)),
        min_similarity=min(1.0, max(0.0, _float_env("RETRIEVAL_MIN_SIMILARITY", 0.12))),
        faithfulness_enabled=_bool_env("FAITHFULNESS_ENABLED", True),
        max_upload_bytes=max(1, _int_env("MAX_UPLOAD_MB", 25)) * 1024 * 1024,
        database_url=os.getenv(
            "DATABASE_URL",
            # Host port 5433 matches docker-compose.yml (avoids a native Postgres
            # on 5432). Keep these in sync.
            "postgresql://grounded:grounded@localhost:5433/grounded",
        ),
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )


# A single shared instance for convenience. Import `settings` where needed.
settings = load_settings()

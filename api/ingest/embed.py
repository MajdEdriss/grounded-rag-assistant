"""Step 3: turn chunk texts into embedding vectors.

Provider switch (the one strategic knob, see docs/concepts.md H1/H3):
  - PROVIDER=cloud  -> OpenAI embeddings
  - PROVIDER=local  -> Ollama embeddings

An embedding turns a piece of text into a vector that encodes its meaning
(docs/concepts.md B2). Similar texts get similar vectors, which is what makes
semantic search possible.
"""

from __future__ import annotations

from ..config import settings
from ..llm import ollama_embed, openai_client

Vector = list[float]

# OpenAI accepts many inputs per request, but we batch to stay well within
# request limits and to keep memory and latency predictable on large documents.
_BATCH_SIZE = 128


def embed_texts(texts: list[str]) -> list[Vector]:
    """Return one embedding vector per input text, in the same order."""
    if not texts:
        return []
    if settings.provider == "cloud":
        return _embed_openai(texts)
    if settings.provider == "local":
        return _embed_ollama(texts)
    raise ValueError(f"Unknown PROVIDER '{settings.provider}' (expected 'cloud' or 'local').")


def _embed_openai(texts: list[str]) -> list[Vector]:
    client = openai_client()
    vectors: list[Vector] = []

    # Send the texts in batches, preserving overall order across batches.
    for start in range(0, len(texts), _BATCH_SIZE):
        batch = texts[start : start + _BATCH_SIZE]
        response = client.embeddings.create(model=settings.embedding_model, input=batch)
        # The API returns one item per input, each with an `index`. Sort by it
        # so the vectors line up exactly with our batch order, then keep the
        # raw float lists.
        for item in sorted(response.data, key=lambda d: d.index):
            vectors.append(item.embedding)

    _validate_vectors(vectors, expected_count=len(texts))
    return vectors


def _embed_ollama(texts: list[str]) -> list[Vector]:
    vectors = ollama_embed(texts)
    _validate_vectors(vectors, expected_count=len(texts))
    return vectors


def _validate_vectors(vectors: list[Vector], *, expected_count: int) -> None:
    if len(vectors) != expected_count:
        raise ValueError(
            f"Embedding model '{settings.embedding_model}' returned {len(vectors)} "
            f"vectors for {expected_count} inputs."
        )

    # Safety net for the B3 rule: every vector length MUST match the dimension
    # the database column was sized to, otherwise storing it would corrupt the
    # index.
    expected_dim = settings.embedding_dimension
    for i, vector in enumerate(vectors):
        if len(vector) != expected_dim:
            raise ValueError(
                f"Embedding model '{settings.embedding_model}' returned "
                f"{len(vector)}-dimensional vector #{i}, but the config expects "
                f"{expected_dim}. Check EMBEDDING_MODEL and EMBEDDING_DIMENSIONS "
                f"in api/config.py (see docs/concepts.md B3)."
            )

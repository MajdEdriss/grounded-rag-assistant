"""Shared provider clients and local Ollama HTTP helpers.

Both embedding and generation use provider APIs, so client/helper code lives
here instead of being duplicated. OpenAI uses the official SDK; Ollama uses its
local JSON API directly to avoid adding a dependency for a tiny wrapper.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any
from urllib import error, request

from .config import settings

_OLLAMA_TIMEOUT_SECONDS = 120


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


class OllamaError(RuntimeError):
    """Raised when the local Ollama API cannot satisfy a request."""


def ollama_embed(texts: list[str]) -> list[list[float]]:
    """Return embeddings from Ollama's `/api/embed` endpoint."""
    data = _ollama_post(
        "/embed",
        {
            "model": settings.embedding_model,
            "input": texts,
        },
    )
    embeddings = data.get("embeddings")
    if not isinstance(embeddings, list):
        raise OllamaError("Ollama returned no 'embeddings' array.")
    return [_as_float_vector(vec, index=i) for i, vec in enumerate(embeddings)]


def ollama_chat(
    messages: list[dict[str, str]],
    *,
    temperature: float,
    json_format: bool = False,
) -> str:
    """Return chat content from Ollama's `/api/chat` endpoint."""
    payload: dict[str, Any] = {
        "model": settings.chat_model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if json_format:
        payload["format"] = "json"

    data = _ollama_post("/chat", payload)
    message = data.get("message")
    if not isinstance(message, dict):
        raise OllamaError("Ollama returned no chat message.")
    content = message.get("content")
    return content if isinstance(content, str) else ""


def _ollama_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    """POST JSON to Ollama and return the decoded JSON object."""
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        _ollama_url(path),
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=_OLLAMA_TIMEOUT_SECONDS) as resp:
            raw = resp.read().decode("utf-8")
    except error.HTTPError as exc:
        detail = _read_error_body(exc)
        raise OllamaError(_ollama_error_message(detail, payload.get("model"))) from exc
    except error.URLError as exc:
        raise OllamaError(
            f"Could not reach Ollama at {settings.ollama_base_url}. "
            "Start Ollama and check OLLAMA_BASE_URL."
        ) from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise OllamaError("Ollama returned invalid JSON.") from exc
    if not isinstance(data, dict):
        raise OllamaError("Ollama returned an unexpected response shape.")
    return data


def _ollama_url(path: str) -> str:
    base = settings.ollama_base_url.rstrip("/")
    if not base.endswith("/api"):
        base = f"{base}/api"
    return f"{base}{path}"


def _read_error_body(exc: error.HTTPError) -> str:
    try:
        return exc.read().decode("utf-8", errors="replace")
    except Exception:
        return str(exc)


def _ollama_error_message(detail: str, model: object) -> str:
    model_hint = f" Run `ollama pull {model}` if the model is not installed." if model else ""
    return f"Ollama request failed: {detail.strip() or 'unknown error'}.{model_hint}"


def _as_float_vector(value: object, *, index: int) -> list[float]:
    if not isinstance(value, list):
        raise OllamaError(f"Ollama embedding #{index} is not a vector.")
    try:
        return [float(x) for x in value]
    except (TypeError, ValueError) as exc:
        raise OllamaError(f"Ollama embedding #{index} contains non-numeric values.") from exc

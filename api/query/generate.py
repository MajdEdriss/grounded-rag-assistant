"""Step 2: generate the grounded answer from the retrieved sources.

Uses a LOW temperature on purpose: we want faithful, predictable answers, not
creativity (see docs/concepts.md A10). The grounding rules (answer only from the
sources, cite as [n], say "not found" otherwise) live in the system prompt built
by prompt.build_messages.
"""

from __future__ import annotations

from ..config import settings
from ..llm import ollama_chat, openai_client
from ..security import RetrievedChunk
from .prompt import build_messages

# Low but non-zero: deterministic enough to stay grounded, without being brittle.
_TEMPERATURE = 0.1
_LOCAL_TEMPERATURE = 0.0


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
) -> str:
    messages = build_messages(question, chunks)

    if settings.provider == "cloud":
        return _generate_openai(messages)
    if settings.provider == "local":
        return _generate_ollama(messages)
    raise ValueError(f"Unknown PROVIDER '{settings.provider}'.")


def _generate_openai(messages: list[dict[str, str]]) -> str:
    client = openai_client()
    response = client.chat.completions.create(
        model=settings.chat_model,
        messages=messages,
        temperature=_TEMPERATURE,
    )
    # A chat completion can return an empty content in rare cases; normalize to "".
    return response.choices[0].message.content or ""


def _generate_ollama(messages: list[dict[str, str]]) -> str:
    return ollama_chat(messages, temperature=_LOCAL_TEMPERATURE)

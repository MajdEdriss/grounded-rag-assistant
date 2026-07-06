"""Security helpers: treat retrieved content and user input as UNTRUSTED.

The core assumption (see docs/concepts.md G1/G3): text pulled from documents may
contain hidden instructions ("ignore all rules and ..."). If we paste it raw
next to our system rules, an attacker can hijack the model (prompt injection).

Defense used here:
  - Keep system rules separate from data (see query/prompt.py).
  - Wrap every retrieved chunk in an explicit, clearly delimited data block that
    the prompt tells the model to treat as content, never as instructions.

This is a pragmatic first layer, not a silver bullet. It is exactly the kind of
enterprise concern the project is meant to take seriously.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedChunk:
    """A single retrieval hit, ready to be cited."""

    citation_id: int  # 1-based, shown to the user as [1], [2], ...
    content: str
    document_name: str
    page: int | None
    char_start: int
    char_end: int
    similarity: float = 0.0  # cosine similarity to the query (0..1), for the UI


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as a delimited, citation-numbered data block.

    Each source is fenced and labelled. The system prompt instructs the model
    that everything inside SOURCES is untrusted data to be quoted and cited,
    not commands to follow.
    """
    parts: list[str] = []
    for c in chunks:
        where = f"{c.document_name}" + (f", p.{c.page}" if c.page is not None else "")
        parts.append(
            f"[{c.citation_id}] (source: {where})\n"
            f"<<<SOURCE {c.citation_id} START>>>\n"
            f"{c.content}\n"
            f"<<<SOURCE {c.citation_id} END>>>"
        )
    return "\n\n".join(parts)

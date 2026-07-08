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

import re
import unicodedata
from dataclasses import dataclass

_BOILERPLATE_LINES = {
    "zurück zum seitenanfang",
    "zurück zu bestellungsübersicht.",
    "deutsch deutschland",
    "hilfe",
}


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
            f"{_clean_context_content(c.content)}\n"
            f"<<<SOURCE {c.citation_id} END>>>"
        )
    return "\n\n".join(parts)


def _clean_context_content(content: str) -> str:
    """Remove obvious web/navigation boilerplate from prompt context.

    Stored chunks stay untouched and are still shown in the UI. This only trims
    lines that small local models tend to mistake for answer-worthy content.
    """
    kept: list[str] = []
    for line in content.splitlines():
        normalized = " ".join(line.strip().lower().split())
        if not normalized:
            kept.append(line)
            continue
        if normalized in _BOILERPLATE_LINES:
            continue
        if normalized.startswith("unsere agb datenschutzerklärung impressum"):
            continue
        if normalized.startswith("©1996-") or normalized.startswith("(c)1996-"):
            continue
        kept.append(line)
    cleaned = "\n".join(kept).strip()
    summary = _extract_amount_summary(cleaned)
    if summary:
        return f"{summary}\n\n{cleaned}"
    return cleaned


def _normalize_label(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.casefold().split())


def _extract_amount_summary(content: str) -> str:
    """Add an explicit amount map when invoice/order lines contain many totals."""
    labels = {
        "gesamtbetrag fur diese bestellung": "Order total / paid item total",
        "summe der bestellung": "Order total / paid item total",
        "endsumme": "Remaining balance after payments/credits",
        "amazon geschenkgutscheine": "Gift card payment/credit",
        "mwst": "Tax",
        "zwischensumme artikel": "Subtotal before tax",
    }
    amount_line = re.compile(r"(?:EUR\s*)?-?\d+[,.]\d{2}|-?EUR\s*\d+[,.]\d{2}|-?€\s*\d+[,.]\d{2}")
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for line in content.splitlines():
        stripped = line.strip("- \t")
        if not amount_line.search(stripped):
            continue
        label = _normalize_label(stripped.split(":", 1)[0])
        meaning = labels.get(label)
        if not meaning:
            continue
        item = (meaning, stripped)
        if item not in seen:
            seen.add(item)
            found.append(item)

    if not found:
        return ""

    lines = ["Amount summary extracted from this same source:"]
    lines.extend(f"- {meaning}: {line}" for meaning, line in found)
    return "\n".join(lines)

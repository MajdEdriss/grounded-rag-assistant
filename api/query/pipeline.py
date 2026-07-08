"""Orchestrates one question into a grounded, cited, checked answer.

    retrieve -> generate -> faithfulness

Returns the answer plus the sources (shown per citation in the UI) and the
faithfulness report (the traffic light). All steps are implemented.

Refusals are detected via a token, not by matching prose: the model outputs the
bare token NOT_FOUND when the sources do not contain the answer (see
query/prompt.py). We detect that token and return a fixed message with
found=False, so a refusal is never mistaken for a real answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..security import RetrievedChunk
from .faithfulness import FaithfulnessReport, check_faithfulness
from .generate import generate_answer
from .retrieve import retrieve

_REFUSAL_MESSAGE = "I could not find this in the provided documents."


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[RetrievedChunk]
    faithfulness: FaithfulnessReport
    found: bool = True


def _is_refusal(text: str) -> bool:
    """True if the model emitted the NOT_FOUND token (any surrounding quotes/dots)."""
    return text.strip().strip("\"'.`").upper() == "NOT_FOUND"


def _is_citation_only(text: str) -> bool:
    """True if the model returned only citation markers and punctuation."""
    cleaned = re.sub(r"\[\d+\]", "", text).strip()
    return bool(text.strip()) and not re.search(r"[A-Za-z0-9]{2,}", cleaned)


def _refusal() -> Answer:
    return Answer(text=_REFUSAL_MESSAGE, sources=[], faithfulness=FaithfulnessReport(1.0, []), found=False)


def answer_question(
    question: str,
    top_k: int | None = None,
    document_ids: list[int] | None = None,
) -> Answer:
    chunks = retrieve(question, top_k=top_k, document_ids=document_ids)
    if not chunks:
        return _refusal()  # nothing retrieved -> cannot ground anything

    text = generate_answer(question, chunks)
    if _is_refusal(text) or _is_citation_only(text):
        return _refusal()

    report = check_faithfulness(text, chunks)
    return Answer(text=text, sources=chunks, faithfulness=report, found=True)

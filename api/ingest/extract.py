"""Step 1: turn a raw file into plain text, preserving what we need for citations.

For PDFs we also record where each page begins (as a character offset) so that a
chunk can later be labelled with its page number. Character offsets are the key
to exact span-level citations (see docs/concepts.md C16).
"""

from __future__ import annotations

import bisect
import io
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Extracted:
    text: str
    source_type: str  # 'txt' | 'md' | 'pdf'
    page_breaks: list[int]  # char offset where each page starts; [] if N/A


def extract(filename: str, data: bytes) -> Extracted:
    """Dispatch on file extension. Plain text and Markdown are fully supported;
    PDF is supported via pypdf; DOCX is planned (stage 2)."""
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext in ("txt",):
        return Extracted(data.decode("utf-8", errors="replace"), "txt", [])
    if ext in ("md", "markdown"):
        return Extracted(data.decode("utf-8", errors="replace"), "md", [])
    if ext == "pdf":
        return _extract_pdf(data)
    if ext == "docx":
        raise NotImplementedError(
            "DOCX ingestion is planned (stage 2). See docs/architecture.md section 15."
        )
    raise ValueError(f"Unsupported file type: '.{ext}'")


def _extract_pdf(data: bytes) -> Extracted:
    from pypdf import PdfReader  # lazy import: only needed for PDFs

    reader = PdfReader(io.BytesIO(data))
    texts: list[str] = []
    page_breaks: list[int] = []
    offset = 0
    for page in reader.pages:
        page_breaks.append(offset)
        page_text = _clean_pdf_text(page.extract_text() or "")
        texts.append(page_text)
        offset += len(page_text) + 1  # +1 for the "\n" used to join below
    return Extracted("\n".join(texts), "pdf", page_breaks)


def _clean_pdf_text(text: str) -> str:
    """Tidy common pypdf extraction artifacts so the text reads cleanly.

    PDF extraction often leaves hyphenated line breaks and irregular spacing.
    We rejoin split words and collapse runs of whitespace. (Rarely a PDF font
    yields character-spaced output that no generic cleanup can fully fix.)
    """
    text = re.sub(r"-\n(?=\w)", "", text)  # rejoin "exam-\nple" -> "example"
    text = re.sub(r"[ \t]+", " ", text)  # collapse runs of spaces/tabs
    text = re.sub(r" *\n *", "\n", text)  # trim spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse excess blank lines
    return text.strip()


def page_at(page_breaks: list[int], char_offset: int) -> int | None:
    """Map a character offset to a 1-based page number, or None if not a PDF."""
    if not page_breaks:
        return None
    return bisect.bisect_right(page_breaks, char_offset)

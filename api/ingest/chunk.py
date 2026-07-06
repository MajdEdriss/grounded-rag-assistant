"""Step 2: split text into overlapping, structure-aware chunks with offsets.

Why chunk at all (see docs/concepts.md C3): a whole document as one vector is too
coarse; small pieces match a question more precisely. We split on paragraph
boundaries, pack paragraphs up to a target size, and let consecutive chunks share
a little text (overlap, concepts.md C4) so an answer never falls exactly on a
seam. Every chunk keeps its char_start/char_end in the ORIGINAL text, which is
what later enables exact citations.

Sizes are given in tokens in the config, but here we approximate 1 token ~ 4
characters. That is good enough for chunking and avoids pulling in a tokenizer.
A precise token-based splitter is a natural later improvement.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class Chunk:
    content: str
    ord: int  # order within the document, 0-based
    char_start: int
    char_end: int
    section: str | None  # nearest Markdown heading above the chunk


@dataclass(frozen=True)
class _Para:
    start: int
    end: int
    content: str


def chunk_text(text: str, *, chunk_tokens: int, chunk_overlap: int) -> list[Chunk]:
    target = max(1, chunk_tokens) * _CHARS_PER_TOKEN
    overlap = max(0, chunk_overlap) * _CHARS_PER_TOKEN

    paras = _split_paragraphs(text)
    if not paras:
        return []
    # Hard cap: split any paragraph longer than the target so no chunk (and thus
    # no embedding request) can blow past the model's token limit.
    paras = _cap_blocks(text, paras, target)

    chunks: list[Chunk] = []
    i = 0
    ord_ = 0
    n = len(paras)
    while i < n:
        # Greedily pack paragraphs [i, j) up to the target size (always at
        # least one paragraph, even if it alone exceeds the target).
        j = i
        size = 0
        while j < n and (j == i or size + len(paras[j].content) <= target):
            size += len(paras[j].content)
            j += 1

        chunk_start = paras[i].start
        chunk_end = paras[j - 1].end
        chunks.append(
            Chunk(
                content=text[chunk_start:chunk_end],
                ord=ord_,
                char_start=chunk_start,
                char_end=chunk_end,
                section=_section_for(text, chunk_start),
            )
        )
        ord_ += 1

        if j >= n:
            break

        # Start the next chunk a little earlier to create overlap, but always
        # make progress (next index strictly greater than i).
        next_i = j
        acc = 0
        while next_i - 1 > i and acc + len(paras[next_i - 1].content) <= overlap:
            acc += len(paras[next_i - 1].content)
            next_i -= 1
        i = max(next_i, i + 1)

    return chunks


def _cap_blocks(text: str, paras: list[_Para], max_chars: int) -> list[_Para]:
    """Split any paragraph longer than max_chars into contiguous sub-blocks.

    Breaks at the last whitespace before the limit (falling back to a hard cut),
    keeping exact offsets. This guarantees every chunk stays within the size
    limit, which is what keeps embedding requests under the model's token cap.
    """
    out: list[_Para] = []
    for para in paras:
        if len(para.content) <= max_chars:
            out.append(para)
            continue
        pos = para.start
        while pos < para.end:
            hard = min(pos + max_chars, para.end)
            if hard < para.end:
                window = text[pos:hard]
                brk = max(window.rfind(" "), window.rfind("\n"))
                cut = pos + brk + 1 if brk > 0 else hard
            else:
                cut = para.end
            if cut <= pos:
                cut = hard
            out.append(_Para(pos, cut, text[pos:cut]))
            pos = cut
    return out


def _split_paragraphs(text: str) -> list[_Para]:
    """Split on blank lines, keeping exact offsets of each (trimmed) paragraph."""
    paras: list[_Para] = []
    pos = 0
    for block in re.split(r"(\n\s*\n)", text):
        if not block:
            continue
        if re.fullmatch(r"\n\s*\n", block):
            pos += len(block)
            continue
        lead = len(block) - len(block.lstrip())
        trail = len(block) - len(block.rstrip())
        stripped = block.strip()
        if stripped:
            paras.append(_Para(pos + lead, pos + len(block) - trail, stripped))
        pos += len(block)
    return paras


def _section_for(text: str, pos: int) -> str | None:
    """Nearest Markdown heading (line starting with '#') before `pos`."""
    section: str | None = None
    for line in text[:pos].splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            section = stripped.lstrip("#").strip()
    return section

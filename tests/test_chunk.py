"""Chunking must keep exact offsets (the basis for citations) and pack sanely."""

from api.ingest.chunk import chunk_text


def test_offsets_reproduce_the_source():
    text = "Para one.\n\nPara two is a bit longer.\n\nThird one."
    # target 32 chars: each paragraph fits alone but two do not pack together
    chunks = chunk_text(text, chunk_tokens=8, chunk_overlap=0)
    assert len(chunks) == 3
    for c in chunks:
        assert text[c.char_start : c.char_end] == c.content


def test_blank_input_yields_no_chunks():
    assert chunk_text("   \n\n  ", chunk_tokens=10, chunk_overlap=0) == []


def test_small_paragraphs_pack_into_one_chunk():
    chunks = chunk_text("a.\n\nb.\n\nc.", chunk_tokens=350, chunk_overlap=0)
    assert len(chunks) == 1


def test_ord_is_sequential():
    text = "\n\n".join(f"Paragraph number {i} with some words." for i in range(6))
    chunks = chunk_text(text, chunk_tokens=2, chunk_overlap=0)
    assert [c.ord for c in chunks] == list(range(len(chunks)))


def test_nearest_heading_becomes_section():
    text = "# Title\n\nBody paragraph under the title."
    chunks = chunk_text(text, chunk_tokens=1, chunk_overlap=0)
    assert any(c.section == "Title" for c in chunks)


def test_long_paragraph_is_hard_split():
    # One giant paragraph with no blank lines (e.g. messy PDF text).
    src = ("word " * 2000).strip()  # ~10k chars, no paragraph breaks
    chunks = chunk_text(src, chunk_tokens=350, chunk_overlap=0)
    assert len(chunks) > 1
    # No chunk exceeds the target size (350 tokens * 4 chars), keeping embedding
    # requests safely under the model token cap.
    assert all(len(c.content) <= 350 * 4 for c in chunks)
    for c in chunks:
        assert src[c.char_start : c.char_end] == c.content

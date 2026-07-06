"""Text extraction dispatch and the char-offset -> page mapping."""

import pytest

from api.ingest.extract import extract, page_at


def test_txt_and_md():
    assert extract("a.txt", b"hello").source_type == "txt"
    md = extract("notes.md", b"# H\n\nbody")
    assert md.source_type == "md" and md.page_breaks == []


def test_unsupported_extension_raises():
    with pytest.raises(ValueError):
        extract("archive.zip", b"x")


def test_docx_is_planned_not_supported():
    with pytest.raises(NotImplementedError):
        extract("report.docx", b"x")


def test_page_at_maps_offsets_to_pages():
    breaks = [0, 100, 250]  # page 1 starts at 0, page 2 at 100, page 3 at 250
    assert page_at(breaks, 0) == 1
    assert page_at(breaks, 50) == 1
    assert page_at(breaks, 100) == 2
    assert page_at(breaks, 300) == 3
    assert page_at([], 5) is None  # not a PDF

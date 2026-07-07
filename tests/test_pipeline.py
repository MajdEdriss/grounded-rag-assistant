"""Ingest orchestration: a duplicate upload must skip all paid work."""

import api.ingest.pipeline as pipe
from api.ingest.pipeline import ingest_document


def test_duplicate_upload_skips_extract_and_embed(monkeypatch):
    # Pretend the file hash is already stored (id 7, 3 chunks).
    monkeypatch.setattr(pipe, "ensure_model_matches", lambda: None)
    monkeypatch.setattr(pipe, "find_document_by_hash", lambda _sha: (7, 3))

    def must_not_run(*_args, **_kwargs):
        raise AssertionError("duplicate upload must not extract or embed")

    monkeypatch.setattr(pipe, "extract", must_not_run)
    monkeypatch.setattr(pipe, "embed_texts", must_not_run)

    result = ingest_document("dup.pdf", b"irrelevant bytes")
    assert result.already_existed is True
    assert result.chunk_count == 3

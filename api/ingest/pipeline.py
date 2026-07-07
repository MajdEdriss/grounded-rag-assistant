"""Orchestrates one document through the ingestion pipeline.

    extract -> chunk -> embed -> store

All four steps are implemented. Each step lives in its own module so it can be
read and tested on its own.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from ..config import settings
from ..db import ensure_model_matches, find_document_by_hash
from .chunk import chunk_text
from .embed import embed_texts
from .extract import extract
from .store import store_document


@dataclass(frozen=True)
class IngestResult:
    document_name: str
    chunk_count: int
    already_existed: bool


def ingest_document(filename: str, data: bytes) -> IngestResult:
    # Refuse early if the DB was initialized with a different embedding model.
    # Otherwise the failure happens later as a low-level pgvector dimension error
    # after we already paid the embedding cost.
    ensure_model_matches()

    # 0) dedup up front: if this exact file is already stored, skip everything so
    #    a re-upload costs no embedding calls.
    existing = find_document_by_hash(hashlib.sha256(data).hexdigest())
    if existing is not None:
        _doc_id, chunk_count = existing
        return IngestResult(filename, chunk_count, already_existed=True)

    # 1) extract text (+ page map for PDFs)
    extracted = extract(filename, data)

    # 2) split into overlapping, offset-carrying chunks
    chunks = chunk_text(
        extracted.text,
        chunk_tokens=settings.chunk_tokens,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        return IngestResult(filename, 0, already_existed=False)

    # 3) embed every chunk
    vectors = embed_texts([c.content for c in chunks])

    # 4) store the document and its embedded chunks (dedup by file hash)
    result = store_document(filename, data, extracted, chunks, vectors)
    return IngestResult(
        document_name=filename,
        chunk_count=result.chunk_count,
        already_existed=not result.was_new,
    )

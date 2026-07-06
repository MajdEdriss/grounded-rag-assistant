"""Step 4: persist a document and its embedded chunks into Postgres/pgvector.

Two things worth understanding here:

  - Deduplication: we hash the raw file (sha256). If a document with the same
    hash is already stored, we skip re-ingesting it. That makes re-uploading the
    same file cheap and idempotent.

  - Sending vectors to Postgres: pgvector's psycopg adapter only knows how to
    send its own `Vector` type (and numpy arrays), NOT plain Python lists. So we
    call register_vector(conn) once per connection and wrap each embedding in
    Vector(...). See docs/concepts.md D2.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from ..db import get_connection
from .chunk import Chunk
from .extract import Extracted, page_at


@dataclass(frozen=True)
class StoreResult:
    document_id: int
    chunk_count: int
    was_new: bool  # False when the document already existed (re-ingest skipped)


def store_document(
    name: str,
    data: bytes,
    extracted: Extracted,
    chunks: list[Chunk],
    vectors: list[list[float]],
) -> StoreResult:
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must have the same length")

    # Local imports: only needed when we actually talk to the database, so the
    # app can still start without the driver installed (see db.py).
    from pgvector import Vector
    from pgvector.psycopg import register_vector

    sha256 = hashlib.sha256(data).hexdigest()

    with get_connection() as conn:
        register_vector(conn)  # teach psycopg how to adapt vector parameters
        with conn.cursor() as cur:
            # Dedup: is this exact file already stored?
            cur.execute("SELECT id FROM documents WHERE sha256 = %s", (sha256,))
            existing = cur.fetchone()
            if existing is not None:
                document_id = existing[0]
                cur.execute(
                    "SELECT count(*) FROM chunks WHERE document_id = %s", (document_id,)
                )
                count = cur.fetchone()[0]
                return StoreResult(document_id, count, was_new=False)

            # Insert the document row and get its generated id back.
            cur.execute(
                "INSERT INTO documents (name, source_type, bytes, sha256) "
                "VALUES (%s, %s, %s, %s) RETURNING id",
                (name, extracted.source_type, len(data), sha256),
            )
            document_id = cur.fetchone()[0]

            # Build one parameter tuple per chunk. page_at maps a character
            # offset to a PDF page number (None for txt/md).
            rows = [
                (
                    document_id,
                    chunk.content,
                    Vector(vector),
                    chunk.ord,
                    page_at(extracted.page_breaks, chunk.char_start),
                    chunk.char_start,
                    chunk.char_end,
                    chunk.section,
                )
                for chunk, vector in zip(chunks, vectors)
            ]
            cur.executemany(
                "INSERT INTO chunks "
                "(document_id, content, embedding, ord, page, char_start, char_end, section) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                rows,
            )
        conn.commit()

    return StoreResult(document_id, len(chunks), was_new=True)

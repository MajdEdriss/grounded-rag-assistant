"""Database access: connection, schema init, and the model-mismatch guard.

This module embodies the "option 1 + 2" decision (see docs/concepts.md B3 and
docs/architecture.md section 6):
  1. The `vector(N)` column is created with the dimension of the CONFIGURED
     embedding model at init time.
  2. `index_meta` records which model built the index, so a later run with a
     different model is detected and rejected instead of silently returning
     garbage (vectors from different models are not comparable).

psycopg is imported lazily inside functions so the app (and /health) can start
even before the database or the driver is available. That keeps the very first
run friendly for a beginner.
"""

from __future__ import annotations

from pathlib import Path

from .config import settings

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def get_connection():
    """Open a new database connection. Caller is responsible for closing it."""
    import psycopg  # lazy import, see module docstring

    return psycopg.connect(settings.database_url)


def init_db() -> None:
    """Create the schema, sizing the vector column to the configured model.

    Safe to call repeatedly: the DDL uses IF NOT EXISTS. Then it records the
    active embedding model in `index_meta` (once).
    """
    dim = settings.embedding_dimension  # raises on unknown model, on purpose
    ddl = _SCHEMA_PATH.read_text(encoding="utf-8").replace("__DIM__", str(dim))

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
            # Record the index model/dimension if not already present.
            cur.execute(
                """
                INSERT INTO index_meta (id, embedding_model, dimension)
                VALUES (1, %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (settings.embedding_model, dim),
            )
        conn.commit()


def get_index_meta() -> tuple[str, int] | None:
    """Return (embedding_model, dimension) the index was built with, or None."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT embedding_model, dimension FROM index_meta WHERE id = 1")
            row = cur.fetchone()
    return (row[0], row[1]) if row else None


def list_documents() -> list[dict[str, object]]:
    """Return the stored documents with their chunk counts, newest first."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT d.id, d.name, d.source_type, count(c.id) AS chunks, d.created_at
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.created_at DESC
                """
            )
            rows = cur.fetchall()
    return [
        {
            "id": doc_id,
            "name": name,
            "type": source_type,
            "chunks": chunks,
            "created_at": created_at.isoformat(),
        }
        for doc_id, name, source_type, chunks, created_at in rows
    ]


def find_document_by_hash(sha256: str) -> tuple[int, int] | None:
    """Return (document_id, chunk_count) for an already-stored file, or None.

    Used to skip extraction/chunking/embedding on a duplicate upload before any
    paid API call happens.
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT d.id, count(c.id)
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                WHERE d.sha256 = %s
                GROUP BY d.id
                """,
                (sha256,),
            )
            row = cur.fetchone()
    return (row[0], row[1]) if row else None


def delete_document(document_id: int) -> bool:
    """Delete a document and its chunks (cascade). Returns True if it existed."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE id = %s", (document_id,))
            deleted = cur.rowcount
        conn.commit()
    return deleted > 0


class ModelMismatchError(RuntimeError):
    """Raised when the configured model differs from the indexed one."""


def ensure_model_matches() -> None:
    """Guard queries: refuse if the current model differs from the index.

    Why: searching with model B against vectors built by model A produces
    meaningless results. The honest fix is a full re-index, not a silent query.
    """
    meta = get_index_meta()
    if meta is None:
        return  # nothing indexed yet, nothing to mismatch
    indexed_model, indexed_dim = meta
    if indexed_model != settings.embedding_model:
        raise ModelMismatchError(
            f"Index was built with '{indexed_model}' ({indexed_dim} dims) but the "
            f"app is configured for '{settings.embedding_model}' "
            f"({settings.embedding_dimension} dims). Re-index your documents "
            f"after changing the embedding model. See docs/concepts.md B3."
        )

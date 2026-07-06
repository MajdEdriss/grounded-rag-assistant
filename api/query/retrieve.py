"""Step 1: find the most relevant chunks for a question (semantic search).

    embed(question) -> nearest neighbours in pgvector -> RetrievedChunk list

Before searching we call db.ensure_model_matches() so we never compare the
question's vector against chunks embedded by a DIFFERENT model (see
docs/concepts.md B3).

The search uses pgvector's cosine distance operator `<=>`: the smaller the
distance, the more similar the meaning. Ordering by it and taking the first k
rows gives the top-k nearest chunks, and the HNSW index makes that fast
(docs/concepts.md C5-C7, D3).
"""

from __future__ import annotations

from ..config import settings
from ..db import ensure_model_matches, get_connection
from ..ingest.embed import embed_texts
from ..security import RetrievedChunk


def retrieve(
    question: str,
    top_k: int | None = None,
    document_ids: list[int] | None = None,
) -> list[RetrievedChunk]:
    k = top_k or settings.top_k
    ensure_model_matches()  # refuse on model/index mismatch

    # Embed the question with the SAME model the chunks were embedded with.
    query_vector = embed_texts([question])[0]

    # Local imports: only needed when we actually talk to the database.
    from pgvector import Vector
    from pgvector.psycopg import register_vector

    # Optional scope: restrict the search to selected documents. This is a plain
    # SQL filter combined with the vector search, which is exactly why pgvector
    # (Postgres) is a good fit (see docs/concepts.md C12).
    where = ""
    params: list[object] = [Vector(query_vector)]
    if document_ids:
        where = "WHERE c.document_id = ANY(%s)"
        params.append(document_ids)
    params.append(k)

    with get_connection() as conn:
        register_vector(conn)  # so we can pass the query vector as a parameter
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT c.content, d.name, c.page, c.char_start, c.char_end,
                       c.embedding <=> %s AS distance
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                {where}
                ORDER BY distance
                LIMIT %s
                """,
                params,
            )
            rows = cur.fetchall()

    # `<=>` is cosine DISTANCE (0 = identical), so similarity = 1 - distance,
    # clamped to [0, 1]. Drop weak hits below the relevance gate: if a chunk is
    # barely similar to the question, keeping it only invites the LLM to guess.
    # citation_id is 1-based (over the KEPT hits) so it shows up as [1], [2], ...
    kept = [
        (content, name, page, char_start, char_end, sim)
        for content, name, page, char_start, char_end, distance in rows
        if (sim := max(0.0, 1.0 - float(distance))) >= settings.min_similarity
    ]
    return [
        RetrievedChunk(
            citation_id=index + 1,
            content=content,
            document_name=name,
            page=page,
            char_start=char_start,
            char_end=char_end,
            similarity=sim,
        )
        for index, (content, name, page, char_start, char_end, sim) in enumerate(kept)
    ]

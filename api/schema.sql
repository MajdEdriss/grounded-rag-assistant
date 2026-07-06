-- Database schema for the Grounded RAG Assistant.
--
-- NOTE: `__DIM__` is a placeholder. db.py replaces it with the dimension of the
-- configured embedding model at init time (see docs/concepts.md B3). We cannot
-- hard-code it because different embedding models produce different-length
-- vectors.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per uploaded document.
CREATE TABLE IF NOT EXISTS documents (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name        TEXT NOT NULL,
    source_type TEXT NOT NULL,          -- 'pdf' | 'docx' | 'md' | 'txt'
    bytes       INTEGER NOT NULL,
    sha256      TEXT NOT NULL UNIQUE,   -- dedup / re-ingest detection
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- The searchable core. Metadata (page, char offsets) is what makes exact
-- span-level citations possible later.
CREATE TABLE IF NOT EXISTS chunks (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    content     TEXT NOT NULL,
    embedding   vector(__DIM__) NOT NULL,   -- length set at init time
    ord         INTEGER NOT NULL,           -- order within the document
    page        INTEGER,                    -- page (PDF) for jump-to-source
    char_start  INTEGER NOT NULL,           -- offset in original text -> span
    char_end    INTEGER NOT NULL,
    section     TEXT                        -- nearest heading (context)
);

-- Approximate nearest neighbour index for fast semantic search (concepts.md D3).
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Exactly one row: records WHICH model built the current index, so we can
-- refuse queries after a model switch instead of mixing incomparable vectors.
CREATE TABLE IF NOT EXISTS index_meta (
    id              INTEGER PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    embedding_model TEXT NOT NULL,
    dimension       INTEGER NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Optional: log queries for evaluation and traceability.
CREATE TABLE IF NOT EXISTS query_log (
    id                 BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    question           TEXT NOT NULL,
    answer             TEXT,
    retrieved_chunk_ids BIGINT[],
    faithfulness_score REAL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

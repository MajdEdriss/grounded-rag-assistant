# Code walkthrough: how the app fits together

This maps the two pipelines to the **actual files and functions**, so you can
follow a request end to end and know exactly where to look. For the *concepts*
behind each step see [`concepts.md`](concepts.md); for the *design rationale* see
[`architecture.md`](architecture.md). This file is the "which function does
what" map in between.

**Mental model:** the two `pipeline.py` files are the **conductors**
(`ingest_document` and `answer_question`). Every other module is a single
**instrument** — one step of the flow. Read a conductor top to bottom and follow
each call into its module.

---

## Flow A — Ingest (turning a document into something searchable)

Runs once per uploaded document. Entry point: the frontend
`web/src/api.ts → uploadDocument()` sends the file to `POST /ingest`.

```text
POST /ingest
  main.py → ingest()
    ingest/pipeline.py → ingest_document()          # the conductor
      db.py → find_document_by_hash()               # sha256 dedup (skip if seen)
      ingest/extract.py → extract()                 # text + page/char offsets
      ingest/chunk.py → chunk_text()                # structure-aware chunks
      ingest/embed.py → embed_texts()               # provider vectors
      ingest/store.py → store_document()            # write to pgvector
```

1. **`api/main.py → ingest()`** — reads the upload in bounded chunks and rejects
   oversized files (413, `MAX_UPLOAD_MB`), then calls the conductor. If nothing
   was extractable (e.g. a scanned PDF → 0 chunks), it returns 422.
2. **`api/ingest/pipeline.py → ingest_document()`** — orchestrates the four steps
   below. First it hashes the bytes (`sha256`) and asks
   **`api/db.py → find_document_by_hash()`**; if the document already exists it
   returns immediately (no re-embedding).
3. **Extraction — `api/ingest/extract.py → extract()`** — pulls plain text from
   PDF/TXT/MD and keeps the **page breaks and character offsets** (later,
   `page_at()` turns a character position into a page number). This is what makes
   exact source citations possible.
4. **Chunking — `api/ingest/chunk.py → chunk_text()`** — splits the text into
   ~350-token chunks along paragraph/heading boundaries (`_split_paragraphs()`,
   `_cap_blocks()` hard-splits over-long blocks, `_section_for()` records the
   nearest heading). Each chunk carries its page + offsets.
5. **Embedding — `api/ingest/embed.py → embed_texts()`** — sends the chunk texts
   to the configured provider (`_embed_openai()` or `_embed_ollama()`) and gets
   one vector per chunk. OpenAI uses the shared SDK client; Ollama uses the local
   REST API helpers in `api/llm.py`.
6. **Storing — `api/ingest/store.py → store_document()`** — writes the document,
   chunks and vectors into pgvector. The schema lives in `api/schema.sql` and is
   created via `api/db.py` (sized to the embedding model, see `concepts.md` B3).

---

## Flow B — Query (turning a question into a backed answer)

Runs on every question. Entry point: the frontend
`web/src/api.ts → askQuestion()` sends the question to `POST /query`.

```text
POST /query
  main.py → query()                                 # validates QueryRequest
    query/pipeline.py → answer_question()           # the conductor
      query/retrieve.py → retrieve()                # embed question, search, relevance gate
      query/prompt.py → build_messages()            # grounding prompt (+ SYSTEM_PROMPT)
        security.py → build_context_block()         # wrap sources as untrusted data
      query/generate.py → generate_answer()         # provider chat, low temperature
      query/faithfulness.py → check_faithfulness()  # second pass: is each sentence backed?
  main.py → QueryResponse                           # answer + found + score + citations
```

1. **`api/main.py → query()`** — validates the request (`QueryRequest`: question
   not blank, `top_k` bounds) and calls the conductor.
2. **`api/query/pipeline.py → answer_question()`** — orchestrates
   retrieve → generate → faithfulness, and owns the shortcuts (`_refusal()`).
3. **Retrieval + relevance gate — `api/query/retrieve.py → retrieve()`** — embeds
   the **question** (`embed_texts()` again), searches pgvector for the nearest
   chunks (`<=>` = cosine distance), **drops** anything below
   `RETRIEVAL_MIN_SIMILARITY`, and renumbers the citations `[1], [2], …`. If
   nothing clears the gate, `answer_question` returns `_refusal()` right away — no
   LLM call.
4. **Grounding prompt — `api/query/prompt.py → build_messages()`** (+
   `SYSTEM_PROMPT`) — builds the message for the model: answer only from the
   sources, cite every claim as `[n]`, output the bare token `NOT_FOUND`
   otherwise. The retrieved text is wrapped by
   **`api/security.py → build_context_block()`** into a clearly delimited,
   **untrusted** block (prompt-injection defense).
5. **Generation — `api/query/generate.py → generate_answer()`** — calls the
   configured chat provider (`_generate_openai()` or `_generate_ollama()`,
   temperature 0.1). If the model returns the `NOT_FOUND` token,
   `pipeline.py → _is_refusal()` detects it → `_refusal()`.
6. **Faithfulness check — `api/query/faithfulness.py → check_faithfulness()`** —
   splits the answer into sentences (`_split_sentences()`), asks a second LLM pass
   (`_judge_openai()` or `_judge_ollama()`) whether each sentence is backed by
   the sources, and computes the score (supported / total). If the judge fails,
   the answer is returned as "not verified" instead of pretending the score is
   trustworthy.
7. **Back in `api/main.py → query()`** — packs everything into `QueryResponse`
   (answer, `found`, faithfulness score, citations). The frontend renders the
   answer, the expandable sources, and the faithfulness light.

---

## Supporting modules (used by both flows)

| File | Responsibility |
|---|---|
| `api/config.py` | Load settings from `.env`, clamp values, derive the embedding dimension (`top_k`, `min_similarity`, models, upload limit). |
| `api/db.py` | Connection, schema init, the model-mismatch guard, `find_document_by_hash`, `list_documents`, `delete_document`. |
| `api/llm.py` | The shared OpenAI client and local Ollama REST helpers used by embedding, generation, and judging. |
| `api/security.py` | `RetrievedChunk` type + `build_context_block()` (untrusted-content isolation). |
| `api/eval.py` | `recall_at_k` (retrieval metric for the eval harness). |
| `api/schema.sql` | The database schema (`vector(N)` sized at init time). |

## Where do I look for…?

- **"the answer cited the wrong source"** → `query/retrieve.py` (what was
  retrieved) and `query/prompt.py` (how sources are numbered and framed).
- **"it refused / said not found"** → the relevance gate in `query/retrieve.py`
  and `_is_refusal` / `_refusal` in `query/pipeline.py`.
- **"the trust score looks off"** → `query/faithfulness.py`.
- **"chunks look wrong / citations point to the wrong place"** →
  `ingest/chunk.py` and the offsets in `ingest/extract.py`.
- **"a re-upload re-embedded everything"** → the dedup in `ingest/pipeline.py`.

Everything runs through the two conductors — start there, then step into the
module for the phase you care about.

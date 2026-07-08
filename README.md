# Grounded RAG Assistant

A local-first, **verifiable** RAG assistant. Ask questions about your own
documents and get answers built **only** from those documents, where **every
claim is cited** and unsupported claims are flagged. When the answer is not in
your documents, it says so instead of making something up.

> Most "chat with your documents" tools lead with the chat. This one leads with
> **trust**: answers you can verify, sources you can expand to read the cited
> passage, and a faithfulness check that shows when a sentence is not backed by
> the text.

<br>

<p align="center">
  <img src="docs/screenshot.png" alt="Grounded RAG Assistant UI" width="820">
</p>

<br>

This is also a **learning project**. The code is deliberately small and free of
heavy frameworks (no LangChain) so the RAG mechanics stay visible. Comments point
to the concept notes in [`docs/`](docs/).

## Features

- **Grounded answers**: the model may only use your documents; it says "I could
  not find this in the provided documents" instead of guessing.
- **Verifiable citations**: every claim carries a `[n]` marker; each cited
  source shows the document, page, and a short preview you can expand to read the
  full cited passage, plus its similarity to your question.
- **Faithfulness check**: a second pass scores how well each sentence is backed
  by the sources and flags the ones that are not (or reports "not verified" if
  the check itself could not run).
- **Relevance gate**: weak retrieval hits are dropped; if nothing is relevant the
  answer is "not found" without spending a generation call.
- **Local-first**: bring your own OpenAI key with `PROVIDER=cloud`, or run fully
  local with Ollama via `PROVIDER=local`.
- **Prompt-injection aware**: retrieved text is treated as untrusted data, kept
  separate from the system rules.

## How it works

Two pipelines (design in [`docs/architecture.md`](docs/architecture.md); a
file-by-file, function-level map in [`docs/code-walkthrough.md`](docs/code-walkthrough.md)):

- **Ingest:** `extract -> chunk -> embed -> store` turns a document into
  searchable vectors in Postgres/pgvector.
- **Query:** `retrieve -> generate -> faithfulness check` turns a question into a
  grounded, cited answer with a trust score.

## Tech

Python + FastAPI, Postgres + pgvector, OpenAI or local Ollama via a
single `PROVIDER` switch, and a small React + Vite frontend under `web/`.

## Prerequisites

- Python 3.11+
- Docker (for the Postgres + pgvector database)
- An OpenAI API key for the default `cloud` provider (bring your own), or Ollama
  for the fully local mode

## Setup (first time)

```bash
# 1. Configure: copy the env file, then choose cloud or local in .env
cp .env.example .env

# 2. Python dependencies
python -m venv .venv
source .venv/Scripts/activate   # Windows (Git Bash); elsewhere: source .venv/bin/activate
pip install -r requirements.txt

# 3. Frontend dependencies
cd web && npm install && cd ..
```

## Run it

You need three things: the database (runs in the background), the API, and the
frontend. The API and the frontend each need their own terminal.

```bash
# 1. Database (Docker Desktop must be running)
docker compose up -d db

# 2. API
source .venv/Scripts/activate   # if not already active
uvicorn api.main:app --reload

# 3. Frontend (new terminal)
cd web && npm run dev
```

Then open the app at <http://localhost:5173>.

On a brand-new database, initialize the schema once:
`curl -X POST http://localhost:8000/admin/init-db`. You can also check the API
directly at <http://localhost:8000/health> or the interactive docs at
<http://localhost:8000/docs>.

### Local Ollama mode

For fully local mode, run Ollama through Docker Compose, pull an embedding model
and a chat model, then set the provider in `.env`:

```bash
docker compose up -d db ollama
docker compose exec ollama ollama pull nomic-embed-text
docker compose exec ollama ollama pull llama3.1
```

```env
PROVIDER=local
EMBEDDING_MODEL=nomic-embed-text
CHAT_MODEL=llama3.1
OLLAMA_BASE_URL=http://localhost:11434
```

`CHAT_MODEL` can be any Ollama chat model you have pulled locally. Changing
`CHAT_MODEL` does not require re-indexing; changing `EMBEDDING_MODEL` does.
The `ollama-data` Docker volume stores pulled models across container restarts.

On CPU-only machines, local generation can be slow. For faster local testing,
lower `TOP_K` and disable the second LLM-based verification pass:

```env
TOP_K=3
FAITHFULNESS_ENABLED=false
```

The answer still shows citations, but the faithfulness badge will say "Not
verified" because the expensive second pass is skipped.

If Docker can expose an NVIDIA GPU to containers, start Ollama with the optional
GPU override:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d ollama
```

Check `docker compose logs ollama`: GPU acceleration is active only if Ollama no
longer reports `inference compute ... cpu`.

### Stopping

- API and frontend: `Ctrl+C` in their terminals.
- Database/Ollama: `docker compose stop db ollama` (your data and pulled models
  persist in Docker volumes, even after `docker compose down`).

## Using it

Upload a `.txt`, `.md`, or `.pdf` in the sidebar, then ask questions in the
conversation. Each answer is built only from your documents, with `[n]` citations
and a faithfulness badge; each cited source lists the document, page, and
similarity, and expands to the passage it is based on. Click documents in the
sidebar to search only those. Answers follow the language of your question.

## Configuration

All settings live in `.env` (see `.env.example`). The one strategic knob is
`PROVIDER` (`cloud` vs. `local`). In local mode, `CHAT_MODEL` is the Ollama chat
model name. The embedding model is a commitment: changing it later requires
re-indexing, because vectors from different models are not
comparable (explained in [`docs/concepts.md`](docs/concepts.md), section B3).

## Project structure

```text
api/
  main.py         FastAPI app and routes
  config.py       settings from .env; derives the embedding dimension
  db.py           connection, schema init, model-mismatch guard
  schema.sql      database schema (vector size filled in at init)
  security.py     treat retrieved content as untrusted (prompt-injection defense)
  eval.py         retrieval metrics (recall@k)
  ingest/         extract -> chunk -> embed -> store
  query/          retrieve -> prompt -> generate -> faithfulness
docs/             architecture and concept notes
web/              React + Vite frontend (chat UI: citations + trust light)
tests/            pytest suite for the deterministic parts
```

## Tests

The deterministic parts (chunking offsets, config/dimension, extraction,
prompt/security, eval, faithfulness scoring) are covered by a fast pytest suite
that needs no database or API key. These are deterministic by design; the
embedding and LLM calls are the only non-deterministic parts (see the
[determinism boundary](docs/architecture.md) in the architecture notes):

```bash
python -m pytest
```

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — architecture and data flow.
- [`docs/code-walkthrough.md`](docs/code-walkthrough.md) — which file/function
  does what, following a request end to end.
- [`docs/concepts.md`](docs/concepts.md) — beginner-friendly concept notes: LLMs,
  embeddings, RAG, vector databases, evaluation, security.
- [`docs/roadmap.md`](docs/roadmap.md) — planned extensions and follow-up work.

## Limitations

Honest scope of the current version:

- **Text only.** Scanned/image PDFs have no extractable text and need OCR, which
  is not supported (the upload is rejected with a clear message). DOCX and URL
  ingestion are not implemented yet.
- **Cloud provider sends data to OpenAI.** With the default `PROVIDER=cloud`,
  your questions and the retrieved document chunks are sent to OpenAI's API for
  embedding and generation. Use `PROVIDER=local` with Ollama when documents and
  questions must stay on your machine.
- **Language following is prompt-based.** The assistant is instructed to answer
  in the same language as the question, but small local models may occasionally
  drift.
- **No conversation memory.** Each question is answered on its own (grounded
  independently); there is no follow-up/multi-turn context. This is deliberate.
- **Faithfulness is a heuristic.** The trust score comes from an LLM judge, not a
  formal proof. It is a strong signal, not a guarantee; treat "not verified" and
  flagged sentences as prompts to check the cited source yourself.

## License

MIT. See [LICENSE](LICENSE).

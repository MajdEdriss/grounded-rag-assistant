# Architecture sketch: Grounded RAG Assistant

> **Living reference.** On every change to the concept, architecture, or flow,
> this file is kept in sync. It is the single source of truth for the project.
>
> The name is deliberately **descriptive** (not a brand): "Grounded" = the core
> principle (an answer that is backed rather than guessed), "RAG Assistant" = the
> kind of application. Repo/slug: `grounded-rag-assistant`. License: **MIT**.
>
> **Learning orientation:** this project also serves as a learning project.
> Rules: code **entirely in English**, but with **instructive comments** (the
> why, not just the what). Concept knowledge is captured in the docs, above all
> [`concepts.md`](concepts.md) (a growing collection of explained terms).

Status: 2026-07-06 · Running end-to-end (ingest + query + chat UI),
31 tests passing, evaluated on real documents (see §14).

---

## 1. Positioning (the core in one sentence)

**Reliable RAG that proves it does not lie, and does not leak customer data.**

The market for "chat with your documents" is crowded (AnythingLLM, Onyx,
PrivateGPT, RAGFlow, Kotaemon). We do **not** compete on feature breadth, but on
**one stance: trust through verifiability.** Others lead with "chat". We lead
with "you can trust every answer, and we show you why".

Three load-bearing themes, two measured supporting roles:

| Role | Theme | What it concretely means |
|---|---|---|
| Backbone | **Accuracy** | grounding, good chunking, reranking, **a measurable eval score** |
| Pillar | **Security** | prompt-injection resistant, untrusted content isolated, local-first, PII-aware |
| Amplifier | **UI** | makes accuracy visible: highlighted source spans, faithfulness light, retrieval inspector |
| Supporting | Performance | streaming answers, HNSW index, async. Polish, not a headline |
| Supporting | Flexibility | exactly **one** strategic switch cloud<->local, otherwise deliberately opinionated |

**Guiding rule:** depth on one theme beats breadth across five. Every feature
decision is checked against "does this strengthen trust in the answer?".

---

## 2. Non-goals (deliberate scope boundaries)

- **No hosted demo.** Open source, runs locally, bring-your-own-API-key.
- **No kitchen sink.** No 20 configuration sliders, no plugin marketplaces, no
  multi-tenant SaaS. Opinionated defaults.
- **No feature race** against funded teams. We win on stance.
- **No custom model training.** We use existing embedding/LLM APIs.

---

## 3. Target user & use case

People with **sensitive or important documents** who **need to be able to trust**
an answer: consultants, law firms, auditors, small teams with a knowledge base.
They do not want "yet another chatbot", but: "a question about my docs, an answer
**only** from the docs, with a citation I can open, and a warning when something
is not covered."

**Core interaction:** load documents locally -> index once -> ask forever -> a
backed answer with a faithfulness light.

---

## 4. Architecture overview

```text
INGEST
[Upload/CLI] -> [Extract] -> [Chunking (structure-aware)] -> [Embedding] -> [pgvector]
                                                                   |
QUERY                                                              |
[Chat UI] -> [Query API] -> [Retrieve top-k] -> [Rerank] -> [Build context]
                                                              |
                              [Grounding prompt (untrusted-isolated)] -> [LLM] -> [Answer + span citations]
                                                              |
                                                   [Faithfulness check] -> [Light: covered / uncovered]
```

Two clearly separated pipelines (ingest offline/reusable, query online), with a
lean frontend in front. Everything starts locally via Docker.

For a file-by-file, function-level map of the flows below (which module and
function does each step), see [`code-walkthrough.md`](code-walkthrough.md).

---

## 5. Tech stack

| Layer | Choice | Why |
|---|---|---|
| API | **Python + FastAPI** | async, OpenAPI for free, the right language for an AI role |
| Vector DB | **Postgres + pgvector** (Docker) | vector **+** SQL filters combinable, local-first, EU-friendly |
| Embeddings | OpenAI `text-embedding-3-small` or Ollama `nomic-embed-text` | the one cloud<->local switch |
| LLM | OpenAI `gpt-4o-mini` or a selectable Ollama chat model | cheap, swappable, BYO key/local |
| Rerank | Cross-encoder, `sentence-transformers` (**planned**, stage 2) | optional, improves accuracy |
| Frontend | React + Vite + TS | shows frontend craft, makes trust visible |
| Orchestration | Docker Compose | one command, everything runs locally |

**Identifiers/code in English**, display text bilingual (DE/EN) as in the other
projects.

---

## 6. Data model (pgvector)

```sql
-- documents: one row per uploaded document
documents(
  id, name, source_type,   -- 'pdf' | 'docx' | 'md' | 'txt'
  bytes, sha256,           -- dedup / re-ingest detection
  created_at
)

-- chunks: the searchable core; metadata makes span citations possible
chunks(
  id, document_id,
  content,                 -- chunk text
  embedding vector(N),     -- N = dimension of the active embedding model,
                           --     derived from config at init time (see below)
  ord,                     -- order within the document
  page,                    -- page (PDF) for jumping into the original
  char_start, char_end,    -- character offset in the original text -> exact span
  section                  -- nearest heading (context)
)
-- Index: HNSW on embedding (Cosine)

-- index_meta: 1 row, records what we indexed with -> mismatch detection
index_meta(
  embedding_model,         -- e.g. 'text-embedding-3-small'
  dimension,               -- e.g. 1536
  created_at
)

-- query_log: optional, for eval + traceability
query_log(
  id, question, answer,
  retrieved_chunk_ids, faithfulness_score,
  created_at
)
```

The key to the USP sits in `page`, `char_start`, `char_end`: with these the UI
shows **the exact passage**, not just "source: doc 3".

**Embedding dimension is dynamic (option 1 + 2):** the `vector(N)` column is
created at first init with the dimension of the configured model. `index_meta`
stores the model name + dimension. If the app starts with a different model than
indexed, it detects the mismatch and **refuses the query with a hint to
re-index**, instead of mixing incomparable vectors. Why this is needed: see
[`concepts.md`](concepts.md).

---

## 7. Flow A: Ingest (document -> searchable)

1. **Upload / CLI:** file in (PDF, DOCX, MD, TXT). Check `sha256` -> already
   present? then skip or re-index.
2. **Extract:** extract text (`pypdf`, `python-docx`), **preserving page and
   character offsets** (prerequisite for span citations).
3. **Chunking:** structure-aware (at headings/paragraphs), 200-500 tokens, 10-20%
   overlap. Keep tables/code separate. Each chunk inherits `page`, `char_start`,
   `char_end`, `section`.
4. **Embedding:** per chunk (cloud/OpenAI or local/Ollama).
5. **Store:** chunk + vector + metadata in pgvector. Reusable, indexed once.

Progress is streamed (many docs = feedback instead of a black box).

---

## 8. Flow B: Query (question -> backed answer)

1. **Embed the question** (same model as ingest).
2. **Retrieval:** top-k via cosine ANN (HNSW). Optional metadata filter (only
   certain documents).
3. **Rerank (optional):** a cross-encoder orders the k hits by real relevance ->
   less noise in the context.
4. **Build context:** the best chunks + their source metadata. Each chunk gets a
   citation ID `[1]`, `[2]`.
5. **Grounding prompt:** the system prompt enforces: "Answer **only** from the
   context. Cite every statement as `[n]`. If it is not contained: say 'not found
   in the documents'." Low temperature. **Retrieved text is marked as untrusted**
   (see §9).
6. **Answer + citations:** the LLM answer with `[n]` references -> the UI shows
   the cited sources **per citation** with pages. `char_start/char_end` are
   stored; span-exact highlighting is a later stage.
7. **Faithfulness check:** a second, cheap pass checks sentence by sentence "is it
   covered by the context?" -> **light:** covered (green) / partial (yellow) /
   uncovered (red). Uncovered sentences are marked in the UI.

---

## 9. Security in detail (the second pillar)

Core assumption: **retrieved document content and user input are untrusted.**
Almost all local-RAG clones ignore this. We do not.

- **System vs. data prompt separated.** Retrieved text sits in a clearly
  delimited block; instructions from within it are ignored (explicit directive +
  structural separation).
- **Prompt-injection awareness:** retrieved text must not override the system
  rules. An optional input scan for suspicious patterns.
- **Local-first / data residency:** nothing leaves the machine except the API
  calls the user deliberately configures. With `PROVIDER=local`, embeddings,
  generation, and the faithfulness check go through the local Ollama API.
- **PII-aware:** no persistence of raw prompts to third parties; the API key
  comes only from `.env`/environment, is never logged, never in the repo.
- **Least privilege:** no automatic tool execution. Pure Q&A, no actions without
  the user.

---

## 10. Accuracy & eval (the backbone)

Accuracy without measurement is marketing. Hence a **built-in mini eval
harness:**

- **Retrieval:** `recall@k` against a small reference set (question -> expected
  source chunks).
- **Generation:** **faithfulness/groundedness** (is every statement covered?) and
  answer relevance.
- **Visible:** the scores appear in the UI and in `query_log`, not just in tests.

Levers for accuracy: structure-aware chunking, overlap, reranking, optionally
hybrid (BM25 + vector) in stage 2.

This also answers the enterprise question "how do you measure RAG quality?" with
running code instead of a claim.

---

## 10·A Determinism boundary

A deliberate line runs through the system: a **deterministic shell around two
non-deterministic external calls** (embedding + LLM). Knowing which side a
component sits on is what makes the project both testable and honest about what
it can guarantee.

**Deterministic** (same input -> same output; exactly what the test suite covers,
no DB or API key needed):

- extraction with page/char offsets, structure-aware chunking, sha256 dedup;
- config loading + value clamping, the model-mismatch guard;
- the relevance gate and citation re-numbering (given the similarities);
- prompt/context assembly and the system/data separation;
- refusal-token detection, sentence splitting, the faithfulness *arithmetic*
  (score = supported / total), recall@k;
- request validation and the size/no-text guards (413, 422).

**Non-deterministic** (the two external calls, plus one approximation):

- **embeddings** (OpenAI): near-stable per model, not bit-identical; a model
  change invalidates the index (hence the `index_meta` guard).
- **answer generation** (`temperature=0.1`): low for faithfulness, but LLM APIs
  are not guaranteed reproducible even at temperature 0, so the answer *text*
  varies.
- **the faithfulness judge**: a second LLM call, so its per-sentence verdicts
  vary (the arithmetic over them does not).
- **ANN retrieval** (HNSW): approximate nearest neighbor; practically stable on
  small corpora, but top-k can shift at the margin (it trades a little exactness
  for speed).

The consequence is the whole verifiability stance (§1): we do not pretend the LLM
is deterministic. We **constrain** it (grounding prompt, low temperature,
NOT_FOUND token) and then **check its output with deterministic logic** (citations
to exact offsets, the relevance gate, the faithfulness score). The
non-deterministic core produces; the deterministic shell controls and tests it.

---

## 11. UI concept (makes trust visible) - implemented

The UI is the amplifier: it shows what the engine backs. Implemented as a **chat
layout** in a reference look (React + Vite + TS, `web/`; floating card app, white
sidebar, periwinkle, **Poppins**):

- **A scrollable history** of question/answer cards (avatar + sender label
  "G.R.A", action row Copy/Regenerate), the composer at the bottom as a floating
  pill (auto-growing textarea, Enter sends / Shift+Enter new line). Deliberately
  **no conversation memory** across questions (each answer grounded on its own).
- **Answer with inline citations** `[n]` and a **faithfulness light** (green/
  yellow/red + score; **"Not verified"** when the check pass did not run; **"Not
  in documents"** on a refusal). Uncovered sentences are listed.
- **Verifiable sources per citation:** for each `[n]` a row with `file · page ·
  % match` and a **truncated excerpt (max 160 characters + "...")**, expandable
  via "Show more" to the full chunk text. Only actually cited sources are shown.
- **Sidebar = document list + search scope:** metadata (type/chunks/date), upload
  with progress/processing spinner, delete (with confirmation); a click selects
  documents as the scope (a pgvector metadata filter). "New chat" clears the
  history; the footer has a theme toggle + the active provider/model.
- **Question-language answers** (the assistant is instructed to answer in the
  same language as the question). A11y:
  un-nested buttons, focus rings; `prefers-reduced-motion` respected.
  `VITE_API_BASE` configurable.
- **Later:** span-exact highlighting **within** the chunk per `[n]`, a
  **glass-box retrieval view** (see §11·A), conversation memory.

---

## 11·A Glass-box retrieval view (planned, not MVP)

> **Why this sketch exists.** The obvious idea was a *knowledge tree* (entities +
> relations from the docs as a graph). **Deliberately rejected:** such a graph
> comes from LLM extraction, so it is non-deterministic and partly guessed,
> exactly the opposite of our USP. A pretty tree with half-invented edges
> undermines the core statement "I invent nothing". Instead we show the **actual**
> structure + the **actual** retrieval process. Nothing guessed, everything from
> the DB.

**Idea:** make retrieval visible, the step that is otherwise the black box. This
is the "glass-box" amplification from §1 (the UI makes accuracy visible) and pays
directly into reliability instead of diluting it.

**Two views, both from existing data:**

1. **Structure view (static, per document).** A tree from what is already in the
   index: `document -> sections (section) -> chunks (ord, page)`. It shows the
   user *what* the system made of their document: how finely chunked, which
   headings were detected, how many chunks per page. No interpretation, a pure
   projection of the `chunks` table.

2. **Retrieval trace (dynamic, per question).** Toggleable after each answer:
   *which* chunks were retrieved for the question, with a **% match** (cosine),
   which were **above** the relevance gate (`min_similarity`) and made it into
   the context, which were **below** and discarded. It makes visible *why* the
   answer came out as it did, and why a refusal happened (nothing above the
   threshold).

**Data situation: already present.** `section`, `ord`, `page`,
`char_start/char_end` sit per chunk in the DB; the similarity already comes from
`retrieve` (the same one shown by the source excerpts in §11). Both views need
**no extra LLM call** and no new extraction, only a read endpoint (`GET
/documents/{id}/structure`) plus the similarities already contained in the
`/query` response (possibly including the *discarded* hits that are filtered out
today).

**Honesty principle (the non-negotiable):** the view shows **only verifiable
facts**, chunk boundaries, pages, headings, cosine values. No invented topic
clusters, no guessed relations. As soon as an edge would need interpretation, it
does not belong in it.

**Rough UI idea** (floating/expandable, not always visible):

```text
Retrieval for "When was the invoice issued?"
────────────────────────────────────────────────
 in context (>= 0.12)
   [1] invoice.pdf · p.1 · "Invoice date ..."      0.71 ████████░░
   [2] invoice.pdf · p.1 · "Service period ..."    0.38 ████░░░░░░
 discarded (< 0.12)
       invoice.pdf · p.2 · "Payment terms ..."     0.09 █░░░░░░░░░
```

**Scope discipline:** explicitly **stage 2**, not MVP. Only once the core story
(backed answer + faithfulness + verifiable source excerpts) is solid and tested.
The *decision* ("knowledge graph rejected because I cannot back its edges;
retrieval transparency instead") carries more than the feature itself, it is
exactly the reliability mindset the project is meant to demonstrate.

---

## 12. Configuration & flexibility (measured)

Exactly **one** strategic switch, otherwise opinionated defaults:

- **`PROVIDER=cloud|local`**
  - `cloud`: OpenAI (BYO key in `.env`). The default mode.
  - `local`: Ollama (embeddings + LLM local, nothing leaves the machine).
    `CHAT_MODEL` selects the local Ollama chat model.
- Fine-tuning via `.env` with sensible defaults **clamped at load** (not as UI
  sliders): `TOP_K` (8), `CHUNK_TOKENS`/`CHUNK_OVERLAP`,
  **`RETRIEVAL_MIN_SIMILARITY`** (0.12, the relevance gate), **`MAX_UPLOAD_MB`**
  (25).

**UI-side query option** (deliberately minimal, high value): **document scope**
(`document_ids` -> search only selected documents), which goes through `/query`
into `retrieve`. Answers follow the question language by prompt instruction;
small local models may occasionally drift.

---

## 13. Performance (polish, not a headline)

- **Streaming answers** (Server-Sent Events) -> perceived latency drops.
- **HNSW index** on pgvector for fast ANN search.
- **async** FastAPI, embeddings batched at ingest.
- Honest: the bottleneck is the LLM call, not the vector search. We optimize
  where it counts and claim no more.

---

## 14. Project structure (scaffolded, as of 2026-07-04)

Implemented. `security` and `eval` are deliberately **flat modules** (not their
own packages), `schema.sql` sits next to `db.py`.

```text
grounded-rag-assistant/
  docs/
    architecture.md         # this file
    concepts.md             # learning/knowledge base (terms explained)
  api/                      # Python / FastAPI
    main.py                 # app + routes (/health, /admin/init-db, /ingest, /query)
    config.py               # settings from .env; derives the embedding dimension
    db.py                   # connection, schema init, model-mismatch guard
    schema.sql              # DDL, vector(__DIM__) replaced at init
    security.py             # untrusted-content isolation (prompt injection)
    eval.py                 # recall@k (retrieval metric)
    llm.py                  # shared OpenAI client + local Ollama REST helpers
    ingest/                 # extract, chunk, embed, store, pipeline
    query/                  # retrieve, prompt, generate, faithfulness, pipeline
  web/                      # React + Vite + TS chat UI
  tests/                    # pytest (deterministic parts)
  docker-compose.yml        # postgres+pgvector (db on host port 5433)
  .gitignore  .gitattributes
  .env.example              # BYO key, PROVIDER switch
  requirements.txt  pytest.ini
  README.md                 # EN, setup + run + usage
  LICENSE                   # MIT
```

**Status (2026-07-07):** both pipelines + the frontend run end-to-end over HTTP,
evaluated on real documents (course PDF 19/20, invoice 20/22).
- **Ingest:** `extract -> chunk -> embed (OpenAI or Ollama) -> store (pgvector)`, **dedup
  before embedding** (a hash check saves API on re-upload), a hard chunk cap
  (large-PDF fix), PDF text cleanup, an **upload size limit** (chunked read ->
  413).
- **Query:** `retrieve (pgvector <=>, optional scope, **relevance gate**
  min_similarity) -> generate (grounded, question-language, token-based refusal via a
  NOT_FOUND token -> found flag) -> faithfulness (score, **"not verified"** on
  judge failure instead of a false 100%)`, model-mismatch guard.
- **Frontend:** chat layout (reference look, Poppins), sidebar scope + metadata,
  **verifiable source excerpts** (expandable + % match), Copy/Regenerate, dark
  mode, upload progress, a11y. **37 tests passing** (incl. dedup, config clamps,
  faithfulness fallback, upload-413, no-extractable-text 422).

**Still open (stage 2 / polish):** reranking (C8), hybrid search (C9),
span-exact highlighting **within** the chunk per `[n]`, the
glass-box retrieval view (§11·A), conversation memory, sender/recipient
disambiguation on forms, a README screenshot.

---

## 15. Scope cut / roadmap

**MVP (build first):**
- Ingest PDF + MD -> chunking with offsets -> pgvector.
- Query: top-k retrieval -> grounding prompt -> answer **with citations**.
- "Not found" honestly.
- A faithfulness light (even simple).
- A minimal, clean UI (chat + verifiable, expandable source excerpts).
- `PROVIDER=cloud` runnable, Docker Compose, README.

**Stage 2 (tellable as "this is how I extend it"):**
- Reranking (cross-encoder), hybrid retrieval (BM25 + vector).
- A full eval harness with a reference set + scores in the UI.
- DOCX/URL ingest, local-model polish, provider-specific health diagnostics.
- The glass-box inspector built out, a metadata filter in the UI.

**Later / product sharpening (idea only):**
- A vertical niche where trust is critical (financial/audit/contract docs), docks
  onto FinScope.

---

## 16. OSS aspects

- **Bring-your-own-API-key:** no vendor lock-in, no hosting requirement, no
  running cost for the user beyond their own key.
- **Local-first:** clone, set `.env`, `docker compose up`, it runs.
- **License:** MIT.
- **Repo audience:** people who want to run RAG with verifiability themselves,
  without trusting a cloud.

---

## 17. Decisions

**Made:**
- **Name:** "Grounded RAG Assistant" (descriptive, not a brand). Slug
  `grounded-rag-assistant`.
- **License:** MIT.
- **Embedding dimension (option 1 + 2):**
  1. **Fixed at config time.** Provider/model from `.env`, the dimension derived
     from it, the `vector(N)` column created at first init. One active embedding
     model per installation.
  2. **Safe switching.** The model name is stored in the metadata. On a model
     switch without a re-index, **the app detects the mismatch and warns/refuses**
     instead of silently returning wrong hits. A model switch always means a clean
     re-index (documented). Explanation: see
     [`concepts.md` -> Embeddings & dimensions](concepts.md).

**Still open:**
- Faithfulness check: a dedicated LLM pass vs. a lightweight local NLI model.
- Frontend depth for the MVP (how much span-highlight polish to invest now).

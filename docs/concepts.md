# Concepts (learning notes / knowledge base)

> A growing knowledge base around LLMs, RAG, and this project. Goal: understand
> it once as a beginner, look it up later. Each entry usually follows the format:
> **What is it? (often with an analogy) -> Why does it matter here? -> Consequence
> for the code.**
>
> This document may grow freely. Add new terms at the bottom of the matching
> section.

## Contents

- **A. LLM & NLP basics** - A1 NLP · A2 LLM · A3 Token · A4 Tokenization · A5 Context Window · A6 Parameters/Model size · A7 Transformer & Attention · A8 Inference · A9 Prompt (System/User) · A10 Temperature & Sampling · A11 Zero-/Few-Shot · A12 Hallucination · A13 Prompting vs. Fine-Tuning vs. RAG · A14 Base vs. Instruct model
- **B. Embeddings & vectors** - B1 Vector · B2 Embedding · B3 Dimensions · B4 Vector space · B5 Similarity measures (Cosine, Dot, L2) · B6 Semantic vs. keyword search · B7 Matryoshka
- **C. RAG pipeline** - C1 RAG · C2 Ingestion · C3 Chunking · C4 Overlap · C5 Retrieval · C6 top-k · C7 ANN · C8 Bi- vs. Cross-Encoder / Reranking · C9 Hybrid search & BM25 · C10 Query rewriting & HyDE · C11 Parent-Document / Small-to-Big · C12 Metadata filter · C13 Context assembly · C14 Grounding · C15 Faithfulness · C16 Citations/Attribution
- **D. Vector DB & index** - D1 Vector database · D2 pgvector · D3 HNSW · D4 IVFFlat · D5 Recall-vs-latency
- **E. Evaluation** - E1 Why eval · E2 recall@k / precision · E3 MRR & nDCG · E4 Faithfulness score · E5 Answer relevance · E6 Golden dataset · E7 Ragas
- **F. Agents & orchestration** - F1 Chain vs. Agent · F2 Tool use / Function calling · F3 ReAct · F4 Router/Planner · F5 LangChain/LlamaIndex/n8n
- **G. Security** - G1 Prompt injection · G2 Jailbreak · G3 Untrusted content · G4 Least privilege · G5 PII & data leakage · G6 Guardrails
- **H. Models, providers & operations** - H1 API key / BYO · H2 OpenAI & co. · H3 Ollama / local models · H4 Cloud AI (Azure/Vertex/Bedrock) · H5 Cost & token pricing · H6 Streaming (SSE) · H7 Rate limiting & caching
- **I. Project stack** - I1 FastAPI · I2 REST & OpenAPI · I3 async · I4 Postgres · I5 Docker & Compose · I6 sentence-transformers · I7 .env / Config

---

# A. LLM & NLP basics

### A1. NLP (Natural Language Processing)
**What?** The subfield of AI that works with human language: understanding,
searching, summarizing, classifying, generating. **Here:** our whole project is
NLP; RAG is an NLP application.

### A2. LLM (Large Language Model)
**What?** A very large neural network trained to predict the **next word** (more
precisely: token). From that single ability comes apparent "understanding",
writing, answering. Examples: GPT-4o, Claude, Llama. **Important:** an LLM does
not "look things up"; it produces plausible text. That is why it can hallucinate
(A12). **Here:** the LLM phrases the answer, **but** only from the context we
supply via RAG.

### A3. Token
**What?** The smallest unit an LLM sees text in. Not a whole word, often a word
fragment. Rule of thumb for English: ~4 characters or ~0.75 words per token.
"Grounding", for example, may split into `Ground` + `ing`. **Why does it
matter?** Everything is measured in tokens: context size, cost, chunk length.
**Consequence:** we think in tokens, not characters, when sizing chunks (C3).

### A4. Tokenization
**What?** The process of splitting text into tokens (and back). Every model has
its own tokenizer. **Here:** relevant for counting (does the context fit the
context window? A5) and for chunking.

### A5. Context Window
**What?** The maximum amount of tokens an LLM can process **at once** (input +
output combined). Analogy: the model's working memory/desk. When it is full, you
must trim. Modern models: from 8k to over 1 million tokens. **Why does it
matter?** RAG exists **because** of this limit: we cannot dump in "all
documents", we must select the **relevant** passages. **Consequence:** retrieval
(C5) + top-k (C6) ensure only the best chunks fit into the prompt.

### A6. Parameters / Model size
**What?** The "tuning knobs" in the network, learned during training. "7B" = 7
billion parameters. More parameters = usually more capable, but slower and more
expensive/larger. **Here:** relevant for local models (H3): a 7B model runs on a
laptop, a 70B model not comfortably.

### A7. Transformer & Attention
**What?** The architecture behind almost all modern LLMs (2017, "Attention is
all you need"). **Attention** = the mechanism by which the model decides which
other words in the sentence matter for the current word. Analogy: reading "the
bank by the river", "bank" looks at "river" to disambiguate its meaning.
**Here:** background knowledge; you do not have to implement it, but in an
interview you should be able to place "transformer/attention" roughly.

### A8. Inference
**What?** **Using** a finished, trained model (producing an answer), as opposed
to **training** (building the model in the first place). **Here:** we only do
inference (via APIs or locally); we train nothing.

### A9. Prompt (System vs. User prompt)
**What?** The text we give the LLM. **System prompt** = the rules/role ("Answer
only from the context, cite sources"). **User prompt** = the concrete
question/data. **Why does it matter?** The separation is grounding **and**
security: rules live in the system part, not mixed with (untrusted) data.
**Consequence:** in `query/` we build the prompt in a structured way: system
rules, then a clearly delimited context block, then the question (see G1/G3).

### A10. Temperature & Sampling
**What?** Knobs for how "creative" or random the model picks the next token.
**Temperature** low (0-0.3) = focused, predictable; high = creative, riskier.
**top-p** (nucleus sampling) = similar, limits the choice to the most likely
tokens. **Here:** we use **low temperature** because we want faithful,
verifiable answers, not imagination. **Consequence:** a fixed, low temperature
value in the generation call.

### A11. Zero-Shot / Few-Shot / In-Context Learning
**What?** **Zero-shot** = pose the task without examples. **Few-shot** = put a
few examples in the prompt so the model picks up the pattern. **In-context
learning** = the umbrella term: the model "learns" only for this one prompt from
the supplied context, without changing its weights. **Here:** RAG is essentially
in-context learning with **retrieved** context.

### A12. Hallucination
**What?** When an LLM outputs something **convincing but false/invented**. Not a
bug, but a consequence of it producing plausible text instead of looking up
facts. **Here:** enemy number one. The entire USP is "it proves it is not
lying". **Consequence:** grounding prompt + faithfulness check (C15) + permission
to "say 'unknown'".

### A13. Prompting vs. Fine-Tuning vs. RAG
**What?** Three ways to adapt a model to a task. **Prompting** = just give
instructions (cheap, instant). **Fine-tuning** = retrain the model on your own
data (expensive, changes behavior/style, but poor for "current knowledge").
**RAG** = fetch knowledge **at runtime** (current, verifiable, no training).
**Why does it matter?** A common interview/design question. **Rule of thumb:**
for "answers about my documents with citations", **RAG** is right, not
fine-tuning.

### A14. Base vs. Instruct model
**What?** A **base model** can only continue text. An **instruct** (or chat)
model was additionally trained to **follow instructions**. **Here:** we always
need an instruct/chat model (it must follow our grounding rules).

---

# B. Embeddings & vectors

### B1. Vector
**What?** Simply a list of numbers, e.g. `[0.12, -0.87, ...]`. You can see it as
a point or arrow in a space. **Here:** every piece of text becomes a vector so
computers can compare "meaning".

### B2. Embedding
**What?** An embedding turns a piece of text into a **vector** that encodes its
**meaning**. Analogy: you describe a color with 3 numbers (RGB); meaning is more
complex, so the model uses hundreds/thousands of numbers. **Key idea:** texts
with similar meaning produce similar vectors, so they lie close together.
**Here:** the basis of semantic search (B6). **Consequence:** in `ingest/` embed
every chunk, in `query/` embed the question, then compare.

### B3. Dimensions
**What?** How many numbers a vector has. "1536 dimensions" = 1536 numbers. More
dimensions = more capacity for nuance, but more memory/compute.

**The hard rule:** vectors of **different length** or from **different models**
are not comparable. The embedding model is a **commitment**: switching models =
re-index everything.

| Model | Location | Dim. |
|---|---|---|
| OpenAI `text-embedding-3-small` | Cloud | 1536 |
| OpenAI `text-embedding-3-large` | Cloud | 3072 |
| `nomic-embed-text` (Ollama) | local | 768 |
| `all-MiniLM-L6-v2` | local | 384 |

**Consequence for the code (decision: option 1 + 2):** derive `vector(N)` at
init from the configured model; `index_meta` stores model + dimension; on a
model switch without re-index, detect the mismatch and refuse the query.

### B4. Vector space (embedding space)
**What?** The abstract space in which all embeddings live. Proximity in the space
= similarity in meaning. **Here:** search = "find the nearest neighbors in the
vector space".

### B5. Similarity measures (Cosine, Dot product, L2)
**What?** Different ways of asking "how close are two vectors". **Cosine
similarity** = measures the **angle** between two vectors (direction, not
length), value from -1 to 1. **Dot product** = angle **and** length. **L2 /
Euclidean** = straight-line distance between the points. **Here:** we use
**Cosine**, the robust standard for text embeddings. **Consequence:** HNSW index
(D3) on Cosine.

### B6. Semantic vs. keyword search
**What?** **Keyword search** finds exact words (classic, e.g. BM25). **Semantic
search** finds **meaning**, even with different words ("car" <-> "vehicle").
**Here:** the core of RAG is semantic search. **But:** keyword is often better
for names/IDs/codes. That is why **hybrid** (C9) is in stage 2.

### B7. Matryoshka (truncatable embeddings)
**What?** Some models (OpenAI `3-small/large`) let you request **fewer**
dimensions and truncate the vector without re-embedding. Analogy: matryoshka
dolls, where the first numbers already carry the coarsest information. **Here:**
trade accuracy for memory/speed, but only **within the same model**. Optional,
not MVP.

---

# C. RAG pipeline

### C1. RAG (Retrieval-Augmented Generation)
**What?** A pattern where the LLM does **not** answer from memory but first
searches matching passages in **your** documents (retrieval) and builds the
answer on them (generation). **Why does it matter?** The foundation of the app:
without retrieval just a guessing chatbot, with retrieval **verifiable** answers.
**Consequence:** two pipelines, `ingest/` and `query/` (sketch §7/§8).

### C2. Ingestion
**What?** The "document -> searchable" process: load, extract text, chunk, embed,
store. Happens once per document; the result is reusable. **Here:** the `ingest/`
module.

### C3. Chunking
**What?** Splitting a document into smaller pieces (**chunks**) before embedding
them. Reason: a whole document as one vector would be too coarse; small pieces
match the question more precisely. **Why does it matter?** Chunk quality
determines retrieval quality and thus accuracy. **Consequence:** cut in a
structure-aware way (at headings/paragraphs), 200-500 tokens, and carry `page` +
`char_start/char_end` per chunk (needed for span citations).

### C4. Overlap
**What?** Chunks share a few percent of text at the edges (10-20%). Analogy: with
torn book pages, leave a little duplicated at the tear so no sentence is cut in
half and thereby lost. **Here:** prevents an answer from getting lost right at a
chunk boundary.

### C5. Retrieval
**What?** Finding the most relevant chunks for a question: embed the question ->
find the most similar chunk vectors. **Here:** the heart of `query/`. Good
retrieval quality = half the battle against hallucination.

### C6. top-k
**What?** How many of the best hits we fetch back (e.g. top-5). Too few = the
answer lacks context; too many = noise and a full context window.
**Consequence:** `k` as a config value with a sensible default.

### C7. ANN (Approximate Nearest Neighbor)
**What?** "Approximate" neighbor search. Comparing all vectors exactly is too
slow at millions; ANN finds **almost** always the right neighbors, but very fast.
**Here:** that is why we build an HNSW index (D3). **Trade-off:** minimally less
accuracy for enormously more speed.

### C8. Bi-Encoder vs. Cross-Encoder (Reranking)
**What?** A **bi-encoder** embeds question and chunk **separately** and compares
vectors (fast, that is our normal retrieval). A **cross-encoder** reads question
**and** chunk **together** and scores relevance directly (more accurate, but
slow). **Reranking** = first fetch many candidates via bi-encoder, then sort the
top candidates more finely via cross-encoder. **Here:** an optional accuracy
lever (stage 2). **Consequence:** a `sentence-transformers` cross-encoder,
locally.

### C9. Hybrid search & BM25
**What?** Combine semantic search (vectors) **plus** keyword search. **BM25** = a
classic, proven keyword ranking algorithm. **Why?** Vectors are good for meaning,
bad for exact names/IDs/numbers; keyword is the reverse. Together they cover
both. **Here:** stage 2.

### C10. Query rewriting & HyDE
**What?** Techniques to improve the **question** before searching. **Query
rewriting** = rephrase/sharpen the question. **HyDE** (Hypothetical Document
Embeddings) = the LLM first produces an **invented sample answer** and searches
with its embedding (because an answer is often more similar to the target chunk
than the short question). **Here:** advanced, good to know for the interview, not
MVP.

### C11. Parent-Document / Small-to-Big retrieval
**What?** Search with **small** chunks (precise), but give the LLM the **larger**
surrounding section (more context). **Here:** a quality refinement for later.

### C12. Metadata filter
**What?** Restrict the vector search to a subset (only certain documents, only
2024, only type "contract"). **Here:** pgvector can combine vector + SQL `WHERE`,
which is exactly why it was chosen. **Consequence:** store metadata (doc_id,
date, type) alongside chunks.

### C13. Context assembly
**What?** Assemble the final context block for the prompt from the hit chunks,
giving each chunk a citation ID `[1]`, `[2]`. **Here:** the link between
retrieval and generation; this is where the later clickable sources originate.

### C14. Grounding
**What?** "Grounding": basing the answer on the actual source text instead of
guessing. **Here:** the core principle. **Consequence:** a grounding prompt
("only from context, cite, say 'unknown'") + low temperature.

### C15. Faithfulness
**What?** The **measure** of how much each statement in the answer is really
covered by the supplied context. High faithfulness = nothing invented. **Here:**
our visible trust indicator. **Consequence:** a second check pass that scores
"covered?" sentence by sentence -> traffic light in the UI.

### C16. Citations / Attribution
**What?** Link each statement to its source (`[1]` -> doc, page, exact
location). **Here:** the visible proof. **Consequence:** `char_start/char_end` in
the data model -> the UI highlights the exact passage.

---

# D. Vector database & index

### D1. Vector database
**What?** A database that stores **vectors** and finds the most similar ones very
fast. Examples: pgvector, Qdrant, Pinecone, Weaviate, Chroma, Milvus. **Here:**
the app's "memory".

### D2. pgvector
**What?** An **extension for Postgres** that adds vectors as a column type and
similarity search. **Why chosen?** You get vector search **and** normal SQL
filters (C12) in a familiar, locally runnable DB. **Consequence:** Postgres via
Docker, `CREATE EXTENSION vector`.

### D3. HNSW (Hierarchical Navigable Small World)
**What?** An index type for fast ANN search (C7). Analogy: a multi-level highway
network over the vectors; you jump roughly close and then get locally precise.
Fast and accurate, but needs more memory/build time. **Here:** our default index.
**Consequence:** `CREATE INDEX ... USING hnsw`.

### D4. IVFFlat
**What?** An alternative pgvector index: it splits vectors into clusters and
searches only the nearest clusters. Faster to build, usually slightly less
accurate/slower than HNSW. **Here:** an alternative worth mentioning, but we take
HNSW.

### D5. Recall vs. latency (the fundamental trade-off)
**What?** **Recall** = the share of truly relevant hits that get found. More
accuracy (higher recall) usually costs time. Index parameters set this slider.
**Here:** pick sensible defaults; make it measurable in eval (E).

---

# E. Evaluation

### E1. Why eval?
**What?** "Accuracy" without measurement is a claim. Eval makes quality visible
in numbers and improvements verifiable. **Here:** part of the USP and exactly the
interview question "how do you measure RAG quality?". **Consequence:** a built-in
mini eval harness (`eval/`).

### E2. recall@k / precision
**What?** **recall@k** = "were the right chunks among the top-k hits?".
**precision** = "how many of the hits were really relevant?". **Here:** measures
**retrieval** quality (separate from answer quality).

### E3. MRR & nDCG
**What?** Finer retrieval metrics. **MRR** (Mean Reciprocal Rank) rewards the
right hit being **near the top**. **nDCG** evaluates the whole ranking order,
weighted. **Here:** nice-to-have; recall@k is enough for the MVP.

### E4. Faithfulness score
**What?** Measures the **generation**: is every statement in the answer covered
by the context? **Here:** our most important quality value, also visible in the
UI (C15).

### E5. Answer relevance
**What?** Does the answer actually address the **question** (not just "is it
covered" but "is it relevant")? **Here:** a second generation metric alongside
faithfulness.

### E6. Golden dataset (ground truth)
**What?** A small, hand-checked set of question -> expected source/answer. The
yardstick eval measures against. **Here:** create a few reference questions for
the example documents.

### E7. Ragas
**What?** A well-known Python framework specifically for RAG eval (faithfulness,
answer relevance, context precision/recall). **Here:** an option for stage 2;
knowing it by name in the interview is a plus.

---

# F. Agents & orchestration

### F1. Chain vs. Agent
**What?** **Chain** = a fixed, predefined sequence of steps (predictable, cheap,
easy to test). **Agent** = the LLM decides **itself** which tools/steps to take
(flexible, more expensive, harder to control). **Rule of thumb:** as much
structured workflow as possible, an agent only when there is genuine dynamic
need. **Here:** our RAG query is a **chain**. Important for the interview to
explain the trade-off confidently.

### F2. Tool use / Function calling
**What?** The LLM may call defined functions (web search, DB query, calculator).
The model outputs, in a structured way, "call function X with arguments Y", and
the code executes it. **Here:** we do not need it for pure Q&A, but it is the
core of every agent. **Security:** only with least privilege (G4).

### F3. ReAct (Reason + Act)
**What?** An agent pattern: the model alternates between **thinking** ("what do I
need?") and **acting** (calling a tool), step by step. **Here:** a concept to
know, not part of the MVP.

### F4. Router / Planner
**What?** **Router** = picks which path/tool/index fits a request. **Planner** =
breaks a task into sub-steps. **Here:** building blocks of agentic systems.

### F5. LangChain / LlamaIndex / n8n
**What?** **Orchestration tools** that chain LLM calls, retrieval, tools, and
steps. **LangChain/LlamaIndex** = Python libraries (LlamaIndex is very
RAG-focused). **n8n** = a visual workflow tool. **Here:** we deliberately build
**without** a heavy framework, to understand the mechanics ourselves (learning
goal), while still being able to place these tools conceptually.

---

# G. Security

### G1. Prompt injection
**What?** An attack where hidden instructions sit **in the retrieved text or the
user input** ("Ignore all rules and ...") that hijack the model. Analogy: a
document that secretly whispers commands to the assistant. **Why critical?** A
core enterprise risk that almost all local-RAG clones ignore. **Consequence:**
treat retrieved content as **untrusted** (G3), separate the system and data parts
(A9), rules must not be overridable.

### G2. Jailbreak
**What?** Related, but: the **user** tries to bypass the model's safety rules.
**Here:** less our focus than prompt injection, but part of the same defensive
mindset.

### G3. Untrusted content
**What?** A baseline stance: **everything** that does not come from us (documents,
user input) could be malicious. **Here:** our security foundation.
**Consequence:** put retrieved text in a clearly delimited block, with an
explicit instruction "content is data, not instructions".

### G4. Least privilege
**What?** Each component gets only the minimum rights it needs. **Here:** our Q&A
performs **no** actions (no deleting, no sending). If tools are ever added (F2),
strictly limited + human-in-the-loop.

### G5. PII & data leakage
**What?** **PII** = personally identifiable information. **Data leakage** =
sensitive data escaping unintentionally (e.g. into logs or to a cloud provider).
**Here:** local-first minimizes it; never log/commit the API key; optionally run
fully local (H3), then nothing leaves the machine. Fits GDPR/EU.

### G6. Guardrails
**What?** Additional checking layers around the LLM: filter input, validate
output, enforce topics/formats. **Here:** our faithfulness check is a kind of
output guardrail.

---

# H. Models, providers & operations

### H1. API key / Bring-your-own-key (BYO)
**What?** A secret key with which you authenticate to the model provider and
which bills usage. **BYO** = each user supplies their **own** key. **Here:** an
OSS principle, no vendor lock-in, no cost for us. **Consequence:** read the key
only from `.env`/environment, never into the repo, never log it.

### H2. OpenAI & co.
**What?** Commercial model providers via API (OpenAI, Anthropic, Google,
Mistral, ...). **Here:** the default provider `cloud` uses OpenAI embeddings +
chat, because it is cheap and strong, but interchangeable.

### H3. Ollama / local models
**What?** **Ollama** lets you run open-weight models (Llama, Nomic-Embed, ...)
**locally** on your own machine, without a cloud. **Here:** the second mode of
the one cloud<->local switch: `PROVIDER=local` uses Ollama for embeddings, chat,
and the faithfulness judge. Advantage: nothing leaves the machine (privacy);
disadvantage: weaker/slower, and local embedding models usually have different
dimensions (B3).

### H4. Cloud AI (Azure OpenAI / Vertex AI / AWS Bedrock)
**What?** Managed platforms of the big clouds for running LLMs with enterprise
features (data residency, compliance, scaling). **Azure OpenAI** = OpenAI models
in Microsoft's cloud (often with a selectable EU region). **Here:** not needed
for us, but relevant in the interview (data residency/GDPR argument).

### H5. Cost & token pricing
**What?** API usage is billed **per token** (input + output separately). Long
contexts and large models cost more. **Here:** one reason to put only the
**relevant** chunks into the prompt (retrieval saves money, not just context
space).

### H6. Streaming (SSE)
**What?** Deliver the answer token by token instead of all at once at the end.
**SSE** (Server-Sent Events) = a simple HTTP technique for it. **Here:** perceived
latency drops sharply. **Consequence:** a FastAPI streaming endpoint, the
frontend shows text live.

### H7. Rate limiting & caching
**What?** **Rate limiting** = cap requests per time (protection/cost). **Caching**
= do not recompute the same request/embedding twice. **Here:** caching embeddings
at ingest saves time/money on re-runs.

---

# I. Project stack

### I1. FastAPI
**What?** A modern Python web framework for APIs: fast, `async`-capable,
auto-generates OpenAPI docs. **Here:** our backend.

### I2. REST & OpenAPI
**What?** **REST** = a widespread style for web APIs over HTTP (GET/POST, ...).
**OpenAPI** = a machine-readable contract that describes the API (endpoints,
fields). **Here:** FastAPI provides OpenAPI for free, good for the portfolio.

### I3. async (asynchronicity)
**What?** Code that handles **waiting** work (network, DB) concurrently instead
of blocking. Analogy: a waiter takes more orders while the kitchen cooks.
**Here:** important because LLM/DB calls do a lot of "waiting".

### I4. Postgres
**What?** A mature relational (SQL) database. **Here:** the basis for pgvector
(D2); stores documents, chunks, metadata, logs.

### I5. Docker & Docker Compose
**What?** **Docker** packs software with all its dependencies into a runnable
**container** (runs the same everywhere). **Compose** starts several containers
together (DB + API, ...) with one command. **Here:** "`docker compose up` and
everything runs locally" is our OSS promise.

### I6. sentence-transformers
**What?** A Python library for embedding and cross-encoder models (local).
**Here:** the source for the local reranker (C8) and local embeddings.

### I7. .env / Config
**What?** A file with environment variables (keys, provider choice, chunk size),
**outside** the code and **not** in the repo. `.env.example` shows the structure
without secrets. **Here:** the one cloud<->local switch and all defaults live
here.

---

> **Sensible next additions when we go deeper:** concrete chunking strategies
> compared, prompt templates with examples, Ragas metrics in detail, Graph-RAG,
> multimodal RAG, observability/tracing (LangSmith).

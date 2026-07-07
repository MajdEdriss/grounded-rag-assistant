# Roadmap

This roadmap keeps the project focused: every extension should strengthen the
core promise of grounded, verifiable answers over private documents.

## Priority 1: local provider option with Ollama

Status: implemented in this branch at the provider boundary; automated tests
cover routing, error handling, dimension checks, and the local faithfulness
fallback. A manual smoke test with a real Ollama install and pulled models is
still required before release.

Goal: make `PROVIDER=local` a fully working option next to the existing
`PROVIDER=cloud` mode. The project should support two clear paths:

- `PROVIDER=cloud`: OpenAI embeddings + chat, bring your own API key.
- `PROVIDER=local`: Ollama embeddings + chat, no OpenAI API key required.

Both modes should use the same ingestion, retrieval, citation, and UI flows. The
provider switch should choose only the embedding/generation backend, not fork the
application architecture.

### User-facing outcome

- A user can set `PROVIDER=local`, start Ollama, pull the documented models, and
  use the app end to end.
- A user can keep using `PROVIDER=cloud` exactly as before.
- Documents, questions, retrieved chunks, and generated answers stay on the
  user's machine in local mode.
- The UI and `/health` make the active provider and models clear.
- If Ollama is not reachable or a model is missing, the API returns a clear,
  actionable error.

### Recommended default models

- Embeddings: `nomic-embed-text` via Ollama, dimension `768`.
- Chat: a small, broadly available default such as `llama3.1` or `qwen2.5`.
- Keep OpenAI defaults unchanged for `PROVIDER=cloud`.

The local chat model should be selectable through `CHAT_MODEL`. In local mode,
`CHAT_MODEL` is interpreted as an Ollama model name, for example `llama3.1`,
`qwen2.5`, `mistral`, or any other model the user has pulled locally. The app
should not hard-code one local LLM beyond providing a documented default.

The embedding model remains a commitment: switching between OpenAI embeddings
and local embeddings requires a clean re-index because vector dimensions and
embedding spaces differ.

### Implementation plan

1. Add an Ollama client boundary.
   - Create provider helpers in `api/llm.py` or a small `api/providers/` module.
   - Keep OpenAI and Ollama code behind the existing `PROVIDER` switch.
   - Preserve the existing OpenAI client behavior for `PROVIDER=cloud`.
   - Use timeouts and clear exception messages for connection/model failures.

2. Implement local embeddings.
   - Replace `_embed_ollama` in `api/ingest/embed.py`.
   - Batch carefully, even if Ollama handles one input per request.
   - Validate returned vector length against `settings.embedding_dimension`.
   - Preserve input order exactly.

3. Implement local answer generation.
   - Replace `_generate_ollama` in `api/query/generate.py`.
   - Reuse the existing grounded prompt and low-temperature behavior.
   - Normalize empty responses to `""`, as the OpenAI path does.

4. Decide the first local faithfulness behavior.
   - Best first version: use the same local chat model as a JSON judge.
   - Fallback if JSON is malformed or the judge fails: return `evaluated=False`,
     matching the existing "not verified" behavior.
   - Do not block the whole answer when only the verification pass fails.

5. Improve provider configuration.
   - Document `OLLAMA_BASE_URL`, `EMBEDDING_MODEL`, and `CHAT_MODEL` examples in
     `.env.example` and README.
   - Explain that `CHAT_MODEL` selects the local Ollama LLM when
     `PROVIDER=local`.
   - Keep the cloud and local setup paths separate and impossible to confuse.
   - Add a health/detail endpoint only if `/health` is not enough.

6. Add tests around routing and failure modes.
   - `PROVIDER=local` calls the Ollama path for embedding and generation.
   - Missing/unreachable Ollama returns a clear application error.
   - Wrong embedding dimension fails before storage.
   - Faithfulness judge failure returns `evaluated=False`.

7. Update docs and examples.
   - README quickstart for cloud mode and local mode.
   - Local quickstart includes `ollama pull nomic-embed-text` and the chosen
     chat model.
   - `docs/architecture.md`: move Ollama from "planned" to implemented.
   - `docs/code-walkthrough.md`: include the local provider path.
   - Mention the re-index requirement when switching providers/models.

### Acceptance checklist

- `PROVIDER=cloud` still passes all existing tests.
- `PROVIDER=cloud` remains the default in `.env.example`.
- `PROVIDER=local` can ingest a `.txt` file, store vectors, answer a question,
  show citations, and show either a faithfulness score or "Not verified".
- Changing `CHAT_MODEL` in local mode switches the Ollama chat model without a
  database re-index.
- Switching from `text-embedding-3-small` to `nomic-embed-text` triggers the
  existing model-mismatch guard until the index is reset/rebuilt.
- README has separate cloud and local setup paths.
- No new secret or hosted-service requirement is introduced.

### Risks and design notes

- Local models are weaker and less deterministic than the OpenAI defaults; the
  faithfulness fallback must stay honest.
- Ollama model names are user-controlled strings, so errors should mention the
  exact missing model and the command to pull it.
- Embedding dimensions must stay explicit in `api/config.py`; guessing a vector
  size from the first response would make schema creation harder to reason about.
- Performance will vary widely by machine. Start with correctness and clear
  feedback before optimizing.

## Further todos

1. Add a re-index/reset workflow.
   - UI warning when the configured embedding model differs from the indexed
     model.
   - Local/admin endpoint to clear documents and rebuild the schema.
   - Documentation for safe model/provider switching.

2. Add hybrid retrieval.
   - Combine pgvector semantic search with Postgres full-text search.
   - Improve exact matches for names, IDs, dates, invoice numbers, and legal
     references.
   - Keep the relevance gate visible and explainable.

3. Add reranking.
   - Use a cross-encoder after initial retrieval.
   - Keep it optional because it adds latency and dependencies.
   - Measure whether it improves recall/precision on the sample eval set.

4. Add DOCX ingestion.
   - Extract paragraphs and tables.
   - Preserve usable section metadata.
   - Keep unsupported formats rejected with clear messages.

5. Add OCR for scanned PDFs.
   - Detect image-only PDFs.
   - Add an optional OCR dependency path.
   - Keep OCR output marked as lower-confidence text where appropriate.

6. Build the glass-box retrieval view.
   - Show retrieved chunks, discarded chunks, similarity values, and the
     relevance threshold.
   - Use only deterministic data already stored in the database.
   - Avoid generated topic graphs or inferred relationships.

7. Add span-exact source highlighting.
   - Use `char_start` and `char_end` to highlight the cited passage inside the
     source text.
   - Keep the current expandable source excerpt as the simple default.

8. Add streaming answers.
   - Use SSE from FastAPI to the React UI.
   - Keep citation/source rendering stable after the final answer is complete.
   - Preserve non-streaming behavior for tests and fallback.

9. Extend the eval harness.
   - Add a small reference question set.
   - Track retrieval recall@k and answer faithfulness over time.
   - Document how to run evals without sending private documents anywhere.

10. Improve multilingual behavior.
    - Decide whether answers should follow the user's language or stay
      English-only.
    - Add tests for refusal behavior and citations across languages.

## Manual release checks for local mode

Run these before merging or tagging a release:

1. Start Ollama through Docker Compose:
   - `docker compose up -d db ollama`
2. Pull models:
   - `docker compose exec ollama ollama pull nomic-embed-text`
   - `docker compose exec ollama ollama pull llama3.1`
3. Set `.env`:
   - `PROVIDER=local`
   - `EMBEDDING_MODEL=nomic-embed-text`
   - `CHAT_MODEL=llama3.1`
4. Initialize a fresh database.
5. Upload a small `.txt` file.
6. Ask a question whose answer is present in the file.
7. Confirm citations render and the answer is either scored or marked
   "Not verified".
8. Change `CHAT_MODEL` to another pulled Ollama chat model and confirm no
   re-index is required.
9. Change `EMBEDDING_MODEL` and confirm the model-mismatch guard refuses until
   the index is rebuilt.

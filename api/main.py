"""FastAPI application: the HTTP surface of the Grounded RAG Assistant.

Run locally:
    uvicorn api.main:app --reload

Routes:
    GET  /health          liveness + active (non-secret) config
    POST /admin/init-db   create the schema sized to the embedding model
    POST /ingest          upload a document -> extract, chunk, embed, store
    POST /query           ask a question -> grounded, cited answer + trust score
"""

from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from .config import settings
from .db import ModelMismatchError, delete_document, init_db, list_documents
from .ingest.pipeline import ingest_document
from .llm import OllamaError
from .query.pipeline import answer_question

app = FastAPI(
    title="Grounded RAG Assistant",
    summary="Local-first RAG that answers only from your documents, with citations.",
    version="0.1.0",
)

# Allow the local frontend (Vite dev server) to call the API from the browser.
# A local-first tool, so any localhost/127.0.0.1 port is fine (Vite may pick
# 5173, 5174, ...). The regex avoids breaking when the dev port changes.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    document_ids: list[int] | None = None  # restrict search to these documents

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be empty")
        return v


class Citation(BaseModel):
    citation_id: int
    document_name: str
    page: int | None
    char_start: int
    char_end: int
    content: str
    similarity: float


class QueryResponse(BaseModel):
    answer: str
    found: bool
    faithfulness_score: float
    faithfulness_evaluated: bool
    unsupported: list[str]
    sources: list[Citation]


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check plus the active (non-secret) configuration."""
    return {
        "status": "ok",
        "provider": settings.provider,
        "embedding_model": settings.embedding_model,
        "chat_model": settings.chat_model,
    }


@app.post("/admin/init-db", status_code=201)
def admin_init_db() -> dict[str, str]:
    """Create the schema sized to the configured embedding model."""
    try:
        init_db()
    except Exception as exc:  # surface DB/config errors clearly to the caller
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"status": "initialized", "dimension": str(settings.embedding_dimension)}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)) -> dict[str, object]:
    # Read in bounded chunks and stop as soon as the limit is exceeded, so a huge
    # upload cannot blow up memory (we never hold more than the limit + one chunk).
    max_bytes = settings.max_upload_bytes
    buffer = bytearray()
    while chunk := await file.read(1024 * 1024):
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise HTTPException(
                status_code=413, detail=f"File too large (limit {max_bytes // (1024 * 1024)} MB)."
            )
    data = bytes(buffer)
    try:
        result = ingest_document(file.filename or "upload", data)
    except ModelMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result.chunk_count == 0 and not result.already_existed:
        # Nothing was extractable (e.g. a scanned/image PDF): fail clearly instead
        # of pretending the upload succeeded with 0 chunks.
        raise HTTPException(
            status_code=422,
            detail="No extractable text found. If this is a scanned PDF, it needs OCR (not supported yet).",
        )
    return {
        "document": result.document_name,
        "chunks": result.chunk_count,
        "already_existed": result.already_existed,
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    try:
        result = answer_question(
            req.question,
            top_k=req.top_k,
            document_ids=req.document_ids,
        )
    except ModelMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return QueryResponse(
        answer=result.text,
        found=result.found,
        faithfulness_score=result.faithfulness.score,
        faithfulness_evaluated=result.faithfulness.evaluated,
        unsupported=result.faithfulness.unsupported,
        sources=[
            Citation(
                citation_id=c.citation_id,
                document_name=c.document_name,
                page=c.page,
                char_start=c.char_start,
                char_end=c.char_end,
                content=c.content,
                similarity=c.similarity,
            )
            for c in result.sources
        ],
    )


@app.get("/documents")
def documents() -> list[dict[str, object]]:
    """List stored documents with their chunk counts (for the frontend)."""
    try:
        return list_documents()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/documents/{document_id}")
def remove_document(document_id: int) -> Response:
    """Delete a document and its chunks. Returns 204 (no content) on success.

    We return an explicit bodyless Response instead of decorating the route with
    status_code=204, because newer FastAPI/Starlette (>=0.48) asserts that a 204
    route declares no response body. This form is compatible across versions.
    """
    try:
        existed = delete_document(document_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if not existed:
        raise HTTPException(status_code=404, detail="Document not found")
    return Response(status_code=204)

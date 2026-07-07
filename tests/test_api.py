"""Request validation for /query and the upload size guard."""

import dataclasses

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import api.main as main_mod
from api.db import ModelMismatchError
from api.llm import OllamaError
from api.main import QueryRequest


def test_blank_question_is_rejected():
    with pytest.raises(ValidationError):
        QueryRequest(question="")
    with pytest.raises(ValidationError):
        QueryRequest(question="   ")


def test_top_k_is_bounded():
    with pytest.raises(ValidationError):
        QueryRequest(question="hi", top_k=0)
    with pytest.raises(ValidationError):
        QueryRequest(question="hi", top_k=999)


def test_valid_request_is_trimmed():
    req = QueryRequest(question="  what is this  ", top_k=5)
    assert req.question == "what is this"
    assert req.top_k == 5


def test_upload_rejects_oversize_file(monkeypatch):
    # Shrink the limit so a tiny payload trips the 413 without a huge upload.
    monkeypatch.setattr(main_mod, "settings", dataclasses.replace(main_mod.settings, max_upload_bytes=8))
    client = TestClient(main_mod.app)
    resp = client.post("/ingest", files={"file": ("big.txt", b"way more than eight bytes", "text/plain")})
    assert resp.status_code == 413


def test_upload_without_extractable_text_returns_422(monkeypatch):
    # Simulate a scanned PDF: extraction yields no text -> 0 chunks -> 422.
    import api.ingest.pipeline as pipe
    from api.ingest.extract import Extracted

    monkeypatch.setattr(pipe, "ensure_model_matches", lambda: None)
    monkeypatch.setattr(pipe, "find_document_by_hash", lambda _sha: None)
    monkeypatch.setattr(pipe, "extract", lambda _name, _data: Extracted(text="", source_type="pdf", page_breaks=[]))
    client = TestClient(main_mod.app)
    resp = client.post("/ingest", files={"file": ("scan.pdf", b"%PDF-fake", "application/pdf")})
    assert resp.status_code == 422


def test_query_provider_error_returns_503(monkeypatch):
    def fail_provider(*_args, **_kwargs):
        raise OllamaError("nope")

    monkeypatch.setattr(main_mod, "answer_question", fail_provider)
    client = TestClient(main_mod.app)

    resp = client.post("/query", json={"question": "What is this?"})

    assert resp.status_code == 503
    assert resp.json()["detail"] == "nope"


def test_ingest_model_mismatch_returns_409(monkeypatch):
    def fail_mismatch(*_args, **_kwargs):
        raise ModelMismatchError("wrong vector size")

    monkeypatch.setattr(main_mod, "ingest_document", fail_mismatch)
    client = TestClient(main_mod.app)

    resp = client.post("/ingest", files={"file": ("doc.txt", b"hello", "text/plain")})

    assert resp.status_code == 409
    assert resp.json()["detail"] == "wrong vector size"

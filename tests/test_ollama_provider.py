"""Local Ollama provider behavior without requiring a running Ollama server."""

import dataclasses

import pytest

import api.ingest.embed as embed
import api.llm as llm
import api.query.faithfulness as faith
import api.query.generate as generate


def _local_settings(**overrides):
    values = {
        "provider": "local",
        "embedding_model": "nomic-embed-text",
        "chat_model": "llama3.1",
        "top_k": 8,
        "chunk_tokens": 350,
        "chunk_overlap": 60,
        "min_similarity": 0.12,
        "faithfulness_enabled": True,
        "max_upload_bytes": 25 * 1024 * 1024,
        "database_url": "",
        "openai_api_key": None,
        "ollama_base_url": "http://localhost:11434",
    }
    values.update(overrides)
    return type(embed.settings)(**values)


def test_local_embeddings_use_ollama_and_preserve_order(monkeypatch):
    monkeypatch.setattr(embed, "settings", _local_settings(embedding_model="all-MiniLM-L6-v2"))
    vectors = [[float(i)] * 384 for i in range(2)]
    monkeypatch.setattr(embed, "ollama_embed", lambda texts: vectors)

    assert embed.embed_texts(["first", "second"]) == vectors


def test_local_embedding_dimension_mismatch_fails(monkeypatch):
    monkeypatch.setattr(embed, "settings", _local_settings(embedding_model="nomic-embed-text"))
    monkeypatch.setattr(embed, "ollama_embed", lambda _texts: [[0.0] * 3])

    with pytest.raises(ValueError, match="768"):
        embed.embed_texts(["too short"])


def test_local_generation_uses_selectable_chat_model(monkeypatch):
    local = _local_settings(chat_model="qwen2.5")
    monkeypatch.setattr(generate, "settings", local)
    monkeypatch.setattr(llm, "settings", local)
    seen = {}

    def fake_post(path, payload):
        seen.update({"path": path, "payload": payload})
        return {"message": {"content": "grounded answer [1]"}}

    monkeypatch.setattr(llm, "_ollama_post", fake_post)

    assert generate._generate_ollama([{"role": "user", "content": "Hi"}]) == "grounded answer [1]"
    assert seen["path"] == "/chat"
    assert seen["payload"]["model"] == "qwen2.5"
    assert seen["payload"]["stream"] is False


def test_local_faithfulness_judge_failure_is_not_verified(monkeypatch):
    monkeypatch.setattr(faith, "settings", _local_settings())

    def boom(*_args, **_kwargs):
        raise llm.OllamaError("model missing")

    monkeypatch.setattr(faith, "ollama_chat", boom)

    report = faith.check_faithfulness("A sentence to verify.", [])
    assert report.evaluated is False
    assert report.score == 0.0


def test_ollama_base_url_accepts_plain_host_and_api_suffix(monkeypatch):
    monkeypatch.setattr(llm, "settings", dataclasses.replace(llm.settings, ollama_base_url="http://x:11434"))
    assert llm._ollama_url("/chat") == "http://x:11434/api/chat"

    monkeypatch.setattr(llm, "settings", dataclasses.replace(llm.settings, ollama_base_url="http://x:11434/api"))
    assert llm._ollama_url("/chat") == "http://x:11434/api/chat"

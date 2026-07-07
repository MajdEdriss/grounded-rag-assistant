"""The embedding dimension must be derived from the model, not guessed."""

import pytest

from api.config import Settings, load_settings


def _settings(model: str) -> Settings:
    return Settings(
        provider="cloud",
        embedding_model=model,
        chat_model="x",
        top_k=5,
        chunk_tokens=350,
        chunk_overlap=60,
        min_similarity=0.0,
        faithfulness_enabled=True,
        max_upload_bytes=25 * 1024 * 1024,
        database_url="",
        openai_api_key=None,
        ollama_base_url="",
    )


def test_known_model_dimension():
    assert _settings("text-embedding-3-small").embedding_dimension == 1536
    assert _settings("nomic-embed-text").embedding_dimension == 768


def test_unknown_model_fails_loudly():
    with pytest.raises(ValueError):
        _ = _settings("no-such-model").embedding_dimension


def test_config_clamps_out_of_range_values(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MIN_SIMILARITY", "-10")
    monkeypatch.setenv("MAX_UPLOAD_MB", "0")
    monkeypatch.setenv("TOP_K", "0")
    s = load_settings()
    assert s.min_similarity == 0.0  # clamped up from negative
    assert s.max_upload_bytes == 1 * 1024 * 1024  # floored to 1 MB
    assert s.top_k == 1  # floored to 1


def test_config_clamps_high_similarity(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MIN_SIMILARITY", "2")
    assert load_settings().min_similarity == 1.0  # clamped down to 1


def test_config_reads_boolean_flags(monkeypatch):
    monkeypatch.setenv("FAITHFULNESS_ENABLED", "false")
    assert load_settings().faithfulness_enabled is False

    monkeypatch.setenv("FAITHFULNESS_ENABLED", "yes")
    assert load_settings().faithfulness_enabled is True

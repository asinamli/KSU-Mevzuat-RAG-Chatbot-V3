import pytest
from pydantic import ValidationError
from pydantic_settings import SettingsError

from config import Settings


def test_settings_load_default_values(monkeypatch):
    env_names = (
        "LLM_MODEL",
        "QDRANT_URL",
        "QDRANT_COLLECTION",
        "EMBED_MODEL",
    )

    for name in env_names:
        monkeypatch.delenv(name, raising=False)

    settings = Settings()

    assert settings.LLM_MODEL == "gemma2:latest"
    assert settings.QDRANT_URL == "http://localhost:6333"
    assert settings.QDRANT_COLLECTION == "mevzuat_rag"
    assert settings.EMBED_MODEL == "ytu-ce-cosmos/turkish-e5-large"


def test_settings_load_environment_overrides(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6334")
    monkeypatch.setenv("QDRANT_COLLECTION", "test_collection")
    monkeypatch.setenv("EMBED_MODEL", "test-embedding-model")

    settings = Settings()

    assert settings.LLM_MODEL == "test-model"
    assert settings.QDRANT_URL == "http://localhost:6334"
    assert settings.QDRANT_COLLECTION == "test_collection"
    assert settings.EMBED_MODEL == "test-embedding-model"


def test_settings_reject_empty_qdrant_url(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "")

    with pytest.raises(ValidationError):
        Settings()


def test_settings_default_cors_allowed_origins_is_empty(monkeypatch):
    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)

    assert Settings().CORS_ALLOWED_ORIGINS == []


def test_settings_loads_cors_allowed_origins_from_environment(monkeypatch):
    monkeypatch.setenv(
        "CORS_ALLOWED_ORIGINS",
        '["http://localhost:5500", "http://127.0.0.1:5500"]',
    )

    assert Settings().CORS_ALLOWED_ORIGINS == [
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ]


def test_settings_accepts_explicit_empty_cors_allowed_origins(monkeypatch):
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "[]")

    assert Settings().CORS_ALLOWED_ORIGINS == []


def test_settings_rejects_invalid_cors_allowed_origins_json(monkeypatch):
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", '["http://localhost:5500"')

    with pytest.raises(SettingsError, match="CORS_ALLOWED_ORIGINS"):
        Settings()


def test_settings_rejects_wildcard_cors_origin(monkeypatch):
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", '["*"]')

    with pytest.raises(ValidationError, match="CORS_ALLOWED_ORIGINS"):
        Settings()

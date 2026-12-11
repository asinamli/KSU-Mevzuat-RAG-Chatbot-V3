from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="",
        extra="ignore",
    )

    LLM_MODEL: str = "gemma2:latest"
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_COLLECTION: str = "mevzuat_rag"
    EMBED_MODEL: str = "ytu-ce-cosmos/turkish-e5-large"
    CORS_ALLOWED_ORIGINS: list[str] = Field(default_factory=list)

    @field_validator("QDRANT_URL")
    @classmethod
    def validate_qdrant_url(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("QDRANT_URL boş olamaz")
        return value

    @field_validator("CORS_ALLOWED_ORIGINS")
    @classmethod
    def validate_cors_allowed_origins(cls, origins: list[str]) -> list[str]:
        if "*" in origins:
            raise ValueError("CORS_ALLOWED_ORIGINS joker karakter (*) içeremez")
        return origins

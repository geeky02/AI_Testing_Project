from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ── Database ──────────────────────────────────────────────────────────────
    DATABASE_URL: str = "postgresql+asyncpg://app:password@localhost:5432/learningpath"
    TEST_DATABASE_URL: str = "postgresql+asyncpg://app:password@localhost:5432/learningpath_test"

    # ── OpenAI ────────────────────────────────────────────────────────────────
    OPENAI_API_KEY: str = "sk-placeholder"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    OPENAI_EMBEDDING_DIMENSIONS: int = 1536

    # ── LLM ───────────────────────────────────────────────────────────────────
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_TEMPERATURE: float = 0.7
    LLM_MAX_TOKENS: int = 2048

    # ── API Security ──────────────────────────────────────────────────────────
    API_KEY: str = "change-me"

    # ── CAG ───────────────────────────────────────────────────────────────────
    CAG_CONFIDENCE_THRESHOLD: float = 0.72
    CAG_CACHE_SIMILARITY_THRESHOLD: float = 0.97

    # ── RAG ───────────────────────────────────────────────────────────────────
    RAG_TOP_K: int = 5
    RAG_SIMILARITY_THRESHOLD: float = 0.70
    RAG_MIN_CHUNKS: int = 2

    # ── Admin UI ──────────────────────────────────────────────────────────────
    ADMIN_USERNAME: str = "admin"
    ADMIN_SECRET_KEY: str = "change-me-admin"
    ADMIN_SESSION_SECRET: str = "change-me-session"

    # ── App ───────────────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    APP_TITLE: str = "Learning Path Generator API"
    APP_VERSION: str = "1.0.0"

    @field_validator("LLM_TEMPERATURE")
    @classmethod
    def temperature_range(cls, v: float) -> float:
        if not 0.0 <= v <= 2.0:
            raise ValueError("LLM_TEMPERATURE must be between 0.0 and 2.0")
        return v

    @field_validator("CAG_CONFIDENCE_THRESHOLD", "CAG_CACHE_SIMILARITY_THRESHOLD", "RAG_SIMILARITY_THRESHOLD")
    @classmethod
    def similarity_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("Similarity thresholds must be between 0.0 and 1.0")
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings: Settings = get_settings()

"""Validated, environment-driven application configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _get_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if value < minimum:
        raise RuntimeError(f"{name} must be at least {minimum}")
    return value


def _get_origins() -> tuple[str, ...]:
    raw = os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    origins = tuple(origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip())
    if not origins or "*" in origins:
        raise RuntimeError("ALLOWED_ORIGINS must contain explicit origins; '*' is not allowed")
    return origins


def _resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class AppSettings:
    app_env: str
    bind_host: str
    api_key: str | None
    allowed_origins: tuple[str, ...]
    gemini_api_key: str | None
    firecrawl_api_key: str | None
    embedding_model: str
    embedding_dimensions: int
    gemini_max_retries: int
    language_model: str
    chroma_db_path: Path
    max_request_chars: int
    max_research_chunks: int
    max_chunks_per_source: int
    min_research_sources: int
    max_research_concurrency: int
    api_rate_limit_per_minute: int
    research_rate_limit_per_hour: int
    max_download_bytes: int
    outbound_timeout_seconds: int

    @property
    def require_api_auth(self) -> bool:
        return self.app_env != "development" or bool(self.api_key)


def load_settings() -> AppSettings:
    app_env = os.getenv("APP_ENV", "development").strip().lower()
    if app_env not in {"development", "test", "production"}:
        raise RuntimeError("APP_ENV must be development, test, or production")

    settings = AppSettings(
        app_env=app_env,
        bind_host=os.getenv("BIND_HOST", "127.0.0.1"),
        api_key=os.getenv("RAG_API_KEY") or None,
        allowed_origins=_get_origins(),
        gemini_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None,
        firecrawl_api_key=os.getenv("FIRECRAWL_API_KEY") or None,
        embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"),
        embedding_dimensions=_get_int("EMBEDDING_DIMENSIONS", 768),
        gemini_max_retries=_get_int("GEMINI_MAX_RETRIES", 6),
        language_model=os.getenv("LANGUAGE_MODEL", "gemini-3.6-flash"),
        chroma_db_path=_resolve_path(os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")),
        max_request_chars=_get_int("MAX_REQUEST_CHARS", 2_000),
        max_research_chunks=_get_int("MAX_RESEARCH_CHUNKS", 20),
        max_chunks_per_source=_get_int("MAX_CHUNKS_PER_SOURCE", 8),
        min_research_sources=_get_int("MIN_RESEARCH_SOURCES", 3),
        max_research_concurrency=_get_int("MAX_RESEARCH_CONCURRENCY", 1),
        api_rate_limit_per_minute=_get_int("API_RATE_LIMIT_PER_MINUTE", 60),
        research_rate_limit_per_hour=_get_int("RESEARCH_RATE_LIMIT_PER_HOUR", 5),
        max_download_bytes=_get_int("MAX_DOWNLOAD_BYTES", 15_000_000),
        outbound_timeout_seconds=_get_int("OUTBOUND_TIMEOUT_SECONDS", 30),
    )
    if settings.require_api_auth and not settings.api_key:
        raise RuntimeError("RAG_API_KEY is required outside development")
    return settings


settings = load_settings()

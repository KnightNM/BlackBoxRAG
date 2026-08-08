"""FastAPI application for the RAG research pipeline."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Annotated, Any
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import RAGFirecrawl2 as rag
from app_config import settings

logger = logging.getLogger(__name__)
executor = ThreadPoolExecutor(max_workers=max(3, settings.max_research_concurrency + 2))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title="RAG Research API",
    version="1.1.0",
    docs_url=None if settings.app_env == "production" else "/docs",
    redoc_url=None if settings.app_env == "production" else "/redoc",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.allowed_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

research_semaphore = asyncio.Semaphore(settings.max_research_concurrency)


class InMemoryRateLimiter:
    """Small single-process limiter; replace with Redis when horizontally scaling."""

    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, window_seconds: int) -> bool:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            events = self._events[key]
            while events and events[0] < cutoff:
                events.popleft()
            if len(events) >= limit:
                return False
            events.append(now)
            return True


rate_limiter = InMemoryRateLimiter()


@app.middleware("http")
async def enforce_rate_limits(request: Request, call_next):
    request_id = uuid4().hex
    started = time.monotonic()
    response = None
    if request.url.path.startswith("/api/"):
        client = request.client.host if request.client else "unknown"
        if not rate_limiter.allow(
            f"api:{client}",
            settings.api_rate_limit_per_minute,
            60,
        ):
            response = JSONResponse(status_code=429, content={"detail": "API rate limit exceeded"})
        if request.url.path == "/api/research" and not rate_limiter.allow(
            f"research:{client}",
            settings.research_rate_limit_per_hour,
            3_600,
        ):
            response = JSONResponse(
                status_code=429,
                content={"detail": "Research rate limit exceeded"},
            )
    if response is None:
        response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        json.dumps(
            {
                "event": "http_request",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round((time.monotonic() - started) * 1000, 2),
            }
        )
    )
    return response


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    if not settings.require_api_auth:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.api_key or ""):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


ApiAuth = Annotated[None, Depends(require_api_key)]


class ResearchRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=settings.max_request_chars)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=settings.max_request_chars)
    topic: str | None = Field(default=None, max_length=settings.max_request_chars)


class ResearchResponse(BaseModel):
    success: bool
    message: str
    documents: int
    sizeMB: float
    collection_name: str


class SearchResult(BaseModel):
    text: str
    distance: float
    sourceUrl: str | None = None


class QueryResponse(BaseModel):
    success: bool
    summary: str
    searchResults: list[SearchResult]
    csvData: list[list[str]]
    csvHeaders: list[str]


class StorageInfo(BaseModel):
    documents: int
    sizeMB: float
    collections: list[str]


def _parse_json_object(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    text = value.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    start = text.find("{")
    if start < 0:
        return {}
    try:
        parsed, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _rows_from_model_output(value: str | None) -> tuple[list[str], list[list[str]]]:
    parsed = _parse_json_object(value)
    records = parsed.get("data")
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        return [], []
    headers = list(dict.fromkeys(key for record in records for key in record))
    rows = [[str(record.get(header, "")) for header in headers] for record in records]
    return headers, rows


def _resolve_query_collection(topic: str | None):
    client = rag.get_chroma_client()
    if topic and topic.strip():
        name = rag.collection_name_for_topic(topic)
        try:
            return client.get_collection(name=name)
        except Exception as exc:
            raise HTTPException(
                status_code=404,
                detail="No research data found for this topic",
            ) from exc

    names = [collection.name for collection in client.list_collections()]
    candidates = [name for name in names if name.startswith(rag.collection_prefix())]
    if len(candidates) == 1:
        return client.get_collection(name=candidates[0])
    if not candidates:
        raise HTTPException(
            status_code=404,
            detail="No Gemini research data exists yet; research a topic first",
        )
    raise HTTPException(
        status_code=400,
        detail="Topic is required when multiple research collections exist",
    )


@app.get("/")
async def root():
    return {"status": "online", "service": "RAG Research API", "version": "1.1.0"}


@app.get("/api/storage", response_model=StorageInfo)
async def get_storage_info(_auth: ApiAuth):
    try:
        storage_bytes = rag.get_dir_size(rag.CHROMA_DB_PATH)
        collections = [
            collection
            for collection in rag.get_chroma_client().list_collections()
            if collection.name.startswith(rag.collection_prefix())
        ]
        return StorageInfo(
            documents=sum(collection.count() for collection in collections),
            sizeMB=round(storage_bytes / (1024 * 1024), 2),
            collections=[collection.name for collection in collections],
        )
    except Exception as exc:
        logger.exception("Storage inspection failed")
        raise HTTPException(status_code=500, detail="Storage inspection failed") from exc


@app.post("/api/research", response_model=ResearchResponse)
async def start_research(request: ResearchRequest, _auth: ApiAuth):
    topic = request.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Topic cannot be empty")

    try:
        async with research_semaphore:
            loop = asyncio.get_running_loop()
            collection, _existing_relevant, _scraped_new = await loop.run_in_executor(
                executor,
                rag.smart_research_pipeline,
                topic,
            )
        if collection is None:
            raise HTTPException(status_code=502, detail="Research sources could not be collected")

        storage_bytes = rag.get_dir_size(rag.CHROMA_DB_PATH)
        return ResearchResponse(
            success=True,
            message=f"Successfully researched: {topic}",
            documents=collection.count(),
            sizeMB=round(storage_bytes / (1024 * 1024), 2),
            collection_name=collection.name,
        )
    except HTTPException:
        raise
    except RuntimeError as exc:
        logger.warning("Research configuration or provider failure: %s", exc)
        raise HTTPException(status_code=503, detail="Research provider is unavailable") from exc
    except Exception as exc:
        logger.exception("Research request failed")
        raise HTTPException(status_code=500, detail="Research request failed") from exc


@app.post("/api/query", response_model=QueryResponse)
async def execute_query(request: QueryRequest, _auth: ApiAuth):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        collection = _resolve_query_collection(request.topic)
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(executor, rag.retrieve, collection, query, 15)
        if not results:
            raise HTTPException(status_code=404, detail="No relevant information found")

        context = "\n\n".join(
            f"Source {index + 1} ({metadata.get('source_url', 'unknown')}):\n{chunk}"
            for index, (chunk, _distance, metadata) in enumerate(results)
        )
        summary_text, data_text = await loop.run_in_executor(
            executor,
            rag.generate_dual_response,
            context,
            query,
        )
        if not summary_text:
            raise HTTPException(
                status_code=502,
                detail="The language model did not return a summary",
            )

        csv_headers, csv_data = _rows_from_model_output(data_text)
        search_results = [
            SearchResult(
                text=chunk[:300] + "..." if len(chunk) > 300 else chunk,
                distance=round(distance, 3),
                sourceUrl=metadata.get("source_url") or None,
            )
            for chunk, distance, metadata in results[:5]
        ]
        return QueryResponse(
            success=True,
            summary=summary_text,
            searchResults=search_results,
            csvData=csv_data,
            csvHeaders=csv_headers,
        )
    except HTTPException:
        raise
    except RuntimeError as exc:
        logger.warning("Query configuration or provider failure: %s", exc)
        raise HTTPException(status_code=503, detail="Query provider is unavailable") from exc
    except Exception as exc:
        logger.exception("Query request failed")
        raise HTTPException(status_code=500, detail="Query request failed") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=settings.bind_host,
        port=8000,
        reload=settings.app_env == "development",
    )

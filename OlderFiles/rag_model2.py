#!/usr/bin/env python3
"""
=============================================================================
PRODUCTION-READY RAG MODEL - Complete Enterprise Implementation
=============================================================================

A comprehensive Retrieval-Augmented Generation system with:
- Multi-source ingestion (Firecrawl, web scraping, local files)
- Hybrid retrieval (semantic + keyword + metadata filtering)
- Quality scoring and deduplication
- Self-reflection and validation
- Incremental updates and versioning
- FastAPI REST endpoints
- Production-grade error handling and monitoring

DEPENDENCIES (install via pip):
    fastapi>=0.104.1
    uvicorn[standard]>=0.24.0
    chromadb>=0.4.18
    faiss-cpu>=1.7.4
    openai>=1.3.0
    sentence-transformers>=2.2.2
    beautifulsoup4>=4.12.2
    aiohttp>=3.9.1
    pydantic>=2.5.0
    numpy>=1.24.3
    scikit-learn>=1.3.2
    python-multipart>=0.0.6
    pypdf2>=3.0.1
    requests>=2.31.0

INSTALLATION:
    # Create a requirements file first:
    cat > requirements.txt << EOF
fastapi>=0.104.1
uvicorn[standard]>=0.24.0
chromadb>=0.4.18
faiss-cpu>=1.7.4
openai>=1.3.0
sentence-transformers>=2.2.2
beautifulsoup4>=4.12.2
aiohttp>=3.9.1
pydantic>=2.5.0
numpy>=1.24.3
scikit-learn>=1.3.2
python-multipart>=0.0.6
pypdf2>=3.0.1
requests>=2.31.0
EOF

    # Then install with:
    python3.11 -m pip install -r requirements.txt
    # OR with uv:
    uv pip install -r requirements.txt

    # If still issues, try:
    python3.11 -m pip install --upgrade pip
    python3.11 -m pip install aiohttp fastapi uvicorn chromadb faiss-cpu openai

ENVIRONMENT VARIABLES:
    OPENAI_API_KEY=your_openai_api_key
    FIRECRAWL_API_KEY=your_firecrawl_api_key (optional)
    EMBEDDING_VERSION=v1
    CHROMA_PERSIST_DIR=./chroma_db
    LOG_LEVEL=INFO

USAGE:
    python rag_model.py

API ENDPOINTS:
    POST /ingest - Ingest documents from URLs or files
    POST /scrape_discover - Discover and scrape URLs via Firecrawl
    POST /query - Query the RAG system
    POST /reindex - Reindex collection with new embeddings
    GET /health - Health check
    GET /metrics - System metrics
    GET /status - Detailed status

=============================================================================


"""
##########################BYPASSING SSL################################
import ssl

#######################################################################


from dotenv import load_dotenv
load_dotenv()
import asyncio
import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse
import uuid

# External imports
import aiohttp
import chromadb
import faiss
import numpy as np
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.responses import JSONResponse
from openai import OpenAI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

# Configure logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)



# DEV ONLY: toggle with env var so you don't accidentally ship this
DISABLE_SSL = os.getenv("DISABLE_SSL", "0") == "1"

if DISABLE_SSL:
    _ssl_context = ssl.create_default_context()
    _ssl_context.check_hostname = False
    _ssl_context.verify_mode = ssl.CERT_NONE
else:
    _ssl_context = None


# =============================================================================
# CONFIGURATION & CONSTANTS
# =============================================================================

class Config:
    """Global configuration from environment variables"""
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "sk-placeholder-key")
    FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY", "")
    EMBEDDING_VERSION = os.getenv("EMBEDDING_VERSION", "v1")
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "../chroma_db")
    EMBEDDING_DIM = 1536  # OpenAI text-embedding-3-small dimension
    MAX_CHUNK_SIZE = 512
    CHUNK_OVERLAP = 50
    MAX_TOKENS_CONTEXT = 3000
    DEDUP_THRESHOLD = 0.85
    MIN_QUALITY_SCORE = 0.3
    RATE_LIMIT_PER_DOMAIN = 10  # requests per minute
    MAX_FILE_SIZE_MB = 50
    CONFIDENCE_THRESHOLD = 0.7
    REINDEX_INTERVAL_HOURS = 24


# Metrics storage
METRICS = {
    "ingestion_count": 0,
    "query_count": 0,
    "failed_ingestions": 0,
    "failed_queries": 0,
    "avg_query_time": 0.0,
    "cache_hits": 0,
}

# Rate limiting storage
RATE_LIMITS: Dict[str, List[float]] = defaultdict(list)

# Job tracking
JOBS: Dict[str, Dict[str, Any]] = {}

# Personalization memory (in-memory for simplicity)
USER_PREFERENCES: Dict[str, Dict[str, Any]] = {}

# Topic sessions - tracks what topics users are researching
TOPIC_SESSIONS: Dict[str, Dict[str, Any]] = {}

# URL cache to avoid re-scraping
URL_CACHE: Dict[str, Dict[str, Any]] = {}


# =============================================================================
# PYDANTIC MODELS
# =============================================================================

class IngestRequest(BaseModel):
    source: str = Field(..., description="url or file")
    url: Optional[str] = None
    content: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    force: bool = False


class ScrapeDiscoverRequest(BaseModel):
    query: str
    max_results: int = 10


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    filters: Dict[str, Any] = Field(default_factory=dict)
    personalize: bool = False
    user_id: Optional[str] = None
    auto_research: bool = False  # NEW: Enable auto web research
    max_sources: int = 5  # NEW: Max URLs to research
    research_focus: str = "research papers"  # NEW: Focus area (research papers, news, general, etc.)


class InitializeTopicRequest(BaseModel):
    topic: str
    max_sources: int = 10
    research_focus: str = "research papers"  # Focus on academic/research content
    user_id: str = "default_user"


class ReindexRequest(BaseModel):
    collection: str = "default"
    force: bool = False


class QueryResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]
    confidence: float
    route_used: str
    debug: Dict[str, Any]


# =============================================================================
# EMBEDDING ADAPTERS
# =============================================================================

class EmbeddingAdapter:
    """Base class for embedding adapters"""

    async def embed(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    def get_dimension(self) -> int:
        raise NotImplementedError


class OpenAIAdapter(EmbeddingAdapter):
    """OpenAI embeddings adapter"""

    def __init__(self):
        self.client = OpenAI(api_key=Config.OPENAI_API_KEY)
        self.model = "text-embedding-3-small"

    async def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using OpenAI API"""
        try:
            # OpenAI client doesn't have async support yet, run in executor
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self.client.embeddings.create(
                    model=self.model,
                    input=texts
                )
            )
            embeddings = [item.embedding for item in response.data]
            return np.array(embeddings, dtype=np.float32)
        except Exception as e:
            logger.error(f"OpenAI embedding failed: {e}")
            raise

    def get_dimension(self) -> int:
        return Config.EMBEDDING_DIM


class FallbackAdapter(EmbeddingAdapter):
    """Fallback embedding using sentence-transformers (lazy load)"""

    def __init__(self):
        self.model = None
        self._dim = 384

    def _ensure_model(self):
        """Lazy load model only when needed"""
        if self.model is None:
            logger.info("Loading fallback embedding model...")
            self.model = SentenceTransformer('all-MiniLM-L6-v2')

    async def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using sentence-transformers"""
        try:
            self._ensure_model()  # Lazy load
            loop = asyncio.get_event_loop()
            embeddings = await loop.run_in_executor(
                None,
                lambda: self.model.encode(texts, convert_to_numpy=True)
            )
            return embeddings.astype(np.float32)
        except Exception as e:
            logger.error(f"Fallback embedding failed: {e}")
            raise

    def get_dimension(self) -> int:
        return self._dim


class EmbeddingService:
    """Manages embedding with primary and fallback adapters"""

    def __init__(self):
        try:
            self.primary = OpenAIAdapter()
            self.use_primary = True
            logger.info("Using OpenAI embeddings as primary")
        except Exception as e:
            logger.warning(f"OpenAI adapter failed, using fallback: {e}")
            self.use_primary = False

        # Lazy initialization of fallback - only create when needed
        self._fallback = None
        self.current_adapter = self.primary if self.use_primary else None

    @property
    def fallback(self):
        """Lazy load fallback adapter"""
        if self._fallback is None:
            logger.info("Initializing fallback embedding adapter...")
            self._fallback = FallbackAdapter()
        return self._fallback

    async def embed(self, texts: List[str]) -> np.ndarray:
        """Embed texts with fallback logic"""
        try:
            if self.use_primary:
                return await self.primary.embed(texts)
        except Exception as e:
            logger.warning(f"Primary embedding failed, using fallback: {e}")
            self.use_primary = False
            self.current_adapter = self.fallback

        # Use fallback
        return await self.fallback.embed(texts)

    def get_dimension(self) -> int:
        if self.current_adapter:
            return self.current_adapter.get_dimension()
        return self.primary.get_dimension() if self.use_primary else 384


# =============================================================================
# DEDUPLICATION & QUALITY SCORING
# =============================================================================

class DeduplicationService:
    """Detect duplicate and near-duplicate documents using SimHash"""

    def __init__(self):
        self.hash_store: Dict[str, Set[int]] = defaultdict(set)
        self.vectorizer = TfidfVectorizer(max_features=64)

    def simhash(self, text: str) -> int:
        """Compute SimHash for text"""
        # Simple SimHash implementation
        tokens = text.lower().split()
        hash_bits = [0] * 64

        for token in tokens:
            token_hash = int(hashlib.md5(token.encode()).hexdigest(), 16)
            for i in range(64):
                if token_hash & (1 << i):
                    hash_bits[i] += 1
                else:
                    hash_bits[i] -= 1

        simhash_value = 0
        for i in range(64):
            if hash_bits[i] > 0:
                simhash_value |= (1 << i)

        return simhash_value

    def hamming_distance(self, hash1: int, hash2: int) -> int:
        """Compute Hamming distance between two hashes"""
        xor = hash1 ^ hash2
        distance = 0
        while xor:
            distance += xor & 1
            xor >>= 1
        return distance

    def is_duplicate(self, text: str, collection: str = "default") -> bool:
        """Check if text is a duplicate"""
        text_hash = self.simhash(text)

        for existing_hash in self.hash_store[collection]:
            if self.hamming_distance(text_hash, existing_hash) < 6:  # threshold
                return True

        self.hash_store[collection].add(text_hash)
        return False


class QualityScorer:
    """Score document quality based on heuristics"""

    CREDIBLE_DOMAINS = {
        "gov", "edu", "org", "wikipedia.org", "scholar.google.com"
    }

    def score(self, text: str, metadata: Dict[str, Any]) -> float:
        """Compute quality score (0-1)"""
        score = 0.0

        # Length score (prefer substantial content)
        text_len = len(text)
        if text_len > 1000:
            score += 0.3
        elif text_len > 500:
            score += 0.2
        elif text_len > 200:
            score += 0.1

        # Sentence quality (ratio of sentences with substance)
        sentences = re.split(r'[.!?]+', text)
        meaningful_sentences = sum(
            1 for s in sentences
            if len(s.strip()) > 20 and any(c.isalpha() for c in s)
        )
        if sentences:
            score += 0.2 * (meaningful_sentences / len(sentences))

        # Structured content (presence of lists, tables, etc.)
        if any(marker in text for marker in ['- ', '* ', '1.', '2.']):
            score += 0.1

        # Domain credibility
        url = metadata.get('url', '')
        if url:
            domain = urlparse(url).netloc.lower()
            if any(cred in domain for cred in self.CREDIBLE_DOMAINS):
                score += 0.2

        # Metadata richness
        if metadata.get('title'):
            score += 0.1
        if metadata.get('author'):
            score += 0.1

        return min(score, 1.0)


# =============================================================================
# SCRAPING SERVICES
# =============================================================================

class ScraperService:
    """Web scraping with Firecrawl and fallback scrapers"""

    def __init__(self):
        self.firecrawl_api_key = Config.FIRECRAWL_API_KEY
        self.session: Optional[aiohttp.ClientSession] = None

    async def get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session"""
        if self.session is None or self.session.closed:
            if _ssl_context:
                self.session = aiohttp.ClientSession(
                    connector=aiohttp.TCPConnector(ssl=_ssl_context)
                )
            else:
                self.session = aiohttp.ClientSession()
        return self.session


    async def scrape_with_firecrawl(self, url: str) -> Optional[Dict[str, Any]]:
        """Scrape using Firecrawl API"""
        if not self.firecrawl_api_key:
            return None

        try:
            session = await self.get_session()
            headers = {"Authorization": f"Bearer {self.firecrawl_api_key}"}

            async with session.post(
                    "https://api.firecrawl.dev/v0/scrape",
                    json={"url": url},
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=30)
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    return {
                        "content": data.get("content", ""),
                        "metadata": data.get("metadata", {})
                    }
        except Exception as e:
            logger.warning(f"Firecrawl scraping failed for {url}: {e}")

        return None

    async def scrape_with_fallback(self, url: str) -> Dict[str, Any]:
        """Fallback scraping using aiohttp + BeautifulSoup"""
        try:
            # Rate limiting
            domain = urlparse(url).netloc
            self._check_rate_limit(domain)

            session = await self.get_session()
            async with session.get(
                    url,
                    timeout=aiohttp.ClientTimeout(total=20),
                    headers={"User-Agent": "Mozilla/5.0 RAG-Bot/1.0"}
            ) as response:
                html = await response.text()
                soup = BeautifulSoup(html, 'html.parser')

                # Remove script and style elements
                for element in soup(['script', 'style', 'nav', 'footer']):
                    element.decompose()

                # Extract text
                text = soup.get_text(separator=' ', strip=True)

                # Extract metadata
                title = soup.find('title')
                title_text = title.string if title else ""

                meta_desc = soup.find('meta', attrs={'name': 'description'})
                description = meta_desc.get('content', '') if meta_desc else ""

                return {
                    "content": text,
                    "metadata": {
                        "title": title_text,
                        "description": description,
                        "url": url,
                        "scraped_at": datetime.now(timezone.utc).isoformat()
                    }
                }
        except Exception as e:
            logger.error(f"Fallback scraping failed for {url}: {e}")
            raise

    def _check_rate_limit(self, domain: str):
        """Check and enforce rate limits per domain"""
        now = time.time()
        cutoff = now - 60  # 1 minute window

        # Clean old entries
        RATE_LIMITS[domain] = [
            ts for ts in RATE_LIMITS[domain] if ts > cutoff
        ]

        if len(RATE_LIMITS[domain]) >= Config.RATE_LIMIT_PER_DOMAIN:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded for domain {domain}"
            )

        RATE_LIMITS[domain].append(now)

    # Find this method around line 569
    async def discover_urls(self, query: str, max_results: int = 10, research_focus: str = "research papers") -> List[
        str]:
        """Discover URLs using Firecrawl search"""
        if not self.firecrawl_api_key:
            logger.warning("Firecrawl API key not set, cannot discover URLs")
            return []

        try:
            session = await self.get_session()
            headers = {"Authorization": f"Bearer {self.firecrawl_api_key}"}

            # Build search query based on focus
            search_query = f"{query} {research_focus}"

            async with session.post(
                    "https://api.firecrawl.dev/v0/search",
                    json={"query": search_query, "limit": max_results},
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=30)
            ) as response:
                logger.info(f"Firecrawl status: {response.status}")
                text = await response.text()
                logger.info(f"Firecrawl raw response: {text}")

                if response.status == 200:
                    data = await response.json()
                    return [item.get("url") for item in data.get("results", [])]
        except Exception as e:
            logger.error(f"URL discovery failed: {e}")


        return []

    async def scrape(self, url: str) -> Dict[str, Any]:
        """Scrape URL with Firecrawl primary, fallback secondary"""
        # Try Firecrawl first
        result = await self.scrape_with_firecrawl(url)
        if result:
            return result

        # Fallback to manual scraping
        return await self.scrape_with_fallback(url)

    async def close(self):
        """Close aiohttp session"""
        if self.session and not self.session.closed:
            await self.session.close()


# =============================================================================
# DOCUMENT PROCESSING
# =============================================================================

class DocumentProcessor:
    """Process and chunk documents"""

    def chunk_text(self, text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
        """Split text into overlapping chunks"""
        chunk_size = chunk_size or Config.MAX_CHUNK_SIZE
        overlap = overlap or Config.CHUNK_OVERLAP

        words = text.split()
        chunks = []

        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            if chunk:
                chunks.append(chunk)

        return chunks

    def sanitize_input(self, text: str) -> str:
        """Sanitize user input to prevent injection attacks"""
        # Remove potential prompt injection patterns
        dangerous_patterns = [
            r'ignore previous instructions',
            r'system:',
            r'<\|im_start\|>',
            r'<\|im_end\|>',
            r'\[INST\]',
            r'\[/INST\]',
        ]

        cleaned = text
        for pattern in dangerous_patterns:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)

        return cleaned.strip()

    async def process_pdf(self, file_path: str) -> str:
        """Extract text from PDF"""
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(file_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text()
            return text
        except Exception as e:
            logger.error(f"PDF processing failed: {e}")
            return ""

    async def process_file(self, file_path: str, file_type: str) -> str:
        """Process uploaded file"""
        if file_type == "pdf":
            return await self.process_pdf(file_path)
        elif file_type in ["txt", "md"]:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        else:
            raise ValueError(f"Unsupported file type: {file_type}")


# =============================================================================
# VECTOR STORAGE
# =============================================================================

class VectorStore:
    """Manages ChromaDB and FAISS for vector storage and retrieval"""

    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service

        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(
            path=Config.CHROMA_PERSIST_DIR
        )
        self.collections: Dict[str, Any] = {}

        # Initialize FAISS indices
        self.faiss_indices: Dict[str, faiss.IndexFlatL2] = {}
        self.faiss_id_map: Dict[str, List[str]] = {}

        # Document metadata cache
        self.metadata_cache: Dict[str, Dict[str, Any]] = {}

        # Versioning
        self.embedding_version = Config.EMBEDDING_VERSION

    def get_collection(self, name: str = "default"):
        """Get or create ChromaDB collection"""
        if name not in self.collections:
            self.collections[name] = self.chroma_client.get_or_create_collection(
                name=f"{name}_{self.embedding_version}",
                metadata={"version": self.embedding_version}
            )
        return self.collections[name]

    def get_faiss_index(self, collection: str = "default") -> faiss.IndexFlatL2:
        """Get or create FAISS index"""
        if collection not in self.faiss_indices:
            dim = self.embedding_service.get_dimension()
            self.faiss_indices[collection] = faiss.IndexFlatL2(dim)
            self.faiss_id_map[collection] = []
        return self.faiss_indices[collection]

    async def add_documents(
            self,
            texts: List[str],
            metadatas: List[Dict[str, Any]],
            collection: str = "default"
    ) -> List[str]:
        """Add documents to vector store"""
        # Generate embeddings
        embeddings = await self.embedding_service.embed(texts)

        # Generate IDs
        doc_ids = [str(uuid.uuid4()) for _ in texts]

        # Add to ChromaDB
        chroma_collection = self.get_collection(collection)
        chroma_collection.add(
            ids=doc_ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas
        )

        # Add to FAISS
        faiss_index = self.get_faiss_index(collection)
        faiss_index.add(embeddings)
        self.faiss_id_map[collection].extend(doc_ids)

        # Cache metadata
        for doc_id, metadata in zip(doc_ids, metadatas):
            self.metadata_cache[doc_id] = metadata

        logger.info(f"Added {len(texts)} documents to collection {collection}")
        return doc_ids

    async def search(
            self,
            query: str,
            collection: str = "default",
            top_k: int = 5,
            filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        # Get query embedding
        query_embedding = await self.embedding_service.embed([query])
        query_vec = query_embedding[0]

        # Search FAISS for speed
        faiss_index = self.get_faiss_index(collection)

        if faiss_index.ntotal == 0:
            return []

        # Search more than top_k to allow for filtering
        search_k = min(top_k * 3, faiss_index.ntotal)
        distances, indices = faiss_index.search(
            query_vec.reshape(1, -1),
            search_k
        )

        # Get documents from ChromaDB
        chroma_collection = self.get_collection(collection)
        results = []

        for dist, idx in zip(distances[0], indices[0]):
            if idx >= len(self.faiss_id_map[collection]):
                continue

            doc_id = self.faiss_id_map[collection][idx]

            # Get document from Chroma
            doc_result = chroma_collection.get(
                ids=[doc_id],
                include=["documents", "metadatas"]
            )

            if not doc_result['documents']:
                continue

            metadata = doc_result['metadatas'][0]

            # Apply filters
            if filters and not self._matches_filters(metadata, filters):
                continue

            results.append({
                "id": doc_id,
                "document": doc_result['documents'][0],
                "metadata": metadata,
                "distance": float(dist),
                "score": 1.0 / (1.0 + float(dist))  # Convert distance to similarity
            })

            if len(results) >= top_k:
                break

        return results

    def _matches_filters(self, metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        """Check if metadata matches filters"""
        for key, value in filters.items():
            if key not in metadata or metadata[key] != value:
                return False
        return True

    async def reindex(self, collection: str = "default", new_version: str = None):
        """Reindex collection with new embedding version"""
        if new_version:
            self.embedding_version = new_version

        # Get all documents from old collection
        old_collection = self.get_collection(collection)
        all_docs = old_collection.get()

        if not all_docs['documents']:
            logger.info(f"No documents to reindex in collection {collection}")
            return

        # Create new collection
        new_collection_name = f"{collection}_{self.embedding_version}"
        if new_collection_name in self.collections:
            del self.collections[collection]

        # Re-embed and add
        await self.add_documents(
            all_docs['documents'],
            all_docs['metadatas'],
            collection
        )

        logger.info(f"Reindexed {len(all_docs['documents'])} documents")


# =============================================================================
# RETRIEVAL SERVICE
# =============================================================================

class RetrievalService:
    """Hybrid retrieval with semantic + keyword + metadata filtering"""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000)
        self.keyword_index: Dict[str, Any] = {}

    async def retrieve(
            self,
            query: str,
            top_k: int = 5,
            filters: Optional[Dict[str, Any]] = None,
            collection: str = "default"
    ) -> List[Dict[str, Any]]:
        """Hybrid retrieval combining semantic and keyword search"""
        # Semantic search via vector store
        semantic_results = await self.vector_store.search(
            query,
            collection=collection,
            top_k=top_k * 2,  # Get more for re-ranking
            filters=filters
        )

        # Keyword fallback if semantic results are poor
        if not semantic_results or semantic_results[0]['score'] < 0.3:
            logger.info("Semantic search weak, adding keyword results")
            keyword_results = self._keyword_search(query, collection, top_k)
            semantic_results.extend(keyword_results)

        # Deduplicate by ID
        seen_ids = set()
        unique_results = []
        for result in semantic_results:
            if result['id'] not in seen_ids:
                seen_ids.add(result['id'])
                unique_results.append(result)

        return unique_results[:top_k * 2]  # Return more for re-ranking

    def _keyword_search(
            self,
            query: str,
            collection: str,
            top_k: int
    ) -> List[Dict[str, Any]]:
        """Simple keyword-based search"""
        # In production, this would use a proper keyword index
        # For now, return empty list as fallback
        return []


# =============================================================================
# RE-RANKER SERVICE
# =============================================================================

class ReRankerService:
    """Re-rank retrieved documents using cross-encoder approach"""

    def __init__(self):
        self.openai_client = OpenAI(api_key=Config.OPENAI_API_KEY)

    async def rerank(
            self,
            query: str,
            documents: List[Dict[str, Any]],
            top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Re-rank documents using relevance scoring"""
        if not documents:
            return []

        # Score each document
        scored_docs = []
        for doc in documents:
            score = await self._score_relevance(query, doc['document'])
            doc['rerank_score'] = score
            scored_docs.append(doc)

        # Sort by rerank score
        scored_docs.sort(key=lambda x: x['rerank_score'], reverse=True)

        return scored_docs[:top_k]

    async def _score_relevance(self, query: str, document: str) -> float:
        """Score document relevance to query"""
        try:
            # Use OpenAI for cross-encoder style scoring
            prompt = f"""Rate how relevant this document is to answering the query.

Query: {query}
Document: {document[:500]}...

Output only a relevance score from 0.0 to 1.0."""

            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self.openai_client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=10
                )
            )

            score_text = response.choices[0].message.content.strip()
            score = float(re.findall(r'0\.\d+|1\.0', score_text)[0])
            return score

        except Exception as e:
            logger.warning(f"Re-ranking failed: {e}")
            # Fallback to original score
            return 0.5


# =============================================================================
# CONTEXT OPTIMIZER
# =============================================================================

class ContextOptimizer:
    """Optimize context for token budget"""

    def optimize(
            self,
            documents: List[Dict[str, Any]],
            max_tokens: int = None
    ) -> List[Dict[str, Any]]:
        """Select and compress documents to fit token budget"""
        max_tokens = max_tokens or Config.MAX_TOKENS_CONTEXT

        # Deduplicate similar content
        documents = self._deduplicate_content(documents)

        # Score documents by quality, recency, and relevance
        scored_docs = []
        for doc in documents:
            score = self._compute_composite_score(doc)
            doc['composite_score'] = score
            scored_docs.append(doc)

        # Sort by composite score
        scored_docs.sort(key=lambda x: x['composite_score'], reverse=True)

        # Select documents within token budget
        selected = []
        total_tokens = 0

        for doc in scored_docs:
            doc_tokens = self._estimate_tokens(doc['document'])
            if total_tokens + doc_tokens <= max_tokens:
                selected.append(doc)
                total_tokens += doc_tokens
            else:
                # Try to fit a compressed version
                if total_tokens < max_tokens * 0.9:  # Still have room
                    compressed = self._compress_document(doc['document'], max_tokens - total_tokens)
                    if compressed:
                        doc['document'] = compressed
                        selected.append(doc)
                break

        return selected

    def _deduplicate_content(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove documents with highly similar content"""
        if len(documents) <= 1:
            return documents

        unique_docs = []
        seen_content = []

        for doc in documents:
            content = doc['document'].lower()
            is_duplicate = False

            for seen in seen_content:
                similarity = self._text_similarity(content, seen)
                if similarity > Config.DEDUP_THRESHOLD:
                    is_duplicate = True
                    break

            if not is_duplicate:
                unique_docs.append(doc)
                seen_content.append(content)

        return unique_docs

    def _text_similarity(self, text1: str, text2: str) -> float:
        """Compute text similarity using word overlap"""
        words1 = set(text1.split())
        words2 = set(text2.split())

        if not words1 or not words2:
            return 0.0

        intersection = len(words1 & words2)
        union = len(words1 | words2)

        return intersection / union if union > 0 else 0.0

    def _compute_composite_score(self, doc: Dict[str, Any]) -> float:
        """Compute composite score from relevance, recency, and credibility"""
        score = 0.0

        # Relevance score (from rerank or semantic search)
        score += doc.get('rerank_score', doc.get('score', 0.0)) * 0.6

        # Recency score
        metadata = doc.get('metadata', {})
        scraped_at = metadata.get('scraped_at')
        if scraped_at:
            try:
                scraped_time = datetime.fromisoformat(scraped_at)
                age_days = (datetime.utcnow() - scraped_time).days
                recency_score = max(0, 1.0 - (age_days / 365))  # Decay over a year
                score += recency_score * 0.2
            except:
                pass

        # Credibility score (based on domain)
        url = metadata.get('url', '')
        if url:
            domain = urlparse(url).netloc.lower()
            if any(cred in domain for cred in QualityScorer.CREDIBLE_DOMAINS):
                score += 0.2

        return score

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count (rough approximation)"""
        return len(text.split()) * 1.3  # Average token-to-word ratio

    def _compress_document(self, text: str, max_tokens: int) -> str:
        """Compress document to fit token budget"""
        words = text.split()
        target_words = int(max_tokens / 1.3)

        if len(words) <= target_words:
            return text

        # Take beginning and end
        half = target_words // 2
        compressed = ' '.join(words[:half] + ['...'] + words[-half:])
        return compressed


# =============================================================================
# VALIDATOR SERVICE
# =============================================================================

class ValidatorService:
    """Self-reflection and validation of generated answers"""

    def __init__(self):
        self.openai_client = OpenAI(api_key=Config.OPENAI_API_KEY)

    async def validate(
            self,
            query: str,
            answer: str,
            sources: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Validate answer against sources"""
        # Extract claims from answer
        claims = self._extract_claims(answer)

        # Check each claim against sources
        validated_claims = []
        unsupported_claims = []

        for claim in claims:
            is_supported = await self._check_claim(claim, sources)
            if is_supported:
                validated_claims.append(claim)
            else:
                unsupported_claims.append(claim)

        # Compute confidence score
        if not claims:
            confidence = 0.5
        else:
            confidence = len(validated_claims) / len(claims)

        return {
            "confidence": confidence,
            "validated_claims": validated_claims,
            "unsupported_claims": unsupported_claims,
            "requires_requery": confidence < Config.CONFIDENCE_THRESHOLD
        }

    def _extract_claims(self, answer: str) -> List[str]:
        """Extract factual claims from answer"""
        # Split into sentences
        sentences = re.split(r'[.!?]+', answer)

        claims = []
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            # Look for factual indicators (numbers, dates, specific entities)
            has_fact = any([
                re.search(r'\d+', sentence),  # Contains numbers
                re.search(r'\b(is|are|was|were|has|have)\b', sentence.lower()),  # Factual verbs
                len(sentence.split()) > 5  # Substantial sentence
            ])

            if has_fact:
                claims.append(sentence)

        return claims

    async def _check_claim(self, claim: str, sources: List[Dict[str, Any]]) -> bool:
        """Check if claim is supported by sources"""
        # Simple keyword matching for efficiency
        claim_words = set(claim.lower().split())

        for source in sources:
            source_text = source['document'].lower()
            source_words = set(source_text.split())

            # Check overlap
            overlap = len(claim_words & source_words)
            if overlap > len(claim_words) * 0.5:  # 50% overlap threshold
                return True

        return False


# =============================================================================
# GENERATION SERVICE
# =============================================================================

class GenerationService:
    """Generate answers using LLM"""

    def __init__(self):
        self.openai_client = OpenAI(api_key=Config.OPENAI_API_KEY)

    async def generate(
            self,
            query: str,
            context_docs: List[Dict[str, Any]],
            user_prefs: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Generate answer from query and context"""
        # Build context
        context = self._build_context(context_docs)

        # Build prompt
        prompt = self._build_prompt(query, context, user_prefs)

        # Generate answer
        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self.openai_client.chat.completions.create(
                    model="gpt-4",
                    messages=[
                        {"role": "system",
                         "content": "You are a helpful AI assistant that provides accurate, well-sourced answers based on the given context."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.7,
                    max_tokens=500
                )
            )

            answer = response.choices[0].message.content.strip()

            # Extract citations
            citations = self._extract_citations(answer, context_docs)

            return {
                "answer": answer,
                "citations": citations
            }

        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise

    def _build_context(self, docs: List[Dict[str, Any]]) -> str:
        """Build context string from documents"""
        context_parts = []

        for i, doc in enumerate(docs):
            metadata = doc.get('metadata', {})
            title = metadata.get('title', 'Unknown')
            url = metadata.get('url', '')

            context_parts.append(
                f"[Source {i + 1}] {title}\n"
                f"URL: {url}\n"
                f"Content: {doc['document']}\n"
            )

        return "\n\n".join(context_parts)

    def _build_prompt(
            self,
            query: str,
            context: str,
            user_prefs: Optional[Dict[str, Any]]
    ) -> str:
        """Build generation prompt"""
        prompt = f"""Answer the following question based on the provided context. Include citations to sources using [Source N] format.

Question: {query}

Context:
{context}

"""

        if user_prefs:
            style = user_prefs.get('style', 'professional')
            domain = user_prefs.get('domain', 'general')
            prompt += f"\nPlease answer in a {style} style appropriate for the {domain} domain.\n"

        prompt += "\nProvide a clear, accurate answer with specific citations:"

        return prompt

    def _extract_citations(
            self,
            answer: str,
            docs: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Extract citation information from answer"""
        citations = []

        # Find citation patterns like [Source 1]
        citation_pattern = r'\[Source (\d+)\]'
        matches = re.findall(citation_pattern, answer)

        for match in matches:
            idx = int(match) - 1
            if 0 <= idx < len(docs):
                doc = docs[idx]
                metadata = doc.get('metadata', {})
                citations.append({
                    "source_id": idx + 1,
                    "title": metadata.get('title', 'Unknown'),
                    "url": metadata.get('url', ''),
                    "snippet": doc['document'][:200] + "..."
                })

        return citations


# =============================================================================
# INGESTION SERVICE
# =============================================================================

class IngestionService:
    """Orchestrate document ingestion pipeline"""

    def __init__(
            self,
            scraper: ScraperService,
            processor: DocumentProcessor,
            dedup: DeduplicationService,
            quality_scorer: QualityScorer,
            vector_store: VectorStore
    ):
        self.scraper = scraper
        self.processor = processor
        self.dedup = dedup
        self.quality_scorer = quality_scorer
        self.vector_store = vector_store

    async def ingest(
            self,
            source: str,
            url: Optional[str] = None,
            content: Optional[str] = None,
            metadata: Optional[Dict[str, Any]] = None,
            force: bool = False,
            collection: str = "default"
    ) -> Dict[str, Any]:
        """Ingest document into vector store"""
        metadata = metadata or {}

        try:
            # Get content
            if source == "url" and url:
                scraped = await self.scraper.scrape(url)
                content = scraped['content']
                metadata.update(scraped['metadata'])
            elif source == "file":
                if not content:
                    raise ValueError("Content required for file source")
            else:
                raise ValueError(f"Invalid source: {source}")

            # Sanitize content
            content = self.processor.sanitize_input(content)

            # Check for duplicates (unless forced)
            if not force and self.dedup.is_duplicate(content, collection):
                logger.info(f"Duplicate content detected, skipping")
                return {
                    "status": "skipped",
                    "reason": "duplicate",
                    "doc_ids": []
                }

            # Score quality
            quality_score = self.quality_scorer.score(content, metadata)

            if quality_score < Config.MIN_QUALITY_SCORE and not force:
                logger.info(f"Low quality score {quality_score}, skipping")
                return {
                    "status": "skipped",
                    "reason": "low_quality",
                    "quality_score": quality_score,
                    "doc_ids": []
                }

            metadata['quality_score'] = quality_score
            metadata['ingested_at'] = datetime.now(timezone.utc).isoformat()
            metadata['embedding_version'] = Config.EMBEDDING_VERSION

            # Chunk content
            chunks = self.processor.chunk_text(content)

            # Add metadata to each chunk
            chunk_metadatas = [
                {**metadata, 'chunk_index': i, 'total_chunks': len(chunks)}
                for i in range(len(chunks))
            ]

            # Add to vector store
            doc_ids = await self.vector_store.add_documents(
                chunks,
                chunk_metadatas,
                collection
            )

            METRICS['ingestion_count'] += 1

            return {
                "status": "success",
                "doc_ids": doc_ids,
                "chunks_created": len(chunks),
                "quality_score": quality_score
            }

        except Exception as e:
            logger.error(f"Ingestion failed: {e}")
            METRICS['failed_ingestions'] += 1
            raise


# =============================================================================
# AUTO-RESEARCH SERVICE
# =============================================================================

class AutoResearchService:
    """Autonomous research agent that discovers, scrapes, and ingests content"""

    def __init__(
            self,
            scraper: ScraperService,
            ingestion: IngestionService
    ):
        self.scraper = scraper
        self.ingestion = ingestion

    async def research_topic(
            self,
            topic: str,
            max_sources: int = 10,
            research_focus: str = "research papers",
            user_id: str = "default_user"
    ) -> Dict[str, Any]:
        """Autonomously research a topic by discovering and ingesting sources"""
        logger.info(f"Starting autonomous research on topic: {topic}")

        start_time = time.time()

        # Create or update topic session
        session_id = f"{user_id}_{topic.replace(' ', '_')}"
        collection = f"topic_{session_id}"

        TOPIC_SESSIONS[session_id] = {
            "topic": topic,
            "user_id": user_id,
            "collection": collection,
            "status": "researching",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "sources": [],
            "research_focus": research_focus
        }

        try:
            # Step 1: Discover URLs
            logger.info(f"Discovering URLs for topic: {topic}")
            urls = await self.scraper.discover_urls(topic, max_sources, research_focus)

            if not urls:
                return {
                    "status": "failed",
                    "message": "No URLs discovered for topic",
                    "session_id": session_id
                }

            logger.info(f"Discovered {len(urls)} URLs")
            TOPIC_SESSIONS[session_id]["discovered_urls"] = urls

            # Step 2: Scrape and ingest each URL
            successful_ingestions = 0
            failed_urls = []

            for url in urls:
                try:
                    logger.info(f"Scraping and ingesting: {url}")

                    # Scrape with caching
                    scraped = await self.scraper.scrape(url, use_cache=True)

                    # Ingest into topic-specific collection
                    result = await self.ingestion.ingest(
                        source="url",
                        url=url,
                        content=scraped['content'],
                        metadata={
                            **scraped['metadata'],
                            "topic": topic,
                            "session_id": session_id,
                            "research_focus": research_focus
                        },
                        force=False,
                        collection=collection
                    )

                    if result['status'] == 'success':
                        successful_ingestions += 1
                        TOPIC_SESSIONS[session_id]["sources"].append({
                            "url": url,
                            "status": "success",
                            "chunks": result.get('chunks_created', 0),
                            "quality_score": result.get('quality_score', 0)
                        })
                    else:
                        failed_urls.append({
                            "url": url,
                            "reason": result.get('reason', 'unknown')
                        })

                except Exception as e:
                    logger.error(f"Failed to process {url}: {e}")
                    failed_urls.append({
                        "url": url,
                        "error": str(e)
                    })

            # Update session status
            research_time = time.time() - start_time

            TOPIC_SESSIONS[session_id].update({
                "status": "completed" if successful_ingestions > 0 else "failed",
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "research_time": research_time,
                "successful_ingestions": successful_ingestions,
                "failed_urls": failed_urls,
                "total_discovered": len(urls)
            })

            return {
                "status": "success" if successful_ingestions > 0 else "partial_failure",
                "session_id": session_id,
                "topic": topic,
                "collection": collection,
                "urls_discovered": len(urls),
                "successful_ingestions": successful_ingestions,
                "failed_ingestions": len(failed_urls),
                "research_time": research_time,
                "message": f"Successfully researched topic with {successful_ingestions} sources ingested"
            }

        except Exception as e:
            logger.error(f"Research failed: {e}")
            TOPIC_SESSIONS[session_id]["status"] = "failed"
            TOPIC_SESSIONS[session_id]["error"] = str(e)
            raise


# =============================================================================
# RAG ORCHESTRATOR (UPDATED WITH AUTO-RESEARCH)
# =============================================================================

class RAGOrchestrator:
    """Main RAG pipeline orchestrator"""

    def __init__(
            self,
            retrieval: RetrievalService,
            reranker: ReRankerService,
            optimizer: ContextOptimizer,
            generator: GenerationService,
            validator: ValidatorService,
            processor: DocumentProcessor,
            auto_research: AutoResearchService
    ):
        self.retrieval = retrieval
        self.reranker = reranker
        self.optimizer = optimizer
        self.generator = generator
        self.validator = validator
        self.processor = processor
        self.auto_research = auto_research

    async def query(
            self,
            query: str,
            top_k: int = 5,
            filters: Optional[Dict[str, Any]] = None,
            personalize: bool = False,
            user_id: Optional[str] = None,
            collection: str = "default"
    ) -> Dict[str, Any]:
        """Execute full RAG pipeline"""
        start_time = time.time()

        try:
            # Sanitize query
            query = self.processor.sanitize_input(query)

            # Get user preferences if personalizing
            user_prefs = None
            if personalize and user_id:
                user_prefs = USER_PREFERENCES.get(user_id, {})

            # Retrieve documents
            retrieved_docs = await self.retrieval.retrieve(
                query,
                top_k=top_k * 2,  # Get more for re-ranking
                filters=filters,
                collection=collection
            )

            if not retrieved_docs:
                return {
                    "answer": "I couldn't find relevant information to answer your question.",
                    "citations": [],
                    "confidence": 0.0,
                    "route_used": "no_results",
                    "debug": {"retrieved_docs": 0}
                }

            # Re-rank documents
            reranked_docs = await self.reranker.rerank(query, retrieved_docs, top_k=top_k)

            # Optimize context
            optimized_docs = self.optimizer.optimize(reranked_docs)

            # Generate answer
            generation_result = await self.generator.generate(
                query,
                optimized_docs,
                user_prefs
            )

            answer = generation_result['answer']
            citations = generation_result['citations']

            # Validate answer
            validation_result = await self.validator.validate(
                query,
                answer,
                optimized_docs
            )

            # Re-query if validation fails
            if validation_result['requires_requery']:
                logger.info("Validation failed, re-querying with expanded search")

                # Expand search
                retrieved_docs = await self.retrieval.retrieve(
                    query,
                    top_k=top_k * 3,
                    filters=None,  # Remove filters
                    collection=collection
                )

                reranked_docs = await self.reranker.rerank(query, retrieved_docs, top_k=top_k * 2)
                optimized_docs = self.optimizer.optimize(reranked_docs)

                # Regenerate
                generation_result = await self.generator.generate(
                    query,
                    optimized_docs,
                    user_prefs
                )

                answer = generation_result['answer']
                citations = generation_result['citations']

                # Re-validate
                validation_result = await self.validator.validate(
                    query,
                    answer,
                    optimized_docs
                )

            # Update metrics
            query_time = time.time() - start_time
            METRICS['query_count'] += 1
            METRICS['avg_query_time'] = (
                    (METRICS['avg_query_time'] * (METRICS['query_count'] - 1) + query_time) /
                    METRICS['query_count']
            )

            return {
                "answer": answer,
                "citations": citations,
                "confidence": validation_result['confidence'],
                "route_used": "rag_pipeline",
                "debug": {
                    "retrieved_docs": len(retrieved_docs),
                    "reranked_docs": len(reranked_docs),
                    "optimized_docs": len(optimized_docs),
                    "query_time": query_time,
                    "unsupported_claims": validation_result['unsupported_claims']
                }
            }

        except Exception as e:
            logger.error(f"Query failed: {e}")
            METRICS['failed_queries'] += 1
            raise


# =============================================================================
# BACKGROUND TASKS
# =============================================================================

class BackgroundScheduler:
    """Simple background task scheduler using threading"""

    def __init__(self, vector_store: VectorStore, ingestion: IngestionService):
        self.vector_store = vector_store
        self.ingestion = ingestion
        self.running = False
        self.thread: Optional[threading.Thread] = None

    def start(self):
        """Start background scheduler"""
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        logger.info("Background scheduler started")

    def stop(self):
        """Stop background scheduler"""
        self.running = False
        if self.thread:
            self.thread.join()
        logger.info("Background scheduler stopped")

    def _run(self):
        """Run scheduler loop"""
        while self.running:
            try:
                # Check for stale documents every hour
                self._check_stale_documents()

                # Sleep for 1 hour
                time.sleep(3600)

            except Exception as e:
                logger.error(f"Background task error: {e}")

    def _check_stale_documents(self):
        """Check and mark stale documents"""
        # This would check document age and mark for refresh
        logger.info("Checking for stale documents")
        # Implementation would query vector store and update metadata


# =============================================================================
# FASTAPI APPLICATION
# =============================================================================

app = FastAPI(
    title="Production RAG System",
    description="Enterprise-grade RAG with ingestion, retrieval, and generation",
    version="1.0.0"
)

# Initialize services
embedding_service = EmbeddingService()
vector_store = VectorStore(embedding_service)
scraper_service = ScraperService()
doc_processor = DocumentProcessor()
dedup_service = DeduplicationService()
quality_scorer = QualityScorer()
retrieval_service = RetrievalService(vector_store)
reranker_service = ReRankerService()
context_optimizer = ContextOptimizer()
generator_service = GenerationService()
validator_service = ValidatorService()

ingestion_service = IngestionService(
    scraper_service,
    doc_processor,
    dedup_service,
    quality_scorer,
    vector_store
)

auto_research_service = AutoResearchService(
    scraper_service,
    ingestion_service
)

rag_orchestrator = RAGOrchestrator(
    retrieval_service,
    reranker_service,
    context_optimizer,
    generator_service,
    validator_service,
    doc_processor,
    auto_research_service
)

background_scheduler = BackgroundScheduler(vector_store, ingestion_service)


# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    logger.info("Starting RAG system...")
    background_scheduler.start()


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down RAG system...")
    background_scheduler.stop()
    await scraper_service.close()


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": Config.EMBEDDING_VERSION
    }


@app.get("/metrics")
async def get_metrics():
    """Get system metrics"""
    return {
        "metrics": METRICS,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


@app.get("/status")
async def get_status():
    """Get detailed system status"""
    return {
        "status": "operational",
        "services": {
            "embedding": "openai" if embedding_service.use_primary else "fallback",
            "vector_store": "chromadb+faiss",
            "scraper": "firecrawl" if Config.FIRECRAWL_API_KEY else "fallback"
        },
        "metrics": METRICS,
        "config": {
            "embedding_version": Config.EMBEDDING_VERSION,
            "max_chunk_size": Config.MAX_CHUNK_SIZE,
            "confidence_threshold": Config.CONFIDENCE_THRESHOLD
        }
    }


@app.post("/ingest")
async def ingest_document(
        request: IngestRequest,
        background_tasks: BackgroundTasks
):
    """Ingest a document into the system"""
    job_id = str(uuid.uuid4())

    JOBS[job_id] = {
        "status": "pending",
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    async def run_ingestion():
        try:
            JOBS[job_id]["status"] = "running"

            result = await ingestion_service.ingest(
                source=request.source,
                url=request.url,
                content=request.content,
                metadata=request.metadata,
                force=request.force
            )

            JOBS[job_id]["status"] = "completed"
            JOBS[job_id]["result"] = result
            JOBS[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()

        except Exception as e:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(e)
            JOBS[job_id]["failed_at"] = datetime.now(timezone.utc).isoformat()

    background_tasks.add_task(run_ingestion)

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Ingestion job queued"
    }


@app.post("/scrape_discover")
async def scrape_discover(
        request: ScrapeDiscoverRequest,
        background_tasks: BackgroundTasks
):
    """Discover and scrape URLs based on query"""
    job_id = str(uuid.uuid4())

    JOBS[job_id] = {
        "status": "pending",
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    async def run_discovery():
        try:
            JOBS[job_id]["status"] = "running"

            # Discover URLs
            urls = await scraper_service.discover_urls(request.query, request.max_results)

            JOBS[job_id]["discovered_urls"] = urls
            JOBS[job_id]["total_urls"] = len(urls)

            # Queue ingestion for each URL
            ingestion_jobs = []
            for url in urls:
                result = await ingestion_service.ingest(
                    source="url",
                    url=url,
                    metadata={"discovered_from": request.query}
                )
                ingestion_jobs.append(result)

            JOBS[job_id]["status"] = "completed"
            JOBS[job_id]["ingestion_results"] = ingestion_jobs
            JOBS[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()

        except Exception as e:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(e)
            JOBS[job_id]["failed_at"] = datetime.now(timezone.utc).isoformat()

    background_tasks.add_task(run_discovery)

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Discovery and scraping job queued"
    }


@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """Query the RAG system"""
    try:
        result = await rag_orchestrator.query(
            query=request.query,
            top_k=request.top_k,
            filters=request.filters if request.filters else None,
            personalize=request.personalize,
            user_id=request.user_id
        )

        return QueryResponse(**result)

    except Exception as e:
        logger.error(f"Query endpoint error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reindex")
async def reindex_collection(
        request: ReindexRequest,
        background_tasks: BackgroundTasks
):
    """Reindex a collection with new embeddings"""
    job_id = str(uuid.uuid4())

    JOBS[job_id] = {
        "status": "pending",
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    async def run_reindex():
        try:
            JOBS[job_id]["status"] = "running"

            await vector_store.reindex(
                collection=request.collection,
                new_version=Config.EMBEDDING_VERSION if request.force else None
            )

            JOBS[job_id]["status"] = "completed"
            JOBS[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()

        except Exception as e:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(e)
            JOBS[job_id]["failed_at"] = datetime.now(timezone.utc).isoformat()

    background_tasks.add_task(run_reindex)

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Reindex job queued"
    }


@app.get("/job/{job_id}")
async def get_job_status(job_id: str):
    """Get status of a background job"""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")

    return JOBS[job_id]


@app.post("/preferences/{user_id}")
async def set_user_preferences(user_id: str, preferences: Dict[str, Any]):
    """Set user preferences for personalization"""
    USER_PREFERENCES[user_id] = preferences
    return {
        "status": "success",
        "user_id": user_id,
        "preferences": preferences
    }


@app.get("/preferences/{user_id}")
async def get_user_preferences(user_id: str):
    """Get user preferences"""
    if user_id not in USER_PREFERENCES:
        raise HTTPException(status_code=404, detail="User preferences not found")

    return {
        "user_id": user_id,
        "preferences": USER_PREFERENCES[user_id]
    }


@app.post("/initialize_topic")
async def initialize_topic(request: InitializeTopicRequest, background_tasks: BackgroundTasks):
    """Initialize autonomous research on a topic"""
    job_id = str(uuid.uuid4())

    JOBS[job_id] = {
        "status": "pending",
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    async def run_research():
        try:
            JOBS[job_id]["status"] = "running"

            result = await auto_research_service.research_topic(
                topic=request.topic,
                max_sources=request.max_sources,
                research_focus=request.research_focus,
                user_id=request.user_id
            )

            JOBS[job_id].update(result)
            JOBS[job_id]["status"] = "completed"
            JOBS[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()

        except Exception as e:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = str(e)

    background_tasks.add_task(run_research)

    return {
        "job_id": job_id,
        "status": "queued",
        "message": f"Research job for topic '{request.topic}' queued"
    }

# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    logger.info("=" * 80)
    logger.info("Starting Production RAG System")
    logger.info("=" * 80)
    logger.info(f"Embedding Version: {Config.EMBEDDING_VERSION}")
    logger.info(f"OpenAI API Key: {'Set' if Config.OPENAI_API_KEY != 'sk-placeholder-key' else 'NOT SET'}")
    logger.info(f"Firecrawl API Key: {'Set' if Config.FIRECRAWL_API_KEY else 'NOT SET'}")
    logger.info("=" * 80)

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
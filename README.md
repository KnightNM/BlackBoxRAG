# RAG Firecrawl Research API

This repository contains a topic-scoped research pipeline and a React frontend. The backend uses
Firecrawl search/scraping, Gemini embeddings and generation, and persistent ChromaDB collections.

`rag-front-end-new/` is the canonical frontend.

## Requirements

- Python 3.11–3.13
- [uv](https://docs.astral.sh/uv/)
- Node.js 24+
- Gemini and Firecrawl API keys

## Local setup

```bash
cp .env.template .env
# Fill in local values. Never commit .env.
uv sync
uv run uvicorn backend_API:app --reload
```

In another terminal:

```bash
cd rag-front-end-new
npm ci
npm run dev
```

The default frontend is served at `http://localhost:5173`. Add that origin to `ALLOWED_ORIGINS`
when using Vite locally, for example:

```dotenv
ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
VITE_API_URL=http://localhost:8000
```

## Security model

- Development mode permits unauthenticated API calls only for local iteration.
- Non-development environments require `RAG_API_KEY`.
- A shared API key is suitable only for server-to-server or private deployments. Do not embed it
  in the browser bundle. Public deployments should place an identity-aware proxy in front of the
  API or replace the dependency with user/session authentication.
- CORS requires explicit origins.
- Outbound PDF URLs are restricted to public HTTP(S) addresses, redirects are revalidated, TLS
  verification remains enabled, and download size/content type are bounded.

The `.env` and Chroma files were historically tracked. Rotate the old provider keys and rewrite
repository history before considering the repository clean.

## Tests and checks

```bash
uv run ruff check app_config.py backend_API.py RAGFirecrawl2.py url_security.py tests
uv run pytest --cov
uv run pip-audit
cd rag-front-end-new
npm test
npm run build
npm audit
```

## Data model

Each normalized topic receives its own Chroma collection. Ingestion computes all embeddings before
touching the current collection, populates a staging collection, and swaps it into place while
holding a process lock. Every chunk retains source URL, source type, topic, retrieval time, and
chunk index metadata.

Gemini collections use a separate namespace because vectors from earlier OpenAI models are not
compatible with Gemini embeddings. Existing OpenAI-backed collections remain on disk but are not
queried; research each topic again to create its Gemini collection.

The default `gemini-embedding-001` model is used because this pipeline embeds text chunks. Document
and query embeddings use Gemini's `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` task types.
The default free-tier profile stores 20 chunks per topic, draws them from at least three sources,
and takes at most eight chunks from any one source. This preserves source diversity while leaving
Gemini quota for retrieval queries. Paid deployments can raise these environment limits. Transient
Gemini quota responses are retried using the provider's suggested delay.

For multi-process deployment, replace the in-memory request limiter and ingestion lock with shared
Redis/database coordination. Establish backup, retention, and deletion policies appropriate to the
content being collected.

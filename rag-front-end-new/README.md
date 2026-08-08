# RAG Research frontend

This is the canonical browser client for the RAG Firecrawl API. It uses React and Vite.

```bash
npm ci
npm run dev
```

Configure the backend URL in the repository root `.env` template or in a frontend-local `.env`:

```dotenv
VITE_API_URL=http://localhost:8000
```

Production builds and tests:

```bash
npm test
npm run build
npm audit
```

Do not place `RAG_API_KEY` or any provider secret in a `VITE_*` variable. Vite variables are bundled
into browser JavaScript and are public. Use an identity-aware reverse proxy for public deployments.

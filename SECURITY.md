# Security policy

## Reporting

Report suspected vulnerabilities privately to the repository maintainers. Do not include live API
keys, scraped private content, or database files in a public issue.

## Current dependency exception

`pip-audit` reports `PYSEC-2026-311` / `CVE-2026-45829` for ChromaDB. The advisory describes
pre-authentication code injection through Chroma's HTTP server collection endpoint when accepting a
malicious model repository with remote code enabled. This application uses `PersistentClient`
in-process and does not start or expose Chroma's HTTP server, so that vulnerable endpoint is not
reachable in the supported deployment.

CI ignores only this advisory while the following controls remain mandatory:

- Never run `chroma run` for this application.
- Never expose a Chroma port or sidecar.
- Keep Chroma storage readable only by the backend service account.
- Remove the exception and upgrade as soon as a fixed release is available.

No other advisory is ignored.

## Historical secret exposure

OpenAI and Firecrawl keys were previously committed. They must be revoked, rotated, and purged from
Git history. Removing `.env` from the current index does not erase earlier commits or forks.

Gemini credentials must be supplied only through `GEMINI_API_KEY` or `GOOGLE_API_KEY` and must
never be committed.

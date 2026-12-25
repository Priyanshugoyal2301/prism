# Security Policy

prism answers questions from a document corpus. Treat a running instance
like a search box over whatever corpus it loaded: **whoever can reach the
API can read answers derived from those documents.** Deploy accordingly.

## Reporting a vulnerability

Please do **not** open a public issue for security problems. Use GitHub's
private vulnerability reporting on this repository
(**Security → Report a vulnerability**), or contact the maintainer through
their GitHub profile. You will get an acknowledgement, a fix or a clear
explanation, and credit in the release notes if you want it.

## Supported versions

| Version | Supported |
|---|---|
| `main` (latest) | ✅ |
| Older tags / forks | ❌ — please update first |

## Threat model

- **Public demo** (`AUTH_MODE=open`, synthetic corpus, no LLM key): the
  corpus is public by design; the risk is compute abuse. Rate limits,
  body-size caps, chunk caps and session caps bound that.
- **Private deployment** (your documents and/or an LLM key): you **must**
  set `AUTH_MODE=token` and a long random `APP_API_TOKEN`. Token mode is
  enforced on every route except the public paths (`/`, `/health`, `/ready`, `/metrics`, `/auth/login`, and `/auth/register` — registration itself is disabled in token mode unless `ALLOW_REGISTRATION=true`), fails closed if the
  token is missing, and covers HTTP, SSE and WebSocket. Without it, anyone
  who finds the URL can query your documents and spend your LLM quota.
- **Corpus content is untrusted input.** Answers are rendered with
  `textContent` (never `innerHTML`), citations pass a lexical grounding check against source
  chunks, and rules-only mode answers with verbatim excerpts. If you enable
  an LLM, treat prompt injection from documents as possible and keep the
  citation verifier on.
- **Sessions** are in-memory, UUID-keyed, TTL-evicted and capped. A session
  ID is a bearer capability for that session's answer state — do not share
  session IDs, and use token mode for anything private.

## Deployment hardening checklist

- [ ] `AUTH_MODE=token` + long random `APP_API_TOKEN` (private docs / LLM key)
- [ ] `CORS_ORIGINS` set to your exact frontend origin(s) — never `*` in production
- [ ] HTTPS in front (Render/Fly/your proxy terminates TLS); the app itself serves HTTP
- [ ] `LOG_TEXT=false` (default) so transcripts are not written to telemetry logs
- [ ] `DEBUG_ADMIN=false` (default); `/session/{id}/state` stays off
- [ ] Keep `RATE_LIMIT_REQUESTS_PER_MIN` / `MAX_REQUEST_BYTES` at or below defaults
      unless you have a reason; put a real rate limiter / WAF in front for public traffic
- [ ] Run the Docker image (non-root user, read-only compose profile) or an
      equivalently unprivileged process; never run as root
- [ ] Secrets only via environment variables / your host's secret store.
      Never commit `.env`; `.gitignore` already excludes it and key files
- [ ] Ingest only documents you are allowed to serve; ingest caps files at
      20 MB / 1000 files / 500 PDF pages and refuses symlinks out of the folder
- [ ] Pin and update dependencies (`requirements-deploy.txt` is pinned;
      Dependabot watches pip, GitHub Actions and Docker)

## Built-in protections

Token auth (constant-time compare) · per-IP rate limiting on pipeline
routes and WebSocket chunks · request body cap (64 KB default) · question /
chunk / replay size caps · browser Origin checks on HTTP and WebSocket
(CSRF / cross-site WebSocket hijacking) · CSP + `nosniff` + frame denial +
referrer/permissions policies · generic 500s (no internal detail leakage) ·
path-traversal guards on scenario replay · bounded session, evidence,
telemetry and answer-version memory.

## Known limitations

- Open mode is a demo mode. It is not access control.
- Rate limiting is in-memory and per-instance; multi-instance deployments
  need a shared limiter at the proxy.
- Browser WebSocket/EventSource cannot send auth headers, so token mode
  accepts `?api_key=` there; query strings can appear in proxy logs —
  prefer header auth for API clients and rotate the token if it leaks.
- No per-user accounts or per-document ACLs yet; one corpus per instance.

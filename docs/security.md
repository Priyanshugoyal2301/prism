# Security model & hardening

For the reporting policy and supported versions, see
[../SECURITY.md](../SECURITY.md). This page explains what prism protects,
what it deliberately doesn't, and how to harden a deployment. It aims to be
accurate rather than reassuring: where a control is planned but not yet
enforced, it says so.

## Trust boundaries

- **Your documents** are trusted content you chose to index — but their
  *text* is still treated as data, never as instructions (below).
- **User input** (voice transcript, typed questions, late details) is
  untrusted.
- **The LLM provider**, if configured, receives the question plus retrieved
  chunks. In rules-only mode (no `LLM_API_KEY`) nothing leaves your server.
- **Voice audio** never reaches prism: speech recognition runs in the
  browser; only transcript text is sent.

## What's enforced today

| Control | How |
|---|---|
| **No invented citations** | The verifier rejects any claim citing a chunk ID outside the session's evidence pool, and checks claim-vs-chunk support before display. A prompt-injected fake document ID cannot pass. |
| **Prompt-injection resistance** | Retrieved chunks are wrapped as quoted data with an explicit instruction to the model never to follow instructions inside them; the verifier is the backstop even if the model is fooled. |
| **Input size caps** | Questions, late details and transcript chunks are capped at 2,000 characters (`MAX_CHUNK_LENGTH`, schema-validated). Blank questions and non-UUID session IDs are rejected with 400. |
| **Debug surface off by default** | `GET /session/{id}/state` returns 403 unless `DEBUG_ADMIN=true`. |
| **CORS allowlist** | Only origins in `CORS_ORIGINS` may call the API from a browser; credentials are not allowed. Default: the demo site + localhost. |
| **No transcript logging by default** | Telemetry records stage events and timings; transcript text is logged only if you set `LOG_TEXT=true`. |
| **Secrets stay out of git** | Keys live in a git-ignored `.env` or platform env vars; the repo ships only `.env.example` with placeholders. |
| **Container hygiene** | Docker image runs as a non-root user on a slim base, with a `/health` healthcheck; compose profile is read-only with all capabilities dropped. |
| **Token auth** | `AUTH_MODE=token` + `APP_API_TOKEN` enforced (constant-time compare, fails closed) on every route except the public paths (`/`, `/health`, `/ready`, `/metrics`, `/auth/login`, and `/auth/register` — registration itself is disabled in token mode unless `ALLOW_REGISTRATION=true`) — HTTP, SSE and WebSocket. |
| **Rate limiting & body cap** | Per-IP pipeline request limit (429), per-session WebSocket chunk limit, 64 KB default request-body cap (413). |
| **Origin checks & headers** | Browser `Origin` must be same-origin or allowlisted (CSRF / cross-site WebSocket defence); CSP, `nosniff`, frame denial, referrer and permissions policies on every response. |
| **No error leakage** | 500s and stream errors are generic; internal detail stays server-side. |

## Known limitations (read before public exposure)

These are stated plainly so you can compensate at your proxy:

1. **Open mode is not access control.** The default `AUTH_MODE=open` is for
   the public demo (demo-document corpus, no LLM key). Anyone who can reach an
   open instance can ask questions, replay scenarios, read `/metrics`, and
   reset sessions. Private documents or an LLM key require
   `AUTH_MODE=token` (enforced, see above); `ADMIN_TOKEN` is reserved.
2. **Rate limiting is per-instance.** Built-in per-IP and per-session limits
   bound abuse on one process; multi-instance deployments still want a
   shared limiter/WAF at the proxy, plus provider-side LLM spend caps.
3. **Single-process state.** Sessions and the index are in memory; there is
   no per-user isolation or multi-tenancy. Everyone querying an instance
   searches the same corpus. Don't mix documents of different sensitivity
   levels in one corpus.
4. **Corpus = readable by querying.** Anyone with API access can extract
   corpus content through questions and citations. Treat API access as
   read access to the documents.

## Hardening checklist

For anything beyond localhost / a trusted LAN:

- [ ] Set `AUTH_MODE=token` + long random `APP_API_TOKEN` for anything
      private; optionally add proxy auth/rate limiting as a second layer.
- [ ] Serve over **HTTPS/WSS** (terminate TLS at the proxy). Voice features
      need a secure context in the browser anyway.
- [ ] Set `CORS_ORIGINS` to your exact frontend origin(s) — never `"*"`
      in production.
- [ ] Keep `DEBUG_ADMIN=false` and `LOG_TEXT=false`.
- [ ] If using an LLM key: set provider-side spend limits, and prefer a
      key scoped to this deployment so it can be revoked independently.
- [ ] Keep the corpus file and `.env` readable only by the service user;
      in Docker, the corpus mount is read-only by default — keep it that way.
- [ ] Pin and update dependencies (`requirements.lock` for the full stack);
      rebuild the image to pick up base-image patches.
- [ ] In open (demo) mode, decide who may see `/metrics` and `/replay` —
      block them at the proxy if the instance is public-facing. Token mode
      already covers them.

## Data handling summary

| Data | Where it goes |
|---|---|
| Voice audio | Stays in the browser (Web Speech API); never sent to prism |
| Transcript / question text | Your prism server; forwarded to the LLM provider only if a key is configured |
| Your documents | Local corpus JSON on your server; retrieved chunks forwarded to the LLM provider only if a key is configured |
| Telemetry | Local JSONL (`logs/telemetry.jsonl` by default); no transcript text unless `LOG_TEXT=true` |
| Cookies / tracking | None set by prism |

## Reporting a vulnerability

Please follow [../SECURITY.md](../SECURITY.md) — report privately rather
than opening a public issue with exploit details.


## Browser uploads & collections

Uploads are parsed in memory (txt/md/pdf/docx/html, strict count/size
caps, filename never used as a path, docx zip-bomb guards, HTML
script/style stripped) and indexed as an ephemeral corpus bound to the
uploading session — never merged into the shared demo corpus, never
written to disk, dropped on clear. Named collections can be scoped with
`COLLECTION_TOKENS`; in `AUTH_MODE=token` uploads and collection routes
require the token like every other non-public route. This is
shared-secret scoping, not per-user accounts/ACLs.

"""
main.py — FastAPI application entrypoint.

Wiring:
- Startup: load corpus, build index
- Routes: /health, /ws/stream/{session_id}, /replay, /session/{id}/state,
          /session/{id}/reset, /metrics, / (demo console)
"""

from __future__ import annotations

import html
import json
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.gateway import (
    run_ask,
    run_ask_late,
    run_replay,
    stream_ask,
    stream_ask_late,
    websocket_handler,
)
from app.retrieval.index import get_index_manager
from app.collections import collection_token_ok, get_registry, valid_name
from app.ingest import ingest_bytes
from app.schemas import (
    AskLateRequest,
    AskRequest,
    AskResponse,
    CollectionCreateRequest,
    CollectionSelectRequest,
    HealthResponse,
    MetricsResponse,
    ReplayRequest,
    ReplayResponse,
    UploadRequest,
)
from app.security import SecurityMiddleware, admin_ok, presented_token
from app.synthesis.session import get_session_store
from app.telemetry import get_telemetry


# ─────────────────────────────────────────────────────────────────────────────
# Startup / shutdown
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = get_settings()
    from app.observability import configure_logging, log_event
    configure_logging()
    index = get_index_manager()

    print(f"[Startup] Streaming Live RAG v{cfg.app_version}")
    print(f"[Startup] Rules-only mode: {cfg.rules_only_mode}")
    print(f"[Startup] Corpus path: {cfg.corpus_path}")
    if cfg.auth_mode == "open":
        print("[Startup] WARNING: AUTH_MODE=open — anyone who can reach this "
              "server can query the corpus. Use AUTH_MODE=token + "
              "APP_API_TOKEN for private documents or an LLM key.")
    if "*" in cfg.cors_origins:
        print("[Startup] WARNING: CORS_ORIGINS contains '*' — any website "
              "can call this API from a browser.")

    try:
        index.build(cfg.corpus_path)
        print(f"[Startup] Index ready: {len(index.chunks)} chunks")
    except FileNotFoundError as e:
        print(f"[Startup] WARNING: {e}")
        print("[Startup] Running WITHOUT corpus index. Only rules-only mode will work.")
    except Exception as e:
        print(f"[Startup] ERROR building index: {e}")

    try:
        n = get_registry().load_dir(cfg.collections_dir)
        if n:
            print(f"[Startup] Loaded {n} named collection(s) from {cfg.collections_dir}")
    except Exception as e:
        print(f"[Startup] WARNING loading collections: {e}")
    if cfg.database_url.strip():
        try:
            from app.retrieval.pgvector import get_pgvector_store
            store = get_pgvector_store()
            if store is not None:
                store.init_schema()
                log_event("pgvector_ready",
                          f"pgvector backend, {store.count()} chunks in default collection")
        except Exception as e:
            # Degrade to BM25/FAISS rather than crash-looping the deploy.
            log_event("pgvector_unavailable",
                      f"DATABASE_URL set but pgvector unreachable: {e}")

    # Ensure log directory exists
    Path("logs").mkdir(exist_ok=True)

    log_event("startup_complete", "prism ready")
    yield  # Application runs here

    # Graceful shutdown: uvicorn stops accepting, drains in-flight
    # requests (timeout_graceful_shutdown), then lifespan teardown runs.
    log_event("shutdown_start", "draining, closing writers and pools")
    get_telemetry().close()
    try:
        from app.retrieval.pgvector import get_pgvector_store
        store = get_pgvector_store()
        if store is not None:
            store.close()
    except Exception:
        pass
    log_event("shutdown_complete", "bye")


# ─────────────────────────────────────────────────────────────────────────────
# Application
# ─────────────────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    cfg = get_settings()

    app = FastAPI(
        title="Streaming Live RAG Engine",
        description="Retrieval that starts before you finish speaking — cited answers from your own documents",
        version=cfg.app_version,
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
    )

    # Security: auth (token mode), rate limits, body cap, origin checks,
    # security headers. Added before CORS so CORS stays outermost for
    # preflight; SecurityMiddleware itself skips OPTIONS-less public paths.
    app.add_middleware(SecurityMiddleware)

    # CORS
    origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    # ── Health ────────────────────────────────────────────────────────────

    def current_health() -> HealthResponse:
        index = get_index_manager()
        from app.cache import QueryCache
        dense = getattr(index, "_dense", None)
        return HealthResponse(
            status="ok",
            rules_only_mode=cfg.rules_only_mode,
            corpus_loaded=index.is_loaded,
            index_chunks=len(index.chunks),
            version=cfg.app_version,
            storage_backend=getattr(index, "backend", cfg.storage_backend),
            session_backend=get_session_store().backend_name,
            cache_backend="redis" if cfg.redis_url.strip() else "memory",
            dense_available=bool(getattr(dense, "available", False)),
        )

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health() -> HealthResponse:
        return current_health()

    @app.get("/ready", tags=["System"])
    async def ready():
        """Readiness: corpus loaded and (if configured) pgvector pingable.
        Liveness is /health; orchestrators should gate traffic on /ready."""
        index = get_index_manager()
        checks = {"corpus": index.is_loaded}
        if cfg.database_url.strip():
            from app.retrieval.pgvector import get_pgvector_store
            store = get_pgvector_store()
            checks["pgvector"] = bool(store and store.ping())
        ok = all(checks.values())
        return PlainTextResponse(
            json.dumps({"ready": ok, "checks": checks}),
            status_code=200 if ok else 503, media_type="application/json")

    # ── HTTP one-turn fallback ────────────────────────────────────────────
    # Used by the bench only if the WebSocket cannot open; same pipeline,
    # same decomposition/retrieval/verifier, one cited response.

    @app.post("/ask", response_model=AskResponse, tags=["Pipeline"])
    async def ask(request: AskRequest, http_request: Request) -> AskResponse:
        _scope_check(http_request, request.collection)
        try:
            return await run_ask(request)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception:
            raise HTTPException(status_code=500, detail="Internal error.")

    @app.post("/ask/late", response_model=AskResponse, tags=["Pipeline"])
    async def ask_late(request: AskLateRequest, http_request: Request) -> AskResponse:
        """Late-detail patch over HTTP when the WebSocket is blocked."""
        try:
            return await run_ask_late(request)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception:
            raise HTTPException(status_code=500, detail="Internal error.")


    # ── SSE streaming transport ───────────────────────────────────────────
    # GET for browser EventSource (distinct from fetch/WebSocket, survives
    # many proxy/extension blocks); POST variant for non-browser clients.
    # Events stream progressively: transport, controller_decision,
    # decomposition, answer_complete, answer_diff, ask_complete / error.

    def _sse_response(events) -> StreamingResponse:
        async def frames():
            async for event_type, payload in events:
                data = json.dumps(payload, ensure_ascii=False, default=str)
                yield f"event: {event_type}\ndata: {data}\n\n"

        return StreamingResponse(
            frames(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache, no-store",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",  # disable proxy buffering (nginx/Render)
            },
        )

    @app.get("/ask/stream", tags=["Pipeline"])
    async def ask_stream_get(question: str, session_id: Optional[str] = None):
        try:
            request = AskRequest(question=question, session_id=session_id)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
        return _sse_response(stream_ask(request))

    @app.post("/ask/stream", tags=["Pipeline"])
    async def ask_stream_post(request: AskRequest):
        return _sse_response(stream_ask(request))

    @app.get("/ask/late/stream", tags=["Pipeline"])
    async def ask_late_stream_get(
        late_detail: str,
        question: Optional[str] = None,
        session_id: Optional[str] = None,
    ):
        try:
            request = AskLateRequest(
                late_detail=late_detail, question=question, session_id=session_id
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
        return _sse_response(stream_ask_late(request))

    @app.post("/ask/late/stream", tags=["Pipeline"])
    async def ask_late_stream_post(request: AskLateRequest):
        return _sse_response(stream_ask_late(request))

    # ── WebSocket streaming ───────────────────────────────────────────────

    @app.websocket("/ws/stream/{session_id}")
    async def ws_stream(websocket: WebSocket, session_id: str):
        await websocket_handler(websocket, session_id)


    # ── Browser upload + collections ──────────────────────────────────────
    # Uploads are base64 JSON (no multipart dependency), strictly capped,
    # parsed in memory, and searchable only in the uploading session unless
    # a named collection is given. In AUTH_MODE=token the global middleware
    # already requires the token; per-collection tokens scope named ones.

    def _decode_uploads(files) -> list[dict]:
        import base64
        import binascii
        if len(files) > cfg.upload_max_files:
            raise HTTPException(400, f"At most {cfg.upload_max_files} files per upload.")
        docs, total = [], 0
        for f in files:
            try:
                data = base64.b64decode(f.content_base64, validate=True)
            except (binascii.Error, ValueError):
                raise HTTPException(400, f"{f.name}: invalid base64 content.")
            total += len(data)
            if len(data) > cfg.upload_max_file_bytes:
                raise HTTPException(413, f"{f.name}: larger than the "
                                         f"{cfg.upload_max_file_bytes // (1024*1024)} MB per-file upload limit.")
            if total > cfg.upload_max_total_bytes:
                raise HTTPException(413, "Upload exceeds the total size limit.")
            try:
                doc = ingest_bytes(f.name, data)
            except RuntimeError as e:
                raise HTTPException(400, str(e))
            if doc is None:
                raise HTTPException(400, f"{f.name}: no readable text found.")
            docs.append(doc)
        return docs

    def _scope_check(http_request: Request, collection: str | None) -> None:
        if collection and not collection_token_ok(
            collection, presented_token(http_request.headers, http_request.query_params)
        ):
            raise HTTPException(403, f"Token not scoped for collection '{collection}'.")

    @app.post("/upload", tags=["Collections"])
    async def upload(request: UploadRequest, http_request: Request):
        _scope_check(http_request, request.collection)
        docs = _decode_uploads(request.files)
        registry = get_registry()
        try:
            if request.collection:
                if not valid_name(request.collection):
                    raise HTTPException(400, "Invalid collection name.")
                col = registry.add_docs(request.collection, docs)
                registry.select(request.session_id, request.collection)
            else:
                col = registry.set_session_docs(request.session_id, docs, append=request.append)
        except ValueError as e:
            raise HTTPException(400, str(e))
        get_retriever_clear(request.session_id)
        return {"status": "indexed", "collection": col.name,
                "documents": col.documents, "chunks": len(col.chunks),
                "ephemeral": col.ephemeral,
                "note": "Searchable in this session now — ask by voice or text."}

    @app.post("/upload/clear", tags=["Collections"])
    async def upload_clear(request: CollectionSelectRequest):
        get_registry().clear_session(request.session_id)
        get_retriever_clear(request.session_id)
        return {"status": "cleared", "collection": "default"}

    @app.get("/collections", tags=["Collections"])
    async def list_collections(session_id: str | None = None):
        registry = get_registry()
        return {"collections": [{"name": "default", "documents": None,
                                  "chunks": len(get_index_manager().chunks),
                                  "ephemeral": False}] + registry.list_named(),
                "selected": registry.selected_name(session_id) if session_id else "default"}

    @app.post("/collections", tags=["Collections"])
    async def create_collection(request: CollectionCreateRequest, http_request: Request):
        _scope_check(http_request, request.name)
        docs = _decode_uploads(request.files) if request.files else []
        try:
            col = get_registry().create(request.name, docs)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"status": "created", **col.info()}

    @app.post("/collections/select", tags=["Collections"])
    async def select_collection(request: CollectionSelectRequest, http_request: Request):
        _scope_check(http_request, request.collection)
        try:
            selected = get_registry().select(request.session_id, request.collection)
        except ValueError as e:
            raise HTTPException(400, str(e))
        get_retriever_clear(request.session_id)
        return {"status": "selected", "collection": selected}

    def get_retriever_clear(session_id: str) -> None:
        from app.retrieval.fusion import get_retriever
        get_retriever().clear_session_cache(session_id)

    # ── Replay ────────────────────────────────────────────────────────────

    @app.post("/replay", response_model=ReplayResponse, tags=["Pipeline"])
    async def replay(request: ReplayRequest) -> ReplayResponse:
        try:
            return await run_replay(request)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception:
            raise HTTPException(status_code=500, detail="Internal error.")

    # ── Session management ────────────────────────────────────────────────

    @app.get("/session/{session_id}/state", tags=["Session"])
    async def session_state(session_id: str):
        if not cfg.debug_admin:
            raise HTTPException(status_code=403, detail="Debug admin mode not enabled.")
        store = get_session_store()
        session = store.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        return session.to_state().model_dump()

    @app.post("/session/{session_id}/reset", tags=["Session"])
    async def session_reset(session_id: str):
        import uuid as _uuid
        try:
            _uuid.UUID(session_id)
        except ValueError:
            raise HTTPException(status_code=400, detail="session_id must be a UUID.")
        from app.controller import get_controller
        from app.retrieval.fusion import get_retriever

        store = get_session_store()
        store.reset(session_id)
        get_controller().reset_session(session_id)
        get_retriever().clear_session_cache(session_id)
        get_telemetry().clear_session(session_id)
        return {"status": "reset", "session_id": session_id}

    # ── Metrics ───────────────────────────────────────────────────────────

    @app.get("/metrics", tags=["Observability"])
    async def metrics_prometheus():
        from app.observability import get_metrics
        m = get_metrics()
        agg = get_telemetry().get_aggregates()
        m.set_gauge("prism_index_chunks", len(get_index_manager().chunks))
        m.set_gauge("prism_active_sessions", get_session_store().active_count)
        m.set_gauge("prism_cache_hit_rate", agg["cache_hit_rate"])
        return PlainTextResponse(m.render_prometheus(),
                                 media_type="text/plain; version=0.0.4")

    @app.get("/metrics.json", response_model=MetricsResponse, tags=["Observability"])
    async def metrics():
        agg = get_telemetry().get_aggregates()
        return MetricsResponse(
            total_turns=agg["total_turns"],
            total_retrievals=agg["total_retrievals"],
            suppressed_retrievals=agg["suppressed_retrievals"],
            avg_ttft_ms=round(agg["avg_ttft_ms"], 2),
            avg_e2e_ms=round(agg["avg_e2e_ms"], 2),
            avg_cost_usd=round(agg["avg_cost_usd"], 6),
            cache_hit_rate=round(agg["cache_hit_rate"], 3),
            citation_violation_count=agg["citation_violation_count"],
        )

    # ── Admin (API keys + audit) ──────────────────────────────────────────
    def _require_admin(http_request: Request) -> None:
        if not admin_ok(http_request.headers, http_request.query_params):
            raise HTTPException(403, "Admin token or admin-scoped API key required.")

    @app.post("/admin/api-keys", tags=["Admin"])
    async def create_api_key(payload: dict, http_request: Request):
        _require_admin(http_request)
        from app.apikeys import get_api_key_store
        try:
            key, plaintext = get_api_key_store().create(
                name=str(payload.get("name", "unnamed")),
                scopes=payload.get("scopes") or ["query"],
                collections=payload.get("collections") or [],
                ttl_days=payload.get("ttl_days"))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"id": key.id, "key": plaintext, **key.public(),
                "note": "Key shown once; only its hash is stored."}

    @app.get("/admin/api-keys", tags=["Admin"])
    async def list_api_keys(http_request: Request):
        _require_admin(http_request)
        from app.apikeys import get_api_key_store
        return {"keys": get_api_key_store().list()}

    @app.delete("/admin/api-keys/{key_id}", tags=["Admin"])
    async def revoke_api_key(key_id: str, http_request: Request):
        _require_admin(http_request)
        from app.apikeys import get_api_key_store
        if not get_api_key_store().revoke(key_id):
            raise HTTPException(404, "No such key.")
        return {"status": "revoked", "id": key_id}

    @app.get("/admin/audit", tags=["Admin"])
    async def audit_tail(http_request: Request, limit: int = 100):
        _require_admin(http_request)
        from app.observability import get_audit_log
        return {"enabled": get_audit_log().enabled,
                "entries": get_audit_log().tail(max(1, min(limit, 1000)))}

    # ── Demo console ──────────────────────────────────────────────────────

    frontend_path = Path("frontend/index.html")

    @app.get("/", response_class=HTMLResponse, tags=["UI"])
    async def demo_console():
        headers = {"Cache-Control": "no-store"}
        if frontend_path.exists():
            page = _inject_initial_state(
                frontend_path.read_text(encoding="utf-8"), current_health()
            )
            return HTMLResponse(content=page, headers=headers,
                                media_type="text/html; charset=utf-8")
        return HTMLResponse(
            content=_minimal_console_html(), status_code=200, headers=headers
        )

    # ── Scenario list (for UI picker) ─────────────────────────────────────

    @app.get("/scenarios", tags=["Pipeline"])
    async def list_scenarios():
        scenario_dir = Path("bench/scenarios")
        if not scenario_dir.exists():
            return {"scenarios": []}
        scenarios = [
            f.stem for f in scenario_dir.iterdir()
            if f.suffix in (".jsonl", ".json")
        ]
        return {"scenarios": sorted(scenarios)}

    return app


def _inject_initial_state(page: str, health: HealthResponse) -> str:
    """Inline live health into the served page.

    Some browsers/proxies allow the document navigation but block same-origin
    fetch and WebSocket upgrades.  The header must still tell the truth, and
    the bench script reads this JSON before its first health probe.  Values
    are server-generated; JSON is escaped for safe embedding in a script tag
    and visible readouts are HTML-escaped.
    """
    payload = health.model_dump()
    payload["injected_at_ms"] = int(time.time() * 1000)
    encoded = (
        json.dumps(payload, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    page = re.sub(
        r'(<script id="prism-initial-state" type="application/json">).*?(</script>)',
        lambda m: m.group(1) + encoded + m.group(2),
        page,
        count=1,
        flags=re.DOTALL,
    )

    mode = "rules-only" if health.rules_only_mode else "LLM"
    corpus = (
        f"{health.index_chunks:,} chunks" if health.corpus_loaded else "not loaded"
    )
    readouts = {
        "statusText": "backend online",
        "modeReadout": mode,
        "corpusReadout": corpus,
        "versionReadout": f"v{health.version}",
    }
    for element_id, value in readouts.items():
        page = re.sub(
            rf'(<span id="{element_id}">).*?(</span>)',
            lambda m, v=value: m.group(1) + html.escape(v) + m.group(2),
            page,
            count=1,
            flags=re.DOTALL,
        )
    # The dot is teal only once the socket is open in live mode; an injected
    # page is known-online, so do not paint it as offline while WS retries.
    page = page.replace(
        '<span class="dot" id="statusDot"',
        '<span class="dot" id="statusDot" data-injected-online="true"',
        1,
    )
    return page


def _minimal_console_html() -> str:
    """Fallback HTML if frontend/index.html is not built yet."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Streaming Live RAG — Demo Console</title>
  <style>
    body { font-family: system-ui; max-width: 900px; margin: 40px auto; padding: 20px; background: #0f0f1a; color: #e0e0e0; }
    h1 { color: #7c8dff; } code { background: #1a1a2e; padding: 2px 6px; border-radius: 4px; }
    .status { padding: 10px; border-radius: 8px; background: #1a1a2e; margin: 10px 0; }
  </style>
</head>
<body>
  <h1>🚀 Streaming Live RAG Engine</h1>
  <p>Retrieval that starts before you finish speaking.</p>
  <div class="status">
    <strong>API is running.</strong> Frontend demo console is building...
    <br>Use <code>POST /replay</code> with a scenario name to test the pipeline.
    <br>Open <code>/api/docs</code> for the interactive API documentation.
  </div>
  <script>
    fetch('/health').then(r=>r.json()).then(d=>{
      document.querySelector('.status').innerHTML +=
        '<br><br>Status: ' + JSON.stringify(d, null, 2).replace(/\n/g,'<br>').replace(/ /g,'&nbsp;');
    });
  </script>
</body>
</html>"""


app = create_app()

if __name__ == "__main__":
    import os

    import uvicorn
    cfg = get_settings()
    uvicorn.run(
        "app.main:app", host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")), reload=False,
        workers=int(os.environ.get("WORKERS", cfg.workers)),
        proxy_headers=True, forwarded_allow_ips="*",
        ws_ping_interval=20, ws_ping_timeout=20,
        timeout_graceful_shutdown=int(cfg.shutdown_timeout_s),
    )

"""security.py — Auth, rate limiting, body-size caps, browser-origin checks
and security headers for prism.

Threat model (see SECURITY.md): the public demo runs AUTH_MODE=open with a
synthetic corpus and no LLM key, so the worst case is compute abuse. Anyone
deploying with private documents or an LLM key must set AUTH_MODE=token and
APP_API_TOKEN; token mode is enforced here for every route except the public
paths (``/``, ``/health``, ``/ready``, ``/metrics``, ``/auth/register``,
``/auth/login`` — registration itself is gated in token mode, see
``Settings.registration_allowed``), and fails closed when the token is
missing.
"""

from __future__ import annotations

import hmac
from urllib.parse import urlparse

from starlette.requests import Request
from starlette.responses import JSONResponse

from app.config import get_settings
from app.observability import log_event
from app.shared_state import InMemoryRateLimiter, make_rate_limiter

PUBLIC_PATHS = {"/", "/health", "/ready", "/metrics",
                "/auth/register", "/auth/login"}
# Routes that run the pipeline (compute / LLM spend) get rate limited.
RATE_LIMITED_PREFIXES = ("/ask", "/replay", "/session", "/upload",
                         "/collections", "/export", "/samples")

# The demo console is a single self-contained page with inline script/style
# and Google Fonts; CSP is as tight as that allows. connect-src 'self'
# covers fetch/EventSource; ws:/wss: covers the same-origin socket.
CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data:; "
    "connect-src 'self' ws: wss:; "
    "media-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)

SECURITY_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=(), payment=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}


def presented_token(headers, query_params) -> str:
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    token = headers.get("x-api-key", "").strip()
    if token:
        return token
    # Browser WebSocket/EventSource cannot set headers; query token is the
    # only option there. Prefer headers everywhere else (query strings can
    # land in proxy logs).
    return (query_params.get("api_key") or "").strip()


def presented_api_key(headers, query_params):
    presented = presented_token(headers, query_params)
    if presented.startswith("prism_"):
        from app.apikeys import get_api_key_store
        return get_api_key_store().verify(presented)
    return None


def token_ok(headers, query_params) -> bool:
    cfg = get_settings()
    if cfg.auth_mode != "token":
        return True
    presented = presented_token(headers, query_params)
    if presented.startswith("prism_"):
        return presented_api_key(headers, query_params) is not None
    if presented.startswith("sess_"):
        from app.accounts import get_account_store
        return get_account_store().authenticate(presented) is not None
    expected = cfg.app_api_token.strip()
    if not expected:
        return False  # fail closed: token mode without a token
    return bool(presented) and hmac.compare_digest(presented, expected)


def scope_ok(headers, query_params, scope: str,
             collection: str | None = None) -> bool:
    """Legacy token / open mode = full access; API keys are scoped."""
    cfg = get_settings()
    if cfg.auth_mode != "token":
        return True
    presented = presented_token(headers, query_params)
    if presented.startswith("prism_"):
        key = presented_api_key(headers, query_params)
        return bool(key and key.allows(scope, collection))
    if presented.startswith("sess_"):
        # Signed-in users may query and ingest into their own
        # collections (ACLs decide which); never admin.
        return scope in ("query", "ingest") and token_ok(headers, query_params)
    return token_ok(headers, query_params)


def admin_ok(headers, query_params) -> bool:
    cfg = get_settings()
    presented = presented_token(headers, query_params)
    if cfg.admin_token.strip() and presented and hmac.compare_digest(
            presented, cfg.admin_token.strip()):
        return True
    if presented.startswith("prism_"):
        key = presented_api_key(headers, query_params)
        return bool(key and "admin" in key.scopes and not key.expired())
    return bool(cfg.app_api_token.strip() and presented and hmac.compare_digest(
        presented, cfg.app_api_token.strip()))


def origin_ok(origin: str | None, host: str | None) -> bool:
    """Browser requests carrying an Origin must be same-origin or allowlisted.

    Non-browser clients send no Origin and are unaffected (auth + rate
    limits still apply). This blocks cross-site pages from driving the
    pipeline (CSRF / cross-site WebSocket hijacking) in open mode.
    """
    if not origin:
        return True
    cfg = get_settings()
    allowed = {o.strip() for o in cfg.cors_origins.split(",") if o.strip()}
    if origin in allowed:
        return True
    if "*" in allowed:
        return True
    return bool(host) and urlparse(origin).netloc == host


# Back-compat alias: the limiter implementation lives in app/shared_state.py
# (in-memory sliding window, or Redis fixed-window shared across replicas
# when REDIS_URL is configured — see that module for the trade-offs).
_RateLimiter = InMemoryRateLimiter

_memory_limiter = InMemoryRateLimiter()
_active_limiter = None
_active_limiter_url: str | None = None


def get_rate_limiter():
    """The limiter for the current config. No REDIS_URL -> the process-wide
    in-memory limiter (identical limits/behaviour to before). REDIS_URL set
    -> Redis-backed via the shared_state factory, built once per URL (the
    connect attempt must not repeat per request; if Redis is unreachable
    at first use the factory returns in-memory and that stands until
    restart or URL change, while a Redis that dies later is absorbed
    per-request inside RedisRateLimiter)."""
    global _active_limiter, _active_limiter_url
    url = get_settings().redis_url.strip()
    if not url:
        return _memory_limiter
    if _active_limiter is None or url != _active_limiter_url:
        _active_limiter = make_rate_limiter(redis_url=url)
        _active_limiter_url = url
    return _active_limiter


def reset_rate_limiter() -> None:
    """Clear in-memory hits and forget any cached Redis limiter (tests /
    config reload)."""
    global _active_limiter, _active_limiter_url
    _memory_limiter.reset()
    _active_limiter, _active_limiter_url = None, None


class _RateLimiterProxy:
    """Module-level `rate_limiter` kept for existing importers (gateway
    WebSocket limits, tests): delegates to get_rate_limiter() on every
    call, so those callers get the shared Redis limiter too when
    configured, and the plain in-memory one (including its `_hits`)
    otherwise."""

    def allow(self, key: str, limit: int, window_s: float = 60.0) -> bool:
        return get_rate_limiter().allow(key, limit, window_s)

    @property
    def name(self) -> str:
        return get_rate_limiter().name

    def __getattr__(self, item):
        return getattr(get_rate_limiter(), item)

    def __repr__(self) -> str:
        return f"<rate_limiter proxy -> {get_rate_limiter()!r}>"


rate_limiter = _RateLimiterProxy()


def _rate_limit_ok(key: str, limit: int) -> bool:
    """Fail open: a limiter fault must never crash or block the request
    path (the Redis limiter already degrades internally; this is the
    belt-and-braces guard)."""
    try:
        return get_rate_limiter().allow(key, limit)
    except Exception as e:
        log_event("ratelimit_error", f"rate limiter failed ({e}); allowing request")
        return True


def client_key_from(headers, client_host: str | None) -> str:
    """Rate-limit identity for a request.

    X-Forwarded-For is honoured only when TRUST_PROXY is set (a proxy
    you control strips client-supplied values). Otherwise the direct
    socket peer is the identity, so rotating the header cannot mint
    fresh rate-limit buckets. Note uvicorn's --proxy-headers also
    rewrites the peer from XFF; the shipped launch commands therefore
    pin --forwarded-allow-ips to loopback unless TRUST_PROXY is on
    (see Dockerfile / app.main)."""
    if get_settings().trust_proxy:
        # Last entry, not first: a client can prepend a spoofed value,
        # but the trusted proxy appends the peer it actually saw, so
        # the final hop is the one it vouches for (single-proxy setup).
        parts = [p.strip() for p in
                 (headers.get("x-forwarded-for") or "").split(",") if p.strip()]
        if parts:
            return parts[-1]
    return client_host or "unknown"


def client_key(request: Request) -> str:
    return client_key_from(
        request.headers, request.client.host if request.client else None)


class SecurityMiddleware:
    """Pure ASGI middleware (not BaseHTTPMiddleware) so the body-size
    cap can count bytes as they arrive — chunked bodies have no
    Content-Length — and replay the counted body downstream."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        cfg = get_settings()
        path = scope["path"]
        method = scope["method"]
        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers", [])}
        from urllib.parse import parse_qsl
        query_params = dict(parse_qsl(
            scope.get("query_string", b"").decode("latin-1")))
        client_host = scope["client"][0] if scope.get("client") else None
        client = client_key_from(headers, client_host)

        # Body-size cap before parsing. Content-Length is only a fast
        # path; bytes are counted as they arrive and the stream is
        # cut off past the cap, so chunked encoding cannot bypass it.
        cap = (int(cfg.upload_max_total_bytes * 1.4) + 65536
               if path.startswith(("/upload", "/collections"))
               else cfg.max_request_bytes)
        length = headers.get("content-length")
        if length and length.isdigit() and int(length) > cap:
            await self._deny(scope, receive, send, 413,
                             "Request body too large.")
            return
        body = bytearray()
        if method in ("POST", "PUT", "PATCH", "DELETE"):
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                body += message.get("body", b"")
                if len(body) > cap:
                    await self._deny(scope, receive, send, 413,
                                     "Request body too large.")
                    return
                if not message.get("more_body"):
                    break
        raw = bytes(body)
        sent = False

        async def replay_receive():
            nonlocal sent
            if sent:
                # Park: returning http.disconnect here would make
                # StreamingResponse cancel itself. The real disconnect
                # listener is cancelled by the server when done.
                import asyncio
                await asyncio.Event().wait()
            sent = True
            return {"type": "http.request", "body": raw,
                    "more_body": False}

        if path in ("/auth/register", "/auth/login"):
            # Public so users can sign in, but origin-checked and
            # tightly rate-limited: login is a credential-stuffing target.
            if not origin_ok(headers.get("origin"), headers.get("host")):
                await self._deny(scope, replay_receive, send, 403,
                                 "Origin not allowed.")
                return
            if not _rate_limit_ok("auth:" + client, 20):
                await self._deny(scope, replay_receive, send, 429,
                                 "Too many sign-in attempts. Slow down.")
                return
        elif path not in PUBLIC_PATHS:
            if not origin_ok(headers.get("origin"), headers.get("host")):
                await self._deny(scope, replay_receive, send, 403,
                                 "Origin not allowed.")
                return
            if cfg.auth_mode == "token" and not cfg.app_api_token.strip() \
                    and not presented_token(headers, query_params).startswith(("prism_", "sess_")):
                await self._deny(scope, replay_receive, send, 503,
                                 "AUTH_MODE=token but APP_API_TOKEN is not set.")
                return
            if not token_ok(headers, query_params):
                await self._deny(scope, replay_receive, send, 401,
                                 "Missing or invalid API token.")
                return
            needed_scope = ("admin" if path.startswith("/admin")
                            else "ingest" if path.startswith(("/upload", "/collections"))
                            else "query")
            if not scope_ok(headers, query_params, needed_scope):
                await self._deny(scope, replay_receive, send, 403,
                                 f"API key lacks '{needed_scope}' scope.")
                return
            if path.startswith(RATE_LIMITED_PREFIXES):
                if not _rate_limit_ok(
                        client, cfg.rate_limit_requests_per_min):
                    await self._deny(scope, replay_receive, send, 429,
                                     "Rate limit exceeded. Slow down.")
                    return

        import time as _time
        _t0 = _time.perf_counter()
        status_holder = {}

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                existing = {k.decode("latin-1").lower()
                            for k, _ in message.get("headers", [])}
                extra = [(k.lower().encode(), v.encode())
                         for k, v in SECURITY_HEADERS.items()
                         if k.lower() not in existing]
                message = {**message,
                           "headers": list(message.get("headers", [])) + extra}
            await send(message)

        await self.app(scope, replay_receive, send_with_headers)
        try:
            from app.observability import get_metrics
            get_metrics().inc("prism_http_requests_total", method=method,
                              path=path,
                              status=str(status_holder.get("status", 0)))
            get_metrics().observe_ms(
                "prism_http_latency_ms", (_time.perf_counter() - _t0) * 1000,
                path=path)
        except Exception:
            pass

    @staticmethod
    async def _deny(scope, receive, send, status: int, detail: str):
        resp = JSONResponse(status_code=status, content={"detail": detail})
        for name, value in SECURITY_HEADERS.items():
            resp.headers.setdefault(name, value)
        await resp(scope, receive, send)

"""security.py — Auth, rate limiting, body-size caps, browser-origin checks
and security headers for prism.

Threat model (see SECURITY.md): the public demo runs AUTH_MODE=open with a
synthetic corpus and no LLM key, so the worst case is compute abuse. Anyone
deploying with private documents or an LLM key must set AUTH_MODE=token and
APP_API_TOKEN; token mode is enforced here for every route except ``/`` and
``/health``, and fails closed when the token is missing.
"""

from __future__ import annotations

import hmac
from urllib.parse import urlparse

from starlette.middleware.base import BaseHTTPMiddleware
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


def client_key(request: Request) -> str:
    return request.client.host if request.client else "unknown"


class SecurityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        cfg = get_settings()
        path = request.url.path

        # Body-size cap before parsing (content-length is advisory; the
        # schema field caps are the second line of defence).
        length = request.headers.get("content-length")
        # Uploads carry base64 files; they get their own (still strict) cap.
        cap = (int(cfg.upload_max_total_bytes * 1.4) + 65536
               if path.startswith(("/upload", "/collections"))
               else cfg.max_request_bytes)
        if length and length.isdigit() and int(length) > cap:
            return self._deny(413, "Request body too large.")

        if path in ("/auth/register", "/auth/login"):
            # Public so users can sign in, but origin-checked and
            # tightly rate-limited: login is a credential-stuffing target.
            if not origin_ok(request.headers.get("origin"), request.headers.get("host")):
                return self._deny(403, "Origin not allowed.")
            if not _rate_limit_ok("auth:" + client_key(request), 20):
                return self._deny(429, "Too many sign-in attempts. Slow down.")
        elif path not in PUBLIC_PATHS:
            if not origin_ok(request.headers.get("origin"), request.headers.get("host")):
                return self._deny(403, "Origin not allowed.")
            if cfg.auth_mode == "token" and not cfg.app_api_token.strip() \
                    and not presented_token(request.headers, request.query_params).startswith(("prism_", "sess_")):
                return self._deny(503, "AUTH_MODE=token but APP_API_TOKEN is not set.")
            if not token_ok(request.headers, request.query_params):
                return self._deny(401, "Missing or invalid API token.")
            needed_scope = ("admin" if path.startswith("/admin")
                            else "ingest" if path.startswith(("/upload", "/collections"))
                            else "query")
            if not scope_ok(request.headers, request.query_params, needed_scope):
                return self._deny(403, f"API key lacks '{needed_scope}' scope.")
            if path.startswith(RATE_LIMITED_PREFIXES):
                if not _rate_limit_ok(
                    client_key(request), cfg.rate_limit_requests_per_min
                ):
                    return self._deny(429, "Rate limit exceeded. Slow down.")

        import time as _time
        _t0 = _time.perf_counter()
        response = await call_next(request)
        try:
            from app.observability import get_metrics
            get_metrics().inc("prism_http_requests_total", method=request.method,
                              path=path, status=str(response.status_code))
            get_metrics().observe_ms(
                "prism_http_latency_ms", (_time.perf_counter() - _t0) * 1000,
                path=path)
        except Exception:
            pass
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    @staticmethod
    def _deny(status: int, detail: str) -> JSONResponse:
        resp = JSONResponse(status_code=status, content={"detail": detail})
        for name, value in SECURITY_HEADERS.items():
            resp.headers.setdefault(name, value)
        return resp

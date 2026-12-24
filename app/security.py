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
import time
from collections import defaultdict, deque
from urllib.parse import urlparse

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.config import get_settings

PUBLIC_PATHS = {"/", "/health"}
# Routes that run the pipeline (compute / LLM spend) get rate limited.
RATE_LIMITED_PREFIXES = ("/ask", "/replay", "/session", "/upload", "/collections")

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


def token_ok(headers, query_params) -> bool:
    cfg = get_settings()
    if cfg.auth_mode != "token":
        return True
    expected = cfg.app_api_token.strip()
    if not expected:
        return False  # fail closed: token mode without a token
    presented = presented_token(headers, query_params)
    return bool(presented) and hmac.compare_digest(presented, expected)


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


class _RateLimiter:
    """Fixed-window per-IP limiter; in-memory, single-instance by design."""

    def __init__(self) -> None:
        self._hits: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str, limit: int, window_s: float = 60.0) -> bool:
        now = time.monotonic()
        bucket = self._hits[key]
        while bucket and now - bucket[0] > window_s:
            bucket.popleft()
        if len(bucket) >= limit:
            return False
        bucket.append(now)
        if len(self._hits) > 10000:  # bound memory under IP churn
            self._hits = {k: v for k, v in self._hits.items() if v}
        return True


rate_limiter = _RateLimiter()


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

        if path not in PUBLIC_PATHS:
            if not origin_ok(request.headers.get("origin"), request.headers.get("host")):
                return self._deny(403, "Origin not allowed.")
            if cfg.auth_mode == "token" and not cfg.app_api_token.strip():
                return self._deny(503, "AUTH_MODE=token but APP_API_TOKEN is not set.")
            if not token_ok(request.headers, request.query_params):
                return self._deny(401, "Missing or invalid API token.")
            if path.startswith(RATE_LIMITED_PREFIXES):
                if not rate_limiter.allow(
                    client_key(request), cfg.rate_limit_requests_per_min
                ):
                    return self._deny(429, "Rate limit exceeded. Slow down.")

        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    @staticmethod
    def _deny(status: int, detail: str) -> JSONResponse:
        resp = JSONResponse(status_code=status, content={"detail": detail})
        for name, value in SECURITY_HEADERS.items():
            resp.headers.setdefault(name, value)
        return resp

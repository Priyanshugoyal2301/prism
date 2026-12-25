"""access.py — one authorization gate for every transport.

Collection access used to be checked route by route, and the streaming
transports (SSE, late-detail, WebSocket) skipped it, so a private
collection readable by nobody via POST /ask leaked via /ask/stream.
Every route that can run retrieval — HTTP, SSE GET/POST, late-detail,
replay, WebSocket — now funnels through ``authorize_collection`` /
``authorize_for_session`` here, so a new transport cannot forget.

Rules:
- ``default`` demo corpus and ``session:`` uploads: no ACL (session
  binding + global auth cover them).
- ``sample-*`` collections are read-only: only an admin token may
  mutate them, so visitors cannot poison the shared sample libraries.
- A claimed collection (owner recorded in app/accounts.py) is readable
  by its owner, granted readers, anyone when public, or a verified
  per-collection share token; writable by the owner only.
- An unclaimed legacy collection keeps per-collection token scoping
  (COLLECTION_TOKENS) and is otherwise open, as before.
- Ownership is claimed only when a collection is first created
  (``claim_new_collection`` with ``existed_before=False``); uploading
  into an existing unclaimed collection never steals it.
"""
from __future__ import annotations

import hashlib
import hmac
from typing import Optional

from app.collections import collection_token_ok, get_registry
from app.config import get_settings
from app.security import admin_ok, presented_token

SAMPLE_PREFIX = "sample-"


class AccessDenied(PermissionError):
    """Caller may not read/write this collection (HTTP 403 / WS 4403)."""


def is_sample_collection(name: Optional[str]) -> bool:
    return bool(name) and name.startswith(SAMPLE_PREFIX)


def current_user(headers, query_params):
    """Signed-in user for a presented sess_ token, else None."""
    token = presented_token(headers, query_params)
    if token.startswith("sess_"):
        from app.accounts import get_account_store
        return get_account_store().authenticate(token)
    return None


def identity_key(headers, query_params) -> str:
    """Stable caller identity for session binding.

    Signed-in user id when a valid sess_ token is presented (re-checked
    against the account store on every call, so logout/expiry changes
    the identity immediately); a hash of any other presented token
    (app/admin/API-key/share token — never the token itself); else
    "anon". Two anonymous callers share an identity by design: their
    sessions only ever hold public/sample/session-upload state, and a
    collection change still clears it (see Session.bind).
    """
    user = current_user(headers, query_params)
    if user is not None:
        return f"user:{user.id}"
    token = presented_token(headers, query_params)
    if token:
        return "token:" + hashlib.sha256(token.encode()).hexdigest()[:16]
    return "anon"


def bind_session(session_id: str, headers, query_params,
                 collection: Optional[str] = None) -> bool:
    """Bind a session to this caller + effective collection.

    Clears claims/evidence/history when the identity or collection
    differs from the one that produced them — the fix for a reused
    session_id leaking a prior (private-collection) answer through
    late-detail patching with collection="default". Returns True when
    state was cleared. Call after authorize_* on every transport.
    """
    from app.synthesis.session import get_session_store
    name = collection if collection is not None else \
        get_registry().selected_name(session_id)
    session = get_session_store().get_or_create(session_id)
    cleared = session.bind(identity_key(headers, query_params), name)
    if cleared:
        from app.controller import get_controller
        from app.retrieval.fusion import get_retriever
        from app.telemetry import get_telemetry
        get_controller().reset_session(session_id)
        get_retriever().clear_session_cache(session_id)
        get_telemetry().clear_session(session_id)
    return cleared


def _share_token_ok(name: str, headers, query_params) -> bool:
    """True only when a per-collection share token is configured for
    this collection AND the presented token matches it."""
    cfg = get_settings()
    presented = presented_token(headers, query_params)
    for pair in (cfg.collection_tokens or "").split(","):
        if ":" in pair:
            k, v = pair.split(":", 1)
            if k.strip() == name and presented and hmac.compare_digest(
                    presented, v.strip()):
                return True
    return False


def authorize_collection(headers, query_params, name: Optional[str],
                         write: bool = False) -> None:
    """Raise AccessDenied unless the caller may read (or write) ``name``."""
    if not name or name == "default" or name.startswith("session:"):
        return
    if write and is_sample_collection(name) \
            and not admin_ok(headers, query_params):
        raise AccessDenied(
            f"Collection '{name}' is a read-only sample library. "
            "Upload into your own collection instead.")
    if not collection_token_ok(name, presented_token(headers, query_params)):
        raise AccessDenied(f"Token not scoped for collection '{name}'.")
    from app.accounts import get_account_store
    acl = get_account_store().acl
    if acl.owner_of(name) is None:
        return  # legacy/unclaimed: token scoping above already applied
    if admin_ok(headers, query_params):
        return
    user = current_user(headers, query_params)
    uid = user.id if user else None
    ok = (acl.can_write(uid, name) if write else
          acl.can_read(uid, name,
                       share_token_ok=_share_token_ok(name, headers,
                                                      query_params)))
    if not ok:
        raise AccessDenied(
            f"No {'write' if write else 'read'} access to collection "
            f"'{name}'. Sign in as its owner or ask the owner to share it.")


def effective_collection(explicit: Optional[str],
                         session_id: Optional[str]) -> Optional[str]:
    """The collection a pipeline run will actually search: the explicit
    one if given, else whatever the session previously selected (via
    upload/select/sample). Checking only the explicit name is what let
    a session pointed at a private collection leak through transports
    that take no collection parameter."""
    if explicit:
        return explicit
    if session_id:
        return get_registry().selected_name(session_id)
    return None


def authorize_for_session(headers, query_params,
                          explicit: Optional[str],
                          session_id: Optional[str]) -> Optional[str]:
    """Read-authorize the effective collection; return its name."""
    name = effective_collection(explicit, session_id)
    authorize_collection(headers, query_params, name)
    return name


def claim_new_collection(headers, query_params, name: str,
                         existed_before: bool) -> None:
    """Claim ownership for a signed-in creator — creation only.

    Uploading/upserting into a collection that already exists (claimed
    or not) never transfers or creates ownership, and sample libraries
    are never claimable."""
    if existed_before or is_sample_collection(name) or name == "default":
        return
    user = current_user(headers, query_params)
    if user is None:
        return
    from app.accounts import get_account_store
    try:
        get_account_store().acl.claim(name, user.id)
    except PermissionError:
        raise AccessDenied(f"Collection '{name}' belongs to another user.")

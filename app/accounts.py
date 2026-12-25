"""accounts.py — per-user accounts, sessions, and collection ACLs.

Checkpoint 1 core: this module is deliberately transport-free. It knows
nothing about FastAPI; the API layer wires it up (see the integration
sketch at the bottom of this docstring). Stdlib only.

Passwords: PBKDF2-HMAC-SHA256 (``hashlib.pbkdf2_hmac``) with a per-user
random salt; the iteration count is stored per user so it can be raised
later without invalidating existing hashes. Verification is constant-time
(``hmac.compare_digest``), and an unknown identifier still runs a dummy
PBKDF2 so login timing does not reveal whether an account exists.

Sessions: login returns an opaque ``sess_<random>`` token. Only the
SHA-256 hash of the token is stored, so a leaked store file yields no
usable session (same pattern as app/apikeys.py). Tokens expire after a
configurable TTL (default 7 days) and can be revoked (logout).

Persistence: in-memory by default (tests/demo). Pass ``path=...`` or set
the ``ACCOUNTS_PATH`` environment variable to persist users, sessions and
collection ACLs to a JSON file, written atomically (temp file + rename,
mode 0600). Plaintext passwords/tokens are never written anywhere.
``ACCOUNTS_SESSION_TTL_S`` overrides the default session TTL.

Collection ACLs: every named collection may have one owner. Owner-only by
default; the owner may grant read access to other users or mark the
collection public. Anonymous callers (``user_id=None``) can read only
public collections and the built-in ``default`` demo corpus, and can
never write. A verified per-collection share token (see
``app.collections.collection_token_ok``) grants read, never write; pass
the already-verified result as ``share_token_ok`` — this module does not
store share tokens. Caution: ``collection_token_ok`` also returns True
when no token is configured for a collection, so only pass
``share_token_ok=True`` when a token was actually presented and verified,
otherwise unclaimed legacy collections become world-readable.

Integration sketch (coordinator wires this into app/main.py)::

    store = get_account_store()  # ACCOUNTS_PATH env, else in-memory

    # POST /auth/register {"username", "password", "email"?}
    user = store.register(username, password, email=email)   # -> user.public()
    # DuplicateAccountError -> 409, AccountValidationError -> 422

    # POST /auth/login {"identifier", "password"}  (identifier = username or email)
    token = store.login(identifier, password)  # InvalidCredentialsError -> 401
    # respond {"token": token, "token_type": "bearer", "user": ...}

    # Authenticated requests send:  Authorization: Bearer <token>
    user = store.authenticate(bearer_token)    # None -> 401

    # POST /auth/logout  (Authorization: Bearer <token>)
    store.logout(bearer_token)

    # GET /auth/me -> user.public()
    # Collection access checks before query/upload:
    store.acl.can_read(user.id if user else None, name,
                       share_token_ok=share_token_verified)
    store.acl.can_write(user.id if user else None, name)
    # On collection creation: store.acl.claim(name, user.id)
"""
from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import os
import re
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Union

# ── Policy constants ─────────────────────────────────────────────────────
PBKDF2_ALGORITHM = "pbkdf2_hmac_sha256"
DEFAULT_PBKDF2_ITERATIONS = 600_000
MIN_PBKDF2_ITERATIONS = 200_000
SALT_BYTES = 16
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 256
DEFAULT_SESSION_TTL_S = 7 * 24 * 3600  # 7 days
SESSION_TOKEN_PREFIX = "sess_"
# The built-in demo corpus: anonymous-readable, never writable via ACL.
PUBLIC_DEMO_COLLECTION = "default"

_USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_RESERVED_USERNAMES = {"admin", "system", "anonymous", "default", "session"}

# Dummy material so unknown-identifier logins cost the same PBKDF2 as
# real ones (blunts account-enumeration timing).
_DUMMY_SALT = b"\x00" * SALT_BYTES
_DUMMY_HASH = bytes(32)


class AccountError(ValueError):
    """Base class for account errors (a ValueError for easy HTTP mapping)."""


class AccountValidationError(AccountError):
    """Invalid username/email/password input."""


class DuplicateAccountError(AccountError):
    """Username or email is already registered."""


class InvalidCredentialsError(AccountError):
    """Unknown identifier or wrong password (deliberately indistinguishable)."""


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _derive(password: str, salt: bytes, iterations: int) -> bytes:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, iterations)


def _normalize_username(username: str) -> str:
    if not isinstance(username, str):
        raise AccountValidationError("username must be a string")
    name = username.strip().lower()
    if not _USERNAME_RE.match(name):
        raise AccountValidationError(
            "username must be 3-64 chars: letters, digits, '.', '-' or '_', "
            "starting with a letter or digit")
    if name in _RESERVED_USERNAMES:
        raise AccountValidationError(f"username '{name}' is reserved")
    return name


def _normalize_email(email: Optional[str]) -> Optional[str]:
    if email is None:
        return None
    if not isinstance(email, str):
        raise AccountValidationError("email must be a string")
    addr = email.strip().lower()
    if not addr:
        return None
    if len(addr) > 254 or not _EMAIL_RE.match(addr):
        raise AccountValidationError("invalid email address")
    return addr


def _check_password(password: str) -> None:
    if not isinstance(password, str):
        raise AccountValidationError("password must be a string")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AccountValidationError(
            f"password must be at least {MIN_PASSWORD_LENGTH} characters")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise AccountValidationError(
            f"password must be at most {MAX_PASSWORD_LENGTH} characters")


@dataclass
class User:
    id: str
    username: str
    email: Optional[str]
    password_hash: str  # hex PBKDF2 output; never the plaintext
    salt: str           # hex, per-user random
    iterations: int
    algorithm: str = PBKDF2_ALGORITHM
    created_at: float = field(default_factory=time.time)

    def public(self) -> dict:
        """Safe-to-serialize view: no hash, salt, or iteration count."""
        return {"id": self.id, "username": self.username,
                "email": self.email, "created_at": self.created_at}


@dataclass
class _Session:
    token_hash: str  # SHA-256 hex of the presented token; token itself unstored
    user_id: str
    created_at: float
    expires_at: float

    def expired(self, now: float) -> bool:
        return now >= self.expires_at


# ── Collection ACLs ──────────────────────────────────────────────────────

@dataclass
class CollectionAccess:
    collection: str
    owner_user_id: str
    readers: list[str] = field(default_factory=list)  # granted read-only users
    public: bool = False
    created_at: float = field(default_factory=time.time)

    def public_dict(self) -> dict:
        return {"collection": self.collection,
                "owner_user_id": self.owner_user_id,
                "readers": list(self.readers), "public": self.public,
                "created_at": self.created_at}


ShareTokenCheck = Union[bool, Callable[[], bool], Callable[[str], bool]]


def _share_token_grants(check: ShareTokenCheck, collection: str) -> bool:
    if callable(check):
        try:
            params = inspect.signature(check).parameters
            takes_arg = any(
                p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                for p in params.values())
        except (TypeError, ValueError):
            takes_arg = False
        return bool(check(collection) if takes_arg else check())
    return bool(check)


class CollectionACL:
    """Ownership + read-sharing registry for named collections.

    Owner-only by default. ``can_read``/``can_write`` take the caller's
    user id (``None`` = anonymous). A verified share token grants read
    only. Mutations that change sharing require the owner's id and raise
    ``PermissionError`` otherwise; unknown collections raise ``KeyError``
    for mutations and simply deny access for checks (except the public
    ``default`` demo corpus, which anyone may read and no one may write
    through the ACL).
    """

    def __init__(self, on_change: Optional[Callable[[], None]] = None,
                 _lock: Optional[threading.RLock] = None) -> None:
        self._lock = _lock or threading.RLock()
        self._on_change = on_change
        self._access: dict[str, CollectionAccess] = {}

    # -- internal ---------------------------------------------------------
    def _changed(self) -> None:
        if self._on_change is not None:
            self._on_change()

    def _require(self, collection: str) -> CollectionAccess:
        access = self._access.get(collection)
        if access is None:
            raise KeyError(f"unknown collection: {collection}")
        return access

    @staticmethod
    def _require_owner(access: CollectionAccess, user_id: Optional[str]) -> None:
        if not user_id or user_id != access.owner_user_id:
            raise PermissionError("only the collection owner may do this")

    # -- ownership --------------------------------------------------------
    def claim(self, collection: str, owner_user_id: str,
              public: bool = False) -> CollectionAccess:
        """Register ``owner_user_id`` as owner of ``collection``.

        Idempotent for the current owner; raises ``PermissionError`` if
        someone else already owns it (ownership transfer is not supported).
        """
        if not collection or not isinstance(collection, str):
            raise ValueError("collection name is required")
        if collection == PUBLIC_DEMO_COLLECTION:
            raise ValueError("the default demo collection cannot be claimed")
        if not owner_user_id:
            raise ValueError("owner_user_id is required")
        with self._lock:
            existing = self._access.get(collection)
            if existing is not None:
                if existing.owner_user_id != owner_user_id:
                    raise PermissionError(
                        f"collection '{collection}' is already owned")
                return existing
            access = CollectionAccess(collection=collection,
                                      owner_user_id=owner_user_id,
                                      public=bool(public))
            self._access[collection] = access
            self._changed()
            return access

    # Alias matching the "register the owner" phrasing.
    register_collection = claim
    set_owner = claim

    def owner_of(self, collection: str) -> Optional[str]:
        with self._lock:
            access = self._access.get(collection)
            return access.owner_user_id if access else None

    def is_public(self, collection: str) -> bool:
        if collection == PUBLIC_DEMO_COLLECTION:
            return True
        with self._lock:
            access = self._access.get(collection)
            return bool(access and access.public)

    def get(self, collection: str) -> Optional[dict]:
        with self._lock:
            access = self._access.get(collection)
            return access.public_dict() if access else None

    def remove(self, collection: str,
               owner_user_id: Optional[str] = None) -> bool:
        """Drop the ACL entry. If ``owner_user_id`` is given it must match."""
        with self._lock:
            access = self._access.get(collection)
            if access is None:
                return False
            if owner_user_id is not None:
                self._require_owner(access, owner_user_id)
            del self._access[collection]
            self._changed()
            return True

    # -- sharing ----------------------------------------------------------
    def grant_read(self, collection: str, owner_user_id: str,
                   reader_user_id: str) -> CollectionAccess:
        if not reader_user_id:
            raise ValueError("reader_user_id is required")
        with self._lock:
            access = self._require(collection)
            self._require_owner(access, owner_user_id)
            if reader_user_id != access.owner_user_id \
                    and reader_user_id not in access.readers:
                access.readers.append(reader_user_id)
                self._changed()
            return access

    def revoke_read(self, collection: str, owner_user_id: str,
                    reader_user_id: str) -> CollectionAccess:
        with self._lock:
            access = self._require(collection)
            self._require_owner(access, owner_user_id)
            if reader_user_id in access.readers:
                access.readers.remove(reader_user_id)
                self._changed()
            return access

    def readers(self, collection: str) -> list[str]:
        with self._lock:
            access = self._access.get(collection)
            return list(access.readers) if access else []

    def set_public(self, collection: str, owner_user_id: str,
                   public: bool) -> CollectionAccess:
        with self._lock:
            access = self._require(collection)
            self._require_owner(access, owner_user_id)
            if access.public != bool(public):
                access.public = bool(public)
                self._changed()
            return access

    # -- checks -----------------------------------------------------------
    def can_read(self, user_id: Optional[str], collection: str,
                 share_token_ok: ShareTokenCheck = False) -> bool:
        """True for the owner, granted readers, anyone if public/demo,
        or anyone presenting a verified share token."""
        if _share_token_grants(share_token_ok, collection):
            return True
        if collection == PUBLIC_DEMO_COLLECTION:
            return True
        with self._lock:
            access = self._access.get(collection)
            if access is None:
                return False
            if access.public:
                return True
            if not user_id:
                return False
            return user_id == access.owner_user_id or user_id in access.readers

    def can_write(self, user_id: Optional[str], collection: str,
                  share_token_ok: ShareTokenCheck = False) -> bool:
        """Owner only. Share tokens, granted readers, public flag and
        anonymous callers never grant write (``share_token_ok`` is
        accepted for call-site symmetry and ignored)."""
        if not user_id or collection == PUBLIC_DEMO_COLLECTION:
            return False
        with self._lock:
            access = self._access.get(collection)
            return bool(access and user_id == access.owner_user_id)

    def readable_collections(self, user_id: Optional[str]) -> list[str]:
        """Claimed collections ``user_id`` may read (excludes ``default``)."""
        with self._lock:
            return sorted(
                name for name, a in self._access.items()
                if a.public or (user_id and (user_id == a.owner_user_id
                                             or user_id in a.readers)))

    def owned_collections(self, user_id: str) -> list[str]:
        with self._lock:
            return sorted(name for name, a in self._access.items()
                          if a.owner_user_id == user_id)

    # -- persistence ------------------------------------------------------
    def to_dict(self) -> list[dict]:
        with self._lock:
            return [asdict(a) for a in
                    sorted(self._access.values(), key=lambda a: a.collection)]

    def load_dict(self, items: list[dict]) -> None:
        with self._lock:
            self._access = {}
            for item in items or []:
                access = CollectionAccess(**item)
                self._access[access.collection] = access


# ── Account store ────────────────────────────────────────────────────────

class AccountStore:
    """Users + sessions + collection ACLs, in-memory or JSON-file backed.

    ``path=None`` reads ``ACCOUNTS_PATH`` from the environment (unset =
    in-memory); ``path=""`` forces in-memory even if the env var is set.
    ``session_ttl_s=None`` reads ``ACCOUNTS_SESSION_TTL_S`` (default
    7 days). ``now_fn`` is injectable for deterministic tests.
    """

    def __init__(self, path: Optional[str] = None,
                 session_ttl_s: Optional[float] = None,
                 pbkdf2_iterations: int = DEFAULT_PBKDF2_ITERATIONS,
                 now_fn: Optional[Callable[[], float]] = None) -> None:
        if pbkdf2_iterations < MIN_PBKDF2_ITERATIONS:
            raise ValueError(
                f"pbkdf2_iterations must be >= {MIN_PBKDF2_ITERATIONS}")
        self._iterations = int(pbkdf2_iterations)
        self._now = now_fn or time.time
        if session_ttl_s is None:
            raw_ttl = os.environ.get("ACCOUNTS_SESSION_TTL_S", "").strip()
            try:
                session_ttl_s = float(raw_ttl) if raw_ttl \
                    else DEFAULT_SESSION_TTL_S
            except ValueError:
                raise ValueError(
                    "ACCOUNTS_SESSION_TTL_S must be a number of seconds")
        if session_ttl_s <= 0:
            raise ValueError("session_ttl_s must be positive")
        self.session_ttl_s = float(session_ttl_s)

        if path is None:
            path = os.environ.get("ACCOUNTS_PATH", "").strip() or None
        self._path: Optional[Path] = Path(path) if path else None

        self._lock = threading.RLock()
        self._users: dict[str, User] = {}            # id -> User
        self._by_username: dict[str, str] = {}       # username -> id
        self._by_email: dict[str, str] = {}          # email -> id
        self._sessions: dict[str, _Session] = {}     # token_hash -> session
        self.acl = CollectionACL(on_change=self._save, _lock=self._lock)
        self._load()

    # -- persistence ------------------------------------------------------
    @property
    def persistent(self) -> bool:
        return self._path is not None

    def _load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            users = [User(**item) for item in raw.get("users", [])]
            sessions = [_Session(**item) for item in raw.get("sessions", [])]
            acl_items = raw.get("collections", [])
        except Exception as e:
            # Unlike API keys, accounts must not silently reset: a corrupt
            # file means real users would lose access / ownership records.
            raise RuntimeError(
                f"accounts file is unreadable/corrupt: {self._path} ({e})")
        now = self._now()
        with self._lock:
            for user in users:
                self._index_user(user)
            self._sessions = {s.token_hash: s for s in sessions
                              if not s.expired(now)}
            self.acl.load_dict(acl_items)

    def _save(self) -> None:
        """Atomic JSON write (temp + rename, 0600). No-op in-memory."""
        if self._path is None:
            return
        with self._lock:
            self._prune_sessions()
            payload = {
                "version": 1,
                "users": [asdict(u) for u in
                          sorted(self._users.values(),
                                 key=lambda u: u.created_at)],
                "sessions": [asdict(s) for s in self._sessions.values()],
                "collections": self.acl.to_dict(),
            }
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_name(self._path.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(json.dumps(payload, indent=1))
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(self._path)
            try:
                self._path.chmod(0o600)
            except OSError:
                pass

    def _index_user(self, user: User) -> None:
        self._users[user.id] = user
        self._by_username[user.username] = user.id
        if user.email:
            self._by_email[user.email] = user.id

    def _prune_sessions(self) -> None:
        now = self._now()
        self._sessions = {h: s for h, s in self._sessions.items()
                          if not s.expired(now)}

    # -- registration / lookup --------------------------------------------
    def register(self, username: str, password: str,
                 email: Optional[str] = None) -> User:
        """Create an account. Raises AccountValidationError for invalid
        input, DuplicateAccountError if username/email is taken."""
        name = _normalize_username(username)
        addr = _normalize_email(email)
        _check_password(password)
        salt = secrets.token_bytes(SALT_BYTES)
        digest = _derive(password, salt, self._iterations)
        with self._lock:
            if name in self._by_username or (addr and addr in self._by_email):
                raise DuplicateAccountError(
                    "username or email is already registered")
            user_id = secrets.token_hex(8)
            while user_id in self._users:
                user_id = secrets.token_hex(8)
            user = User(id=user_id, username=name, email=addr,
                        password_hash=digest.hex(), salt=salt.hex(),
                        iterations=self._iterations,
                        created_at=self._now())
            self._index_user(user)
            self._save()
            return user

    def get_user(self, user_id: Optional[str]) -> Optional[User]:
        if not user_id:
            return None
        with self._lock:
            return self._users.get(user_id)

    def find_user(self, identifier: str) -> Optional[User]:
        """Look up by username or email (case-insensitive)."""
        if not identifier or not isinstance(identifier, str):
            return None
        key = identifier.strip().lower()
        with self._lock:
            user_id = self._by_username.get(key) or self._by_email.get(key)
            return self._users.get(user_id) if user_id else None

    # -- login / sessions ---------------------------------------------------
    def verify_password(self, user: User, password: str) -> bool:
        if not isinstance(password, str):
            return False
        digest = _derive(password, bytes.fromhex(user.salt), user.iterations)
        return hmac.compare_digest(digest.hex(), user.password_hash)

    def login(self, identifier: str, password: str,
              ttl_s: Optional[float] = None) -> str:
        """Verify credentials (username or email) and return a session
        token. Only its SHA-256 hash is stored. Raises
        InvalidCredentialsError for unknown identifier or wrong password.
        ``ttl_s`` overrides the store TTL for this session only."""
        user = self.find_user(identifier)
        if user is None or not isinstance(password, str):
            # Same PBKDF2 cost as a real check; result discarded.
            dummy = _derive(password if isinstance(password, str) else "",
                            _DUMMY_SALT, self._iterations)
            hmac.compare_digest(dummy, _DUMMY_HASH)
            raise InvalidCredentialsError(
                "invalid username/email or password")
        if not self.verify_password(user, password):
            raise InvalidCredentialsError(
                "invalid username/email or password")
        now = self._now()
        ttl = self.session_ttl_s if ttl_s is None else float(ttl_s)
        token = SESSION_TOKEN_PREFIX + secrets.token_urlsafe(32)
        with self._lock:
            self._sessions[_hash_token(token)] = _Session(
                token_hash=_hash_token(token), user_id=user.id,
                created_at=now, expires_at=now + ttl)
            self._save()
        return token

    def authenticate(self, token: Optional[str]) -> Optional[User]:
        """Resolve a session token to its user, or None if the token is
        missing, unknown, revoked, or expired."""
        if not token or not isinstance(token, str):
            return None
        token_hash = _hash_token(token.strip())
        with self._lock:
            session = self._sessions.get(token_hash)
            if session is None:
                return None
            if session.expired(self._now()):
                del self._sessions[token_hash]
                self._save()
                return None
            return self._users.get(session.user_id)

    def logout(self, token: Optional[str]) -> bool:
        """Revoke one session token. True if a live session was removed."""
        if not token or not isinstance(token, str):
            return False
        with self._lock:
            removed = self._sessions.pop(_hash_token(token.strip()), None)
            if removed is not None:
                self._save()
            return removed is not None

    revoke = logout

    def revoke_all(self, user_id: str) -> int:
        """Revoke every session for a user; returns how many were removed."""
        with self._lock:
            before = len(self._sessions)
            self._sessions = {h: s for h, s in self._sessions.items()
                              if s.user_id != user_id}
            removed = before - len(self._sessions)
            if removed:
                self._save()
            return removed


_store: Optional[AccountStore] = None


def get_account_store() -> AccountStore:
    """Process-wide store (ACCOUNTS_PATH env, else in-memory)."""
    global _store
    if _store is None:
        _store = AccountStore()
    return _store


def reset_account_store() -> None:
    """Drop the process-wide store (tests / reconfiguration)."""
    global _store
    _store = None

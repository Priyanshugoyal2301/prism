"""apikeys.py — per-collection API keys with scopes and expiry.

Keys look like ``prism_<id>_<secret>``. Only a SHA-256 hash of the secret
is stored (JSON file, API_KEYS_PATH), so a leaked file does not leak
usable keys. Each key carries scopes: ``query`` (ask/upload-read),
``ingest`` (upload/create collections), ``admin`` (everything + key
management), optionally restricted to named collections, with optional
expiry. The legacy APP_API_TOKEN remains a full-access admin token.

CLI:  python -m app.apikeys create --name acme --collections handbook
      python -m app.apikeys list | revoke <id>
The plaintext key is printed once at creation and never stored.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from app.config import get_settings

SCOPES = ("query", "ingest", "admin")


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


@dataclass
class ApiKey:
    id: str
    name: str
    secret_hash: str
    scopes: list[str] = field(default_factory=lambda: ["query"])
    collections: list[str] = field(default_factory=list)  # empty = all
    created_at: float = field(default_factory=time.time)
    expires_at: Optional[float] = None
    revoked: bool = False
    last_used_at: Optional[float] = None

    def public(self) -> dict:
        d = asdict(self)
        d.pop("secret_hash", None)
        return d

    def expired(self, now: float | None = None) -> bool:
        return self.expires_at is not None and (now or time.time()) > self.expires_at

    def allows(self, scope: str, collection: str | None = None) -> bool:
        if self.revoked or self.expired():
            return False
        if "admin" not in self.scopes and scope not in self.scopes:
            return False
        if collection and self.collections and collection not in self.collections \
                and collection != "default":
            return False
        return True


class ApiKeyStore:
    def __init__(self, path: str | None = None) -> None:
        cfg = get_settings()
        self._path = Path(path or cfg.api_keys_path)
        self._lock = threading.Lock()
        self._keys: dict[str, ApiKey] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            for item in raw.get("keys", []):
                key = ApiKey(**item)
                self._keys[key.id] = key
        except Exception:
            self._keys = {}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(
            {"keys": [asdict(k) for k in self._keys.values()]}, indent=1),
            encoding="utf-8")
        tmp.replace(self._path)
        try:
            self._path.chmod(0o600)
        except OSError:
            pass

    def create(self, name: str, scopes: list[str] | None = None,
               collections: list[str] | None = None,
               ttl_days: float | None = None) -> tuple[ApiKey, str]:
        scopes = scopes or ["query"]
        bad = [s for s in scopes if s not in SCOPES]
        if bad:
            raise ValueError(f"unknown scopes {bad}; valid: {SCOPES}")
        key_id = secrets.token_hex(4)
        secret = secrets.token_urlsafe(32)
        key = ApiKey(
            id=key_id, name=name, secret_hash=_hash(secret), scopes=scopes,
            collections=collections or [],
            expires_at=(time.time() + ttl_days * 86400) if ttl_days else None,
        )
        with self._lock:
            self._keys[key_id] = key
            self._save()
        return key, f"prism_{key_id}_{secret}"

    def verify(self, presented: str) -> Optional[ApiKey]:
        if not presented or not presented.startswith("prism_"):
            return None
        parts = presented.split("_", 2)
        if len(parts) != 3:
            return None
        _, key_id, secret = parts
        with self._lock:
            key = self._keys.get(key_id)
            if key is None or key.revoked or key.expired():
                return None
            if not hmac.compare_digest(_hash(secret), key.secret_hash):
                return None
            key.last_used_at = time.time()
            return key

    def revoke(self, key_id: str) -> bool:
        with self._lock:
            key = self._keys.get(key_id)
            if key is None:
                return False
            key.revoked = True
            self._save()
            return True

    def list(self) -> list[dict]:
        return [k.public() for k in sorted(self._keys.values(),
                                           key=lambda k: k.created_at)]


_store: Optional[ApiKeyStore] = None


def get_api_key_store() -> ApiKeyStore:
    global _store
    if _store is None:
        _store = ApiKeyStore()
    return _store


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.apikeys")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--name", required=True)
    c.add_argument("--scopes", default="query", help="comma list: query,ingest,admin")
    c.add_argument("--collections", default="", help="comma list; empty = all")
    c.add_argument("--ttl-days", type=float, default=None)
    sub.add_parser("list")
    r = sub.add_parser("revoke")
    r.add_argument("id")
    args = ap.parse_args(argv)
    store = ApiKeyStore()
    if args.cmd == "create":
        key, plaintext = store.create(
            args.name,
            scopes=[s.strip() for s in args.scopes.split(",") if s.strip()],
            collections=[s.strip() for s in args.collections.split(",") if s.strip()],
            ttl_days=args.ttl_days)
        print(f"id: {key.id}\nkey (shown once): {plaintext}")
        return 0
    if args.cmd == "list":
        for k in store.list():
            print(json.dumps(k))
        return 0
    print("revoked" if store.revoke(args.id) else "no such key")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

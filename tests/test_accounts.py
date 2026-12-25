"""Account, session, and collection-ACL tests (app/accounts.py).

Uses the minimum allowed PBKDF2 iteration count and a fake clock so the
suite stays fast and expiry is deterministic.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from app.accounts import (
    AccountStore,
    AccountValidationError,
    CollectionACL,
    DuplicateAccountError,
    InvalidCredentialsError,
)

PASSWORD = "correct horse battery staple"


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture()
def clock():
    return FakeClock()


@pytest.fixture()
def store(clock):
    return AccountStore(path="", session_ttl_s=3600,
                        pbkdf2_iterations=200_000, now_fn=clock)


@pytest.fixture()
def alice(store):
    return store.register("alice", PASSWORD, email="alice@example.com")


@pytest.fixture()
def bob(store):
    return store.register("bob", "bob-password-123", email="bob@example.com")


# ── Registration ─────────────────────────────────────────────────────────

def test_register_returns_public_user_without_secrets(store, alice):
    assert alice.username == "alice"
    assert alice.email == "alice@example.com"
    public = alice.public()
    assert public["id"] == alice.id
    assert "password_hash" not in public and "salt" not in public
    assert PASSWORD not in json.dumps(public)


def test_register_normalizes_case(store):
    user = store.register("  MixedCase ", PASSWORD, email="UP@Example.COM")
    assert user.username == "mixedcase"
    assert user.email == "up@example.com"
    assert store.find_user("MIXEDCASE").id == user.id
    assert store.find_user("up@example.com").id == user.id


def test_duplicate_username_and_email_rejected(store, alice):
    with pytest.raises(DuplicateAccountError):
        store.register("alice", "another-password")
    with pytest.raises(DuplicateAccountError):
        store.register("ALICE", "another-password")
    with pytest.raises(DuplicateAccountError):
        store.register("alice2", "another-password",
                       email="alice@example.com")


@pytest.mark.parametrize("username", ["", "ab", "bad name", "bad!name",
                                      "-leading", "admin", "x" * 65])
def test_invalid_usernames_rejected(store, username):
    with pytest.raises(AccountValidationError):
        store.register(username, PASSWORD)


@pytest.mark.parametrize("email", ["not-an-email", "a@b", "a b@c.com",
                                   "@example.com"])
def test_invalid_emails_rejected(store, email):
    with pytest.raises(AccountValidationError):
        store.register("validname", PASSWORD, email=email)


def test_password_length_policy(store):
    with pytest.raises(AccountValidationError):
        store.register("shorty", "1234567")  # 7 < 8 minimum
    with pytest.raises(AccountValidationError):
        store.register("longy", "x" * 257)
    store.register("justright", "12345678")


def test_same_password_gets_different_salts_and_hashes(store):
    one = store.register("userone", PASSWORD)
    two = store.register("usertwo", PASSWORD)
    assert one.salt != two.salt
    assert one.password_hash != two.password_hash
    assert one.iterations >= 200_000


def test_iterations_below_minimum_rejected():
    with pytest.raises(ValueError):
        AccountStore(path="", pbkdf2_iterations=100_000)


# ── Login / sessions ─────────────────────────────────────────────────────

def test_login_by_username_and_email(store, alice):
    for identifier in ("alice", "ALICE", "alice@example.com"):
        token = store.login(identifier, PASSWORD)
        assert token.startswith("sess_")
        assert store.authenticate(token).id == alice.id


def test_wrong_password_and_unknown_user_rejected(store, alice):
    with pytest.raises(InvalidCredentialsError):
        store.login("alice", "wrong password")
    with pytest.raises(InvalidCredentialsError):
        store.login("nosuchuser", PASSWORD)


def test_logout_revokes_token(store, alice):
    token = store.login("alice", PASSWORD)
    assert store.authenticate(token) is not None
    assert store.logout(token) is True
    assert store.authenticate(token) is None
    assert store.logout(token) is False


def test_authenticate_rejects_garbage(store, alice):
    assert store.authenticate(None) is None
    assert store.authenticate("") is None
    assert store.authenticate("sess_not-a-real-token") is None


def test_token_expiry(store, clock, alice):
    token = store.login("alice", PASSWORD)
    clock.advance(3599)
    assert store.authenticate(token) is not None
    clock.advance(2)  # past the 3600s TTL
    assert store.authenticate(token) is None


def test_per_login_ttl_override(store, clock, alice):
    token = store.login("alice", PASSWORD, ttl_s=60)
    clock.advance(61)
    assert store.authenticate(token) is None


def test_revoke_all_sessions(store, alice, bob):
    t1 = store.login("alice", PASSWORD)
    t2 = store.login("alice", PASSWORD)
    t3 = store.login("bob", "bob-password-123")
    assert store.revoke_all(alice.id) == 2
    assert store.authenticate(t1) is None
    assert store.authenticate(t2) is None
    assert store.authenticate(t3).id == bob.id


# ── Persistence ──────────────────────────────────────────────────────────

def test_persistence_round_trip(tmp_path, clock):
    path = tmp_path / "accounts.json"
    first = AccountStore(path=str(path), session_ttl_s=3600,
                         pbkdf2_iterations=200_000, now_fn=clock)
    user = first.register("carol", PASSWORD, email="carol@example.com")
    token = first.login("carol", PASSWORD)
    first.acl.claim("handbook", user.id)
    other = first.register("dave", "dave-password-123")
    first.acl.grant_read("handbook", user.id, other.id)

    second = AccountStore(path=str(path), session_ttl_s=3600,
                          pbkdf2_iterations=200_000, now_fn=clock)
    assert second.authenticate(token).username == "carol"
    assert second.login("carol@example.com", PASSWORD)
    assert second.acl.owner_of("handbook") == user.id
    assert second.acl.can_read(other.id, "handbook")
    with pytest.raises(DuplicateAccountError):
        second.register("carol", "another-password")


def test_no_plaintext_password_or_token_on_disk(tmp_path, clock):
    path = tmp_path / "accounts.json"
    store = AccountStore(path=str(path), pbkdf2_iterations=200_000,
                         now_fn=clock)
    store.register("erin", PASSWORD)
    token = store.login("erin", PASSWORD)

    raw = path.read_text(encoding="utf-8")
    assert PASSWORD not in raw
    assert token not in raw
    # Only the SHA-256 hash of the token is stored.
    assert hashlib.sha256(token.encode()).hexdigest() in raw
    data = json.loads(raw)
    assert data["users"][0]["password_hash"] != PASSWORD
    assert data["users"][0]["salt"]


def test_env_path_is_used(tmp_path, monkeypatch, clock):
    path = tmp_path / "env-accounts.json"
    monkeypatch.setenv("ACCOUNTS_PATH", str(path))
    store = AccountStore(pbkdf2_iterations=200_000, now_fn=clock)
    assert store.persistent
    store.register("frank", PASSWORD)
    assert path.exists()


def test_empty_path_forces_in_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("ACCOUNTS_PATH", str(tmp_path / "nope.json"))
    store = AccountStore(path="", pbkdf2_iterations=200_000)
    assert not store.persistent
    store.register("grace", PASSWORD)
    assert not (tmp_path / "nope.json").exists()


def test_corrupt_accounts_file_fails_loudly(tmp_path):
    path = tmp_path / "accounts.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError):
        AccountStore(path=str(path), pbkdf2_iterations=200_000)


# ── Collection ACLs ──────────────────────────────────────────────────────

@pytest.fixture()
def acl(store, alice):
    store.acl.claim("alice-docs", alice.id)
    return store.acl


def test_owner_can_read_and_write(acl, alice):
    assert acl.can_read(alice.id, "alice-docs")
    assert acl.can_write(alice.id, "alice-docs")
    assert acl.owner_of("alice-docs") == alice.id


def test_other_user_isolated(acl, bob):
    assert not acl.can_read(bob.id, "alice-docs")
    assert not acl.can_write(bob.id, "alice-docs")


def test_anonymous_only_reads_public_and_demo(acl, alice):
    assert not acl.can_read(None, "alice-docs")
    assert not acl.can_write(None, "alice-docs")
    # Built-in demo corpus: readable by anyone, writable by no one.
    assert acl.can_read(None, "default")
    assert not acl.can_write(None, "default")
    assert not acl.can_write(alice.id, "default")
    # Unknown/unclaimed collections deny everyone.
    assert not acl.can_read(alice.id, "unclaimed")
    assert not acl.can_write(alice.id, "unclaimed")


def test_public_collection_readable_not_writable(acl, alice, bob):
    acl.set_public("alice-docs", alice.id, True)
    assert acl.can_read(None, "alice-docs")
    assert acl.can_read(bob.id, "alice-docs")
    assert not acl.can_write(bob.id, "alice-docs")
    assert not acl.can_write(None, "alice-docs")


def test_share_token_grants_read_not_write(acl, bob):
    assert acl.can_read(None, "alice-docs", share_token_ok=True)
    assert acl.can_read(bob.id, "alice-docs", share_token_ok=True)
    assert not acl.can_write(None, "alice-docs", share_token_ok=True)
    assert not acl.can_write(bob.id, "alice-docs", share_token_ok=True)
    # Callable form (bool or collection-arg) is accepted too.
    assert acl.can_read(None, "alice-docs", share_token_ok=lambda: True)
    assert acl.can_read(None, "alice-docs",
                        share_token_ok=lambda name: name == "alice-docs")
    assert not acl.can_read(None, "alice-docs",
                            share_token_ok=lambda name: False)


def test_grant_and_revoke_read(acl, alice, bob):
    acl.grant_read("alice-docs", alice.id, bob.id)
    assert acl.can_read(bob.id, "alice-docs")
    assert not acl.can_write(bob.id, "alice-docs")
    assert acl.readers("alice-docs") == [bob.id]
    acl.revoke_read("alice-docs", alice.id, bob.id)
    assert not acl.can_read(bob.id, "alice-docs")


def test_only_owner_can_share_or_publish(acl, alice, bob):
    with pytest.raises(PermissionError):
        acl.grant_read("alice-docs", bob.id, bob.id)
    with pytest.raises(PermissionError):
        acl.revoke_read("alice-docs", bob.id, bob.id)
    with pytest.raises(PermissionError):
        acl.set_public("alice-docs", bob.id, True)
    with pytest.raises(KeyError):
        acl.grant_read("no-such-collection", alice.id, bob.id)


def test_claim_conflict_and_idempotence(acl, alice, bob):
    acl.claim("alice-docs", alice.id)  # same owner: fine
    with pytest.raises(PermissionError):
        acl.claim("alice-docs", bob.id)
    with pytest.raises(ValueError):
        acl.claim("default", alice.id)


def test_readable_and_owned_listings(store, acl, alice, bob):
    store.acl.claim("bob-docs", bob.id)
    store.acl.claim("open-docs", bob.id, public=True)
    acl.grant_read("alice-docs", alice.id, bob.id)
    assert acl.owned_collections(alice.id) == ["alice-docs"]
    assert acl.readable_collections(bob.id) == [
        "alice-docs", "bob-docs", "open-docs"]
    assert acl.readable_collections(None) == ["open-docs"]


def test_standalone_acl_without_store(alice, bob):
    acl = CollectionACL()
    acl.claim("solo", alice.id)
    assert acl.can_write(alice.id, "solo")
    assert not acl.can_read(bob.id, "solo")

"""
synthesis/session.py — Per-session state model.

The session is the source of truth for:
- The current utterance buffer
- All answer versions (versioned claims → citations)
- The evidence pool (chunk_id → Chunk)
- Sub-query registry
- Event history for telemetry

Research spike R3: claim graph — claims link to sub_query_id AND evidence_chunk_ids,
enabling surgical delta patching.
"""

from __future__ import annotations

import time
import uuid
from collections import defaultdict
from threading import RLock
from typing import Optional

from app.config import get_settings
from app.schemas import (
    AnswerDiff,
    AnswerDiffOp,
    AnswerVersion,
    Chunk,
    Claim,
    PatchOp,
    SessionState,
    SubQuery,
)


class Session:
    """
    In-memory session. One instance per active session_id.
    Thread-safe via RLock.
    """

    def __init__(self, session_id: str) -> None:
        cfg = get_settings()
        self.session_id = session_id
        self.created_at = time.time()
        self.ttl_s = cfg.session_ttl_s
        self._lock = RLock()

        # Utterance buffer (raw concatenated text)
        self.utterance_buffer: str = ""
        self.buffer_start_t: float = 0.0

        # Answer state
        self.answer_version: int = 0
        self.answer_versions: list[AnswerVersion] = []
        self.current_claims: list[Claim] = []

        # Sub-queries
        self.sub_queries: dict[str, SubQuery] = {}  # sub_query_id → SubQuery

        # Evidence pool — all chunks retrieved in this session
        self.evidence_pool: dict[str, Chunk] = {}  # chunk_id → Chunk

        # Event history (lightweight, for debug)
        self.history: list[dict] = []

        # Binding: identity + collection that produced current claims /
        # evidence. None until first bound (see bind()).
        self.owner_key: Optional[str] = None
        self.collection: Optional[str] = None

        # Timestamps
        self.last_retrieval_t: float = 0.0
        self.last_answer_t: float = 0.0

    # ── Buffer management ──────────────────────────────────────────────────

    def append_chunk(self, text: str, t_start_s: float) -> None:
        with self._lock:
            if not self.utterance_buffer:
                self.buffer_start_t = t_start_s
            self.utterance_buffer = (self.utterance_buffer + " " + text).strip()[-10000:]

    def clear_buffer(self) -> None:
        with self._lock:
            self.utterance_buffer = ""
            self.buffer_start_t = 0.0

    # ── Binding (who / which collection this state belongs to) ────────────

    def clear_state(self) -> None:
        """Drop every claim/evidence/buffer derived from prior turns."""
        with self._lock:
            self.utterance_buffer = ""
            self.buffer_start_t = 0.0
            self.answer_version = 0
            self.answer_versions = []
            self.current_claims = []
            self.sub_queries = {}
            self.evidence_pool = {}
            self.history = []

    def bind(self, owner_key: str, collection: Optional[str]) -> bool:
        """Bind to (identity, collection); clear inherited state on change.

        Returns True when prior state was cleared. The first bind of a
        fresh session and a re-bind by the same identity on the same
        collection keep state (late-detail patching depends on it). Any
        identity change (signed-in -> anonymous, user A -> user B,
        logout) or collection change drops claims + evidence, so a
        reused session_id can never surface another caller's answer.
        """
        with self._lock:
            changed = (
                (self.owner_key is not None and self.owner_key != owner_key)
                or (self.collection is not None
                    and collection is not None
                    and self.collection != collection))
            if changed:
                self.clear_state()
            self.owner_key = owner_key
            if collection is not None:
                self.collection = collection
            return changed

    # ── Evidence pool ──────────────────────────────────────────────────────

    def add_evidence(self, chunks: list[Chunk]) -> None:
        with self._lock:
            for c in chunks:
                if len(self.evidence_pool) >= 500 and c.chunk_id not in self.evidence_pool:
                    break
                self.evidence_pool[c.chunk_id] = c

    def chunk_in_pool(self, chunk_id: str) -> bool:
        return chunk_id in self.evidence_pool

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        return self.evidence_pool.get(chunk_id)

    # ── Sub-query registry ─────────────────────────────────────────────────

    def register_sub_queries(self, sub_queries: list[SubQuery]) -> None:
        with self._lock:
            for sq in sub_queries:
                self.sub_queries[sq.sub_query_id] = sq

    # ── Answer versioning ──────────────────────────────────────────────────

    def commit_answer(self, claims: list[Claim], uncertainty: str = "") -> AnswerVersion:
        """
        Commit a new answer version. Returns the new AnswerVersion.
        R3: claims carry sub_query_id and citations, enabling delta patching.
        """
        with self._lock:
            self.answer_version += 1
            all_citations = list({
                cit.chunk_id
                for claim in claims
                for cit in claim.citations
                if cit.verified
            })
            version = AnswerVersion(
                version=self.answer_version,
                claims=claims,
                citations=all_citations,
                uncertainty=uncertainty,
                t_created_s=time.time(),
            )
            self.answer_versions.append(version)
            del self.answer_versions[:-20]  # bound per-session memory
            self.current_claims = claims
            self.last_answer_t = time.time()
            return version

    def get_current_version(self) -> Optional[AnswerVersion]:
        if not self.answer_versions:
            return None
        return self.answer_versions[-1]

    # ── R3: Claim graph delta patching ────────────────────────────────────

    def build_claim_graph(self) -> dict[str, set[str]]:
        """
        R3: Build a mapping sub_query_id → set of claim_ids.
        Used to identify which claims are affected by a late constraint.
        """
        graph: dict[str, set[str]] = defaultdict(set)
        for claim in self.current_claims:
            graph[claim.sub_query_id].add(claim.claim_id)
        return graph

    def patch_claims(
        self,
        affected_sub_query_ids: list[str],
        new_claims: list[Claim],
        new_uncertainty: str = "",
    ) -> tuple[AnswerVersion, AnswerDiff]:
        """
        R3: Apply a delta patch to the current answer.

        For each claim:
        - RETAIN: claim's sub_query_id is not in affected_sub_query_ids
        - UPDATE/ADD: comes from new_claims
        - (Removed claims are dropped silently)

        Returns (new_version, diff).
        """
        with self._lock:
            claim_graph = self.build_claim_graph()
            affected_claim_ids: set[str] = set()
            for sq_id in affected_sub_query_ids:
                affected_claim_ids.update(claim_graph.get(sq_id, set()))

            # Build patched claim list
            ops: list[AnswerDiffOp] = []
            patched: list[Claim] = []

            # 1. Retain unaffected claims
            for claim in self.current_claims:
                if claim.claim_id not in affected_claim_ids:
                    claim.patch_op = PatchOp.RETAIN
                    patched.append(claim)
                    ops.append(AnswerDiffOp(
                        op=PatchOp.RETAIN,
                        claim_id=claim.claim_id,
                        text_after=claim.text,
                    ))

            # 2. Apply new/updated claims
            new_claim_ids = {c.claim_id for c in new_claims}
            for new_claim in new_claims:
                # Check if this is an update to an existing claim
                existing_match = next(
                    (c for c in self.current_claims
                     if c.claim_id in affected_claim_ids
                     and _claims_similar(c.text, new_claim.text)),
                    None,
                )
                if existing_match:
                    new_claim.patch_op = PatchOp.UPDATE
                    patched.append(new_claim)
                    ops.append(AnswerDiffOp(
                        op=PatchOp.UPDATE,
                        claim_id=new_claim.claim_id,
                        text_before=existing_match.text,
                        text_after=new_claim.text,
                        citations_added=[c.chunk_id for c in new_claim.citations],
                    ))
                else:
                    new_claim.patch_op = PatchOp.ADD
                    patched.append(new_claim)
                    ops.append(AnswerDiffOp(
                        op=PatchOp.ADD,
                        claim_id=new_claim.claim_id,
                        text_after=new_claim.text,
                        citations_added=[c.chunk_id for c in new_claim.citations],
                    ))

            # Commit patched answer
            retained_count = sum(1 for o in ops if o.op == PatchOp.RETAIN)
            updated_count = sum(1 for o in ops if o.op == PatchOp.UPDATE)
            added_count = sum(1 for o in ops if o.op == PatchOp.ADD)

            prev_version = self.answer_version
            new_version = self.commit_answer(patched, new_uncertainty)

            diff = AnswerDiff(
                version_from=prev_version,
                version_to=new_version.version,
                ops=ops,
                summary=(
                    f"Retained {retained_count} claims · "
                    f"Updated {updated_count} · "
                    f"Added {added_count} · "
                    f"Retrieval only for delta"
                ),
            )
            return new_version, diff

    # ── Serialisation ──────────────────────────────────────────────────────

    def to_state(self) -> SessionState:
        with self._lock:
            return SessionState(
                session_id=self.session_id,
                created_at=self.created_at,
                ttl_s=self.ttl_s,
                utterance_buffer=self.utterance_buffer,
                answer_version=self.answer_version,
                answer_versions=list(self.answer_versions),
                sub_queries=dict(self.sub_queries),
                evidence_pool=dict(self.evidence_pool),
                history=list(self.history),
                owner_key=self.owner_key,
                collection=self.collection,
            )

    @classmethod
    def from_state(cls, state: SessionState) -> "Session":
        """Restore a session serialised by to_state() (Redis backend)."""
        session = cls(state.session_id)
        session.created_at = state.created_at
        session.ttl_s = state.ttl_s
        session.utterance_buffer = state.utterance_buffer
        session.answer_version = state.answer_version
        session.answer_versions = list(state.answer_versions)
        session.current_claims = (list(state.answer_versions[-1].claims)
                                  if state.answer_versions else [])
        session.sub_queries = dict(state.sub_queries)
        session.evidence_pool = dict(state.evidence_pool)
        session.history = list(state.history)
        session.owner_key = state.owner_key
        session.collection = state.collection
        return session

    @property
    def is_expired(self) -> bool:
        return (time.time() - self.created_at) > self.ttl_s


def _claims_similar(text1: str, text2: str, threshold: float = 0.5) -> bool:
    """Lightweight Jaccard similarity to detect updated vs new claims."""
    w1 = set(text1.lower().split())
    w2 = set(text2.lower().split())
    if not w1 or not w2:
        return False
    return len(w1 & w2) / len(w1 | w2) >= threshold


# ─────────────────────────────────────────────────────────────────────────────
# Session Store
# ─────────────────────────────────────────────────────────────────────────────

class SessionStore:
    """
    In-memory session store with TTL eviction.
    Session-bound and ephemeral: no cross-session access, no persistence.
    """

    def __init__(self, backend=None) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = RLock()
        cfg = get_settings()
        self._max_sessions = cfg.session_max_concurrent
        if backend is None:
            from app.session_backend import make_backend
            backend = make_backend()
        self.backend = backend

    @property
    def backend_name(self) -> str:
        return getattr(self.backend, "name", "memory")

    def get_or_create(self, session_id: str) -> Session:
        with self._lock:
            self._evict_expired()
            if session_id not in self._sessions:
                while len(self._sessions) >= self._max_sessions and self._sessions:
                    # Evict the least-recently-active session (persisted
                    # first, so Redis-backed deploys can restore it)
                    # instead of failing new users with a 500.
                    oldest = min(
                        self._sessions,
                        key=lambda sid: max(
                            self._sessions[sid].created_at,
                            self._sessions[sid].last_answer_t,
                            self._sessions[sid].last_retrieval_t))
                    evicted = self._sessions.pop(oldest)
                    try:
                        self.backend.save(
                            oldest, evicted.to_state().model_dump(),
                            evicted.ttl_s)
                    except Exception:
                        pass
                restored = None
                raw = self.backend.load(session_id)
                if raw:
                    try:
                        restored = Session.from_state(SessionState.model_validate(raw))
                        if restored.is_expired:
                            restored = None
                    except Exception:
                        restored = None
                self._sessions[session_id] = restored or Session(session_id)
            return self._sessions[session_id]

    def get(self, session_id: str) -> Optional[Session]:
        if session_id in self._sessions:
            return self._sessions[session_id]
        raw = self.backend.load(session_id)
        if raw:
            try:
                return Session.from_state(SessionState.model_validate(raw))
            except Exception:
                return None
        return None

    def persist(self, session_id: str) -> None:
        """Write the working copy to the backend (Redis in production).

        Called after each completed turn; a no-op cost in memory mode.
        """
        session = self._sessions.get(session_id)
        if session is not None:
            self.backend.save(session_id, session.to_state().model_dump(),
                              session.ttl_s)

    def clear_for(self, owner_key: Optional[str] = None,
                  collection: Optional[str] = None,
                  except_owner_key: Optional[str] = None) -> int:
        """Clear claim/evidence state of sessions matching the filter.

        Used on logout (owner's sessions) and share revocation /
        un-publishing (sessions bound to that collection). Binding is
        kept so the next turn re-checks authorization from scratch;
        only derived answer state is dropped. Returns sessions cleared.
        """
        cleared = []
        with self._lock:
            for sid, session in self._sessions.items():
                if owner_key is not None and session.owner_key != owner_key:
                    continue
                if collection is not None and session.collection != collection:
                    continue
                if except_owner_key is not None \
                        and session.owner_key == except_owner_key:
                    continue
                session.clear_state()
                cleared.append(sid)
        for sid in cleared:
            try:
                self.persist(sid)
            except Exception:
                pass
        return len(cleared)

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
        self.backend.delete(session_id)

    def _evict_expired(self) -> None:
        expired = [sid for sid, s in self._sessions.items() if s.is_expired]
        for sid in expired:
            del self._sessions[sid]

    @property
    def active_count(self) -> int:
        return len(self._sessions)


# ── Module-level singleton ──────────────────────────────────────────────────
_session_store: Optional[SessionStore] = None


def get_session_store() -> SessionStore:
    global _session_store
    if _session_store is None:
        _session_store = SessionStore()
    return _session_store

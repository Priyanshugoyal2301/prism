"""
schemas.py — All Pydantic v2 models for the Streaming Live RAG Engine.
These models define the full API contract and internal data structures.
TODO(SCHEMA): Align field names with the released test-suite schema when available.
"""

from __future__ import annotations

import uuid
from enum import Enum
from typing import Any, Optional

from pydantic import (BaseModel, ConfigDict, Field, field_validator,
                      model_validator)


# ─────────────────────────────────────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────────────────────────────────────

class ControllerDecision(str, Enum):
    WAIT = "WAIT"
    RETRIEVE = "RETRIEVE"
    NO_RETRIEVAL = "NO_RETRIEVAL"


class TriggerType(str, Enum):
    PROVISIONAL = "provisional"
    MULTI_INTENT = "multi_intent"
    LATE_CONSTRAINT = "late_constraint"
    PRESENTATION_RESTRUCTURE = "presentation_restructure"


class ReasonCode(str, Enum):
    INTENT_INCOMPLETE = "intent_incomplete"
    PROVISIONAL_STABLE = "provisional_stable"
    MULTI_INTENT = "multi_intent"
    PRESENTATION_RESTRUCTURE = "presentation_restructure"
    LATE_CONSTRAINT = "late_constraint"
    DEBOUNCE = "debounce"
    SIMILARITY_GUARD = "similarity_guard"
    NO_ENTITY = "no_entity"


class PatchOp(str, Enum):
    ADD = "add"
    UPDATE = "update"
    RETAIN = "retain"


class TelemetryEventType(str, Enum):
    CHUNK_RECEIVED = "chunk_received"
    CONTROLLER_DECISION = "controller_decision"
    RETRIEVAL_STARTED = "retrieval_started"
    RETRIEVAL_DONE = "retrieval_done"
    DECOMPOSITION = "decomposition"
    FUSION_DONE = "fusion_done"
    SYNTHESIS_FIRST_TOKEN = "synthesis_first_token"
    SYNTHESIS_DONE = "synthesis_done"
    CITATION_CHECK = "citation_check"
    ANSWER_VERSION_BUMP = "answer_version_bump"
    SUPPRESSED_RETRIEVAL = "suppressed_retrieval"
    CACHE_HIT = "cache_hit"
    ERROR = "error"


# ─────────────────────────────────────────────────────────────────────────────
# Ingestion — Transcript Stream Events
# ─────────────────────────────────────────────────────────────────────────────

class ChunkEvent(BaseModel):
    """A single transcript chunk from the stream."""
    session_id: str = Field(..., description="UUID4 identifying the session")
    chunk_id: str = Field(..., max_length=64, description="Monotonic chunk identifier within the session")
    text: str = Field(..., max_length=2000, description="Raw transcript text of this chunk")
    t_start_s: float = Field(..., ge=0.0, le=86400.0, description="Timestamp (seconds) when this chunk was spoken")
    is_final: bool = Field(default=False, description="True when the utterance has ended")

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, v: str) -> str:
        try:
            uuid.UUID(v)
        except ValueError:
            raise ValueError("session_id must be a valid UUID4")
        return v

    @field_validator("text")
    @classmethod
    def text_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Chunk text must not be empty")
        return v


class UtteranceEndEvent(BaseModel):
    """Signals the end of the current utterance."""
    session_id: str
    t_end_s: float = Field(..., ge=0.0)


class ResetEvent(BaseModel):
    """Resets the session state."""
    session_id: str


# ─────────────────────────────────────────────────────────────────────────────
# Corpus & Retrieval
# ─────────────────────────────────────────────────────────────────────────────

class Chunk(BaseModel):
    """A single retrievable document chunk with stable citation ID."""
    chunk_id: str = Field(..., description="Stable ID: 'Doc_12 §2.3' style")
    doc_id: str
    section: str
    text: str
    token_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """Single chunk with its retrieval scores."""
    chunk: Chunk
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    sub_query_id: str = ""


class FusedResults(BaseModel):
    """RRF-fused and deduplicated retrieval results for one or more sub-queries."""
    sub_query_id: str
    query: str
    hits: list[RetrievalResult]
    retrieval_latency_ms: float = 0.0
    cache_hit: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Controller
# ─────────────────────────────────────────────────────────────────────────────

class ControllerOutput(BaseModel):
    """Output of the retrieval controller for one chunk."""
    session_id: str
    chunk_id: str
    decision: ControllerDecision
    trigger: Optional[TriggerType] = None
    reason: ReasonCode
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    t_wall_s: float = 0.0
    # Research spike: embedding drift signal
    embedding_drift: Optional[float] = None
    entity_count: int = 0


# ─────────────────────────────────────────────────────────────────────────────
# Decomposition
# ─────────────────────────────────────────────────────────────────────────────

class SubQuery(BaseModel):
    """One orthogonal sub-query derived from an utterance."""
    sub_query_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    text: str
    carried_context: dict[str, str] = Field(
        default_factory=dict,
        description="Context entities carried into this sub-query, e.g. {'city': 'Pune', 'capacity': '30'}"
    )
    status: str = "queued"  # queued | running | done | no_evidence


class DecompositionOutput(BaseModel):
    """Output of the multi-intent decomposer."""
    session_id: str
    sub_queries: list[SubQuery]
    is_refinement: bool = False
    affected_sub_query_ids: list[str] = Field(
        default_factory=list,
        description="Sub-query IDs affected by a late constraint (refinement mode)"
    )
    # Research spike metrics
    orthogonality_scores: list[float] = Field(
        default_factory=list,
        description="Pairwise cosine similarities between sub-queries (post-dedupe)"
    )
    decomposer_mode: str = "llm"  # llm | rules | rules_fallback


# ─────────────────────────────────────────────────────────────────────────────
# Claims & Citations
# ─────────────────────────────────────────────────────────────────────────────

class Citation(BaseModel):
    """A single verified citation."""
    chunk_id: str  # e.g. "Doc_12 §2"
    doc_id: str
    section: str
    support_score: float = Field(
        default=1.0, ge=0.0, le=1.0,
        description="Semantic support score between claim text and cited chunk"
    )
    verified: bool = True


class Claim(BaseModel):
    """One factual claim in the answer, linked to citations and a sub-query."""
    claim_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    text: str
    sub_query_id: str = ""
    citations: list[Citation] = Field(default_factory=list)
    is_uncertain: bool = False
    patch_op: Optional[PatchOp] = None  # Set during delta patching


# ─────────────────────────────────────────────────────────────────────────────
# Session State
# ─────────────────────────────────────────────────────────────────────────────

class AnswerVersion(BaseModel):
    """One versioned snapshot of the answer."""
    version: int
    claims: list[Claim]
    citations: list[str]  # flat deduplicated list of chunk_ids
    uncertainty: str = ""
    t_created_s: float = 0.0


class AnswerDiffOp(BaseModel):
    """One operation in an answer diff."""
    op: PatchOp
    claim_id: str
    text_before: Optional[str] = None
    text_after: Optional[str] = None
    citations_added: list[str] = Field(default_factory=list)


class AnswerDiff(BaseModel):
    """Diff between two answer versions."""
    version_from: int
    version_to: int
    ops: list[AnswerDiffOp]
    summary: str = ""


class SessionState(BaseModel):
    """Full ephemeral session state."""
    session_id: str
    created_at: float
    ttl_s: float
    utterance_buffer: str = ""
    answer_version: int = 0
    answer_versions: list[AnswerVersion] = Field(default_factory=list)
    sub_queries: dict[str, SubQuery] = Field(default_factory=dict)
    evidence_pool: dict[str, Chunk] = Field(default_factory=dict)  # chunk_id -> Chunk
    history: list[dict] = Field(default_factory=list)
    # Session binding: identity + collection that produced the claims /
    # evidence above. A different caller (or collection) reusing this
    # session_id must not inherit them (see app/access.py bind_session).
    owner_key: Optional[str] = None
    collection: Optional[str] = None
    last_retrieval_query: Optional[str] = None
    last_retrieval_t: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Turn Record — The main output contract (FR-8)
# TODO(SCHEMA): Align exact field names with released test-suite schema
# ─────────────────────────────────────────────────────────────────────────────

class RetrievalEvent(BaseModel):
    """A single retrieval event within a turn."""
    timestamp_s: float
    query: str
    trigger: str
    sub_query_id: str = ""
    n_hits: int = 0
    latency_ms: float = 0.0
    cache_hit: bool = False


class TurnRecord(BaseModel):
    """
    Structured output for one complete turn.
    This is the primary output contract checked by the evaluation suite.
    TODO(SCHEMA): Verify field names against released test-suite schema.
    """
    session_id: str
    turn_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    retrieval_events: list[RetrievalEvent] = Field(default_factory=list)
    sub_queries: list[str] = Field(default_factory=list)
    answer: str = ""
    answer_version: int = 1
    citations: list[str] = Field(default_factory=list)  # ["Doc_12 §2", ...]
    uncertainty: str = ""
    answer_diff: Optional[AnswerDiff] = None
    # Extended telemetry fields
    ttft_ms: float = 0.0
    end_to_end_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    controller_decisions: list[ControllerOutput] = Field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Telemetry Events
# ─────────────────────────────────────────────────────────────────────────────

class TelemetryEvent(BaseModel):
    """Base class for all telemetry events emitted to JSONL."""
    event_type: TelemetryEventType
    ts: float  # Unix timestamp
    session_id: str
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    payload: dict[str, Any] = Field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# API Request/Response models
# ─────────────────────────────────────────────────────────────────────────────

class ReplayRequest(BaseModel):
    """Request to replay a scenario from a file or inline chunks."""
    scenario_name: Optional[str] = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    chunks: Optional[list[ChunkEvent]] = Field(default=None, max_length=200)
    speed_multiplier: float = Field(default=1.0, gt=0.0, le=100.0)
    session_id: Optional[str] = None  # if None, one is generated


class ReplayResponse(BaseModel):
    """Full event log from a replay run."""
    session_id: str
    turn_record: TurnRecord
    telemetry_events: list[TelemetryEvent]
    duration_ms: float


class AskRequest(BaseModel):
    """Single complete question for the HTTP fallback transport.

    This is deliberately a one-turn request: the server resets the named
    session before running it, so a browser whose WebSocket failed can retry
    safely without the question being interpreted as a late detail.
    """

    question: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = None
    collection: Optional[str] = Field(default=None, max_length=80)

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, v: str) -> str:
        question = v.strip()
        if not question:
            raise ValueError("question must not be blank")
        return question

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        try:
            uuid.UUID(v)
        except ValueError:
            raise ValueError("session_id must be a valid UUID4")
        return v


class AskLateRequest(BaseModel):
    """Late detail for the HTTP fallback transport.

    ``question`` is the original question; it is only required when the
    named session has no answer yet (e.g. the page was reloaded, or the
    owner sends a late detail before streaming).  In that case the server
    runs the question first, then patches it with ``late_detail``, so the
    response is still a v1 -> v2 patch rather than a dead end.
    """

    late_detail: str = Field(..., min_length=1, max_length=2000)
    question: Optional[str] = Field(default=None, max_length=2000)
    session_id: Optional[str] = None
    collection: Optional[str] = Field(default=None, max_length=80)

    @field_validator("late_detail")
    @classmethod
    def late_detail_not_blank(cls, v: str) -> str:
        detail = v.strip()
        if not detail:
            raise ValueError("late_detail must not be blank")
        return detail

    @field_validator("question")
    @classmethod
    def question_trimmed(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        return v.strip() or None

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        try:
            uuid.UUID(v)
        except ValueError:
            raise ValueError("session_id must be a valid UUID4")
        return v


class AskSubQuery(BaseModel):
    id: str
    text: str


class AskResponse(BaseModel):
    """Cited one-turn answer plus the events the live UI normally renders."""

    session_id: str
    question: str
    late_detail: Optional[str] = None
    previous_answer_version: Optional[int] = None
    is_refinement: bool = False
    transport: str = "http_fallback"
    controller: dict[str, Any] = Field(default_factory=dict)
    sub_queries: list[AskSubQuery] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    answer: str = ""
    answer_version: int = 1
    citations: list[str] = Field(default_factory=list)
    uncertainty: str = ""
    answer_diff: Optional[AnswerDiff] = None
    retrieval_events: list[RetrievalEvent] = Field(default_factory=list)
    telemetry_events: list[TelemetryEvent] = Field(default_factory=list)
    end_to_end_ms: float = 0.0
    duration_ms: float = 0.0
    turn_record: TurnRecord


class HealthResponse(BaseModel):
    status: str = "ok"
    rules_only_mode: bool = False
    corpus_loaded: bool = False
    index_chunks: int = 0
    version: str = "0.1.0"
    storage_backend: str = "in-memory"   # in-memory | pgvector
    session_backend: str = "memory"      # memory | redis
    cache_backend: str = "memory"
    dense_available: bool = False


class MetricsResponse(BaseModel):
    """Aggregate metrics snapshot."""
    total_turns: int = 0
    total_retrievals: int = 0
    suppressed_retrievals: int = 0
    avg_ttft_ms: float = 0.0
    avg_e2e_ms: float = 0.0
    avg_sub_queries: float = 0.0
    cache_hit_rate: float = 0.0
    citation_violation_count: int = 0
    avg_cost_usd: float = 0.0
    g2_early_retrieval_rate: float = 0.0
    g3_multi_intent_rate: float = 0.0
    g4_citation_support_rate: float = 0.0
    g6_trace_coverage: float = 1.0


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket message envelopes (server → client)
# ─────────────────────────────────────────────────────────────────────────────

class WSMessage(BaseModel):
    """Generic WebSocket message envelope."""
    type: str
    session_id: str
    payload: dict[str, Any] = Field(default_factory=dict)


class UploadFileIn(BaseModel):
    """One browser-uploaded file, base64-encoded (no multipart dependency,
    strict size/type limits enforced server-side in app/main.py)."""
    name: str = Field(..., min_length=1, max_length=255)
    content_base64: str = Field(..., min_length=1, max_length=4_000_000)


class UploadRequest(BaseModel):
    session_id: str
    files: list[UploadFileIn] = Field(..., min_length=1, max_length=20)
    collection: Optional[str] = Field(default=None, max_length=80)
    append: bool = False

    @field_validator("session_id")
    @classmethod
    def _sid(cls, v: str) -> str:
        uuid.UUID(v)
        return v


class CollectionCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    files: list[UploadFileIn] = Field(default_factory=list, max_length=20)


class CollectionSelectRequest(BaseModel):
    session_id: str
    collection: str = Field(..., min_length=1, max_length=80)

    @field_validator("session_id")
    @classmethod
    def _sid(cls, v: str) -> str:
        uuid.UUID(v)
        return v


# ─────────────────────────────────────────────────────────────────────────────
# Answer export (typed + bounded; was an untyped dict)
# ─────────────────────────────────────────────────────────────────────────────

class ExportCitation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chunk_id: str = Field(default="", max_length=512)
    doc_id: str = Field(default="", max_length=512)
    section: str = Field(default="", max_length=512)
    support_score: float = Field(default=1.0, ge=0.0, le=1.0)
    verified: bool = True


class ExportClaim(BaseModel):
    model_config = ConfigDict(extra="ignore")
    claim_id: str = Field(default="", max_length=128)
    text: str = Field(default="", max_length=10_000)
    sub_query_id: str = Field(default="", max_length=128)
    citations: list[ExportCitation] = Field(default_factory=list,
                                            max_length=50)
    is_uncertain: bool = False


class ExportAnswer(BaseModel):
    """The /ask answer object, bounded. Extra fields from the full
    AskResponse (events, turn_record, ...) are ignored rather than
    rendered, and the whole payload is size-capped."""
    model_config = ConfigDict(extra="ignore")
    answer: str = Field(default="", max_length=100_000)
    question: Optional[str] = Field(default=None, max_length=2_000)
    uncertainty: str = Field(default="", max_length=10_000)
    claims: list[ExportClaim] = Field(default_factory=list, max_length=200)
    citations: list[str] = Field(default_factory=list, max_length=500)

    @field_validator("citations")
    @classmethod
    def _citation_lengths(cls, v: list[str]) -> list[str]:
        if any(len(c) > 512 for c in v):
            raise ValueError("citation entries are capped at 512 chars")
        return v


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    answer: ExportAnswer
    format: str = Field(default="markdown", max_length=16)
    question: Optional[str] = Field(default=None, max_length=2_000)

    @model_validator(mode="after")
    def _format_known(self):
        if self.format.lower() not in ("markdown", "md", "pdf"):
            raise ValueError("format must be 'markdown' or 'pdf'")
        return self

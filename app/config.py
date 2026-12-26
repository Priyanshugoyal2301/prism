"""
config.py — Centralised configuration loaded from environment variables.
All tunable thresholds live here so judges can change them without touching code.
"""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings
from pydantic_settings import SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ──────────────────────────────────────────────────────────────────
    app_version: str = "0.1.0"
    log_level: str = "INFO"
    log_text: bool = False  # if True, log full transcript text (local debug only)

    # ── LLM ──────────────────────────────────────────────────────────────────
    llm_api_key: str = ""
    llm_provider: str = "openai"   # openai | gemini
    llm_base_url: str = "https://api.openai.com/v1"
    llm_controller_model: str = "gpt-4o-mini"
    llm_synthesizer_model: str = "gpt-4o"
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2

    @field_validator("auth_mode")
    @classmethod
    def _auth_mode_known(cls, v: str) -> str:
        v = (v or "open").strip().lower()
        if v not in ("open", "token"):
            raise ValueError("AUTH_MODE must be 'open' or 'token'")
        return v

    @property
    def registration_allowed(self) -> bool:
        if self.allow_registration is not None:
            return self.allow_registration
        return self.auth_mode != "token"

    @property
    def rules_only_mode(self) -> bool:
        """True when no LLM key is provided — entire pipeline runs rule-based."""
        return not self.llm_api_key.strip()

    # ── Retrieval ─────────────────────────────────────────────────────────────
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    dense_enabled: bool = True  # DENSE_ENABLED=false -> BM25-only (slim/tests)
    faiss_index_type: str = "flat"
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60
    top_k_retrieval: int = 20
    top_k_rerank: int = 4
    rerank_enabled: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Chunking
    chunk_size_tokens: int = 300
    chunk_overlap_tokens: int = 40

    # ── Controller ────────────────────────────────────────────────────────────
    controller_debounce_s: float = 0.4
    controller_similarity_threshold: float = 0.92
    controller_min_tokens: int = 8
    controller_drift_threshold: float = 0.15  # R2: embedding-drift signal
    controller_use_llm_fallback: bool = False

    # ── Decomposer ────────────────────────────────────────────────────────────
    decomposer_max_subqueries: int = 4
    decomposer_orthogonality_threshold: float = 0.85  # R5: merge similar sub-queries

    # ── Session ───────────────────────────────────────────────────────────────
    session_ttl_s: float = 1800.0
    session_max_concurrent: int = 100

    # ── Grounding ─────────────────────────────────────────────────────────────
    grounding_cosine_threshold: float = 0.35   # R6: claim-support scoring
    # Raised from 0.20: at 0.20 a claim sharing a fifth of its content
    # words with the source passed. 0.35 (with the bigram blend in
    # verifier.py) still passes faithful paraphrases, which score
    # well above it, and rejects vocabulary-reuse nonsense.
    grounding_lexical_threshold: float = 0.35

    # ── Security ──────────────────────────────────────────────────────────────
    auth_mode: str = "open"
    app_api_token: str = ""
    debug_admin: bool = False
    admin_token: str = ""
    # Public self-registration (POST /auth/register). Unset = allowed in
    # open/demo mode, disabled in token mode (a stranger must not be able
    # to mint an account that satisfies token-mode auth). Set
    # ALLOW_REGISTRATION=true to opt in explicitly; in token mode a
    # request presenting APP_API_TOKEN/ADMIN_TOKEN may always register
    # (operator-provisioned accounts).
    allow_registration: bool | None = None
    # Trust X-Forwarded-For for rate-limit client identity. Only enable
    # behind a proxy you control that strips/sets the header; otherwise
    # clients can rotate it to bypass per-IP limits. The direct socket
    # peer is used when false (default).
    trust_proxy: bool = False
    # Comma-separated browser origins allowed to call the API.
    # Default: the GitHub Pages frontend + local dev. Override with
    # the CORS_ORIGINS env var (e.g. "*" only for local experiments).
    cors_origins: str = (
        "https://priyanshugoyal2301.github.io,"
        "http://localhost:8000,http://127.0.0.1:8000"
    )
    max_chunk_length: int = 2000
    rate_limit_chunks_per_sec: int = 20
    rate_limit_sessions_per_min: int = 30
    # Enforced by app/security.py: pipeline requests per IP per minute,
    # and the largest HTTP request body accepted anywhere.
    rate_limit_requests_per_min: int = 60
    max_request_bytes: int = 65536

    # ── Telemetry ─────────────────────────────────────────────────────────────
    telemetry_log_path: str = "logs/telemetry.jsonl"

    # ── Data paths ────────────────────────────────────────────────────────────
    corpus_path: str = "data/corpus"
    index_cache_path: str = ".index_cache"
    collections_dir: str = "data/collections"
    # Per-collection shared secrets: "name:token,other:token" (optional).
    collection_tokens: str = ""
    # Optional persistent vector store; empty = in-memory index (default).
    database_url: str = ""
    # Browser upload limits (ephemeral session corpus; see app/collections.py).
    upload_max_files: int = 10
    upload_max_file_bytes: int = 2 * 1024 * 1024
    upload_max_total_bytes: int = 8 * 1024 * 1024
    # Hard ceiling per named/session collection (chunks). Bounds memory
    # a single collection can pin via repeated uploads/upserts.
    collection_max_chunks: int = 20_000

    # ── Production / scaling ─────────────────────────────────────────────
    # DATABASE_URL set -> pgvector dense retrieval (see app/retrieval/pgvector.py).
    db_pool_min: int = 1
    db_pool_max: int = 10
    db_statement_timeout_ms: int = 5000
    embedding_dim: int = 384
    embedding_batch_size: int = 64
    # REDIS_URL set -> sessions + query cache shared across replicas
    # (optional `redis` package). Blank = in-memory, single instance.
    redis_url: str = ""
    session_backend: str = "auto"  # auto | memory | redis
    query_cache_ttl_s: float = 300.0
    query_cache_max_entries: int = 2000
    # Structured JSON logs to stdout (log aggregators); text for local dev.
    log_format: str = "json"  # json | text
    # Privacy-safe query audit log (opt-in; hashes, never raw text by default).
    audit_log_enabled: bool = False
    audit_log_path: str = "logs/audit.jsonl"
    audit_log_text: bool = False
    # Hashed API keys file (app/apikeys.py); scopes + expiry per key.
    api_keys_path: str = "data/api_keys.json"
    # Index warmup queries run at startup so first user query is hot.
    warmup_queries: str = "workshop cancellation policy,catering options"
    workers: int = 1
    shutdown_timeout_s: float = 25.0

    @field_validator("log_format")
    @classmethod
    def _log_format_known(cls, v: str) -> str:
        v = (v or "json").strip().lower()
        if v not in ("json", "text"):
            raise ValueError("LOG_FORMAT must be 'json' or 'text'")
        return v

    @field_validator("session_backend")
    @classmethod
    def _session_backend_known(cls, v: str) -> str:
        v = (v or "auto").strip().lower()
        if v not in ("auto", "memory", "redis"):
            raise ValueError("SESSION_BACKEND must be auto, memory or redis")
        return v

    @model_validator(mode="after")
    def _validate_production(self):
        if self.db_pool_min < 0 or self.db_pool_max < 1 or self.db_pool_min > self.db_pool_max:
            raise ValueError("DB_POOL_MIN/MAX invalid: need 0 <= min <= max, max >= 1")
        if self.embedding_dim <= 0 or self.embedding_batch_size <= 0:
            raise ValueError("EMBEDDING_DIM and EMBEDDING_BATCH_SIZE must be positive")
        if self.query_cache_ttl_s < 0 or self.query_cache_max_entries < 0:
            raise ValueError("query cache ttl/entries must be >= 0")
        if self.session_backend == "redis" and not self.redis_url.strip():
            raise ValueError("SESSION_BACKEND=redis requires REDIS_URL")
        if self.redis_url.strip() and not self.redis_url.strip().startswith(
                ("redis://", "rediss://", "unix://")):
            raise ValueError("REDIS_URL must start with redis://, rediss:// or unix://")
        if self.database_url.strip() and not self.database_url.strip().startswith(
                ("postgres://", "postgresql://")):
            raise ValueError("DATABASE_URL must be a postgres:// or postgresql:// URL")
        if self.workers < 1:
            raise ValueError("WORKERS must be >= 1")
        return self

    @property
    def storage_backend(self) -> str:
        return "pgvector" if self.database_url.strip() else "in-memory"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


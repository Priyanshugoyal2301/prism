"""
gateway.py — Stream Gateway: WebSocket live streaming + replay endpoint.

Handles:
- WS /ws/stream/{session_id}: live chunk-by-chunk ingestion
- POST /replay: scripted scenario replay at 1x or accelerated speed

The gateway orchestrates the full pipeline:
chunk → controller → decomposer → retrieval → synthesis → verifier → session
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import WebSocket, WebSocketDisconnect

from app.config import get_settings
from app.controller import get_controller
from app.decomposer import MultiIntentDecomposer
from app.llm import get_llm_client
from app.retrieval.fusion import get_retriever
from app.collections import get_registry
from app.retrieval.index import get_index_manager
from app.schemas import (
    AnswerDiff,
    AskLateRequest,
    AskRequest,
    AskResponse,
    AskSubQuery,
    ChunkEvent,
    ControllerDecision,
    FusedResults,
    ReplayRequest,
    ReplayResponse,
    RetrievalEvent,
    SubQuery,
    TelemetryEvent,
    TelemetryEventType,
    TriggerType,
    TurnRecord,
)
from app.synthesis.session import Session, get_session_store
from app.synthesis.synth import GroundedSynthesiser
from app.synthesis.verifier import CitationVerifier
from app.telemetry import get_telemetry


def _bind(session: Session, identity: str, session_id: str,
          collection: Optional[str] = None) -> None:
    """Bind session state to (identity, effective collection).

    Clears inherited claims/evidence when either changed, so a reused
    session_id cannot patch/surface a previous caller's answer.
    """
    name = collection if collection is not None else \
        get_registry().selected_name(session_id)
    if session.bind(identity, name):
        get_controller().reset_session(session_id)
        get_retriever().clear_session_cache(session_id)
        get_telemetry().clear_session(session_id)


class PipelineOrchestrator:
    """
    Orchestrates the full streaming RAG pipeline for one session.
    Called by both the WebSocket handler and the replay runner.
    """

    def __init__(self) -> None:
        self._controller = get_controller()
        self._retriever = get_retriever()
        self._verifier = CitationVerifier()
        llm = get_llm_client()
        self._decomposer = MultiIntentDecomposer(llm)
        self._synth = GroundedSynthesiser(llm)
        self._tel = get_telemetry()
        self._index = get_index_manager()
        self._active_index = self._index

    async def process_chunk(
        self,
        chunk: ChunkEvent,
        session: Session,
        ws_send=None,  # optional: async callable to push WS events
    ) -> Optional[TurnRecord]:
        """
        Process a single transcript chunk through the pipeline.
        Returns a TurnRecord only when synthesis completes (is_final=True or multi-intent).
        """
        cfg = get_settings()
        # Uploaded/named collection for this session, else the default corpus.
        self._active_index = get_registry().index_for_session(chunk.session_id)
        t_chunk_received = time.time()

        # Append to session buffer
        session.append_chunk(chunk.text, chunk.t_start_s)

        await self._tel.emit(
            TelemetryEventType.CHUNK_RECEIVED,
            chunk.session_id,
            chunk_id=chunk.chunk_id,
            text=chunk.text if cfg.log_text else f"[{len(chunk.text)} chars]",
            t_start_s=chunk.t_start_s,
            buffer_len=len(session.utterance_buffer.split()),
        )

        # Get dense index (for R2 embedding drift, optional)
        dense_index = self._active_index.dense if self._active_index.is_loaded else None

        # Controller decision
        has_prior_answer = session.answer_version > 0
        if has_prior_answer and chunk.is_final:
            ctrl = self._controller.decide_late_constraint(
                chunk, session.utterance_buffer
            )
        else:
            ctrl = self._controller.decide(
                chunk, session.utterance_buffer,
                has_prior_answer=has_prior_answer,
                dense_index=dense_index,
            )

        await self._tel.emit(
            TelemetryEventType.CONTROLLER_DECISION,
            chunk.session_id,
            decision=ctrl.decision.value,
            trigger=ctrl.trigger.value if ctrl.trigger else None,
            reason=ctrl.reason.value,
            confidence=ctrl.confidence,
            entity_count=ctrl.entity_count,
            embedding_drift=ctrl.embedding_drift,
        )

        if ws_send:
            await ws_send("controller_decision", {
                "decision": ctrl.decision.value,
                "trigger": ctrl.trigger.value if ctrl.trigger else None,
                "reason": ctrl.reason.value,
                "confidence": ctrl.confidence,
                "t": t_chunk_received,
            })

        # ── NO_RETRIEVAL: reformat from session ───────────────────────────
        if ctrl.decision == ControllerDecision.NO_RETRIEVAL:
            await self._tel.emit(
                TelemetryEventType.SUPPRESSED_RETRIEVAL,
                chunk.session_id,
                reason=ctrl.reason.value,
                buffer=session.utterance_buffer[:100],
            )
            if ws_send:
                await ws_send("suppressed_retrieval", {
                    "reason": ctrl.reason.value,
                })
            if has_prior_answer and chunk.is_final:
                # Reformat mode
                reformatted = await self._synth.reformat(
                    session_id=chunk.session_id,
                    current_claims=session.current_claims,
                    format_request=session.utterance_buffer,
                )
                current_version = session.get_current_version()
                return TurnRecord(
                    session_id=chunk.session_id,
                    retrieval_events=[],
                    sub_queries=[session.utterance_buffer],
                    answer=reformatted,
                    answer_version=session.answer_version,
                    citations=current_version.citations if current_version else [],
                    uncertainty="",
                )
            return None

        # ── WAIT: just buffer ─────────────────────────────────────────────
        if ctrl.decision == ControllerDecision.WAIT and not chunk.is_final:
            return None

        # ── RETRIEVE: run the pipeline ────────────────────────────────────
        if ctrl.decision == ControllerDecision.RETRIEVE or chunk.is_final:
            return await self._run_retrieval_pipeline(
                chunk=chunk,
                session=session,
                ctrl_trigger=ctrl.trigger,
                t_chunk_received=t_chunk_received,
                ws_send=ws_send,
            )

        return None

    async def _run_retrieval_pipeline(
        self,
        chunk: ChunkEvent,
        session: Session,
        ctrl_trigger: Optional[TriggerType],
        t_chunk_received: float,
        ws_send=None,
    ) -> TurnRecord:
        """Full retrieval + synthesis pipeline for one turn."""
        cfg = get_settings()
        t0_pipeline = time.perf_counter()
        retrieval_events: list[RetrievalEvent] = []
        dense_index = self._active_index.dense if self._active_index.is_loaded else None

        # 1. Decompose
        prior_sq_texts = [sq.text for sq in session.sub_queries.values()]
        decomp = await self._decomposer.decompose(
            session_id=chunk.session_id,
            utterance=session.utterance_buffer,
            prior_sub_queries=prior_sq_texts if session.answer_version > 0 else None,
            dense_index=dense_index,
        )
        session.register_sub_queries(decomp.sub_queries)

        if ws_send:
            await ws_send("decomposition", {
                "sub_queries": [{"id": sq.sub_query_id, "text": sq.text} for sq in decomp.sub_queries],
                "is_refinement": decomp.is_refinement,
            })

        # 2. Determine affected sub-queries (for refinement)
        if decomp.is_refinement and session.answer_version > 0:
            affected_sq_ids = decomp.affected_sub_query_ids or [sq.sub_query_id for sq in decomp.sub_queries]
            sub_queries_to_retrieve = [sq for sq in decomp.sub_queries if sq.sub_query_id in affected_sq_ids]
        else:
            sub_queries_to_retrieve = decomp.sub_queries

        # 3. Parallel retrieval (asyncio.gather)
        if self._active_index.is_loaded:
            retrieval_tasks = [
                self._retrieve_one(
                    session_id=chunk.session_id,
                    sub_query=sq,
                    t_chunk_received=t_chunk_received,
                )
                for sq in sub_queries_to_retrieve
            ]
            fused_results: list[FusedResults] = await asyncio.gather(*retrieval_tasks)

            # Emit retrieval events for timeline
            for fr in fused_results:
                retrieval_events.append(RetrievalEvent(
                    timestamp_s=t_chunk_received,
                    query=fr.query,
                    trigger=ctrl_trigger.value if ctrl_trigger else "final",
                    sub_query_id=fr.sub_query_id,
                    n_hits=len(fr.hits),
                    latency_ms=fr.retrieval_latency_ms,
                    cache_hit=fr.cache_hit,
                ))
            # Add retrieved chunks to session evidence pool
            for fr in fused_results:
                session.add_evidence([hit.chunk for hit in fr.hits])
        else:
            # No index — will use uncertainty flag
            fused_results = []

        await self._tel.emit(
            TelemetryEventType.FUSION_DONE,
            chunk.session_id,
            sub_query_count=len(sub_queries_to_retrieve),
            total_hits=sum(len(fr.hits) for fr in fused_results),
            cache_hits=sum(1 for fr in fused_results if fr.cache_hit),
        )

        # 4. Synthesis
        t_synth_start = time.perf_counter()

        if decomp.is_refinement and session.answer_version > 0:
            # Delta synthesis (G5)
            affected_claims = [
                c for c in session.current_claims
                if c.sub_query_id in (decomp.affected_sub_query_ids or [])
            ]
            new_claims, uncertainty = await self._synth.synthesise_delta(
                session_id=chunk.session_id,
                affected_sub_queries=sub_queries_to_retrieve,
                existing_claims=affected_claims,
                new_constraint=session.utterance_buffer,
                new_fused_results=fused_results,
            )
            # Verify new claims
            verified_new, removed_new, _ = await self._verifier.verify_claims(
                session_id=chunk.session_id,
                claims=new_claims,
                evidence_pool=session.evidence_pool,
                dense_index=dense_index,
            )
            # Patch session (R3: claim graph)
            new_version, diff = session.patch_claims(
                affected_sub_query_ids=decomp.affected_sub_query_ids or [sq.sub_query_id for sq in sub_queries_to_retrieve],
                new_claims=verified_new,
                new_uncertainty=uncertainty,
            )
            answer_diff = diff
        else:
            # Initial synthesis
            all_claims, uncertainty, ttft_ms = await self._synth.synthesise(
                session_id=chunk.session_id,
                sub_queries=decomp.sub_queries,
                fused_results=fused_results,
            )
            # Verify
            verified, removed, unc_from_verifier = await self._verifier.verify_claims(
                session_id=chunk.session_id,
                claims=all_claims,
                evidence_pool=session.evidence_pool,
                dense_index=dense_index,
            )
            final_uncertainty = " ".join(filter(None, [uncertainty, unc_from_verifier]))
            # Commit answer version
            new_version = session.commit_answer(verified, final_uncertainty)
            answer_diff = None
            uncertainty = final_uncertainty

        # 5. Build TurnRecord
        current_version = session.get_current_version()
        answer_text = self._synth.claims_to_answer_text(current_version.claims) if current_version else ""

        e2e_ms = (time.perf_counter() - t0_pipeline) * 1000
        await self._tel.emit(
            TelemetryEventType.ANSWER_VERSION_BUMP,
            chunk.session_id,
            answer_version=session.answer_version,
            e2e_ms=round(e2e_ms, 2),
            claim_count=len(current_version.claims) if current_version else 0,
        )

        if ws_send:
            await ws_send("answer_complete", {
                "version": session.answer_version,
                "answer": answer_text,
                "claims": [c.model_dump() for c in (current_version.claims if current_version else [])],
                "citations": current_version.citations if current_version else [],
                "uncertainty": current_version.uncertainty if current_version else "",
            })
            if answer_diff:
                await ws_send("answer_diff", answer_diff.model_dump())

        # Clear buffer after successful synthesis
        session.clear_buffer()
        # Production: persist session (Redis when configured), audit, metrics.
        try:
            get_session_store().persist(chunk.session_id)
            from app.observability import get_audit_log, get_metrics
            get_metrics().inc("prism_turns_total")
            get_metrics().observe_ms("prism_turn_latency_ms", e2e_ms)
            get_audit_log().record_query(
                session_id=chunk.session_id,
                collection=get_registry().selected_name(chunk.session_id),
                query=chunk.text,
                answer_version=session.answer_version,
                citations=len(current_version.citations) if current_version else 0,
                transport="pipeline")
        except Exception:
            pass  # observability must never break answers

        return TurnRecord(
            session_id=chunk.session_id,
            retrieval_events=retrieval_events,
            sub_queries=[sq.text for sq in decomp.sub_queries],
            answer=answer_text,
            answer_version=session.answer_version,
            citations=current_version.citations if current_version else [],
            uncertainty=current_version.uncertainty if current_version else "",
            answer_diff=answer_diff,
            end_to_end_ms=round(e2e_ms, 2),
        )

    async def _retrieve_one(
        self,
        session_id: str,
        sub_query: SubQuery,
        t_chunk_received: float,
    ) -> FusedResults:
        """Retrieve evidence for one sub-query (runs in asyncio.gather)."""
        await self._tel.emit(
            TelemetryEventType.RETRIEVAL_STARTED,
            session_id,
            sub_query_id=sub_query.sub_query_id,
            query=sub_query.text,
            t=t_chunk_received,
        )
        sub_query.status = "running"
        result = self._retriever.query(
            session_id=session_id,
            sub_query_id=sub_query.sub_query_id,
            query=sub_query.text,
            bm25_index=self._active_index.bm25,
            dense_index=self._active_index.dense,
            collection=get_registry().selected_name(session_id),
        )
        sub_query.status = "done" if result.hits else "no_evidence"

        await self._tel.emit(
            TelemetryEventType.RETRIEVAL_DONE,
            session_id,
            sub_query_id=sub_query.sub_query_id,
            n_hits=len(result.hits),
            latency_ms=result.retrieval_latency_ms,
            cache_hit=result.cache_hit,
        )
        return result


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket handler
# ─────────────────────────────────────────────────────────────────────────────

async def websocket_handler(ws: WebSocket, session_id: str) -> None:
    """Handle a live WebSocket streaming session."""
    # Auth + origin + session-id shape are checked before accept so an
    # unauthorised socket never reaches the pipeline (CSWSH defence).
    from app.access import (AccessDenied, authorize_for_session,
                            identity_key)
    from app.security import client_key_from, origin_ok, rate_limiter, token_ok
    try:
        uuid.UUID(session_id)
    except ValueError:
        await ws.close(code=4400, reason="session_id must be a UUID")
        return
    if not origin_ok(ws.headers.get("origin"), ws.headers.get("host")):
        await ws.close(code=4403, reason="Origin not allowed")
        return
    if not token_ok(ws.headers, ws.query_params):
        await ws.close(code=4401, reason="Missing or invalid API token")
        return
    # Collection ACL: the session may be pointed at a private named
    # collection (selected earlier over HTTP). Same gate as every HTTP
    # transport (app/access.py); re-checked per chunk below because the
    # selection can change while the socket is open.
    try:
        authorize_for_session(ws.headers, ws.query_params, None, session_id)
    except AccessDenied as e:
        await ws.close(code=4403, reason=str(e)[:120])
        return
    client = client_key_from(ws.headers,
                             ws.client.host if ws.client else None)
    if not rate_limiter.allow(f"ws:{client}", get_settings().rate_limit_requests_per_min):
        await ws.close(code=4429, reason="Rate limit exceeded")
        return
    await ws.accept()
    store = get_session_store()
    tel = get_telemetry()
    orchestrator = PipelineOrchestrator()

    try:
        session = store.get_or_create(session_id)
    except RuntimeError as e:
        await ws.close(code=1008, reason=str(e))
        return

    async def ws_send(event_type: str, payload: dict) -> None:
        try:
            await ws.send_json({"type": event_type, "session_id": session_id, "payload": payload})
        except Exception:
            pass

    chunk_counter = 0
    try:
        while True:
            raw = await ws.receive_text()
            if len(raw) > 65536:
                await ws_send("error", {"code": "frame_too_large",
                                        "message": "Frame exceeds 64 KB limit"})
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await ws_send("error", {"code": "invalid_json", "message": "Expected JSON"})
                continue
            if not isinstance(msg, dict):
                await ws_send("error", {"code": "invalid_message",
                                        "message": "Expected a JSON object"})
                continue

            msg_type = msg.get("type", "chunk")

            # Re-validate on EVERY message, not just connect: the
            # account store is consulted fresh, so logout / token
            # revocation / share revocation take effect mid-socket,
            # and the session binding follows the current identity.
            if not token_ok(ws.headers, ws.query_params):
                await ws_send("error", {"code": "unauthorized",
                                        "message": "Session token no "
                                                   "longer valid"})
                await ws.close(code=4401, reason="Token revoked")
                return
            identity = identity_key(ws.headers, ws.query_params)

            if msg_type == "reset":
                # Only the bound identity may wipe the session; a
                # stranger reusing the id must not clear (or probe) it.
                if session.owner_key is not None \
                        and session.owner_key != identity:
                    await ws_send("error", {"code": "forbidden",
                                            "message": "Session belongs "
                                                       "to another caller"})
                    continue
                store.reset(session_id)
                session = store.get_or_create(session_id)
                _bind(session, identity, session_id)
                get_controller().reset_session(session_id)
                get_retriever().clear_session_cache(session_id)
                await ws_send("reset_ack", {})
                continue

            try:
                authorize_for_session(ws.headers, ws.query_params,
                                      None, session_id)
            except AccessDenied as e:
                await ws_send("error", {"code": "forbidden",
                                        "message": str(e)})
                await ws.close(code=4403, reason="No access to the "
                                                 "selected collection")
                return
            _bind(session, identity, session_id)

            if msg_type == "utterance_end":
                # Force final processing of whatever is buffered
                if session.utterance_buffer:
                    chunk_counter += 1
                    dummy_chunk = ChunkEvent(
                        session_id=session_id,
                        chunk_id=f"end_{chunk_counter}",
                        text=" ",
                        t_start_s=time.time() - session.buffer_start_t,
                        is_final=True,
                    )
                    await orchestrator.process_chunk(dummy_chunk, session, ws_send)
                continue

            # Regular chunk
            text = msg.get("text", "")
            if not isinstance(text, str):
                await ws_send("error", {"code": "validation_error",
                                        "message": "text must be a string"})
                continue
            if len(text) > get_settings().max_chunk_length:
                await ws_send("error", {"code": "chunk_too_large",
                                        "message": f"Chunk exceeds {get_settings().max_chunk_length} characters"})
                continue
            if not rate_limiter.allow(
                f"ws-chunk:{session_id}", get_settings().rate_limit_chunks_per_sec, 1.0
            ):
                await ws_send("error", {"code": "rate_limited",
                                        "message": "Too many chunks per second"})
                continue
            chunk_counter += 1
            try:
                chunk = ChunkEvent(
                    session_id=session_id,
                    chunk_id=msg.get("chunk_id", f"c{chunk_counter}"),
                    text=msg.get("text", ""),
                    t_start_s=float(msg.get("t_start_s", time.time() - session.buffer_start_t)),
                    is_final=bool(msg.get("is_final", False)),
                )
            except Exception as e:
                await ws_send("error", {"code": "validation_error", "message": str(e)})
                continue

            turn_record = await orchestrator.process_chunk(chunk, session, ws_send)
            if turn_record:
                await ws_send("turn_record", turn_record.model_dump())

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws_send("error", {"code": "internal_error", "message": str(e)})
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# HTTP one-turn fallback
# ─────────────────────────────────────────────────────────────────────────────

async def run_ask(request: AskRequest, emit=None,
                  identity: str = "anon") -> AskResponse:
    """Run one complete question through the normal pipeline over HTTP.

    The browser uses this only when its WebSocket cannot open.  We collect the
    exact event payloads that would have been pushed over that socket, so the
    frontend can render the same controller/decomposition/cards/answer state
    from one response.  A named session is reset first: /ask is one-turn and
    retry-safe, never a late-detail patch against an unseen prior answer.
    """
    t_start = time.perf_counter()
    session_id = request.session_id or str(uuid.uuid4())

    if request.collection:
        get_registry().select(session_id, request.collection)
    store = get_session_store()
    store.reset(session_id)
    session = store.get_or_create(session_id)
    _bind(session, identity, session_id, request.collection)
    get_controller().reset_session(session_id)
    get_retriever().clear_session_cache(session_id)
    tel = get_telemetry()
    tel.clear_session(session_id)

    events: list[tuple[str, dict[str, Any]]] = []

    async def collect(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))
        if emit is not None:
            await emit(event_type, payload)

    orchestrator = PipelineOrchestrator()
    chunk = ChunkEvent(
        session_id=session_id,
        chunk_id="ask-1",
        text=request.question,
        t_start_s=0.0,
        is_final=True,
    )
    turn_record = await orchestrator.process_chunk(chunk, session, collect)

    # A presentation-only question in a fresh session can be classified
    # NO_RETRIEVAL because there is no prior answer to reformat.  /ask still
    # owes the caller a retrieval-backed answer, so run the same retrieval
    # pipeline directly rather than returning an empty turn.
    if turn_record is None:
        turn_record = await orchestrator._run_retrieval_pipeline(
            chunk=chunk,
            session=session,
            ctrl_trigger=TriggerType.PROVISIONAL,
            t_chunk_received=time.time(),
            ws_send=collect,
        )

    return _build_ask_response(
        session_id=session_id,
        question=request.question,
        events=events,
        turn_record=turn_record,
        t_start=t_start,
    )


def _build_ask_response(
    *,
    session_id: str,
    question: str,
    events: list[tuple[str, dict[str, Any]]],
    turn_record: TurnRecord,
    t_start: float,
    late_detail: Optional[str] = None,
    previous_answer_version: Optional[int] = None,
    transport: str = "http_fallback",
) -> AskResponse:
    """Render collected pipeline events as the HTTP response the UI draws."""
    controller: dict[str, Any] = {}
    sub_queries: list[AskSubQuery] = []
    claims = []
    answer = turn_record.answer
    answer_version = turn_record.answer_version
    citations = turn_record.citations
    uncertainty = turn_record.uncertainty
    answer_diff = turn_record.answer_diff
    is_refinement = False

    for event_type, payload in events:
        if event_type == "controller_decision":
            controller = payload
        elif event_type == "decomposition":
            sub_queries = [
                AskSubQuery(id=str(sq.get("id", "")), text=str(sq.get("text", "")))
                for sq in payload.get("sub_queries", [])
            ]
            is_refinement = bool(payload.get("is_refinement", is_refinement))
        elif event_type == "answer_complete":
            from app.schemas import Claim

            claims = [Claim.model_validate(c) for c in payload.get("claims", [])]
            answer = str(payload.get("answer", answer))
            answer_version = int(payload.get("version", answer_version))
            citations = list(payload.get("citations", citations))
            uncertainty = str(payload.get("uncertainty", uncertainty))
        elif event_type == "answer_diff":
            answer_diff = AnswerDiff.model_validate(payload)

    # Defensive fallback if a future pipeline path returns a turn without the
    # decomposition event: keep the response renderable from TurnRecord.
    if not sub_queries:
        sub_queries = [
            AskSubQuery(id=f"SQ-{i + 1}", text=text)
            for i, text in enumerate(turn_record.sub_queries)
        ]

    return AskResponse(
        session_id=session_id,
        question=question,
        late_detail=late_detail,
        previous_answer_version=previous_answer_version,
        is_refinement=is_refinement,
        transport=transport,
        controller=controller,
        sub_queries=sub_queries,
        claims=claims,
        answer=answer,
        answer_version=answer_version,
        citations=citations,
        uncertainty=uncertainty,
        answer_diff=answer_diff,
        retrieval_events=turn_record.retrieval_events,
        telemetry_events=get_telemetry().get_session_events(session_id),
        end_to_end_ms=turn_record.end_to_end_ms,
        duration_ms=round((time.perf_counter() - t_start) * 1000, 2),
        turn_record=turn_record,
    )



async def run_ask_late(request: AskLateRequest, emit=None,
                       identity: str = "anon") -> AskResponse:
    """Patch an answer with a late detail over HTTP (WebSocket fallback).

    Unlike /ask this does NOT reset the session: the late detail is fed to
    the existing session as one final chunk, exactly like the violet-beam
    chunk on the socket, so the claim graph patches to v2 with a diff.
    If the session has no answer yet, the original ``question`` is run
    first in the same session, then patched — the button never dead-ends.
    """
    t_start = time.perf_counter()
    session_id = request.session_id or str(uuid.uuid4())
    if request.collection:
        get_registry().select(session_id, request.collection)
    store = get_session_store()
    session = store.get_or_create(session_id)
    # Identity/collection change clears the prior answer before any
    # patching: late detail can only patch the caller's own answer on
    # the same collection it was produced from.
    _bind(session, identity, session_id, request.collection)
    orchestrator = PipelineOrchestrator()

    events: list[tuple[str, dict[str, Any]]] = []

    async def collect(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))
        if emit is not None:
            await emit(event_type, payload)

    if session.answer_version == 0:
        if not request.question:
            raise ValueError(
                "No prior answer in this session — stream a question first, "
                "or include the original question with the late detail."
            )
        # Fresh session: build v1 from the original question first.
        get_controller().reset_session(session_id)
        get_retriever().clear_session_cache(session_id)
        get_telemetry().clear_session(session_id)
        q_chunk = ChunkEvent(
            session_id=session_id, chunk_id="ask-late-q",
            text=request.question, t_start_s=0.0, is_final=True,
        )
        q_events: list[tuple[str, dict[str, Any]]] = []

        async def collect_q(event_type: str, payload: dict) -> None:
            q_events.append((event_type, payload))
            if emit is not None:
                await emit(event_type, payload)

        q_record = await orchestrator.process_chunk(q_chunk, session, collect_q)
        if q_record is None:
            await orchestrator._run_retrieval_pipeline(
                chunk=q_chunk, session=session,
                ctrl_trigger=TriggerType.PROVISIONAL,
                t_chunk_received=time.time(), ws_send=collect_q,
            )

    previous_version = session.answer_version
    late_chunk = ChunkEvent(
        session_id=session_id, chunk_id="ask-late-1",
        text=request.late_detail, t_start_s=5.0, is_final=True,
    )
    turn_record = await orchestrator.process_chunk(late_chunk, session, collect)

    # A late detail must patch, not merely reformat/suppress: if the
    # controller suppressed retrieval (version unchanged), run the
    # retrieval pipeline directly on the still-buffered detail.
    if turn_record is None or session.answer_version == previous_version:
        if not session.utterance_buffer:
            session.append_chunk(request.late_detail, 5.0)
        turn_record = await orchestrator._run_retrieval_pipeline(
            chunk=late_chunk, session=session,
            ctrl_trigger=TriggerType.LATE_CONSTRAINT,
            t_chunk_received=time.time(), ws_send=collect,
        )

    return _build_ask_response(
        session_id=session_id,
        question=request.question or "",
        events=events,
        turn_record=turn_record,
        t_start=t_start,
        late_detail=request.late_detail,
        previous_answer_version=previous_version,
    )



# ─────────────────────────────────────────────────────────────────────────────
# Server-Sent Events streaming transport
# ─────────────────────────────────────────────────────────────────────────────
# Resilient live path between WebSocket and one-shot HTTP: plain HTTP GET
# (EventSource in the browser — a different API from fetch/WebSocket, so
# proxies/extensions that kill upgrades or fetch often let it through),
# events pushed progressively as the pipeline produces them.

async def _sse_events(runner, request, identity: str = "anon"):
    """Yield (event_type, payload) progressively while runner executes."""
    queue: asyncio.Queue = asyncio.Queue()

    async def emit(event_type: str, payload: dict) -> None:
        await queue.put((event_type, payload))

    async def work():
        try:
            result = await runner(request, emit=emit, identity=identity)
            result.transport = "sse"
            await queue.put(("ask_complete", result.model_dump(mode="json")))
        except ValueError as e:
            await queue.put(("error", {"code": "validation_error", "message": str(e)}))
        except Exception:  # generic to client; detail stays server-side
            await queue.put(("error", {"code": "internal_error",
                                       "message": "Internal error."}))
        finally:
            await queue.put(None)

    task = asyncio.create_task(work())
    try:
        # Immediate comment/heartbeat frame flushes proxies so the browser
        # sees the stream open before the pipeline finishes.
        yield ("transport", {"transport": "sse", "status": "open"})
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item
    finally:
        if not task.done():
            task.cancel()


def stream_ask(request: AskRequest, identity: str = "anon"):
    return _sse_events(run_ask, request, identity)


def stream_ask_late(request: AskLateRequest, identity: str = "anon"):
    return _sse_events(run_ask_late, request, identity)


# ─────────────────────────────────────────────────────────────────────────────
# Replay runner
# ─────────────────────────────────────────────────────────────────────────────

async def run_replay(request: ReplayRequest,
                     identity: str = "anon") -> ReplayResponse:
    """
    Run a scripted scenario replay.
    Loads chunks from a bundled scenario or inline chunks, plays them at speed.
    Returns the full event log.
    """
    from app.schemas import TelemetryEvent

    t_start = time.perf_counter()
    session_id = request.session_id or str(uuid.uuid4())

    store = get_session_store()
    store.reset(session_id)
    session = store.get_or_create(session_id)
    _bind(session, identity, session_id)
    get_controller().reset_session(session_id)
    get_retriever().clear_session_cache(session_id)

    orchestrator = PipelineOrchestrator()
    tel = get_telemetry()

    # Load scenario chunks
    chunks: list[ChunkEvent] = []
    if request.scenario_name:
        chunks = _load_scenario(request.scenario_name, session_id)
    elif request.chunks:
        chunks = request.chunks

    if not chunks:
        raise ValueError("No chunks provided and scenario not found.")

    # Simulate timing
    t0_stream = chunks[0].t_start_s if chunks else 0.0
    last_turn_record: Optional[TurnRecord] = None

    for chunk in chunks:
        # Simulate real-time delay (scaled by speed multiplier)
        if len(chunks) > 1 and request.speed_multiplier < 100:
            delay = (chunk.t_start_s - t0_stream) / request.speed_multiplier
            if delay > 0:
                await asyncio.sleep(min(delay, 5.0))

        turn_record = await orchestrator.process_chunk(chunk, session)
        if turn_record:
            last_turn_record = turn_record

    # Build final turn record if none produced (e.g., all WAIT)
    if last_turn_record is None:
        if session.utterance_buffer:
            final_chunk = ChunkEvent(
                session_id=session_id,
                chunk_id="replay_final",
                text=" ",
                t_start_s=chunks[-1].t_start_s if chunks else 0.0,
                is_final=True,
            )
            last_turn_record = await orchestrator.process_chunk(final_chunk, session)

    if last_turn_record is None:
        last_turn_record = TurnRecord(
            session_id=session_id,
            answer="No answer generated.",
            uncertainty="Pipeline did not produce a response.",
        )

    telemetry_events = tel.get_session_events(session_id)
    duration_ms = (time.perf_counter() - t_start) * 1000

    return ReplayResponse(
        session_id=session_id,
        turn_record=last_turn_record,
        telemetry_events=telemetry_events,
        duration_ms=round(duration_ms, 2),
    )


def _load_scenario(scenario_name: str, session_id: str) -> list[ChunkEvent]:
    """Load a bundled scenario from bench/scenarios/."""
    scenario_dir = Path("bench/scenarios").resolve()
    # Reject path traversal: scenario names are bare stems only.
    if "/" in scenario_name or "\\" in scenario_name or ".." in scenario_name:
        raise ValueError(f"Invalid scenario name: {scenario_name!r}")
    # Try exact name first, then with .jsonl extension
    candidates = [
        scenario_dir / scenario_name,
        scenario_dir / f"{scenario_name}.jsonl",
        scenario_dir / f"{scenario_name}.json",
    ]
    for path in candidates:
        if path.exists() and path.resolve().parent == scenario_dir:
            chunks: list[ChunkEvent] = []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    try:
                        data = json.loads(line)
                        chunks.append(ChunkEvent(
                            session_id=session_id,
                            chunk_id=data.get("chunk_id", f"c{len(chunks)+1}"),
                            text=data.get("text", ""),
                            t_start_s=float(data.get("t_start_s", 0.0)),
                            is_final=bool(data.get("is_final", False)),
                        ))
                    except Exception as e:
                        print(f"[Replay] Warning: skipped line in {path}: {e}")
            return chunks
    raise FileNotFoundError(f"Scenario '{scenario_name}' not found in {scenario_dir}")

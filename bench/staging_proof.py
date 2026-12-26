"""Local staging proof against real Postgres+pgvector and Redis.

Requires: DATABASE_URL + REDIS_URL pointing at real services, and
requirements-prod installed (psycopg, redis) plus an embedding model
(sentence-transformers) for the dense leg.

What it proves, with printed numbers:
1. Demo corpus ingested into pgvector; dense kNN + FTS return the
   expected documents; collection filtering isolates collections.
2. Re-ingest delete-stale: a removed document stops being searchable.
3. Scale: N generated chunks (default 50000, labelled generated data)
   in pgvector; query latency p50/p95 for dense kNN and FTS.
4. Redis: two independent limiter/store objects sharing one Redis
   enforce one shared rate limit and share session uploads.

Run:
  DATABASE_URL=postgresql://postgres:prism@127.0.0.1:5432/prism \
  REDIS_URL=redis://127.0.0.1:6379/0 \
  python bench/staging_proof.py [--chunks 50000] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _pct(samples, p):
    s = sorted(samples)
    return s[min(len(s) - 1, int(p * len(s)))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=50000)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    if not os.environ.get("DATABASE_URL"):
        print("DATABASE_URL not set"); return 1
    out: dict = {}

    from app.retrieval.pgvector import PgVectorStore, ingest_to_db
    from app.retrieval.dense import get_embedder
    store = PgVectorStore(os.environ["DATABASE_URL"])
    store.init_schema()
    embedder = get_embedder()

    # 1. Demo corpus -> pgvector, dense + FTS + collection isolation
    docs = []
    for name in ("knowledge_base.json", "demo_corpus.json"):
        docs += json.loads(Path("data/corpus", name).read_text())
    t0 = time.perf_counter()
    n = ingest_to_db(docs, collection="default", store=store, embedder=embedder)
    out["demo_ingest"] = {"docs": len(docs), "chunks": n,
                          "seconds": round(time.perf_counter() - t0, 2)}
    print("demo ingest:", out["demo_ingest"], "count:", store.count("default"))

    checks = []
    for q, expected in [("earned leave carry forward cap", "KB_HR_001"),
                        ("salary credited payslip access", "KB_HR_005"),
                        ("VPN access troubleshooting", None)]:
        vec = embedder.embed_query(q)
        dense = [r.chunk.doc_id for r in store.query(vec, top_k=5, collection="default")]
        fts = [r.chunk.doc_id for r in store.query_text(q, top_k=5, collection="default")]
        checks.append({"q": q, "expected": expected, "dense_top5": dense, "fts_top5": fts})
        print(q, "| dense:", dense, "| fts:", fts)
    out["demo_checks"] = checks

    # Collection isolation: same query in an empty collection finds nothing.
    iso = store.query_text("earned leave", top_k=5, collection="no-such-collection")
    out["collection_isolation_empty_hits"] = len(iso)
    print("isolation (empty collection hits):", len(iso))

    # 2. Delete-stale on re-ingest (small throwaway collection)
    probe = [{"doc_id": "Probe_A", "title": "Zebra Quota Policy",
              "sections": [{"id": "§1", "heading": "Rule",
                            "body": "The zebra quota is forty two units per quarter."}]},
             {"doc_id": "Probe_B", "title": "Yak Permit Policy",
              "sections": [{"id": "§1", "heading": "Rule",
                            "body": "The yak permit renews every spring season."}]}]
    ingest_to_db(probe, collection="probe", store=store, embedder=embedder)
    before = [r.chunk.doc_id for r in store.query_text("zebra quota", collection="probe")]
    ingest_to_db(probe[1:], collection="probe", store=store, embedder=embedder)
    after = [r.chunk.doc_id for r in store.query_text("zebra quota", collection="probe")]
    out["delete_stale"] = {"before": before, "after_reingest_without_doc": after,
                           "probe_count": store.count("probe")}
    print("delete-stale:", out["delete_stale"])
    store.delete_collection("probe")

    # 3. Scale: generated chunks (labelled generated, not real documents)
    topics = ["leave policy", "travel booking", "invoice payment",
              "password reset", "insurance claim", "laptop refresh",
              "workshop venue", "tax deduction", "vpn access", "appraisal cycle"]
    gen_docs = []
    per_doc = 10
    for i in range(args.chunks // per_doc):
        topic = topics[i % len(topics)]
        gen_docs.append({
            "doc_id": f"GEN_{i:05d}", "title": f"Generated {topic} note {i}",
            "sections": [{"id": f"§{j+1}", "heading": f"{topic} part {j+1}",
                          "body": (f"Generated load-test text about {topic}. "
                                   f"Reference number {i}-{j}. The rule mentions "
                                   f"approval, timeline, owner and exception handling "
                                   f"for {topic} in department {i % 37}.")}
                         for j in range(per_doc)]})
    t0 = time.perf_counter()
    gn = ingest_to_db(gen_docs, collection="loadtest", store=store, embedder=embedder)
    ingest_s = time.perf_counter() - t0
    out["scale"] = {"generated_chunks": gn, "ingest_seconds": round(ingest_s, 1),
                    "chunks_per_second": round(gn / ingest_s, 1)}
    print("scale ingest:", out["scale"], "count:", store.count("loadtest"))

    queries = [f"{t} approval timeline" for t in topics]
    dense_ms, fts_ms = [], []
    for _ in range(5):
        for q in queries:
            vec = embedder.embed_query(q)
            t0 = time.perf_counter(); store.query(vec, top_k=20, collection="loadtest")
            dense_ms.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter(); store.query_text(q, top_k=20, collection="loadtest")
            fts_ms.append((time.perf_counter() - t0) * 1000)
    out["scale"]["dense_knn_ms"] = {"p50": round(statistics.median(dense_ms), 2),
                                    "p95": round(_pct(dense_ms, 0.95), 2), "n": len(dense_ms)}
    out["scale"]["fts_ms"] = {"p50": round(statistics.median(fts_ms), 2),
                              "p95": round(_pct(fts_ms, 0.95), 2), "n": len(fts_ms)}
    print("dense kNN ms:", out["scale"]["dense_knn_ms"], "FTS ms:", out["scale"]["fts_ms"])

    # 4. Redis shared state across two independent objects (= two replicas)
    if os.environ.get("REDIS_URL"):
        from app.shared_state import make_rate_limiter, make_session_upload_store
        a = make_rate_limiter(); b = make_rate_limiter()
        key = f"proof-{int(time.time())}"
        results = [a.allow(key, 3, 60), b.allow(key, 3, 60),
                   a.allow(key, 3, 60), b.allow(key, 3, 60)]
        out["redis_rate_limit"] = {"limiter_a": a.name, "limiter_b": b.name,
                                   "allow_sequence_limit_3": results}
        print("redis rate limit (limit 3, alternating replicas):", results)
        sa = make_session_upload_store(); sb = make_session_upload_store()
        doc = [{"doc_id": "Shared_1", "title": "Shared upload",
                "sections": [{"id": "§1", "heading": "Rule", "body": "shared body"}]}]
        sa.save("proof-session", doc)
        got = sb.load("proof-session")
        out["redis_session_upload"] = {"store_a": sa.name, "store_b": sb.name,
                                       "visible_on_other_replica": got == doc}
        print("redis session upload visible on other replica:", got == doc)
    else:
        print("REDIS_URL not set; redis proof skipped")

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("wrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

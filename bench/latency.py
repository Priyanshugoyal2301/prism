"""Latency benchmark at production corpus size.

Measures index build time, BM25 query latency, and hybrid (BM25+dense
fallback) retrieval latency over a fixed query set, rules-only mode.
Run: python bench/latency.py [--rounds 50]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval.fusion import HybridRetriever  # noqa: E402
from app.retrieval.index import IndexManager  # noqa: E402

QUERIES = [
    "workshop in Pune cancellation policy catering options",
    "reimbursement policy for business travel",
    "international travel booking made after travel",
    "how many casual leaves can I carry forward",
    "VPN not connecting remote access troubleshooting",
    "laptop replacement cycle and hardware request",
    "vendor invoice payment timeline TDS deduction",
    "API rate limits and SSO configuration",
    "on-call rotation escalation and incident SLA",
    "health insurance claim cashless hospital",
    "password reset and multi factor authentication",
    "performance review calibration rating cycle",
]


def _stats(samples_ms: list[float]) -> str:
    s = sorted(samples_ms)
    p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
    return (f"p50 {statistics.median(s):.2f} ms · p95 {p95:.2f} ms · "
            f"max {s[-1]:.2f} ms · n={len(s)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=50)
    args = ap.parse_args()

    mgr = IndexManager()
    t0 = time.perf_counter()
    mgr.build("data/corpus")
    build_s = time.perf_counter() - t0
    print(f"corpus: {len(mgr.chunks)} chunks · index build {build_s:.2f}s "
          f"(dense available: {getattr(mgr.dense, 'available', 'n/a')})")

    # Warm-up
    for q in QUERIES:
        mgr.bm25.query(q, top_k=20)

    bm25_ms: list[float] = []
    for _ in range(args.rounds):
        for q in QUERIES:
            t0 = time.perf_counter()
            mgr.bm25.query(q, top_k=20)
            bm25_ms.append((time.perf_counter() - t0) * 1000)
    print(f"BM25 query:   {_stats(bm25_ms)}")

    retriever = HybridRetriever()
    hybrid_ms: list[float] = []
    for r in range(args.rounds):
        for i, q in enumerate(QUERIES):
            t0 = time.perf_counter()
            # Unique session per round defeats the provisional cache.
            retriever.query(f"bench-{r}", f"sq-{i}", q, mgr.bm25, mgr.dense)
            hybrid_ms.append((time.perf_counter() - t0) * 1000)
    print(f"Hybrid query: {_stats(hybrid_ms)} (cache-cold)")


if __name__ == "__main__":
    main()

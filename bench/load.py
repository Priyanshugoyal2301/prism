"""bench/load.py — HTTP load test for /ask (in-memory or deployed).

Usage:
  python bench/load.py --url http://localhost:8000 --requests 200 --concurrency 20
  python bench/load.py --in-process --requests 100   # no server needed

Reports throughput, p50/p95/p99 latency, error rate. Uses httpx when
available, else stdlib urllib (in-process uses FastAPI TestClient).
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import time
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

QUESTIONS = [
    "I need to plan a customer workshop in Pune for 30 people, and I need the cancellation policy and the catering options.",
    "What is the reimbursement policy for international travel?",
    "What is the leave policy for new joiners?",
    "How do I reset my VPN password?",
]


def _summarise(latencies: list[float], errors: int, elapsed: float) -> dict:
    lat = sorted(latencies)
    def pct(p: float) -> float:
        return lat[min(len(lat) - 1, int(p * len(lat)))] if lat else 0.0
    return {
        "requests": len(latencies) + errors,
        "errors": errors,
        "elapsed_s": round(elapsed, 2),
        "throughput_rps": round(len(latencies) / elapsed, 1) if elapsed else 0,
        "p50_ms": round(pct(0.50), 1),
        "p95_ms": round(pct(0.95), 1),
        "p99_ms": round(pct(0.99), 1),
        "mean_ms": round(statistics.mean(lat), 1) if lat else 0,
    }


async def _run_http(url: str, n: int, concurrency: int, token: str) -> dict:
    import httpx
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors = 0
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    async with httpx.AsyncClient(base_url=url, timeout=60, headers=headers) as client:
        async def one(i: int) -> None:
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await client.post("/ask", json={
                        "question": QUESTIONS[i % len(QUESTIONS)],
                        "session_id": str(uuid.uuid4())})
                    if r.status_code != 200:
                        errors += 1
                        return
                    latencies.append((time.perf_counter() - t0) * 1000)
                except Exception:
                    errors += 1
        t0 = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(n)))
        return _summarise(latencies, errors, time.perf_counter() - t0)


def _run_in_process(n: int) -> dict:
    from fastapi.testclient import TestClient
    from app.main import create_app
    latencies, errors = [], 0
    with TestClient(create_app()) as client:
        t0 = time.perf_counter()
        for i in range(n):
            start = time.perf_counter()
            r = client.post("/ask", json={
                "question": QUESTIONS[i % len(QUESTIONS)],
                "session_id": str(uuid.uuid4())})
            if r.status_code != 200:
                errors += 1
            else:
                latencies.append((time.perf_counter() - start) * 1000)
        return _summarise(latencies, errors, time.perf_counter() - t0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--token", default="")
    ap.add_argument("--in-process", action="store_true")
    args = ap.parse_args()
    if args.in_process:
        result = _run_in_process(args.requests)
    else:
        result = asyncio.run(_run_http(args.url, args.requests,
                                       args.concurrency, args.token))
    for k, v in result.items():
        print(f"{k}: {v}")
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

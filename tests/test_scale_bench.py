"""Smoke tests for bench/scale.py helpers.

Fast and small on purpose: the full 5k/25k/100k run is a manual
benchmark (python bench/scale.py), not a unit test. These tests pin the
generator's determinism/count and the percentile helper only.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench.scale import (  # noqa: E402
    generate_chunks,
    generate_queries,
    latency_stats,
    percentile,
)


def test_generator_produces_requested_count():
    assert len(generate_chunks(37)) == 37
    assert generate_chunks(0) == []


def test_generator_is_deterministic():
    a = generate_chunks(50, seed=123)
    b = generate_chunks(50, seed=123)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert [c.text for c in a] == [c.text for c in b]
    # Smaller n is a prefix of larger n (same seed).
    assert [c.text for c in generate_chunks(10, seed=123)] == [c.text for c in a[:10]]


def test_generator_chunks_are_realistic_and_varied():
    chunks = generate_chunks(120)
    # Section-sized bodies, not one-liners.
    assert all(60 <= c.token_count <= 260 for c in chunks)
    # Varied vocabulary across domains, not degenerate repeats.
    vocab = {w for c in chunks for w in c.text.lower().split()}
    assert len(vocab) > 400
    assert len({c.metadata["domain"] for c in chunks}) >= 8
    assert all(c.metadata["title"] and c.metadata["heading"] for c in chunks)


def test_queries_are_varied_and_deterministic():
    q1 = generate_queries(120)
    q2 = generate_queries(120)
    assert q1 == q2
    assert len(q1) == 120
    assert len(set(q1)) == 120


def test_percentile_helper():
    samples = [float(i) for i in range(1, 101)]  # 1..100
    assert percentile(samples, 50) == 50.5
    assert abs(percentile(samples, 95) - 95.05) < 1e-9
    assert abs(percentile(samples, 99) - 99.01) < 1e-9
    assert percentile([7.0], 99) == 7.0
    # Order of input must not matter.
    assert percentile(list(reversed(samples)), 50) == 50.5


def test_latency_stats_shape():
    stats = latency_stats([1.0, 2.0, 3.0, 4.0])
    assert stats["samples"] == 4
    assert stats["max_ms"] == 4.0
    assert stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"] <= stats["max_ms"]

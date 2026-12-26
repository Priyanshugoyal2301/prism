# Answer-quality benchmark

Measured with `python bench/quality.py --json bench/quality_results.json`
(rules-only mode, no LLM key, BM25 leg, bundled demo corpus:
216 documents / 642 chunks).

## Golden set

36 hand-written questions, each with the document that should answer
it (two VPN questions accept either of the corpus's two VPN documents).
Questions cover HR, IT, finance and workshop topics, including
paraphrases ("VPN not connecting, how to fix remote access?").

## Results (2026-12-26, local)

| Metric | Value |
|---|---|
| Recall@1 | 0.972 (35/36) |
| Recall@5 | 1.000 (36/36) |
| Citation correctness (`/ask` cites expected doc) | 1.000 (36/36) |
| Questions answered | 36/36 |
| Claims with verified citation support ≥ 0.35 | 49/49 |

## Honest limits

- Demo corpus only; questions were written by the project author
  against known document titles, so this measures retrieval +
  citation plumbing, not quality on unseen real-world corpora.
- BM25 leg measured; dense (BGE) numbers need the embedding model
  installed and are reported separately when run.
- "Support" is the verifier's lexical grounding check (word/bigram
  overlap + number/negation guards), not human judgement.

## HTTP load (same machine, BM25-only, rate limit raised for the test)

4 vCPU / 8 GB VM, single uvicorn worker, demo corpus, `/ask`:

| Concurrency | Requests | Errors | Throughput | p50 | p95 |
|---|---|---|---|---|---|
| 1 | 20 | 0 | 276 req/s | 3.4 ms | 5.8 ms |
| 10 | 100 | 0 | 299 req/s | 29.6 ms | 72.0 ms |
| 25 | 250 | 0 | 293 req/s | 83.9 ms | 89.4 ms |
| 50 | 500 | 0 | 288 req/s | 164.3 ms | 217.3 ms |

This load test found and fixed a real bug: at the 100-session cap,
new sessions failed with HTTP 500; the store now evicts the
least-recently-active session (persisted first) instead.

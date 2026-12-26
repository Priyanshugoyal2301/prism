"""Answer-quality benchmark over the bundled demo corpus.

Golden set: 36 hand-written questions, each with the document that
should answer it. Measures, in rules-only mode (no LLM key):

- Recall@5 / Recall@1: expected doc in the top-5 / top-1 BM25 chunks
- Citation correctness: /ask answer cites the expected doc
- Answer support: share of claims whose citations are verified with
  support_score >= 0.35 (the verifier's own lexical threshold)

Run: python bench/quality.py [--json bench/quality_results.json]
Honest limits: demo corpus only (216 docs), questions written by the
project author against known titles, BM25 leg only unless dense is
installed. This measures retrieval+citation plumbing, not real-world
answer quality on unseen corpora.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

GOLDEN = [
    ("How many earned leaves are credited each month and what is the carry-forward cap?", "KB_HR_001"),
    ("What are the casual leave and sick leave rules?", "KB_HR_002"),
    ("How much maternity and paternity leave do employees get?", "KB_HR_003"),
    ("How many days of bereavement leave are allowed?", "KB_HR_004"),
    ("When is salary credited and how do I access my payslip?", "KB_HR_005"),
    ("How do provident fund contributions and UAN work?", "KB_HR_006"),
    ("Who is eligible for ESI coverage?", "KB_HR_007"),
    ("When am I eligible for gratuity and how is it calculated?", "KB_HR_008"),
    ("How does the annual appraisal cycle and ratings work?", "KB_HR_009"),
    ("What is a performance improvement plan?", "KB_HR_011"),
    ("What is the POSH policy and internal committee process?", "KB_HR_012"),
    ("How does the employee referral bonus scheme work?", "KB_HR_013"),
    ("What is the notice period and exit formalities?", "KB_HR_015"),
    ("What are the full and final settlement timelines?", "KB_HR_016"),
    ("How long is the probation period before confirmation?", "KB_HR_017"),
    ("What is the work from home and hybrid attendance policy?", "KB_HR_018"),
    ("What is the learning and development budget?", "KB_HR_020"),
    ("What does group health insurance cover for dependants?", "KB_HR_021"),
    ("How do I set up VPN access and troubleshoot it?", ["KB_IT_001", "Doc_14"]),  # two VPN docs in corpus
    ("What is the laptop refresh and replacement cycle?", "KB_IT_002"),
    ("What is the password policy and account lockout rule?", "KB_IT_003"),
    ("How do I request software and licence approval?", "KB_IT_004"),
    ("What are the IT incident priorities and SLA matrix?", "KB_IT_005"),
    ("How do I enrol in multi-factor authentication?", "KB_IT_007"),
    ("What is the office Wi-Fi and guest network access?", "KB_IT_008"),
    ("How does data backup and file recovery work?", "KB_IT_014"),
    ("What are the helpdesk hours and escalation path?", "KB_IT_020"),
    ("What are the vendor invoice submission requirements?", "KB_FIN_001"),
    ("What is the vendor payment cycle and terms?", "KB_FIN_002"),
    ("How do purchase orders and three-way match work?", "KB_FIN_003"),
    ("What are the TDS deduction rates and certificates?", "KB_FIN_005"),
    ("How does GST input credit reconciliation work?", "KB_FIN_006"),
    ("Where can customer workshops be booked in Pune and how many people fit?", "Doc_01"),
    ("How many earned leaves carry forward?", "KB_HR_001"),
    ("VPN not connecting, how to fix remote access?", ["KB_IT_001", "Doc_14"]),
    ("When will my full and final settlement be paid after exit?", "KB_HR_016"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    from app.retrieval.index import IndexManager
    mgr = IndexManager()
    mgr.build("data/corpus")
    print(f"corpus chunks: {len(mgr.chunks)} dense_available="
          f"{getattr(mgr.dense, 'available', 'n/a')}")

    rows, r1, r5 = [], 0, 0
    for q, expected in GOLDEN:
        expected = [expected] if isinstance(expected, str) else expected
        hits = mgr.bm25.query(q, top_k=5)
        docs = [h.chunk.doc_id for h in hits]
        hit1 = bool(docs and docs[0] in expected)
        hit5 = any(d in docs for d in expected)
        r1 += hit1; r5 += hit5
        rows.append({"q": q, "expected": expected, "top5": docs,
                     "recall_at_1": hit1, "recall_at_5": hit5})

    # Citation correctness + support via the real /ask pipeline.
    from fastapi.testclient import TestClient
    from app.main import create_app
    cite_ok = claims_total = claims_supported = answered = 0
    with TestClient(create_app()) as client:
        for row in rows:
            resp = client.post("/ask", json={"question": row["q"],
                                             "session_id": str(uuid.uuid4())})
            body = resp.json()
            cited = {c["doc_id"] for cl in body.get("claims", [])
                     for c in cl.get("citations", [])}
            row["cited_docs"] = sorted(cited)
            row["citation_correct"] = any(e in cited for e in row["expected"])
            cite_ok += row["citation_correct"]
            answered += bool(body.get("answer"))
            for cl in body.get("claims", []):
                claims_total += 1
                if any(c.get("verified") and c.get("support_score", 0) >= 0.35
                       for c in cl.get("citations", [])):
                    claims_supported += 1

    n = len(GOLDEN)
    summary = {
        "questions": n, "chunks": len(mgr.chunks),
        "recall_at_1": round(r1 / n, 4), "recall_at_5": round(r5 / n, 4),
        "citation_correct": round(cite_ok / n, 4),
        "answered": answered,
        "claims_total": claims_total,
        "claims_supported_share": round(claims_supported / claims_total, 4)
        if claims_total else None,
        "mode": "rules-only, BM25 leg (dense only if installed)",
    }
    print(json.dumps(summary, indent=2))
    for row in rows:
        if not row["recall_at_5"] or not row["citation_correct"]:
            print("MISS:", row["expected"], "|", row["q"][:70],
                  "| top5:", row["top5"], "| cited:", row.get("cited_docs"))
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
        print("wrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

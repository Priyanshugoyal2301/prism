"""BM25 scale benchmark: index build + query latency at 5k/25k/100k chunks.

Generates a deterministic synthetic corpus (seeded; templated documents
across a dozen domains with varied vocabulary, entities, thresholds and a
long tail of rare codenames, so BM25 postings are not degenerate), builds
the real ``app.retrieval.bm25.BM25Index`` at each requested size, and
measures:

- index build time (tokenisation + BM25Okapi construction) and chunks/sec
- warm query latency p50/p95/p99 over >= 100 varied queries, top_k=20
- peak memory: process peak RSS (resource.getrusage ru_maxrss) and
  tracemalloc peak for corpus + index allocations

Each size runs in a fresh subprocess so peak-RSS figures are per-size,
not a running maximum across sizes.

Usage:
    python -m bench.scale                 # 5000 25000 100000
    python bench/scale.py 5000 25000      # explicit sizes
    python bench/scale.py --queries 150 --rounds 3 --out bench/scale_results.json

Writes a JSON results file and prints a table. BM25-only, single process;
synthetic corpus -- see docs/scaling.md for caveats.
"""

from __future__ import annotations

import argparse
import json
import random
import resource
import subprocess
import sys
import time
import tracemalloc
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval.bm25 import BM25Index  # noqa: E402
from app.schemas import Chunk  # noqa: E402

SEED = 20261226
DEFAULT_SIZES = [5000, 25000, 100000]
DEFAULT_OUT = Path(__file__).resolve().parent / "scale_results.json"

# ---------------------------------------------------------------------------
# Synthetic corpus vocabulary. Each domain has its own topic terms (the
# discriminative vocabulary BM25 ranks on), actors, tools and places.
# Shared pools add the generic glue words real corpora have. A syllable
# combinator produces thousands of rare codenames for a long-tail term
# distribution instead of every term appearing in every chunk.
# ---------------------------------------------------------------------------

DOMAINS: dict[str, dict] = {
    "human resources": {
        "terms": "leave accrual carryforward probation appraisal payroll payslip gratuity pension provident fund insurance dependants referral onboarding notice period grievance maternity paternity bereavement overtime allowance vesting relocation probation confirmation appraisal rating calibration promotion increment bonus retention attrition headcount roster shift".split(),
        "actors": ["people operations", "the HR business partner", "total rewards", "the payroll team"],
        "tools": ["PeopleHub", "the HRMS portal", "the employee app"],
    },
    "information technology": {
        "terms": "vpn laptop password lockout licence incident priority mailbox quota authentication wifi printer endpoint patching antivirus backup recovery asset inventory helpdesk escalation browser extension cloud storage workstation deprovisioning provisioning firmware driver peripheral docking monitor keyboard".split(),
        "actors": ["the service desk", "workplace technology", "IT operations", "the infrastructure team"],
        "tools": ["ServiceDesk", "the IT portal", "the device console"],
    },
    "finance": {
        "terms": "invoice vendor payment purchase order budget forecast taxation deduction gst credit procurement petty cash corporate card capital expenditure audit treasury depreciation billing provisioning ledger reconciliation journal accrual payable receivable invoicing remittance withholding dividend amortization".split(),
        "actors": ["finance operations", "accounts payable", "the controllership team", "FP&A"],
        "tools": ["the FinOps portal", "the ERP module", "the procure-to-pay system"],
    },
    "travel services": {
        "terms": "visa passport forex cab hotel per-diem insurance luggage roaming itinerary approval departure arrival boarding layover baggage upgrade lounge shuttle mileage toll flight rail conference venue accommodation cancellation rescheduling".split(),
        "actors": ["travel services", "the travel desk", "workplace services"],
        "tools": ["the travel portal", "TripDesk", "the employee services app"],
    },
    "product support": {
        "terms": "api rate limit quota sso saml oidc export webhook retry permission audit log retention backup disaster recovery browser integration sandbox migration notification accessibility deprecation analytics trial upgrade attachment scanning freshness uptime sla credits".split(),
        "actors": ["customer support", "the platform team", "product operations"],
        "tools": ["the admin console", "the developer portal", "the support centre"],
    },
    "facilities": {
        "terms": "meeting room reservation desk hot-desking visitor pass cafeteria parking charging housekeeping temperature courier mailroom relocation fire drill evacuation first aid ergonomic pantry recycling maintenance shutdown signage recreation locker ventilation plumbing elevator".split(),
        "actors": ["facilities", "workplace experience", "the admin team"],
        "tools": ["the workplace app", "FacilitiesDesk", "the building portal"],
    },
    "information security": {
        "terms": "classification phishing clean desk vendor assessment incident breach coding penetration retention deletion privileged encryption training acceptable use tailgating secrets vault logging siem licence cctv malware ransomware vulnerability patching firewall intrusion forensics".split(),
        "actors": ["information security", "the security operations team", "GRC", "the CISO office"],
        "tools": ["the security portal", "the GRC register", "the identity console"],
    },
    "engineering": {
        "terms": "code review on-call release branching sprint estimation postmortem feature flag migration versioning coverage architecture debt pairing documentation performance budget dependency staging error budget load testing ladder promotion hackathon meeting hygiene refactoring deployment rollback canary observability tracing".split(),
        "actors": ["engineering operations", "the platform team", "developer experience"],
        "tools": ["the engineering handbook", "the service catalogue", "the internal wiki"],
    },
    "sales": {
        "terms": "lead qualification scoring discovery discount proof concept renewal health churn business review escalation training survey expansion cross-sell compensation quota partner referral pipeline forecast battlecard pricing packaging redline contract negotiation territory account".split(),
        "actors": ["revenue operations", "sales enablement", "the deal desk"],
        "tools": ["the CRM", "the playbook hub", "the revenue dashboard"],
    },
    "logistics": {
        "terms": "warehouse shipment consignment freight customs tariff container pallet forklift dispatch route fleet driver fuel tollway depot inventory stocktake shrinkage packaging labelling barcode tracking delivery returns reverse hub spoke crossdock coldchain".split(),
        "actors": ["the logistics team", "warehouse operations", "fleet management"],
        "tools": ["the warehouse system", "the dispatch board", "the tracking portal"],
    },
    "healthcare operations": {
        "terms": "patient appointment triage referral discharge prescription dosage pharmacy laboratory radiology ward bed occupancy nursing roster sterilisation infection protocol consent records billing insurer claim preauthorisation ambulance emergency outpatient inpatient clinic".split(),
        "actors": ["clinical operations", "the nursing office", "medical records"],
        "tools": ["the hospital system", "the appointment desk", "the pharmacy module"],
    },
    "manufacturing": {
        "terms": "assembly line tolerance calibration machining welding casting forging extrusion moulding quality inspection defect scrap rework throughput downtime maintenance spare parts bill materials work order batch traceability safety guarding lockout tagout".split(),
        "actors": ["plant operations", "quality assurance", "maintenance engineering"],
        "tools": ["the MES console", "the maintenance log", "the quality dashboard"],
    },
}

GENERIC = (
    "policy process procedure guideline review approval request form document "
    "record update change effective date owner team manager department "
    "quarter monthly annual weekly deadline timeline exception escalation "
    "notification confirmation checklist standard practice requirement "
    "compliance audit evidence sample threshold limit maximum minimum "
    "eligible criteria condition applies cases where note section appendix"
).split()

PLACES = (
    "Bengaluru Hyderabad Chennai Pune Mumbai Delhi Gurugram Noida Kolkata "
    "Ahmedabad Jaipur Kochi Coimbatore Indore Lucknow Nagpur Surat Vadodara "
    "Mysuru Thiruvananthapuram"
).split()

# Syllables for rare codenames (project / module / vendor names): the long
# tail. 24 x 24 x 16 = 9216 combinations, each appearing in few chunks.
_CODENAME_A = "ka ve lo mi ra ta se ni po du ha ri ko me sa ti vu ne ba jo fe gu wa ze".split()
_CODENAME_B = "ran dil mor sen vik tal nor pesh gar lum fen dor sil mar kel tun vas ril pon dar mir sol van tek".split()
_CODENAME_C = "a i o u ex ix or ar en il um ek av ot ys ir".split()


def _codename(rng: random.Random) -> str:
    return rng.choice(_CODENAME_A) + rng.choice(_CODENAME_B) + rng.choice(_CODENAME_C)


def _weighted_terms(rng: random.Random, terms: list[str], k: int) -> list[str]:
    """Sample k terms with Zipf-like weights so a few terms are common in a
    domain and most are comparatively rare, as in real corpora."""
    weights = [1.0 / (i + 2) for i in range(len(terms))]
    return rng.choices(terms, weights=weights, k=k)


def _sentence(rng: random.Random, domain: str, cfg: dict) -> str:
    terms = _weighted_terms(rng, cfg["terms"], rng.randint(2, 4))
    actor = rng.choice(cfg["actors"])
    tool = rng.choice(cfg["tools"])
    generic = " ".join(rng.choices(GENERIC, k=rng.randint(3, 6)))
    days = rng.choice([1, 2, 3, 5, 7, 10, 14, 15, 30, 45, 60, 90])
    pct = rng.choice([2, 5, 10, 12, 15, 20, 25, 30, 50, 80, 90])
    amount = rng.choice([500, 1000, 2500, 5000, 10000, 25000, 50000, 100000])
    place = rng.choice(PLACES)
    code = _codename(rng)
    templates = [
        f"The {terms[0]} and {terms[1]} rules are owned by {actor}, with {generic} recorded in {tool} within {days} working days.",
        f"Requests involving {terms[0]} above Rs {amount} need approval from {actor} before the {terms[1]} step can proceed.",
        f"In {place}, {terms[0]} is reviewed every quarter; {generic} and the {terms[1]} threshold of {pct} percent both apply.",
        f"Where {terms[0]} interacts with {terms[1]}, {actor} publishes the {generic} in {tool} and notifies affected teams.",
        f"The {code} programme tracks {terms[0]} separately, because {terms[1]} exceptions there follow a {days}-day escalation path.",
        f"Employees unsure about {terms[0]} should check {tool} first; {generic} decides most {terms[1]} cases without escalation.",
        f"A {pct} percent variance in {terms[0]} triggers a review by {actor}, covering {terms[1]} and the related {generic}.",
        f"For {domain}, {terms[0]} and {terms[1]} are audited together, with evidence retained in {tool} for {days} days.",
    ]
    return rng.choice(templates)


def generate_chunks(n: int, seed: int = SEED) -> list[Chunk]:
    """Deterministically generate exactly n synthetic chunks.

    Chunk text is 6-10 templated sentences (~110-170 words), in line with
    the section-sized chunks the real chunker produces. Same seed and n
    always produce identical chunks; smaller n is a prefix of larger n.
    """
    rng = random.Random(seed)
    domain_names = sorted(DOMAINS)
    chunks: list[Chunk] = []
    for i in range(n):
        domain = domain_names[i % len(domain_names)] if rng.random() < 0.7 else rng.choice(domain_names)
        cfg = DOMAINS[domain]
        focus = " ".join(_weighted_terms(rng, cfg["terms"], 2))
        title = f"{domain.title()}: {focus.title()} Guide {i // len(domain_names) + 1}"
        heading = f"{focus.title()} rules and thresholds"
        body = " ".join(_sentence(rng, domain, cfg) for _ in range(rng.randint(6, 10)))
        doc_id = f"ScaleDoc_{i:06d}"
        chunks.append(Chunk(
            chunk_id=f"{doc_id} §1",
            doc_id=doc_id,
            section="§1",
            text=body,
            token_count=len(body.split()),
            metadata={"title": title, "heading": heading, "domain": domain},
        ))
    return chunks


def generate_queries(count: int = 120, seed: int = SEED) -> list[str]:
    """Deterministic varied queries drawn from the corpus vocabulary:
    domain term pairs/triples in question and keyword shapes."""
    rng = random.Random(seed + 1)
    domain_names = sorted(DOMAINS)
    queries: list[str] = []
    seen: set[str] = set()
    while len(queries) < count:
        domain = rng.choice(domain_names)
        terms = _weighted_terms(rng, DOMAINS[domain]["terms"], rng.randint(2, 4))
        shape = rng.randint(0, 3)
        if shape == 0:
            q = f"what are the {' and '.join(terms[:2])} rules and thresholds"
        elif shape == 1:
            q = f"{' '.join(terms)} approval process"
        elif shape == 2:
            q = f"how does {terms[0]} interact with {terms[1]} in {domain}"
        else:
            q = f"{terms[0]} {terms[1]} deadline escalation {rng.choice(PLACES)}"
        if q not in seen:
            seen.add(q)
            queries.append(q)
    return queries


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------

def percentile(samples: list[float], q: float) -> float:
    """q-th percentile (0-100) by linear interpolation between closest ranks."""
    if not samples:
        raise ValueError("percentile of empty sample set")
    s = sorted(samples)
    if len(s) == 1:
        return s[0]
    rank = (q / 100.0) * (len(s) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (rank - lo)


def latency_stats(samples_ms: list[float]) -> dict:
    return {
        "p50_ms": round(percentile(samples_ms, 50), 3),
        "p95_ms": round(percentile(samples_ms, 95), 3),
        "p99_ms": round(percentile(samples_ms, 99), 3),
        "mean_ms": round(sum(samples_ms) / len(samples_ms), 3),
        "max_ms": round(max(samples_ms), 3),
        "samples": len(samples_ms),
    }


def measure_size(n: int, queries: list[str], rounds: int = 3, top_k: int = 20) -> dict:
    """Generate n chunks, build the real BM25Index, time warm queries.

    Memory: tracemalloc peak from before corpus generation through the
    query rounds (corpus + index Python allocations), plus the process
    peak RSS (ru_maxrss, KiB on Linux) at the end. Run in a fresh
    process per size for the RSS figure to be per-size.
    """
    tracemalloc.start()
    t0 = time.perf_counter()
    chunks = generate_chunks(n)
    gen_s = time.perf_counter() - t0

    index = BM25Index()
    t0 = time.perf_counter()
    index.build(chunks)
    build_s = time.perf_counter() - t0

    # Warm-up: one full pass so caches / numpy paths are hot.
    for q in queries:
        index.query(q, top_k=top_k)

    samples_ms: list[float] = []
    hits = 0
    for _ in range(rounds):
        for q in queries:
            t0 = time.perf_counter()
            results = index.query(q, top_k=top_k)
            samples_ms.append((time.perf_counter() - t0) * 1000)
            hits += len(results)

    _, trace_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    vocab = None
    inner = getattr(index, "_index", None)
    if inner is not None and hasattr(inner, "idf"):
        vocab = len(inner.idf)

    return {
        "chunks": n,
        "avg_chunk_words": round(sum(c.token_count for c in chunks) / n, 1),
        "vocab_terms": vocab,
        "corpus_gen_s": round(gen_s, 3),
        "index_build_s": round(build_s, 3),
        "index_chunks_per_s": round(n / build_s) if build_s > 0 else None,
        "queries": len(queries),
        "rounds": rounds,
        "top_k": top_k,
        "avg_hits_per_query": round(hits / len(samples_ms), 2),
        "query_latency": latency_stats(samples_ms),
        "tracemalloc_peak_mib": round(trace_peak / (1024 * 1024), 1),
        "process_peak_rss_mib": round(rss_peak_kib / 1024, 1),
    }


# ---------------------------------------------------------------------------
# CLI: parent spawns one worker subprocess per size for clean peak RSS.
# ---------------------------------------------------------------------------

def _worker(n: int, n_queries: int, rounds: int) -> None:
    result = measure_size(n, generate_queries(n_queries), rounds=rounds)
    print(json.dumps(result))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sizes", nargs="*", type=int, default=DEFAULT_SIZES,
                    help="chunk counts to measure (default: 5000 25000 100000)")
    ap.add_argument("--queries", type=int, default=120,
                    help="distinct queries per round (default 120)")
    ap.add_argument("--rounds", type=int, default=3,
                    help="timed rounds over the query set (default 3)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="JSON results path")
    ap.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.worker is not None:
        _worker(args.worker, args.queries, args.rounds)
        return 0

    results = []
    for n in args.sizes:
        print(f"measuring {n} chunks ...", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", str(n),
             "--queries", str(args.queries), "--rounds", str(args.rounds)],
            capture_output=True, text=True,
        )
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"  FAILED at {n} chunks (exit {proc.returncode}):\n{proc.stderr[-2000:]}")
            results.append({"chunks": n, "error": proc.stderr.strip()[-500:]})
            continue
        r = json.loads(proc.stdout.strip().splitlines()[-1])
        r["worker_wall_s"] = round(wall, 2)
        results.append(r)
        lat = r["query_latency"]
        print(f"  build {r['index_build_s']}s ({r['index_chunks_per_s']} chunks/s) · "
              f"query p50 {lat['p50_ms']}ms p95 {lat['p95_ms']}ms p99 {lat['p99_ms']}ms · "
              f"peak RSS {r['process_peak_rss_mib']} MiB")

    payload = {
        "benchmark": "bm25-scale",
        "date": date.today().isoformat(),
        "seed": SEED,
        "method": (
            "Deterministic synthetic corpus (bench/scale.py generate_chunks, "
            f"seed {SEED}): templated chunks across {len(DOMAINS)} domains, "
            "Zipf-weighted domain vocabulary plus rare codenames. Real "
            "app.retrieval.bm25.BM25Index build (tokenisation + BM25Okapi). "
            f"{args.queries} distinct queries, 1 warm-up pass, then "
            f"{args.rounds} timed rounds, top_k=20. Each size in a fresh "
            "subprocess; memory is process peak RSS (ru_maxrss) and "
            "tracemalloc peak (corpus + index). BM25-only, single process."
        ),
        "results": results,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}")

    ok = [r for r in results if "error" not in r]
    if ok:
        print("\n| Chunks | Build (s) | Chunks/s | Query p50 (ms) | p95 (ms) | p99 (ms) | Peak RSS (MiB) | tracemalloc peak (MiB) |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in ok:
            lat = r["query_latency"]
            print(f"| {r['chunks']:,} | {r['index_build_s']} | {r['index_chunks_per_s']:,} | "
                  f"{lat['p50_ms']} | {lat['p95_ms']} | {lat['p99_ms']} | "
                  f"{r['process_peak_rss_mib']} | {r['tracemalloc_peak_mib']} |")
    return 0 if len(ok) == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

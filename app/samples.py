"""Hosted-playground sample corpora registry and loader.

Three synthetic samples are offered in the playground picker:

- ``company-handbook`` — the built-in demo corpus already indexed at
  startup from ``data/corpus`` (the default collection).
- ``research-papers`` — synthetic paper abstracts/methods/results in
  ``data/samples/research-papers.json``.
- ``legal-policies`` — synthetic policy clauses in
  ``data/samples/legal-policies.json``.

All three are invented data for demonstration; the registry says so via
``synthetic: True`` and each sample document repeats the label in its
first section, so a cited answer can never be mistaken for a real paper
or a real policy.

Coordinator wiring
------------------
``list_samples()`` feeds the picker (id/label/description/example
questions). When a visitor picks a sample:

- ``company-handbook``: keep/select the default collection — it is
  already indexed, so ``load_sample_docs`` returns ``None`` as a marker
  meaning "nothing to load".
- the other two: call ``load_sample_docs(sample_id)`` and hand the doc
  dicts to the existing collection machinery (e.g.
  ``CollectionRegistry.create(sample_id, docs)`` or
  ``set_session_docs``), which chunks them via
  ``app.collections.docs_to_chunks``. Doc dicts use the exact corpus
  shape parsed by ``CorpusLoader._parse_raw_doc``:
  ``{"doc_id", "title", "sections": [{"id", "heading", "body"}],
  "metadata": {...}}``.

Note: sample corpora make the playground answerable the moment the
server is up, but they cannot remove the free-tier wake-up wait — a
sleeping instance still has to cold-start before any sample can be
served.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parent.parent

SAMPLE_CORPORA: list[dict] = [
    {
        "id": "company-handbook",
        "label": "Company handbook (synthetic sample)",
        "description": (
            "The built-in demo corpus: invented HR, IT, and workplace "
            "policies for a fictional company. Already indexed at startup."
        ),
        "synthetic": True,
        "builtin": True,
        "path": "data/corpus",
        "example_questions": [
            "How many days of earned leave carry forward?",
            "What are the API rate limits?",
            "How do I book a customer workshop venue?",
        ],
    },
    {
        "id": "research-papers",
        "label": "Research papers (synthetic sample)",
        "description": (
            "30 invented paper abstracts with methods and results across "
            "retrieval, speech, vision, systems, and forecasting. Every "
            "dataset, method name, and number is made up for the demo."
        ),
        "synthetic": True,
        "builtin": False,
        "path": "data/samples/research-papers.json",
        "example_questions": [
            "What nDCG did LatticeRank report?",
            "What chunk size worked best for document question answering?",
            "How much did active learning reduce the labelling budget?",
        ],
    },
    {
        "id": "legal-policies",
        "label": "Legal & policies (synthetic sample)",
        "description": (
            "30 invented policy clauses covering refunds, privacy, "
            "tenancy, employment, and consumer terms, with specific "
            "amounts and deadlines. Demonstration data, not legal advice."
        ),
        "synthetic": True,
        "builtin": False,
        "path": "data/samples/legal-policies.json",
        "example_questions": [
            "How many days do I have to get a full refund on an annual subscription?",
            "Within how many days must a security deposit be returned?",
            "How long is the probation period and what notice applies?",
        ],
    },
]

SAMPLE_IDS: tuple[str, ...] = tuple(s["id"] for s in SAMPLE_CORPORA)
_BY_ID = {s["id"]: s for s in SAMPLE_CORPORA}


def list_samples() -> list[dict]:
    """Registry entries for the picker, as copies safe to mutate/serialise."""
    return [dict(s, example_questions=list(s["example_questions"]))
            for s in SAMPLE_CORPORA]


def get_sample(sample_id: str) -> dict:
    """One registry entry (a copy). Raises ValueError for unknown ids."""
    entry = _BY_ID.get(sample_id)
    if entry is None:
        raise ValueError(
            f"unknown sample corpus: {sample_id!r} "
            f"(valid ids: {', '.join(SAMPLE_IDS)})")
    return dict(entry, example_questions=list(entry["example_questions"]))


def is_valid_sample_id(sample_id: str) -> bool:
    return sample_id in _BY_ID


def load_sample_docs(sample_id: str) -> Optional[list[dict]]:
    """Doc dicts for a sample, ready for ``docs_to_chunks``/collections.

    Returns ``None`` for the built-in ``company-handbook`` sample: it is
    the default corpus indexed at startup, so the coordinator should
    simply select the default collection instead of loading anything.

    Raises ValueError for an unknown id or a malformed sample file.
    Each call re-reads the file, so callers may mutate the result.
    """
    entry = get_sample(sample_id)  # validates the id
    if entry["builtin"]:
        return None
    path = _ROOT / entry["path"]
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"sample corpus file missing: {entry['path']}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"sample corpus {sample_id!r} is not valid JSON: {e}") from None
    docs = raw if isinstance(raw, list) else [raw]
    for i, doc in enumerate(docs):
        if not isinstance(doc, dict) or not str(doc.get("title", "")).strip():
            raise ValueError(f"sample corpus {sample_id!r}: doc {i} has no title")
        sections = doc.get("sections") or []
        if not sections or any(
                not str(s.get("heading", "")).strip()
                or not str(s.get("body", "")).strip()
                for s in sections if isinstance(s, dict)) \
                or not all(isinstance(s, dict) for s in sections):
            raise ValueError(
                f"sample corpus {sample_id!r}: doc {i} "
                f"({doc.get('doc_id', '?')}) has missing/empty sections")
    return docs

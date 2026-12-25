"""
synthesis/verifier.py — Citation grounding check (lexical, deterministic).

Gate G4: >=85% citation support, ZERO hallucinated Doc IDs.

Checks, in order:
1. ID existence: chunk_id must be in the session's evidence pool.
2. Hard mismatch checks against the best-matching source sentence(s):
   every number in the claim must appear in the source, and negation
   must agree (a flipped "not" or 5 -> 500 fails however high the word
   overlap is).
3. Support score: content-word containment of the claim in the chunk
   (stopwords excluded), blended with embedding cosine when a dense
   index is available; must clear the configured threshold.

This is a lexical grounding check, not proof of truth: it catches
invented IDs, altered numbers, flipped negations and unsupported
wording, but a claim can pass while still misreading its source.

Claims that fail are removed (no supporting citation) or flagged
uncertain (partial support). A prompt-injected fake Doc_999 always
fails step 1.
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np

from app.config import get_settings
from app.schemas import Chunk, Citation, Claim
from app.telemetry import get_telemetry, TelemetryEventType


# ─────────────────────────────────────────────────────────────────────────────
# Lexical support score (fast, no model needed)
# ─────────────────────────────────────────────────────────────────────────────

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "being", "it", "its", "this", "that", "these", "those", "you", "your",
    "we", "our", "they", "their", "he", "she", "his", "her", "will",
    "would", "can", "could", "may", "might", "must", "shall", "should",
    "do", "does", "did", "have", "has", "had", "if", "then", "than",
    "so", "such", "into", "over", "under", "per", "via",
}

_NEGATIONS = {
    "not", "no", "never", "none", "neither", "nor", "without", "cannot",
    "cant", "wont", "dont", "doesnt", "didnt", "isnt", "arent", "wasnt",
    "werent", "hasnt", "havent", "hadnt", "shouldnt", "wouldnt",
    "couldnt", "mustnt", "nothing", "nobody", "nowhere", "hardly",
    "barely", "scarcely", "refuse", "refuses", "refused", "deny",
    "denies", "denied", "prohibited", "forbidden", "banned",
}

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90, "hundred": 100, "thousand": 1000, "million": 1_000_000,
}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower().replace("'", ""))


def _content_words(text: str) -> set[str]:
    return {w for w in _words(text) if w not in _STOPWORDS and len(w) > 1}


def _lexical_overlap(text1: str, text2: str) -> float:
    """Claim containment: fraction of the claim's content words present
    in the chunk. Stopwords are excluded so a nonsense claim sharing
    only "the/is/of" with the source scores near zero. Jaccard against
    the whole chunk would punish long source chunks (a verbatim excerpt
    of a 300-word chunk scores ~0.1), so support is measured as how
    much of the claim the chunk actually contains."""
    w1 = _content_words(text1)
    w2 = set(_words(text2))
    if not w1 or not w2:
        return 0.0
    unigram = len(w1 & w2) / len(w1)
    # Adjacent content-word pairs: a nonsense claim that merely reuses
    # source vocabulary in a new arrangement keeps unigram overlap but
    # loses bigram overlap, so blend the two.
    seq1 = [w for w in _words(text1) if w in w1]
    seq2 = _words(text2)
    pairs1 = set(zip(seq1, seq1[1:]))
    if not pairs1:
        return unigram
    pairs2 = set(zip(seq2, seq2[1:]))
    bigram = len(pairs1 & pairs2) / len(pairs1)
    return 0.6 * unigram + 0.4 * bigram


def _numbers(text: str) -> set[float]:
    """Numeric values mentioned: digits (commas/decimals/% tolerated)
    and simple number words, normalised to floats."""
    out: set[float] = set()
    for raw in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        try:
            out.add(float(raw.replace(",", "")))
        except ValueError:
            pass
    for w in _words(text):
        # "one" is excluded: it is as often a pronoun ("one of the...")
        # as a quantity, and flagging it would reject faithful claims.
        if w in _NUMBER_WORDS and w != "one":
            out.add(float(_NUMBER_WORDS[w]))
    return out


def _negated(text: str) -> bool:
    return bool(set(_words(text)) & _NEGATIONS)


def _best_sentences(claim_text: str, chunk_text: str) -> str:
    """Source sentence(s) the claim most plausibly came from.

    Number/negation checks run against these rather than the whole
    chunk, so an unrelated "not" or number elsewhere in a long chunk
    neither condemns a faithful excerpt nor launders a flipped one.
    Falls back to the whole chunk when nothing matches at all."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk_text)
                 if s.strip()]
    if len(sentences) <= 1:
        return chunk_text
    claim_words = _content_words(claim_text)
    if not claim_words:
        return chunk_text
    scored = sorted(
        ((len(claim_words & set(_words(s))) / len(claim_words), s)
         for s in sentences),
        key=lambda t: t[0], reverse=True)
    best = scored[0][0]
    if best == 0:
        return chunk_text
    # Keep every sentence close to the best match (multi-sentence claims).
    return " ".join(s for score, s in scored if score >= max(0.3, best - 0.15))


def hard_mismatch(claim_text: str, chunk_text: str) -> Optional[str]:
    """Deterministic contradiction checks word overlap cannot see.

    Returns "number_mismatch" when the claim states a number the
    best-matching source sentence(s) do not, "negation_mismatch" when
    exactly one of claim/source is negated, else None."""
    best = _best_sentences(claim_text, chunk_text)
    # A near-verbatim excerpt spanning several sentences (extractive
    # synthesis) legitimately draws its numbers from across the chunk,
    # so numbers are checked chunk-wide then. Negation stays anchored
    # to the best-matching sentence(s), except that a negated excerpt
    # may take its negation from anywhere in the chunk it excerpts.
    claim_words = _content_words(claim_text)
    containment = (len(claim_words & set(_words(chunk_text)))
                   / len(claim_words)) if claim_words else 0.0
    number_source = chunk_text if containment >= 0.9 else best
    claim_numbers = _numbers(claim_text)
    if claim_numbers and not claim_numbers <= _numbers(number_source):
        return "number_mismatch"
    if _negated(claim_text):
        if not _negated(best) and not (containment >= 0.9
                                       and _negated(chunk_text)):
            return "negation_mismatch"
    elif _negated(best):
        return "negation_mismatch"
    return None


def _embedding_support(
    claim_text: str,
    chunk_text: str,
    dense_index=None,
) -> Optional[float]:
    """
    R6 spike: cosine similarity between claim and chunk embeddings.
    Returns None if the dense index is not available.
    """
    if dense_index is None:
        return None
    try:
        c_emb = dense_index.embed_query(claim_text)
        k_emb = dense_index.embed_query(chunk_text)
        return float(np.dot(c_emb, k_emb))
    except Exception:
        return None


def compute_support_score(
    claim_text: str,
    chunk: Chunk,
    dense_index=None,
) -> float:
    """
    Combined support score: max(lexical, embedding) if embedding is available,
    otherwise lexical only.
    """
    if hard_mismatch(claim_text, chunk.text):
        return 0.0
    lexical = _lexical_overlap(claim_text, chunk.text)
    emb = _embedding_support(claim_text, chunk.text, dense_index)
    if emb is not None:
        # Weighted combination — embedding is more reliable
        return 0.3 * lexical + 0.7 * max(emb, 0.0)
    return lexical


# ─────────────────────────────────────────────────────────────────────────────
# Citation verifier
# ─────────────────────────────────────────────────────────────────────────────

class CitationVerifier:
    """
    Verifies claims and their citations against the session evidence pool.
    Modifies citations in-place: marks them verified=False if they fail.
    Removes or flags claims that have no verified citations.
    """

    def __init__(self) -> None:
        cfg = get_settings()
        self._cosine_threshold = cfg.grounding_cosine_threshold
        self._lexical_threshold = cfg.grounding_lexical_threshold

    async def verify_claims(
        self,
        session_id: str,
        claims: list[Claim],
        evidence_pool: dict[str, Chunk],
        dense_index=None,
    ) -> tuple[list[Claim], list[Claim], str]:
        """
        Verify all claims.

        Returns:
            (verified_claims, removed_claims, uncertainty_text)

        verified_claims: claims with at least one verified citation (may have is_uncertain=True
                         if support is partial).
        removed_claims: claims with NO valid citations — stripped from the answer.
        uncertainty_text: human-readable summary of what could not be verified.
        """
        tel = get_telemetry()
        verified: list[Claim] = []
        removed: list[Claim] = []
        uncertain_topics: list[str] = []

        for claim in claims:
            verified_citations, violations = await self._verify_claim(
                claim, evidence_pool, dense_index
            )

            # Log each citation check
            for cit_id, ok, score, reason in violations:
                await tel.emit(
                    TelemetryEventType.CITATION_CHECK,
                    session_id,
                    claim_id=claim.claim_id,
                    chunk_id=cit_id,
                    verified=ok,
                    support_score=score,
                    reason=reason,
                )

            if verified_citations:
                # Capture before overwriting: comparing after assignment
                # always compared the list to itself, so partial support
                # was never flagged.
                partial = len(verified_citations) < len(claim.citations)
                claim.citations = verified_citations
                if partial:
                    claim.is_uncertain = True
                verified.append(claim)
            else:
                # No valid citations — remove or flag
                removed.append(claim)
                # Build uncertainty text
                short_claim = claim.text[:80] + ("..." if len(claim.text) > 80 else "")
                uncertain_topics.append(short_claim)

        uncertainty = ""
        if uncertain_topics:
            if len(uncertain_topics) == 1:
                uncertainty = (
                    f"The following could not be verified from the retrieved corpus: "
                    f"{uncertain_topics[0]}"
                )
            else:
                uncertainty = (
                    f"The following {len(uncertain_topics)} claims could not be verified "
                    f"from the retrieved corpus: " + "; ".join(uncertain_topics[:3])
                )

        return verified, removed, uncertainty

    async def _verify_claim(
        self,
        claim: Claim,
        evidence_pool: dict[str, Chunk],
        dense_index=None,
    ) -> tuple[list[Citation], list[tuple[str, bool, float, str]]]:
        """
        Verify all citations in a single claim.
        Returns (valid_citations, [(chunk_id, ok, score, reason)])
        """
        valid: list[Citation] = []
        violations: list[tuple[str, bool, float, str]] = []

        for citation in claim.citations:
            chunk_id = citation.chunk_id

            # Step 1: ID existence check (hard gate — no hallucinated IDs)
            chunk = evidence_pool.get(chunk_id)
            if chunk is None:
                citation.verified = False
                violations.append((chunk_id, False, 0.0, "id_not_in_pool"))
                continue

            # Step 2: hard mismatch (numbers / negation), then support
            mismatch = hard_mismatch(claim.text, chunk.text)
            if mismatch:
                citation.verified = False
                citation.support_score = 0.0
                violations.append((chunk_id, False, 0.0, mismatch))
                continue
            score = compute_support_score(claim.text, chunk, dense_index)
            threshold = self._cosine_threshold if dense_index else self._lexical_threshold

            if score >= threshold:
                citation.verified = True
                citation.support_score = score
                valid.append(citation)
                violations.append((chunk_id, True, score, "supported"))
            else:
                citation.verified = False
                citation.support_score = score
                violations.append((chunk_id, False, score, "below_threshold"))

        return valid, violations

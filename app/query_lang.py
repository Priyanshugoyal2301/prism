"""Hindi / Hinglish query expansion for keyword retrieval.

Speech recognition can listen in Hindi (hi-IN), but the documents are
usually English. This module maps common Hindi words — Devanagari and
roman Hinglish — to the English terms documents actually use, and
appends them to the query before BM25/FTS search. It is a small,
honest keyword bridge, not translation: unknown Hindi words pass
through unchanged, and answers stay in the documents' language.
"""
from __future__ import annotations

import re

# Hindi (roman + Devanagari) -> English search terms.
_HINDI_TERMS: dict[str, str] = {
    "chhutti": "leave", "chutti": "leave", "छुट्टी": "leave",
    "tankhwah": "salary payslip", "tankha": "salary payslip",
    "तनख्वाह": "salary payslip", "vetan": "salary", "वेतन": "salary",
    "naukri": "job employment", "नौकरी": "job employment",
    "bharti": "hiring recruitment joining", "भर्ती": "hiring recruitment",
    "istifa": "resignation exit notice", "इस्तीफा": "resignation exit",
    "notice": "notice period exit",
    "bima": "insurance", "बीमा": "insurance",
    "ilaj": "medical health claim", "इलाज": "medical health",
    "bimari": "sick illness medical", "बीमारी": "sick medical",
    "kharid": "purchase procurement", "खरीद": "purchase",
    "bhugtan": "payment", "भुगतान": "payment",
    "paisa": "payment money reimbursement", "पैसा": "payment money",
    "kharcha": "expense reimbursement", "खर्चा": "expense reimbursement",
    "yatra": "travel trip", "यात्रा": "travel trip",
    "safar": "travel trip", "सफर": "travel",
    "ghar": "home remote work", "घर": "home",
    "daftar": "office", "दफ्तर": "office",
    "kaam": "work", "काम": "work",
    "samay": "time hours timing", "समय": "time hours",
    "niyam": "policy rules", "नियम": "policy rules",
    "shikayat": "grievance complaint", "शिकायत": "grievance complaint",
    "padhai": "learning training budget", "पढ़ाई": "learning training",
    "prashikshan": "training learning", "प्रशिक्षण": "training",
    "padonnati": "promotion appraisal", "पदोन्नति": "promotion",
    "mulyankan": "appraisal review rating", "मूल्यांकन": "appraisal review",
    "bonus": "bonus", "बोनस": "bonus",
    "laptop": "laptop", "लैपटॉप": "laptop",
    "password": "password", "पासवर्ड": "password",
    "internet": "internet wifi network", "इंटरनेट": "internet network",
    "suraksha": "security safety", "सुरक्षा": "security safety",
    "mahila": "women maternity posh", "महिला": "women maternity",
    "bachcha": "child maternity paternity", "बच्चा": "child maternity",
    "shadi": "marriage wedding", "शादी": "marriage",
    "mrityu": "bereavement death", "मृत्यु": "bereavement",
    "sevanivritti": "retirement gratuity pension",
    "सेवानिवृत्ति": "retirement gratuity",
    "bhavishya": "provident fund", "भविष्य": "provident fund",
    "kar": "tax tds gst", "कर": "tax",
    "invoice": "invoice vendor", "bill": "invoice bill payment",
    "बिल": "invoice bill",
    "meeting": "meeting workshop", "बैठक": "meeting",
    "workshop": "workshop", "कार्यशाला": "workshop",
    "shahar": "city location venue", "शहर": "city venue",
    "kitni": "", "kitna": "", "kab": "", "kaise": "", "kya": "",
    "कितनी": "", "कितना": "", "कब": "", "कैसे": "", "क्या": "",
    "meri": "", "mera": "", "mujhe": "", "hai": "", "hain": "",
    "मेरी": "", "मेरा": "", "मुझे": "", "है": "", "हैं": "",
    "milegi": "", "milega": "", "मिलेगी": "", "मिलेगा": "",
}

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def expand_query(query: str) -> str:
    """Append English equivalents for known Hindi/Hinglish words.

    Original words are kept (documents may contain them); expansions
    are added once each. Pure-English queries return unchanged.
    """
    if not query:
        return query
    words = re.findall(r"[^\s,.;:!?()\[\]{}'\"]+", query.lower())
    extra: list[str] = []
    for w in words:
        mapped = _HINDI_TERMS.get(w)
        if mapped:
            for term in mapped.split():
                if term not in extra and term not in words:
                    extra.append(term)
    if not extra:
        return query
    return query + " " + " ".join(extra)


def looks_hindi(query: str) -> bool:
    """True if the query contains Devanagari or known Hinglish words."""
    if _DEVANAGARI.search(query or ""):
        return True
    words = set(re.findall(r"[a-z]+", (query or "").lower()))
    return bool(words & {k for k in _HINDI_TERMS if k.isascii() and _HINDI_TERMS[k]})

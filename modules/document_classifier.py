"""
Rule-based document classification.

classify(text) scores the OCR'd text against a keyword table per category and
returns the best match. This is deliberately simple and stateless so it can
be swapped later for an ML/LLM-based classifier without changing any caller —
document_manager.py only ever calls classify(text) and gets back
(category_label, confidence).

Filenames are never used for classification: OCR text is the only signal, so
a mislabelled file ("scan001.pdf") still lands in the right category.
"""

from __future__ import annotations

import re

import config

# Each category's keywords/phrases, lower-cased. A phrase counts for more than
# a single word since it's a stronger, less ambiguous signal (e.g. "policy
# number" is Insurance-specific; "number" alone is not).
_KEYWORDS: dict[str, list[str]] = {
    "Insurance": [
        "policy number", "premium", "insurance company", "policy period",
        "insured", "sum assured", "policyholder", "claim settlement",
        "irdai", "insurer", "beneficiary", "coverage", "deductible",
    ],
    "Warranty": [
        "warranty", "warranty period", "warranty claim", "product serial number",
        "guarantee", "serial no", "authorized service center", "invoice date",
        "purchase date", "model number",
    ],
    "Medical": [
        "diagnosis", "prescription", "patient name", "doctor", "hospital",
        "medicine", "dosage", "rx", "physician", "clinic", "blood pressure",
        "symptoms", "treatment", "medical report", "lab report",
    ],
    "Bank": [
        "account number", "ifsc", "bank statement", "transaction",
        "account balance", "cheque", "branch", "swift code", "deposit",
        "withdrawal", "account holder", "micr",
    ],
    "Property": [
        "property", "sale deed", "registration", "survey number", "title deed",
        "land record", "khata", "encumbrance", "possession", "registrar",
        "plot number",
    ],
    "Education": [
        "degree", "certificate", "marks", "university", "grade", "semester",
        "transcript", "diploma", "cgpa", "roll number", "board of education",
        "school", "college",
    ],
    "Identity": [
        "aadhaar", "passport", "pan card", "driving license", "voter id",
        "date of birth", "permanent account number", "national id",
        "identity card", "citizen",
    ],
}

_word_pattern_cache: dict[str, re.Pattern] = {}


def _pattern_for(keyword: str) -> re.Pattern:
    pattern = _word_pattern_cache.get(keyword)
    if pattern is None:
        pattern = re.compile(r"\b" + re.escape(keyword) + r"\b", re.IGNORECASE)
        _word_pattern_cache[keyword] = pattern
    return pattern


def classify(text: str) -> tuple[str, float]:
    """
    Returns (category_label, confidence) where confidence is the winning
    category's keyword-hit share among all hits found (0 when nothing matched,
    in which case the category is config.DEFAULT_CATEGORY).
    """
    if not text or not text.strip():
        return config.DEFAULT_CATEGORY, 0.0

    scores: dict[str, int] = {}
    for category, keywords in _KEYWORDS.items():
        hits = sum(1 for kw in keywords if _pattern_for(kw).search(text))
        if hits:
            scores[category] = hits

    if not scores:
        return config.DEFAULT_CATEGORY, 0.0

    total_hits = sum(scores.values())
    best_category = max(scores, key=scores.get)
    confidence = round(scores[best_category] / total_hits, 3)
    return best_category, confidence

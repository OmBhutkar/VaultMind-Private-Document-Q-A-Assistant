"""
Checks that an LLM answer is supported by the retrieved context.

A small local model can still slip in outside knowledge or a plausible guess
("the colour is white"). Before an answer is shown:
  * every number in it (IDs, amounts, dates) must occur in the context, and
  * most of its remaining content words must occur there too —
    words the user themselves used in the question don't count as evidence.
Failing answers are replaced by the deterministic extractive answer.

Also recognises "not in the documents" phrasings so they can be normalised
to the one standard message.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from modules import query_processing as qp

# Answer scaffolding that carries no factual claim (stems). The second line: how a
# structured answer introduces its list ("The key details are as follows:", "follow
# these steps:") — the system prompt asks for lists, so these must not count against it.
_SCAFFOLD = {qp.stem(w) for w in (
    "based", "according", "provided", "context", "information", "mentioned", "stated",
    "states", "shows", "indicates", "specified", "listed", "answer", "found", "page",
    "source", "sources", "filename", "section", "yes", "no", "not", "value", "refer",
    "note", "following", "shown", "records", "record", "exact", "appear", "appears",
    "which", "that", "then", "than", "also", "only", "within", "under", "into",
    "follow", "follows", "step", "steps", "below", "here", "key", "summary", "points")}

# A numbered point's own number ("1. ", "2) ") and a bullet ("- ", "• ") at the start
# of a line, and "**" bold markers: layout, not claims. Without this, the "2." of a
# correct two-step answer was "a number not in the document" and the whole answer
# was rejected (seen with the real model once answers became structured).
_LIST_MARKER = re.compile(r"^[ \t]*(?:\d{1,2}[.)]|[-•*])[ \t]+", re.MULTILINE)


def layout_free(text: str) -> str:
    """`text` without list numbering, bullets and "**" markers — what is actually
    claimed. Shared with modules/dual_llm, which compares two answers' facts."""
    return _LIST_MARKER.sub("", text).replace("**", "")

_NOT_FOUND_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    r"\b(could ?n[o']?t|can ?n[o']?t|cannot|unable to|did ?n[o']?t|do ?n[o']?t) (find|locate|identify|see)\b",
    r"\bnot (mentioned|specified|stated|listed|found|given|present|provided|available|included)\b",
    r"\bno (information|mention|details?|data|record)\b",
    r"\b(document|documents|context|text|information) (does|do|did) ?n[o']?t "
    r"(mention|specify|contain|include|state|say|list|provide)\b",
    r"\bthere (is|are) no\b.*\b(mention|information|details?)\b",
)]

_DIGITS = re.compile(r"\d+")

# "yes"/"no"/"not" are excluded from the word-overlap check below (they're
# scaffolding words, not facts on their own) — but for a yes/no QUESTION,
# that word IS the entire factual claim, so an LLM answer with the OPPOSITE
# polarity of the real field value would otherwise pass grounding as long as
# the surrounding topic words ("roadside", "assistance") are in context,
# which they are regardless of whether the true value is Yes or No. Checked
# separately here against the actual structured field, not the word-overlap
# heuristic.
_YES_START = re.compile(r"^\s*(yes|yeah|yep|correct|indeed|affirmative)\b", re.IGNORECASE)
_NO_START = re.compile(r"^\s*(no|nope|not|nah|negative)\b", re.IGNORECASE)

# Recognisable date spans, checked VERBATIM (unlike the word/number checks
# below, which normalise month names — "Feb"/"February" — because that
# normalisation is exactly what would hide a reformatted date). The spec
# requires dates be preserved character-for-character; a small local model
# will still sometimes rewrite "09-Feb-2027" as "February 9, 2027" — same
# fact, wrong format — and that must be caught even though it's not a
# hallucination in the word-overlap sense.
_MONTH_NAMES = ("january|february|march|april|may|june|july|august|september|sept|"
               "october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec")

_DATE_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    r"\b\d{1,2}[-/][A-Za-z]{3,9}[-/]\d{2,4}\b",                       # 09-Feb-2027
    r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b",                                # 2027-02-09
    r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b",                              # 09/02/2027
    r"\b[A-Za-z]{3,9}\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b",       # February 9, 2027
    r"\b\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\.?,?\s+\d{4}\b",       # 9th February 2027
    rf"\b(?:{_MONTH_NAMES})\.?\s+\d{{4}}\b",                            # November 2027 (day-less)
)]


# An amount an answer states — "₹12,500", "Rs. 1,200.00", "12,500" — must be one the
# context writes, as a whole value. The digit check above splits "12,500" into 12 and
# 500, which any context with those two numbers somewhere passes: a total the model
# added up itself ("₹1,200 + ₹2,500 = ₹3,700") got through that way. Arithmetic is done
# in code (modules/calculate); a model's own sum is not a fact from the document.
_AMOUNT = re.compile(r"(?:₹|\brs\.?|\binr|\$|€|£)\s*(\d[\d,]*(?:\.\d+)?)"
                     r"|(?<![\d.,/\-])(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?)(?![\d,]*\d)", re.IGNORECASE)
_SCALE_AFTER = re.compile(r"\s*(?:lakhs?|lacs?|crores?|cr\b|thousand|k\b|million|mn\b|billion)", re.IGNORECASE)
_CONTEXT_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _value(text: str) -> Decimal | None:
    try:
        return Decimal(text.replace(",", "").rstrip("."))
    except InvalidOperation:
        return None


def _amounts(text: str) -> set[Decimal]:
    """The money amounts `text` states, as values ("Rs. 1,200.00" and "₹1200" are one).
    "₹5 lakh" is a way of writing a number, not a figure to look up: skipped."""
    found = set()
    for match in _AMOUNT.finditer(text):
        if _SCALE_AFTER.match(text, match.end()):
            continue
        value = _value(match.group(1) or match.group(2))
        if value is not None:
            found.add(value)
    return found


def _context_values(text: str) -> set[Decimal]:
    return {v for n in _CONTEXT_NUMBER.findall(text) if (v := _value(n.rstrip(","))) is not None}


def unsupported_amounts(claim: str, context: str, question: str = "") -> list[Decimal]:
    """The amounts `claim` states that neither the context nor the question writes."""
    return sorted(_amounts(claim) - _context_values(context) - _context_values(question))


def is_not_found(answer: str) -> bool:
    return any(p.search(answer) for p in _NOT_FOUND_PATTERNS)


def _terms(text: str) -> set[str]:
    tokens = qp.tokenize(text)
    return {qp.stem(t) for t in qp.subtokens(tokens)} | set(qp.subtokens(tokens))


def _numbers(text: str) -> set[int]:
    return {int(d) for d in _DIGITS.findall(text)}


def _dates(text: str) -> set[str]:
    return {m.group(0) for pattern in _DATE_PATTERNS for m in pattern.finditer(text)}


def has_unsupported_facts(claim: str, context: str) -> bool:
    """True if `claim` contains a number that never appears in `context`, or
    a date written differently from how the context writes it — the checks
    from check() that still apply to text that's MEANT to paraphrase (a
    summary), where word-overlap checking would be too strict. Page
    references ("page 2") are citations, not claims, and are ignored."""
    claim = re.sub(r"\bpage\s*\d+\b", " ", layout_free(claim), flags=re.IGNORECASE)
    return bool((_numbers(claim) - _numbers(context)) or (_dates(claim) - _dates(context))
                or unsupported_amounts(claim, context))


def _claimed_polarity(answer: str) -> str | None:
    """The answer's own leading yes/no verdict, or None if it doesn't
    obviously open with one."""
    if _YES_START.match(answer):
        return "yes"
    if _NO_START.match(answer):
        return "no"
    return None


def _true_polarity(question: str, chunks: list[dict]):
    """The actual yes/no value from a matched structured field, or None when
    the question isn't a yes/no question or no field clearly answers it."""
    from modules import extractive  # local import: avoids a module cycle at import time

    if not extractive.is_yes_no(question):
        return None
    matches = [m for m in extractive._matches(question, chunks) if extractive._well_matched(m)]
    if not matches:
        return None
    best = matches[0]
    row = best.field["row"] or best.field["label"]
    for match in extractive._matches(question, [best.chunk]):
        if (match.field["row"] or match.field["label"]) != row:
            continue
        value = match.field["value"].strip().lower()
        if value in {"yes", "no"}:
            return value
    return None


def check(answer: str, question: str, chunks: list[dict]) -> tuple[bool, dict]:
    """(grounded?, details). Filenames/page references in the answer are
    ignored — those are citations, not claims."""
    context = "\n".join(f"{c['filename']} {c['category']} {c['text']}" for c in chunks)
    claim = layout_free(answer)
    for chunk in chunks:
        claim = claim.replace(chunk["filename"], " ")
    claim = re.sub(r"\bpage\s*\d+\b", " ", claim, flags=re.IGNORECASE)

    context_terms = _terms(context)
    question_stems = set(qp.content_terms(question))

    missing_numbers = sorted(_numbers(claim) - _numbers(context))
    reformatted_dates = sorted(_dates(claim) - _dates(context))
    missing_amounts = unsupported_amounts(claim, context, question)

    true_polarity = _true_polarity(question, chunks)
    claimed_polarity = _claimed_polarity(claim) if true_polarity else None
    polarity_conflict = bool(claimed_polarity and true_polarity != claimed_polarity)

    words = {qp.stem(t) for t in qp.tokenize(claim)
             if t not in qp.STOPWORDS and not _DIGITS.search(t)}
    words -= question_stems | _SCAFFOLD
    missing_words = sorted(w for w in words if w not in context_terms)

    grounded = (not missing_numbers and not reformatted_dates and not polarity_conflict and not missing_amounts
               and (not words or len(missing_words) / len(words) <= 0.34))
    return grounded, {"missing_numbers": missing_numbers, "missing_words": missing_words,
                      "missing_amounts": [str(a) for a in missing_amounts],
                      "reformatted_dates": reformatted_dates,
                      "polarity_conflict": polarity_conflict, "checked_words": len(words)}


def supporting_chunks(answer: str, question: str, chunks: list[dict]) -> list[dict]:
    """The retrieved chunks the answer actually draws on (for citations)."""
    claim = _terms(answer) - set(qp.content_terms(question)) - _SCAFFOLD - qp.STOPWORDS
    scored = [(len(claim & _terms(c["text"])), c) for c in chunks]
    best = max((s for s, _ in scored), default=0)
    if best == 0:
        return chunks[:1]
    return [c for s, c in scored if s >= max(1, best * 0.5)]

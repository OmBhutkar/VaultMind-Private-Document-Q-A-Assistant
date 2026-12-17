"""
Which lines of a page an answer came from — for the chat's source popup.

    find_highlights(page_text, answer, question="") -> [[start, end], ...]

The page is cut into lines, and long lines into sentences. Each piece scores by the
answer's words it contains: numbers, IDs, dates and amounts count most, since an
answer quotes those exactly; the question's own words add a little. The best pieces
(at most MAX_PIECES) come back in page order as character offsets into `page_text`,
neighbouring lines joined into one range. Nothing matches well enough: no highlight.

Words are compared loosely — lower case, "5,00,000" == "500000", "12-Mar-2027" also
counts as "12", "mar" and "2027", and long English words by their first five letters
("expires" ~ "expiry") — so a reworded answer still finds its line. Indian-script
words are kept whole (their vowel signs are not split off).
"""

from __future__ import annotations

import re

MAX_PIECES = 6
MIN_SCORE = 2.0         # below this a piece is a coincidence, not a source
RELATIVE = 0.5          # a piece must score at least this share of the best one
_LONG_LINE = 220        # longer lines are cut into sentences

_PIECE = re.compile(r"[^\n]+")
_SENTENCE = re.compile(r"[^.!?।॥]+(?:[.!?।॥]+|$)")
_TOKEN = re.compile(r"[^\s.,;:!?()\[\]{}\"'“”‘’<>|\\*=+#@&~`^]+")
_DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d)")
_PARTS = re.compile(r"[-/_]+")
_EDGES = "-/_₹$€£%"
_STOP = frozenset("""
a an and any are as at be been by can could did do does for from had has have how i if in into is it
its me my no not of on or our please show so tell than that the their them then there these this those
to was we were what when where which who whom whose why will with would you your yes also about
document documents page pages answer file
""".split())


def _stem(word: str) -> str:
    return word[:5] if len(word) > 5 and word.isascii() and word.isalpha() else word


def _analyse(text: str) -> tuple[set[str], dict[str, set[str]]]:
    """(words, {compound: its parts}) — "12-mar-2027" is a word and so are its parts."""
    words, compounds = set(), {}
    for raw in _TOKEN.findall(_DIGIT_COMMA.sub("", text.casefold())):
        token = raw.strip(_EDGES)
        if not token:
            continue
        parts = {_stem(part) for part in _PARTS.split(token) if _useful(part)}
        if len(parts) > 1 or (parts and _stem(token) not in parts):
            compounds[_stem(token)] = parts
        words.update({_stem(token)} | parts if _useful(token) else parts)
    return words, compounds


def _useful(word: str) -> bool:
    return bool(word) and word not in _STOP and (len(word) > 1 or word.isdigit())


def _tokens(text: str) -> set[str]:
    return _analyse(text)[0]


def _weight(word: str) -> float:
    if any(ch.isdigit() for ch in word):
        return 3.0 if len(word) >= 3 else 1.0   # "2027", "HSP-77" vs a stray "2"
    return 1.0


def _pieces(text: str) -> list[tuple[int, int]]:
    """(start, end) of every non-blank line, long ones as sentences, trimmed."""
    spans = []
    for line in _PIECE.finditer(text):
        parts = [line.span()] if len(line.group()) <= _LONG_LINE else [
            (line.start() + m.start(), line.start() + m.end()) for m in _SENTENCE.finditer(line.group())]
        for start, end in parts:
            chunk = text[start:end]
            if chunk.strip():
                lead = len(chunk) - len(chunk.lstrip())
                spans.append((start + lead, start + len(chunk.rstrip())))
    return spans


def find_highlights(page_text: str, answer: str, question: str = "") -> list[list[int]]:
    page_text = page_text or ""
    wanted = _tokens(answer or "")
    asked = _tokens(question or "") - wanted
    if not page_text.strip() or not (wanted or asked):
        return []
    scored = []
    for start, end in _pieces(page_text):
        words, compounds = _analyse(page_text[start:end])
        matched = words & wanted
        for whole, parts in compounds.items():
            if whole in matched:
                matched -= parts     # an ID matched whole counts once, not once per part
        score = sum(_weight(word) for word in matched) + 0.5 * len(words & asked)
        if score >= MIN_SCORE:
            scored.append((score, start, end))
    if not scored:
        return []
    best = max(score for score, _, _ in scored)
    strongest = sorted((item for item in scored if item[0] >= best * RELATIVE), key=lambda item: -item[0])
    ranges: list[list[int]] = []
    for start, end in sorted((start, end) for _, start, end in strongest[:MAX_PIECES]):
        gap = page_text[ranges[-1][1]:start] if ranges else "x"
        if not gap.strip() and gap.count("\n") <= 1:
            ranges[-1][1] = end      # the very next line or sentence: one highlight
        else:
            ranges.append([start, end])
    return ranges

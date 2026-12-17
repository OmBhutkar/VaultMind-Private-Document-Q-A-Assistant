"""
Finds the dated actions in a document's text: a date, and what it is for.

Input is the cleaned text modules/text_processing already produces, read the
way modules/extractive.py reads it — `parse_fields()` turns every line into
{label, value, row, header} — so labels are the document's own words. Three
shapes of line are understood:

  field    "Expiry Date: 09-Feb-2027"      the LABEL says what the date is
  schedule "10-Mar-2027 — Match: A vs B"   a table row that starts with a date,
                                           in a table with an event column
  prose    "... valid until 31-Dec-2026"   a keyword right before the date

A date with no words saying what it is for is never an alert, and neither is
an action word with no date: "Premium: Rs. 15,000" and "valid for one year"
produce nothing. All word lists live in alerts/alert_rules.py.
"""

from __future__ import annotations

import logging
import re

from alerts import alert_rules as rules
from alerts import date_parser
from alerts.models import Candidate
from modules import text_processing

logger = logging.getLogger(__name__)

_WORD = re.compile(r"[A-Za-z0-9&]+")
_MAX_SUBJECT = 120


def subject_from_label(label: str) -> str:
    """The part of a label that isn't the action: "PUC Expiry Date" -> "PUC",
    "Expiry Date" -> ""."""
    words = [w for w in _WORD.findall(label or "") if w.lower() not in rules.LABEL_FILLER_WORDS]
    return " ".join(words)


def _date_for(rule: rules.LabelRule, value: str):
    span = date_parser.date_range(value)
    if span:
        return span[1] if rule.range_end else span[0]
    if rule.needs_range:
        return None          # "Policy Period: 10-Feb-2026" alone is a start, not an expiry
    return date_parser.first_date(value)


def _action_for_text(text: str) -> str | None:
    """The action an event description spells out ("Last date of registration"), if any."""
    if rules.IGNORE_LABELS.search(text):
        return None
    for rule in rules.LABEL_RULES:
        if rule.action in rules.PROSE_ACTIONS and not rule.needs_range and rule.pattern.search(text):
            return rule.action
    return None


def _from_field(field: dict, category: str | None, page: int) -> list[Candidate]:
    rule = rules.classify_label(field["label"])
    if rule is None:
        return []
    when = _date_for(rule, field["value"])
    if when is None:
        return []
    action = rules.DOC_TYPE_ACTIONS.get((category, rule.action), rule.action)
    return [Candidate(action, when, field["label"], subject_from_label(field["label"]), "", page)]


def _from_schedule_row(fields: list[dict], page: int) -> list[Candidate]:
    """A table row that starts with a date, in a table with a column that
    names the event (Match, Milestone, Event, Exam ...)."""
    row = fields[0].get("row")
    when = date_parser.only_date(row) if row else None
    if when is None:
        return []
    cells = [(f["header"], f["value"]) for f in fields if f.get("header")]
    event = next(((h, v) for h, v in cells if rules.EVENT_ROW_HEADERS.search(h)), None)
    if event is None:
        return []
    header, subject = event
    time = next((v for h, v in cells if rules.TIME_HEADERS.search(h)), "")
    action = _action_for_text(subject) or "event"
    return [Candidate(action, when, f"{row} {header}", subject[:_MAX_SUBJECT], time, page)]


def _from_prose(text: str, page: int, flat: str = "", base: int | None = None) -> list[Candidate]:
    """A keyword followed (after at most a few filler words) by a date. With the page
    as one string (`flat`) and where `text` starts in it (`base`), the candidate also
    carries the whole sentence the date is in — what it is that expires, in the
    document's own words, even when the sentence is wrapped over several lines."""
    out = []
    for match in date_parser.find_dates(text):
        before = text[:match.start]
        for rule in rules.LABEL_RULES:
            if rule.action not in rules.PROSE_ACTIONS or rule.needs_range:
                continue
            hit = next((h for h in rule.pattern.finditer(before)
                        if rules.PROSE_FILLER.match(before[h.end():])), None)
            if hit:
                context = sentence_around(flat, base + match.start) if base is not None else ""
                out.append(Candidate(rule.action, match.date, hit.group(0).strip(), "", "", page, context))
                break
    return out


# Words a full stop follows without ending the sentence ("Policy No. HSP-2024-88213").
_ABBREVIATIONS = {"no", "nos", "rs", "dr", "mr", "mrs", "ms", "st", "vs", "etc", "ltd", "pvt", "co", "inc",
                  "approx", "dept", "govt", "ref", "sr", "jr", "fig", "vol", "pg", "ph", "tel", "mob", "a/c"}
_MAX_CONTEXT = 300


def _ends_sentence(text: str, i: int) -> bool:
    """Whether the character at i ends a sentence: a line break between paragraphs,
    ! or ?, or a full stop followed by a space that is not after an abbreviation or
    a lone initial (decimals and dates like 15.10.2026 have no space after the dot)."""
    char = text[i]
    if char in "\n!?":
        return True
    if char != "." or (i + 1 < len(text) and not text[i + 1].isspace()):
        return False
    start = i
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] == "/"):
        start -= 1
    word = text[start:i].lower()
    return word not in _ABBREVIATIONS and not (len(word) == 1 and word.isalpha())


def sentence_around(text: str, index: int) -> str:
    """The sentence of `text` that contains position `index` (brackets never split
    one), whitespace tidied, at most _MAX_CONTEXT characters around the index."""
    if not text or not 0 <= index < len(text):
        return ""
    start, depth = 0, 0
    for i in range(index - 1, -1, -1):
        if text[i] == ")":
            depth += 1
        elif text[i] == "(":
            depth = max(0, depth - 1)
        elif depth == 0 and _ends_sentence(text, i):
            start = i + 1
            break
    end, depth = len(text), 0
    for i in range(index, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and _ends_sentence(text, i):
            end = i + (text[i] != "\n")
            break
    if end - start > _MAX_CONTEXT:
        start, end = max(start, index - 200), min(end, index + 100)
    return " ".join(text[start:end].split())


def _flatten(lines: list[str]) -> tuple[str, list[int]]:
    """The page as one string — lines joined by spaces, a blank line kept as a
    paragraph break — and where each line starts in it."""
    parts, offsets, position = [], [], 0
    for line in lines:
        piece = line + " " if line else "\n"
        offsets.append(position)
        parts.append(piece)
        position += len(piece)
    return "".join(parts), offsets


def detect_page(text: str, category: str | None = None, page: int = 1) -> list[Candidate]:
    """Every dated action on one page of cleaned text."""
    found: list[Candidate] = []
    lines = [line.strip() for line in (text or "").splitlines()]
    flat, offsets = _flatten(lines)
    for line, offset in zip(lines, offsets):
        if not line:
            continue
        fields = text_processing.parse_fields(line)
        if not fields:
            found += _from_prose(line, page, flat, offset)
            continue
        found += _from_schedule_row(fields, page)
        for field in fields:
            if field.get("row") and date_parser.only_date(field["row"]):
                continue                     # a schedule row: handled above
            candidates = _from_field(field, category, page)
            if not candidates and not field.get("row"):
                at = line.find(field["value"])                   # "Note: payment due on ..."
                candidates = _from_prose(field["value"], page, flat, offset + at if at >= 0 else None)
            found += candidates
    return found


def detect_document(pages: list[dict], category: str | None = None) -> list[Candidate]:
    """Every dated action in a document, each once (the same action, date and
    subject found twice — a header repeated on every page — is one)."""
    seen: set[tuple] = set()
    found: list[Candidate] = []
    for page in pages or []:
        # an intentionally empty cleaned page (only watermarks) has nothing to find —
        # its raw text is only for pages that were never cleaned
        text = (page["clean_text"] if "clean_text" in page else page.get("text")) or ""
        for c in detect_page(text, category, page.get("page_number", 1)):
            key = (c.action_type, c.date, c.subject.lower())
            if key not in seen:
                seen.add(key)
                found.append(c)
    return found

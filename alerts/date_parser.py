"""
Finds dates that are explicitly written in text and turns them into real dates.

It never guesses. These produce NO date: a month without a day ("November
2027"), a two-digit year ("09/02/27" — which century?), an impossible date
("31-Feb-2026", "12/25/2026" read day-first), a date glued into an identifier
("MSI/MOT/2026/12/05") and anything not written out in one of the formats below.

Formats (month names in English, case-insensitive):
    01-Oct-2026   1 October 2026   1st Oct, 2026   October 1, 2026
    01/10/2026    01-10-2026       01.10.2026      (day first — alert_rules.DATE_ORDER)
    2026-10-01
Digits of any script count ("०१-१०-२०२६").
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date

from alerts import alert_rules

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
    "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))

# Not glued to an identifier on either side: no word character, "/", "." or "-"
# before, and no further digits (or "-1", "/2") after.
_BEFORE = r"(?<![\w/.\-])"
_AFTER = r"(?!\d)(?![/\-]\d)"

_DAY_MONTH_YEAR = re.compile(
    rf"{_BEFORE}(\d{{1,2}})(?:st|nd|rd|th)?[\s\-/.]*({_MONTH})\.?,?[\s\-/.]*(\d{{4}}){_AFTER}",
    re.IGNORECASE)
_MONTH_DAY_YEAR = re.compile(
    rf"{_BEFORE}({_MONTH})\.?[\s\-/.]*(\d{{1,2}})(?:st|nd|rd|th)?,?[\s\-/.]*(\d{{4}}){_AFTER}",
    re.IGNORECASE)
_NUMERIC = re.compile(rf"{_BEFORE}(\d{{1,2}})([-/.])(\d{{1,2}})\2(\d{{4}}){_AFTER}")
_ISO = re.compile(rf"{_BEFORE}(\d{{4}})([-/.])(\d{{1,2}})\2(\d{{1,2}}){_AFTER}")

_MIN_YEAR, _MAX_YEAR = 1900, 2100

_RANGE_CONNECTOR = re.compile(r"^\s*(to|till|until|thru|through|-|–|—)\s*$", re.IGNORECASE)
_WEEKDAY = re.compile(r"\b(mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)(day|sday|nesday|rsday|urday)?\b",
                      re.IGNORECASE)
_TIME = re.compile(r"\b\d{1,2}[:.]\d{2}\s*(am|pm)?\b|\b\d{1,2}\s*(am|pm)\b", re.IGNORECASE)


@dataclass(frozen=True)
class DateMatch:
    date: date
    start: int
    end: int
    text: str


def _ascii_digits(text: str) -> str:
    """Same length as the input, so match positions stay valid."""
    return "".join(str(unicodedata.digit(c)) if c.isdecimal() and not c.isascii() else c
                   for c in text)


def _make(year: int, month: int, day: int) -> date | None:
    if not _MIN_YEAR <= year <= _MAX_YEAR:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def find_dates(text: str) -> list[DateMatch]:
    """Every valid explicit date in `text`, in reading order."""
    text = text or ""
    scan = _ascii_digits(text)
    found: list[DateMatch] = []

    for m in _DAY_MONTH_YEAR.finditer(scan):
        d = _make(int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1)))
        if d:
            found.append(DateMatch(d, m.start(), m.end(), text[m.start():m.end()]))
    for m in _MONTH_DAY_YEAR.finditer(scan):
        d = _make(int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2)))
        if d:
            found.append(DateMatch(d, m.start(), m.end(), text[m.start():m.end()]))
    for m in _NUMERIC.finditer(scan):
        first, second = int(m.group(1)), int(m.group(3))
        day, month = (first, second) if alert_rules.DATE_ORDER == "DMY" else (second, first)
        d = _make(int(m.group(4)), month, day)
        if d:
            found.append(DateMatch(d, m.start(), m.end(), text[m.start():m.end()]))
    for m in _ISO.finditer(scan):
        d = _make(int(m.group(1)), int(m.group(3)), int(m.group(4)))
        if d:
            found.append(DateMatch(d, m.start(), m.end(), text[m.start():m.end()]))

    found.sort(key=lambda match: (match.start, -(match.end - match.start)))
    kept: list[DateMatch] = []
    for match in found:
        if not kept or match.start >= kept[-1].end:
            kept.append(match)
    return kept


def parse_date(text: str) -> str | None:
    """The first explicit date in `text` as YYYY-MM-DD, or None."""
    matches = find_dates(text)
    return matches[0].date.isoformat() if matches else None


def first_date(text: str) -> date | None:
    matches = find_dates(text)
    return matches[0].date if matches else None


def date_range(text: str) -> tuple[date, date] | None:
    """(start, end) when the text starts with "<date> to <date>" (also till,
    until, through, "-"), else None."""
    matches = find_dates(text)
    if len(matches) < 2:
        return None
    a, b = matches[0], matches[1]
    if _RANGE_CONNECTOR.match(text[a.end:b.start]) and a.date <= b.date:
        return a.date, b.date
    return None


def only_date(text: str) -> date | None:
    """The date when `text` is nothing but one date (a weekday and a time of
    day may come with it) — what a schedule's first column looks like."""
    matches = find_dates(text)
    if len(matches) != 1:
        return None
    rest = text[:matches[0].start] + " " + text[matches[0].end:]
    rest = _TIME.sub(" ", _WEEKDAY.sub(" ", rest))
    return matches[0].date if not re.search(r"\w", rest) else None

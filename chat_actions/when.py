"""
Dates the way people say them in chat.

    parse(text, today) -> When | None

    "on 5 November 2026", "20/11/2026"   an exact day (alerts/date_parser formats)
    "on 5 Nov", "5th november"            the next 5 November
    "on the 20th"                         the next 20th
    "today", "tomorrow", "day after tomorrow"
    "in 3 days", "after 2 weeks", "a month from now", "next week", "next month"
    "on monday", "next friday"
    "end of the month", "end of next month"
    "30 days before it expires", "a week before the due date", "on the expiry date"
        -> When(before=(30, "day"), event="expiry"): counted back from the
           document's own date, which the caller looks up (service._event_date).

`span` is where the date words sit in the text, so they can be left out of a title.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta

from alerts import date_parser

_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
            "thirty": 30, "forty": 40, "forty five": 45, "fifty": 50, "sixty": 60, "ninety": 90,
            "couple of": 2, "a couple of": 2, "few": 3, "a few": 3}
_NUM = r"(\d{1,3}|" + "|".join(sorted((re.escape(k) for k in _NUMBERS), key=len, reverse=True)) + r")"
_UNIT = r"(day|week|month|year)s?"
_MONTHS = {"jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
           "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9,
           "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12}
_MONTH = "|".join(sorted(_MONTHS, key=len, reverse=True))
_WEEKDAYS = {"monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1, "wednesday": 2, "wed": 2,
             "thursday": 3, "thu": 3, "thurs": 3, "friday": 4, "fri": 4, "saturday": 5, "sat": 5,
             "sunday": 6, "sun": 6}
_WEEKDAY = "|".join(sorted(_WEEKDAYS, key=len, reverse=True))
_EVENT = r"(expir\w*|expiry|due(?:\s+date)?|renew\w*|lapse\w*|valid\w*|end\w*|deadline)"

_BEFORE = re.compile(rf"\b{_NUM}\s+{_UNIT}\s+(?:before|prior\s+to|ahead\s+of|earlier\s+than)\b", re.I)
_BEFORE_PLAIN = re.compile(rf"\bbefore\b[^.]*?\b{_EVENT}", re.I)
_ON_EVENT = re.compile(rf"\b(?:on|at)\s+(?:the\s+)?(?:day\s+(?:it|of)\b[^.]*?|{_EVENT}(?:\s+date|\s+day)?)\b"
                       rf"|\bwhen\s+(?:it|the\s+\w+|my\s+\w+)\s+{_EVENT}", re.I)
_EVENT_WORD = re.compile(_EVENT, re.I)
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH})\b\.?", re.I)
_MONTH_DAY = re.compile(rf"\b({_MONTH})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", re.I)
_ORDINAL = re.compile(r"\b(?:on\s+)?the\s+(\d{1,2})(?:st|nd|rd|th)\b|\bon\s+(\d{1,2})(?:st|nd|rd|th)\b", re.I)
_IN = re.compile(rf"\b(?:in|after|within)\s+{_NUM}\s+{_UNIT}\b|\b{_NUM}\s+{_UNIT}\s+from\s+(?:now|today)\b", re.I)
_NEXT = re.compile(r"\bnext\s+(week|month|year)\b", re.I)
_RELATIVE_DAY = re.compile(r"\b(day\s+after\s+tomorrow|tomorrow|tmrw|tmr|today|tonight)\b", re.I)
_ON_WEEKDAY = re.compile(rf"\b(next|this|on|coming)\s+({_WEEKDAY})\b", re.I)
_END_OF = re.compile(r"\bend\s+of\s+(?:the\s+|this\s+)?(next\s+)?(month|year)\b", re.I)


@dataclass
class When:
    date: date | None = None
    before: tuple[int, str] | None = None
    event: str = "expiry"
    span: tuple[int, int] | None = None


def _number(text: str) -> int:
    text = text.lower().strip()
    return int(text) if text.isdigit() else _NUMBERS.get(text, 1)


def add_months(day: date, months: int) -> date:
    month = day.month - 1 + months
    year = day.year + month // 12
    month = month % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def shift(day: date, amount: int, unit: str) -> date:
    unit = unit.lower().rstrip("s")
    if unit == "day":
        return day + timedelta(days=amount)
    if unit == "week":
        return day + timedelta(weeks=amount)
    if unit == "month":
        return add_months(day, amount)
    return add_months(day, 12 * amount)


def _event_name(text: str) -> str:
    found = _EVENT_WORD.search(text or "")
    word = (found.group(1) if found else "expiry").lower()
    if word.startswith("due") or word == "deadline":
        return "due"
    if word.startswith("renew"):
        return "renewal"
    return "expiry"


def _next_day_month(day: int, month: int, today: date) -> date | None:
    for year in (today.year, today.year + 1):
        try:
            candidate = date(year, month, day)
        except ValueError:
            return None
        if candidate >= today:
            return candidate
    return None


def parse(text: str, today: date) -> When | None:
    if not text:
        return None
    found = _BEFORE.search(text)
    if found:
        return When(before=(_number(found.group(1)), found.group(2).lower()),
                    event=_event_name(text[found.end():]), span=(found.start(), len(text)))
    found = _ON_EVENT.search(text)
    if found:
        return When(before=(0, "day"), event=_event_name(found.group(0)), span=found.span())
    found = _BEFORE_PLAIN.search(text)
    if found:   # "before my passport expires": a month ahead, said in the confirmation
        return When(before=(30, "day"), event=_event_name(found.group(0)), span=(found.start(), len(text)))

    exact = date_parser.find_dates(text)
    if exact:
        return When(date=exact[0].date, span=(exact[0].start, exact[0].end))
    found = _DAY_MONTH.search(text)
    if found:
        day = _next_day_month(int(found.group(1)), _MONTHS[found.group(2).lower()], today)
        if day:
            return When(date=day, span=found.span())
    found = _MONTH_DAY.search(text)
    if found:
        day = _next_day_month(int(found.group(2)), _MONTHS[found.group(1).lower()], today)
        if day:
            return When(date=day, span=found.span())
    found = _RELATIVE_DAY.search(text)
    if found:
        word = found.group(1).lower()
        offset = 2 if word.startswith("day after") else 1 if word in {"tomorrow", "tmrw", "tmr"} else 0
        return When(date=today + timedelta(days=offset), span=found.span())
    found = _IN.search(text)
    if found:
        amount, unit = (found.group(1), found.group(2)) if found.group(1) else (found.group(3), found.group(4))
        return When(date=shift(today, _number(amount), unit), span=found.span())
    found = _NEXT.search(text)
    if found:
        return When(date=shift(today, 1, found.group(1)), span=found.span())
    found = _ON_WEEKDAY.search(text)
    if found:
        target = _WEEKDAYS[found.group(2).lower()]
        ahead = (target - today.weekday()) % 7 or 7     # "on monday" on a Monday: the next one
        return When(date=today + timedelta(days=ahead), span=found.span())
    found = _END_OF.search(text)
    if found:
        base = add_months(today, 1) if found.group(1) and found.group(2).lower() == "month" else today
        if found.group(2).lower() == "year":
            year = today.year + (1 if found.group(1) else 0)
            return When(date=date(year, 12, 31), span=found.span())
        return When(date=date(base.year, base.month, calendar.monthrange(base.year, base.month)[1]),
                    span=found.span())
    found = _ORDINAL.search(text)
    if found:
        day = int(found.group(1) or found.group(2))
        for months in (0, 1, 2):
            month_start = add_months(today.replace(day=1), months)
            if day <= calendar.monthrange(month_start.year, month_start.month)[1]:
                candidate = month_start.replace(day=day)
                if candidate >= today:
                    return When(date=candidate, span=found.span())
    return None

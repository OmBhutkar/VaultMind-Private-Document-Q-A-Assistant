"""
"Add to Calendar" for one alert, without any calendar library:

    google_calendar_url(alert) -> str                        what the button opens: Google
                                                             Calendar, the event filled in
    build_ics(alert, now=None) -> str                        the same event as a standard
                                                             iCalendar file (RFC 5545), for
                                                             Outlook / Apple Calendar via
                                                             GET /api/alerts/<id>/calendar.ics
    filename(alert) -> str                                   e.g. "car-insurance-2026-expiry-2026-10-15.ics"

The event is an ALL-DAY event on the alert's own date — exactly the date read from the
document (Alert.date), never shifted by a time zone: all-day dates have none
(DTSTART;VALUE=DATE). It says what type of date it is ("PUC expiry", "Extended warranty
expiry", "Registration deadline" — kind()), the date as the document writes it, the
document's own sentence about it when the date came from one, and the document's name;
the .ics adds two reminders, a week and a day before. Its UID is the alert's stable id,
so importing it again updates the same event instead of adding a second one.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime, timedelta, timezone
from urllib.parse import quote, urlencode

APP_NAME = "Document AI"


def _text(value: str) -> str:
    """RFC 5545 TEXT escaping: backslash, semicolon, comma, and newlines."""
    return (str(value or "").replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")
            .replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n"))


def _fold(line: str) -> str:
    """A content line folded at 75 octets (RFC 5545 §3.1), never inside a UTF-8
    character — Tamil, Hindi and ₹ are several bytes each."""
    out, current, size = [], "", 0
    for char in line:
        width = len(char.encode("utf-8"))
        limit = 75 if not out else 74          # continuation lines start with one space
        if size + width > limit:
            out.append(current)
            current, size = "", 0
        current += char
        size += width
    out.append(current)
    return "\r\n ".join(out)


def _get(alert, name: str, default=""):
    return alert.get(name, default) if isinstance(alert, dict) else getattr(alert, name, default)


_DETERMINERS = {"the", "a", "an", "your", "our", "my", "this", "that", "these", "those", "its", "their", "his", "her"}
_PRONOUNS = {"i", "we", "you", "they", "he", "she", "it", "us", "them", "me", "him", "one", "someone", "everyone"}
# Where the thing that expires stops and the rest of the sentence begins.
_PHRASE_END = re.compile(r"\s(?:on|of|for|in|at|with|from|under|to|by|is|are|was|were|will|shall|has|have|"
                         r"must|should|can|would|which|who)\b", re.IGNORECASE)
_CLAUSE_START = re.compile(r"[:;,]|\b(?:that|note|please|kindly|as per|per)\b", re.IGNORECASE)


def _kind_from_sentence(sentence: str, keyword: str) -> str:
    """What the sentence says expires (or is due ...): "The extended warranty on this
    vehicle (...) expires on 15-Oct-2026" -> "extended warranty"; "Please note that
    your PUC certificate expires on ..." -> "PUC certificate". "" when unclear."""
    at = sentence.lower().find((keyword or "").lower()) if keyword else -1
    if at <= 0:
        return ""
    before = re.sub(r"\([^)]*\)", " ", sentence[:at])                # parentheticals out
    before = _CLAUSE_START.split(before)[-1]                           # the last clause before it
    before = _PHRASE_END.split(" " + before, maxsplit=1)[0]            # the noun phrase it starts with
    words = re.findall(r"[\w'’/&-]+", before)
    while words and words[0].lower() in _DETERMINERS:
        words.pop(0)
    if not 0 < len(words) <= 5 or words[0].lower() in _PRONOUNS:   # "we bought last year": not a thing
        return ""
    return " ".join(words)


def kind(alert) -> str:
    """What type of expiry (deadline, renewal ...) this is, in a few words: "PUC
    expiry", "Extended warranty expiry", "Registration deadline" — from the label's
    subject, else from the document's sentence, else the document's type. The user's
    own reminder is called what they called it ("Renew passport")."""
    if _get(alert, "custom", False) and _get(alert, "subject"):
        subject = _get(alert, "subject")
        return subject[0].upper() + subject[1:]
    label = _get(alert, "action_label") or "Date"
    what = (_get(alert, "subject") or _kind_from_sentence(_get(alert, "context"), _get(alert, "source_field"))
            or ("" if _get(alert, "document_type") in ("", "Other") else _get(alert, "document_type")))
    if not what:
        return label
    phrase = f"{what} {label.lower()}"
    return phrase[0].upper() + phrase[1:]


def _summary(alert) -> str:
    """"PUC expiry: Car Insurance 2026" — what happens, to which document."""
    return f"{kind(alert)}: {_get(alert, 'title')}"


def _description(alert) -> str:
    """A few plain lines: what it is and when (the date exactly as the document writes
    it), the document's own sentence about it, and which document."""
    lines = [f"{kind(alert)} on {_get(alert, 'date_display')}."]
    if _get(alert, "context"):
        lines.append(f'"{_get(alert, "context")}"')
    if _get(alert, "detail"):
        lines.append(_get(alert, "detail"))
    document_type = _get(alert, "document_type")
    lines.append(f"Document: {_get(alert, 'document_name')}"
                 + (f" ({document_type})" if document_type and document_type != "Other" else ""))
    lines.append(f"Added from {APP_NAME} alerts.")
    return "\n".join(lines)


def build_ics(alert, now: datetime | None = None) -> str:
    """The .ics text for one alert (an Alert or its to_dict())."""
    day = date.fromisoformat(_get(alert, "date"))           # exactly the document's date
    stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    title = _summary(alert)
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        f"PRODID:-//{APP_NAME}//Alerts//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "BEGIN:VEVENT",
        f"UID:{_get(alert, 'id')}@document-ai.local",
        f"DTSTAMP:{stamp}",
        f"DTSTART;VALUE=DATE:{day:%Y%m%d}",
        f"DTEND;VALUE=DATE:{day + timedelta(days=1):%Y%m%d}",   # all-day: the end is exclusive
        f"SUMMARY:{_text(title)}",
        f"DESCRIPTION:{_text(_description(alert))}",
    ]
    if _get(alert, "document_type"):
        lines.append(f"CATEGORIES:{_text(_get(alert, 'document_type'))}")
    lines += ["TRANSP:TRANSPARENT"]                                 # does not block the day as busy
    for before in ("-P7D", "-P1D"):
        lines += ["BEGIN:VALARM", "ACTION:DISPLAY", f"TRIGGER:{before}",
                  f"DESCRIPTION:{_text(title)}", "END:VALARM"]
    lines += ["END:VEVENT", "END:VCALENDAR"]
    return "\r\n".join(_fold(line) for line in lines) + "\r\n"


GOOGLE_CALENDAR = "https://calendar.google.com/calendar/render"


def google_calendar_url(alert) -> str:
    """
    Google Calendar's own "create event" link for the alert — what "Add to Calendar"
    opens: Google Calendar in a new tab, in the Google account signed in to that
    browser, with the event filled in (what type of expiry it is, the exact date as an
    all-day event, the document's own sentence about it). The user presses Save there; nothing is
    downloaded and no Google sign-in is set up in this app. Google adds its own
    default reminders (a link cannot set them).
    """
    day = date.fromisoformat(_get(alert, "date"))           # exactly the document's date
    params = {
        "action": "TEMPLATE",
        "text": _summary(alert),
        "dates": f"{day:%Y%m%d}/{day + timedelta(days=1):%Y%m%d}",   # all-day: the end is exclusive
        "details": _description(alert),
    }
    return f"{GOOGLE_CALENDAR}?{urlencode(params, quote_via=quote)}"


def _slug(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")[:60]


def filename(alert) -> str:
    """A file name that says what it is, ASCII only (any language's title is fine in
    the file itself)."""
    parts = [_slug(_get(alert, "title")) or "alert", _slug(_get(alert, "action_label")), _get(alert, "date")]
    return "-".join(part for part in parts if part) + ".ics"

"""
The dates in the user's information that need action -> the existing Alerts.

    for_document(user_id, record) -> [event, ...]
        Every alert this note or file produces — the Alerts system's own reading of its
        text (alerts/action_detector: expiry, renewal, warranty, due dates...) plus the
        reminders made from a note's wording below — each with its Google Calendar link
        and its .ics download (alerts/calendar_export, /api/alerts/<id>/calendar.ics).
    remind_from_text(user_id, record, text) -> [reminder_id, ...]
        For a typed or spoken note only: a sentence that names something to act on
        ("appointment", "service due", "PUC expires", "renew", "deadline"...) and a date
        the Alerts system didn't already pick up — "on 5 Nov" (no year), "tomorrow", "next
        Monday", "in 6 months", or an exact date beside a word the rules don't know —
        becomes one of the user's own reminders (alerts/custom_reminders) on that date.

Nothing is invented: a date comes only from the user's own words (relative ones counted
from the day the note is saved), and a sentence without an action word or without a
date makes no alert. Past dates make none either.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime

from flask import url_for

from alerts import alert_service, calendar_export, custom_reminders, date_parser
from chat_actions import when as when_mod
from modules import document_manager

logger = logging.getLogger(__name__)

_ACTIONABLE = re.compile(
    r"\b(expir\w*|renew\w*|warranty|due|deadline|last\s+date|valid\s+(?:till|until|upto|up\s+to)|"
    r"next\s+service|service\s+(?:due|on|date)|servicing\s+(?:due|on)|puc|appointment|meeting|"
    r"check-?up|vaccin\w*|exam\w*|interview|submit\w*|pay\s+(?:by|before|on)|payment|emi|"
    r"remind\w*|booking|booked|visit|follow-?up|hearing|insurance\s+ends|ends\s+on)\b"
    r"|समाप्ति|समाप्ती|नवीनीकरण|नूतनीकरण|देय|अपॉइंटमेंट|मुदत|संपण|காலாவதி|புதுப்பி|சந்திப்பு",
    re.IGNORECASE)
_SENTENCE = re.compile(r"[^.!?\n।]+[.!?।]?")


def _alert_event(alert) -> dict:
    # A date read from a sentence is best described by that sentence ("PUC expires on
    # 12 Dec 2026"); a reminder by its own title; otherwise what the alert is about.
    sentence = " ".join((alert.context or "").split())[:120]
    return {
        "id": alert.id,
        "title": (alert.subject if alert.custom else sentence or alert.subject) or alert.title,
        "label": alert.action_label,
        "date": alert.date,
        "date_display": alert.date_display,
        "custom": bool(alert.custom),
        "google_url": calendar_export.google_calendar_url(alert),
        "ics_url": url_for("alerts.alert_calendar", alert_id=alert.id),
    }


def _derived(user_id: str, record: dict) -> list:
    pages = document_manager.get_document_text(user_id, record["document_id"]) or []
    return alert_service.alerts_for_document(record, pages, date.today(), datetime.now().isoformat())


def for_document(user_id: str, record: dict) -> list[dict]:
    alerts = list(_derived(user_id, record))
    mine = set(record.get("auto_reminders") or [])
    if mine:
        now = datetime.now().isoformat()
        for entry in custom_reminders.entries(user_id):
            if entry["id"] in mine:
                built = custom_reminders.build_alert(entry, record, date.today(), now)
                if built:
                    alerts.append(built)
    alerts.sort(key=lambda a: a.date)
    return [_alert_event(a) for a in alerts]


def _title(sentence: str, span) -> str:
    text = sentence if not span else sentence[:span[0]] + " " + sentence[span[1]:]
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+(?:on|by|at|in|from|before|is|for)\s*([,.!?।]|$)", r"\1", text)
    text = text.strip(" ,.;:-!?।")
    return (text[:1].upper() + text[1:])[:120] or "Reminder"


def remind_from_text(user_id: str, record: dict, text: str) -> list[str]:
    today = date.today()
    derived = {a.date for a in _derived(user_id, record)}
    made, seen = [], set()
    for match in _SENTENCE.finditer(text or ""):
        sentence = match.group().strip()
        if not sentence or not _ACTIONABLE.search(sentence):
            continue
        exact = date_parser.find_dates(sentence)
        if exact:
            found = [(m.date, (m.start, m.end)) for m in exact]
        else:
            parsed = when_mod.parse(sentence, today)
            found = [(parsed.date, parsed.span)] if parsed and parsed.date else []
        for day, span in found:
            if day < today or day.isoformat() in derived:
                continue           # past, or the Alerts system already has it from the text
            try:
                title = custom_reminders.clean_title(_title(sentence, span))
                if (day, title.casefold()) in seen:
                    continue       # the same reminder twice (a title repeating its details)
                seen.add((day, title.casefold()))
                made.append(custom_reminders.add(user_id, record["document_id"], title, day))
            except custom_reminders.ReminderError:
                logger.info("Skipped a reminder from a note: %r", sentence[:80])
    return made


def forget_reminders(user_id: str, record: dict) -> None:
    """A note is being rewritten: the reminders made from its old words go."""
    for reminder_id in record.get("auto_reminders") or []:
        custom_reminders.remove(user_id, reminder_id)

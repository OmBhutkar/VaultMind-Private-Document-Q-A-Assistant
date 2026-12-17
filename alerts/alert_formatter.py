"""
Turns a dated action into a dashboard alert: how many days away it is, what to
say about it (alert_rules.message_for) and how urgent it is
(alert_rules.severity_for). Pure functions of their arguments — `today` is
always passed in, so nothing here reads the clock.
"""

from __future__ import annotations

import hashlib
import os
import re
from datetime import date

from alerts import alert_rules as rules
from alerts.models import Alert, Candidate

_WORD = re.compile(r"[A-Za-z0-9]+")


def display_name(filename: str) -> str:
    """"Electricity_Bill.pdf" -> "Electricity Bill"; "car_insurance.pdf" -> "Car Insurance"."""
    stem = os.path.splitext(filename or "")[0]
    name = re.sub(r"[_\s]+", " ", stem).strip()
    if " " not in name:
        name = name.replace("-", " ")
    name = name.strip() or (filename or "Document")
    return name.title() if name.islower() else name


def format_date(value: date) -> str:
    return value.strftime("%d-%b-%Y")


def alert_id(document_id: str, candidate: Candidate) -> str:
    """Stable identity of an alert: the same document, action, date and subject
    is the same alert however often the document is processed."""
    key = f"{document_id}|{candidate.action_type}|{candidate.date.isoformat()}|{candidate.subject.lower()}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def _subject(candidate: Candidate, name: str) -> str:
    """The qualifier worth showing next to the document's name — none when the
    document's own name already says it ("Bill" on "Electricity Bill")."""
    words = {w.lower() for w in _WORD.findall(name)}
    if candidate.subject and all(w.lower() in words for w in _WORD.findall(candidate.subject)):
        return ""
    return candidate.subject


def build_alert(candidate: Candidate, record: dict, today: date, now_iso: str) -> Alert | None:
    """The alert for one dated action of one document, or None when it falls
    outside what is worth showing (alert_rules.is_shown)."""
    days = (candidate.date - today).days
    if not rules.is_shown(candidate.action_type, days):
        return None
    name = display_name(record.get("filename", ""))
    return Alert(
        id=alert_id(record["document_id"], candidate),
        document_id=record["document_id"],
        document_name=record.get("filename", ""),
        document_type=record.get("category", ""),
        action_type=candidate.action_type,
        action_label=rules.ACTIONS[candidate.action_type].label,
        title=name,
        date=candidate.date.isoformat(),
        date_display=format_date(candidate.date),
        days_remaining=days,
        severity=rules.severity_for(days),
        message=rules.message_for(candidate.action_type, days),
        source_field=candidate.source_field,
        subject=_subject(candidate, name),
        detail=candidate.detail,
        page=candidate.page,
        created_at=record.get("uploaded_at", ""),
        updated_at=now_iso,
        context=candidate.context,
    )


def sort_key(alert: Alert) -> tuple:
    """Critical first, then nearest date; ties by title for a stable order."""
    return (rules.SEVERITY_ORDER[alert.severity], alert.date, alert.title.lower(), alert.subject.lower())

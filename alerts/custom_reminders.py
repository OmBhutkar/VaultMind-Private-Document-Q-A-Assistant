"""
Custom reminders: the user's own alert on any of their documents — "Renew passport"
on 15-Oct-2026 — next to the dates the documents themselves produce.

    data/users/<user_id>/documents/alerts_custom.json
    { "<reminder id>": {"document_id", "title", "date": "YYYY-MM-DD", "created_at"} }

A reminder becomes an ordinary Alert (build_alert, action "reminder", custom=True), so
everything alerts can do works on it unchanged: Mark as read, Snooze, Add to Calendar,
the bell count, and the lock rule — a reminder of a locked (Private) document is as
hidden as its other alerts until the document is unlocked (alert_service._compute).
Its id is its own (not derived from the date), so two reminders on the same day are
two alerts, and changing nothing else about a document never touches it.

Only this user's own file is ever read or written; writes replace it atomically, and a
damaged file starts afresh instead of taking the alerts page down. Deleting a
document deletes its reminders (remove_for_document).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from datetime import date, datetime, timedelta

from alerts import alert_formatter
from alerts import alert_rules as rules
from alerts.models import Alert
from utils import file_utils

logger = logging.getLogger(__name__)

ACTION = "reminder"
MAX_TITLE = 120
MAX_YEARS_AHEAD = 10

_lock = threading.Lock()
_ID = re.compile(r"r[0-9a-f]{15}")


class ReminderError(ValueError):
    """A reminder that cannot be saved; the message says why."""


class ReminderLocked(ReminderError):
    """The document is locked and no password was given."""


# --------------------------------------------------------------------------- #
# storage
# --------------------------------------------------------------------------- #

def _path(user_id: str) -> str:
    return file_utils.user_custom_reminders_path(user_id)


def _read(user_id: str) -> dict:
    path = _path(user_id)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        logger.exception("Could not read %s", path)
        return {}
    return data if isinstance(data, dict) else {}


def _write(user_id: str, data: dict) -> None:
    path = _path(user_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + f".{uuid.uuid4().hex[:8]}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def version(user_id: str) -> int:
    """Changes whenever the user's reminders do (alert_service caches on it)."""
    try:
        return os.stat(_path(user_id)).st_mtime_ns
    except OSError:
        return 0


def entries(user_id: str) -> list[dict]:
    """Every reminder: {"id", "document_id", "title", "date", "created_at"}, valid ones only."""
    with _lock:
        data = _read(user_id)
    rows = []
    for reminder_id, entry in data.items():
        if not (isinstance(entry, dict) and _ID.fullmatch(str(reminder_id))):
            continue
        try:
            date.fromisoformat(entry.get("date", ""))
        except (TypeError, ValueError):
            continue
        if entry.get("document_id") and entry.get("title"):
            rows.append({"id": reminder_id, **{k: entry.get(k, "") for k in ("document_id", "title", "date",
                                                                              "created_at")}})
    return rows


def is_custom(alert_id: str) -> bool:
    return bool(_ID.fullmatch(alert_id or ""))


def clean_title(title: str) -> str:
    title = " ".join((title or "").split())
    if not title:
        raise ReminderError("Say what the reminder is for, e.g. “Renew passport”.")
    if len(title) > MAX_TITLE:
        raise ReminderError(f"Keep the reminder under {MAX_TITLE} characters.")
    return title


def clean_date(value: str, today: date) -> date:
    """A YYYY-MM-DD date (what <input type=date> sends) from today on, at most
    MAX_YEARS_AHEAD years ahead."""
    try:
        when = date.fromisoformat((value or "").strip())
    except ValueError:
        raise ReminderError("Choose the date for the reminder.") from None
    # One day of slack: a browser in a time zone behind this server's may still be on
    # "yesterday", and must not be refused the date its own form calls today.
    if when < today - timedelta(days=1):
        raise ReminderError("Choose today or a later date.")
    if when > today + timedelta(days=366 * MAX_YEARS_AHEAD):
        raise ReminderError(f"Choose a date within {MAX_YEARS_AHEAD} years.")
    return when


def add(user_id: str, document_id: str, title: str, when: date) -> str:
    """Stores a reminder (already validated) and returns its id."""
    reminder_id = "r" + uuid.uuid4().hex[:15]
    with _lock:
        data = _read(user_id)
        data[reminder_id] = {"document_id": document_id, "title": title, "date": when.isoformat(),
                             "created_at": datetime.now().isoformat(timespec="seconds")}
        _write(user_id, data)
    return reminder_id


def remove(user_id: str, reminder_id: str) -> dict | None:
    """Deletes one reminder; the stored entry, or None if there was none."""
    with _lock:
        data = _read(user_id)
        entry = data.pop(reminder_id, None)
        if entry is not None:
            _write(user_id, data)
        return entry


def remove_for_document(user_id: str, document_id: str) -> int:
    """A document was deleted: its reminders go with it."""
    with _lock:
        data = _read(user_id)
        kept = {k: v for k, v in data.items() if not (isinstance(v, dict) and v.get("document_id") == document_id)}
        if len(kept) != len(data):
            _write(user_id, kept)
        return len(data) - len(kept)


# --------------------------------------------------------------------------- #
# as an alert
# --------------------------------------------------------------------------- #

def build_alert(entry: dict, record: dict, today: date, now_iso: str) -> Alert | None:
    """The Alert for one reminder of `record`, or None once its date is long past
    (the same display window as every other alert)."""
    when = date.fromisoformat(entry["date"])
    days = (when - today).days
    if not rules.is_shown(ACTION, days):
        return None
    return Alert(
        id=entry["id"],
        document_id=record["document_id"],
        document_name=record.get("filename", ""),
        document_type=record.get("category", ""),
        action_type=ACTION,
        action_label=rules.ACTIONS[ACTION].label,
        title=alert_formatter.display_name(record.get("filename", "")),
        date=when.isoformat(),
        date_display=alert_formatter.format_date(when),
        days_remaining=days,
        severity=rules.severity_for(days),
        message=rules.message_for(ACTION, days),
        source_field="Your reminder",
        subject=entry["title"],
        created_at=entry.get("created_at", ""),
        updated_at=now_iso,
        custom=True,
    )

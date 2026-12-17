"""
Snoozed alerts: "Snooze for N days" — any whole number of days from 1 to 365 the user
types (DEFAULT_DAYS = 7 to start with).

Alerts are derived from the documents on every call (alert_service), so — exactly like
"Mark as read" (completion_store) — a snooze cannot be a flag on an alert: it is
remembered by the alert's stable id, in data/users/<user_id>/documents/alerts_snoozed.json:

    { "<alert id>": { "snooze_until": "YYYY-MM-DD", "snoozed_at": "<iso>", "days": 7 } }

An alert is hidden while today < snooze_until, and is back ON snooze_until. A snooze
never hides an alert past its own date (until_date): snoozing an expiry that is three
days away for 30 days brings it back on the expiry day, not four weeks late. Ended
snoozes are dropped whenever the file is written.

Only this user's own file is ever read or written; writes replace it atomically, and a
damaged file starts afresh instead of taking the alerts page down.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import date, datetime, timedelta

from utils import file_utils

logger = logging.getLogger(__name__)

DEFAULT_DAYS = 7        # what the days box starts with
MIN_DAYS, MAX_DAYS = 1, 365


def valid_days(days) -> bool:
    """A whole number of days from MIN_DAYS to MAX_DAYS (True/False are not numbers)."""
    return isinstance(days, int) and not isinstance(days, bool) and MIN_DAYS <= days <= MAX_DAYS

_lock = threading.Lock()


def _read(user_id: str) -> dict:
    path = file_utils.user_snoozed_alerts_path(user_id)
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
    path = file_utils.user_snoozed_alerts_path(user_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + f".{uuid.uuid4().hex[:8]}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)


def _until(entry) -> date | None:
    try:
        return date.fromisoformat(entry["snooze_until"])
    except (TypeError, KeyError, ValueError):
        return None


def until_date(today: date, days: int, alert_date: date) -> date:
    """When an alert snoozed today for `days` comes back: after `days`, or on its own
    date if that is sooner (a deadline is never hidden past itself)."""
    until = today + timedelta(days=days)
    if today < alert_date < until:
        until = alert_date
    return until


def active(user_id: str, today: date) -> dict[str, date]:
    """{alert id: snooze_until} of the snoozes still running today."""
    with _lock:
        data = _read(user_id)
    snoozed = {}
    for alert_id, entry in data.items():
        until = _until(entry) if isinstance(entry, dict) else None
        if until is not None and until > today:
            snoozed[alert_id] = until
    return snoozed


def snooze(user_id: str, alert_id: str, until: date, days: int, today: date) -> None:
    with _lock:
        data = {alert_id: entry for alert_id, entry in _read(user_id).items()
                if isinstance(entry, dict) and (_until(entry) or today) > today}   # drop ended snoozes
        data[alert_id] = {"snooze_until": until.isoformat(),
                          "snoozed_at": datetime.now().isoformat(timespec="seconds"), "days": days}
        _write(user_id, data)


def unsnooze(user_id: str, alert_id: str) -> bool:
    """Ends a snooze now. False if the alert was not snoozed."""
    with _lock:
        data = _read(user_id)
        if data.pop(alert_id, None) is None:
            return False
        _write(user_id, data)
        return True

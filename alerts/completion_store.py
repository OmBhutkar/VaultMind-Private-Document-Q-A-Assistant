"""
Which alerts a user has marked as read — their "completed events".

Alerts are derived from the documents on every call (alert_service), so "done"
cannot be a flag on an alert: it is remembered here, by the alert's stable id
(alert_formatter.alert_id: document + action + date + subject), in
data/users/<user_id>/documents/alerts_completed.json:

    { "<alert id>": { "completed_at": "<iso>", "alert": { ...Alert.to_dict()... } } }

The alert is stored whole so the Completed list can still describe it after
the document no longer produces it (an event whose day has passed, say). A
renewed document has a new date and so a new id: its alert comes back by itself.

Only this user's own file is ever read or written, and writes replace the file
atomically, the same way modules/document_manager keeps its index.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import datetime

from utils import file_utils

logger = logging.getLogger(__name__)

_lock = threading.Lock()


def _read(user_id: str) -> dict:
    path = file_utils.user_completed_alerts_path(user_id)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        # A damaged file must not take the alerts page down: it starts afresh.
        logger.exception("Could not read %s", path)
        return {}
    return data if isinstance(data, dict) else {}


def _write(user_id: str, data: dict) -> None:
    path = file_utils.user_completed_alerts_path(user_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + f".{uuid.uuid4().hex[:8]}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)


def completed_ids(user_id: str) -> set[str]:
    with _lock:
        return set(_read(user_id))


def entries(user_id: str) -> list[dict]:
    """Every completed alert, the most recently completed first:
    {"id", "completed_at", "alert": {...}}."""
    with _lock:
        data = _read(user_id)
    rows = [{"id": alert_id, "completed_at": str(entry.get("completed_at") or ""),
             "alert": entry.get("alert") or {}}
            for alert_id, entry in data.items() if isinstance(entry, dict)]
    return sorted(rows, key=lambda row: row["completed_at"], reverse=True)


def mark(user_id: str, alert: dict, keep_documents: set[str] | None = None) -> None:
    """Records `alert` (an Alert.to_dict()) as completed; marking it twice keeps
    the first time. `keep_documents`, when given, is every document the user
    still has: entries of any other (deleted) document are dropped on the way."""
    with _lock:
        data = _read(user_id)
        if keep_documents is not None:
            data = {alert_id: entry for alert_id, entry in data.items()
                    if isinstance(entry, dict)
                    and (entry.get("alert") or {}).get("document_id") in keep_documents}
        data.setdefault(alert["id"], {
            "completed_at": datetime.now().isoformat(timespec="seconds"),
            "alert": alert,
        })
        _write(user_id, data)


def unmark(user_id: str, alert_id: str) -> dict | None:
    """Moves an alert back to the open ones. Returns the stored entry, or None
    if it was not completed."""
    with _lock:
        data = _read(user_id)
        entry = data.pop(alert_id, None)
        if entry is not None:
            _write(user_id, data)
        return entry

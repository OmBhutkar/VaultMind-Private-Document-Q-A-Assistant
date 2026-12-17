"""
The service layer: one user's documents -> their alerts, most urgent first.

    documents (modules/document_manager) -> not locked -> newest of each file
      -> dated actions (action_detector) -> alerts (alert_formatter) -> sorted

Reusable from routes, the dashboard, a background job or a future notifier:
nothing here touches Flask. Alerts are DERIVED from the stored documents on
every call (with a small cache keyed on what could change the answer), not kept
in a table of their own — so a document that is deleted, re-categorised or
re-uploaded can never leave a stale alert behind, and processing a document any
number of times yields the same alerts (identity: alert_formatter.alert_id).

Two rules decide which documents count:
  * a locked document (Private + password, not unlocked this session) never
    contributes its content — it must not surface without its password, the
    same rule chat follows (modules/retrieval.locked_document_ids).
    get_locked_documents() says only THAT such a document has alerts (its name
    and how many), so the alerts page can ask for the password;
  * of several uploads with the same file name, only the newest does, so
    uploading a renewed "Health Insurance.pdf" replaces the old expiry instead
    of sitting beside it — whether or not the newest is locked.

An alert the user has marked as read (complete()) is remembered by its id in
alerts/completion_store and leaves get_alerts(); get_completed() lists them.
A snoozed one (snooze()) is remembered with its snooze_until in alerts/
snooze_store and leaves get_alerts() until that day; get_snoozed() lists them.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from collections import Counter
from datetime import date, datetime

from alerts import action_detector, alert_formatter, completion_store, custom_reminders, snooze_store
from alerts.models import Alert
from modules import document_manager, retrieval, text_processing
from utils import file_utils

logger = logging.getLogger(__name__)

SEVERITIES = ("critical", "warning", "upcoming", "normal")


def _version_key(filename: str) -> str:
    """"Health Insurance (1).pdf" and "health_insurance - copy.pdf" are the same file."""
    stem = os.path.splitext(filename or "")[0].lower()
    stem = re.sub(r"\(\d+\)|\bcopy(\s*\d+)?\b", "", stem)
    return re.sub(r"[^a-z0-9]+", "", stem) or (filename or "")


def _current_documents(records: list[dict]) -> list[dict]:
    newest: dict[str, dict] = {}
    for record in records:
        key = _version_key(record.get("filename", ""))
        if key not in newest or record.get("uploaded_at", "") > newest[key].get("uploaded_at", ""):
            newest[key] = record
    return list(newest.values())


def alerts_for_document(record: dict, pages: list[dict], today: date, now_iso: str) -> list[Alert]:
    """The alerts of one document, from its pages of text."""
    alerts = {}
    for candidate in action_detector.detect_document(pages, record.get("category")):
        alert = alert_formatter.build_alert(candidate, record, today, now_iso)
        if alert is not None:
            alerts.setdefault(alert.id, alert)
    return list(alerts.values())


def _pages(user_id: str, record: dict) -> list[dict]:
    pages = document_manager.get_document_text(user_id, record["document_id"]) or []
    if pages and not any(p.get("clean_text") for p in pages):
        text_processing.clean_pages(pages)       # stored before cleaning existed
    return pages


def _compute(user_id: str, today: date) -> list[Alert]:
    now_iso = datetime.now().isoformat(timespec="seconds")
    locked = retrieval.locked_document_ids(user_id)
    records = document_manager.list_documents(user_id)
    alerts: dict[str, Alert] = {}
    for record in _current_documents(records):
        if record["document_id"] in locked:
            continue
        try:
            for alert in alerts_for_document(record, _pages(user_id, record), today, now_iso):
                alerts.setdefault(alert.id, alert)
        except Exception:
            # One unreadable document must not take the dashboard down with it.
            logger.exception("Could not read alerts from document_id=%s (user_id=%s)",
                             record.get("document_id"), user_id)
    # The user's own reminders: on the document they were set on (any version of it),
    # hidden with it while it is locked, gone with it once it is deleted.
    by_id = {r["document_id"]: r for r in records}
    for entry in custom_reminders.entries(user_id):
        record = by_id.get(entry["document_id"])
        if record is None or record["document_id"] in locked:
            continue
        alert = custom_reminders.build_alert(entry, record, today, now_iso)
        if alert is not None:
            alerts.setdefault(alert.id, alert)
    return sorted(alerts.values(), key=alert_formatter.sort_key)


# What can change a user's alerts between two calls: their documents (the index
# file is rewritten on every upload, delete and category change), their own
# reminders, which documents are locked right now, and the date.
_cache: dict[str, tuple[tuple, list[Alert]]] = {}
_cache_lock = threading.Lock()


def _signature(user_id: str, today: date) -> tuple:
    try:
        mtime = os.stat(file_utils.user_index_path(user_id)).st_mtime_ns
    except OSError:
        mtime = 0
    return (mtime, custom_reminders.version(user_id), today,
            tuple(sorted(retrieval.locked_document_ids(user_id))))


def _derived(user_id: str, today: date | None) -> list[Alert]:
    """Every alert the user's unlocked documents produce, completed or not."""
    if today is not None:
        return _compute(user_id, today)
    today = date.today()
    signature = _signature(user_id, today)
    with _cache_lock:
        cached = _cache.get(user_id)
        if cached and cached[0] == signature:
            return list(cached[1])
    alerts = _compute(user_id, today)
    with _cache_lock:
        _cache[user_id] = (signature, alerts)
    return list(alerts)


def get_alerts(user_id: str, today: date | None = None) -> list[Alert]:
    """This user's open alerts — those not marked as read and not snoozed right
    now — critical first and nearest date first within each severity. `today` is
    for tests; leave it out to use the local date."""
    alerts = _derived(user_id, today)
    hidden = completion_store.completed_ids(user_id) | set(snooze_store.active(user_id, today or date.today()))
    return [a for a in alerts if a.id not in hidden] if hidden else alerts


def get_alert(user_id: str, alert_id: str, today: date | None = None) -> Alert | None:
    return next((a for a in get_alerts(user_id, today) if a.id == alert_id), None)


def complete(user_id: str, alert_id: str, today: date | None = None) -> Alert | None:
    """Marks one of the user's open alerts as read: it leaves get_alerts() and
    shows in get_completed(). None if there is no such open alert — which is
    also the answer for an alert of a document that is locked right now, so a
    locked document's alerts cannot be touched without its password."""
    alert = get_alert(user_id, alert_id, today)
    if alert is None:
        return None
    still_there = {r["document_id"] for r in document_manager.list_documents(user_id)}
    completion_store.mark(user_id, alert.to_dict(), keep_documents=still_there)
    return alert


def reopen(user_id: str, alert_id: str) -> bool:
    """Moves a completed alert back to the open ones (if its date still shows).
    False if it was not completed, or its document is locked right now."""
    locked = retrieval.locked_document_ids(user_id)
    for entry in completion_store.entries(user_id):
        if entry["id"] == alert_id:
            if entry["alert"].get("document_id") in locked:
                return False
            completion_store.unmark(user_id, alert_id)
            return True
    return False


def find_alert(user_id: str, alert_id: str, today: date | None = None) -> Alert | None:
    """Any alert of this user's unlocked documents — open, snoozed or marked as read
    — by its id; None for anything else, including an alert of a locked document or
    of another user (ids are only ever looked up among this user's own alerts)."""
    return next((a for a in _derived(user_id, today) if a.id == alert_id), None)


def snooze(user_id: str, alert_id: str, days: int, today: date | None = None) -> tuple[Alert, date] | None:
    """Hides one of the user's open alerts for `days` (1 to 365, snooze_store.valid_days)
    — never past its own date. Returns (the alert, the day it comes back), or None if
    there is no such open alert (which is also the answer for a locked document's)."""
    if not snooze_store.valid_days(days):
        raise ValueError(f"Snooze for {snooze_store.MIN_DAYS} to {snooze_store.MAX_DAYS} days")
    alert = get_alert(user_id, alert_id, today)
    if alert is None:
        return None
    today = today or date.today()
    until = snooze_store.until_date(today, days, date.fromisoformat(alert.date))
    snooze_store.snooze(user_id, alert_id, until, days, today)
    return alert, until


def unsnooze(user_id: str, alert_id: str, today: date | None = None) -> bool:
    """Shows a snoozed alert again now. False if it is not snoozed, or its document is
    locked right now (it can't be touched without the password)."""
    if find_alert(user_id, alert_id, today) is None:
        return False
    return snooze_store.unsnooze(user_id, alert_id)


def get_snoozed(user_id: str, today: date | None = None) -> list[dict]:
    """The alerts snoozed right now, the soonest back first: the alert plus
    `snooze_until` / `snooze_until_display`. Only unlocked documents' — a locked
    document's snoozed alerts stay hidden with it."""
    snoozed = snooze_store.active(user_id, today or date.today())
    if not snoozed:
        return []
    done = completion_store.completed_ids(user_id)
    rows = [{**a.to_dict(), "snooze_until": snoozed[a.id].isoformat(),
             "snooze_until_display": alert_formatter.format_date(snoozed[a.id])}
            for a in _derived(user_id, today) if a.id in snoozed and a.id not in done]
    return sorted(rows, key=lambda row: (row["snooze_until"], row["date"]))


def add_reminder(user_id: str, document_id: str, title: str, when: str, password: str | None = None,
                 today: date | None = None) -> Alert:
    """
    Sets the user's own reminder on one of THEIR documents and returns it as an alert.
    A Private document that is locked right now needs its 4-digit document password
    (the same rule as viewing or downloading it); the reminder then stays hidden with
    its other alerts until the document is unlocked. Raises ReminderError (a bad title
    or date, no such document of theirs, a missing password) or
    document_manager.WrongPasswordError.
    """
    from modules import access_control, auth

    record = document_manager.get_document(user_id, document_id)
    if record is None:
        raise custom_reminders.ReminderError("That document is no longer there.")
    if not access_control.can_view(user_id, user_id, record):
        if not password:
            raise custom_reminders.ReminderLocked("This document is locked. Enter its 4-digit document password.")
        if not access_control.verify_pin(password):
            raise custom_reminders.ReminderError("The document password must be exactly 4 digits.")
        if not auth.verify_document_password(user_id, password):
            raise document_manager.WrongPasswordError("Incorrect password.")
    today = today or date.today()
    title = custom_reminders.clean_title(title)
    when_date = custom_reminders.clean_date(when, today)
    reminder_id = custom_reminders.add(user_id, document_id, title, when_date)
    entry = {"id": reminder_id, "document_id": document_id, "title": title, "date": when_date.isoformat(),
             "created_at": datetime.now().isoformat(timespec="seconds")}
    return custom_reminders.build_alert(entry, record, today, entry["created_at"])


def delete_reminder(user_id: str, reminder_id: str, today: date | None = None) -> bool:
    """Deletes one of the user's own reminders, wherever it is listed (open, snoozed or
    marked as read). False for anything else — a document's own alert, another user's,
    or one whose document is locked right now."""
    if not custom_reminders.is_custom(reminder_id):
        return False
    entry = next((e for e in custom_reminders.entries(user_id) if e["id"] == reminder_id), None)
    if entry is None or entry["document_id"] in retrieval.locked_document_ids(user_id):
        return False
    custom_reminders.remove(user_id, reminder_id)
    snooze_store.unsnooze(user_id, reminder_id)
    completion_store.unmark(user_id, reminder_id)
    return True


def _completed_display(completed_at: str) -> str:
    try:
        return alert_formatter.format_date(datetime.fromisoformat(completed_at).date())
    except ValueError:
        return ""


def get_completed(user_id: str) -> list[dict]:
    """The alerts marked as read, the latest first: the alert as it was when it
    was completed plus `completed_at` / `completed_display`, and `can_reopen`
    (False once the document no longer produces it: an event whose day has
    passed would just vanish if moved back). Those of a deleted document are
    gone with it, and those of a locked one are not listed
    (get_locked_documents() counts them) until it is unlocked."""
    existing = {r["document_id"] for r in document_manager.list_documents(user_id)}
    locked = retrieval.locked_document_ids(user_id)
    derived = {a.id for a in _derived(user_id, None)}
    rows = []
    for entry in completion_store.entries(user_id):
        document_id = entry["alert"].get("document_id")
        if document_id not in existing or document_id in locked:
            continue
        rows.append({**entry["alert"], "id": entry["id"], "completed_at": entry["completed_at"],
                     "completed_display": _completed_display(entry["completed_at"]),
                     "can_reopen": entry["id"] in derived})
    return rows


def get_locked_documents(user_id: str, today: date | None = None) -> list[dict]:
    """The user's locked documents that have something to show once unlocked:
    {document_id, filename, category, open, completed}. Deliberately only a
    name and two counts — no date, title or message of what is inside."""
    locked = retrieval.locked_document_ids(user_id)
    if not locked:
        return []
    today = today or date.today()
    now_iso = datetime.now().isoformat(timespec="seconds")
    records = document_manager.list_documents(user_id)
    current = {r["document_id"] for r in _current_documents(records)}
    done = completion_store.entries(user_id)
    done_ids = {entry["id"] for entry in done}
    done_per_document = Counter(entry["alert"].get("document_id") for entry in done)

    reminders = custom_reminders.entries(user_id)
    rows = []
    for record in records:
        document_id = record["document_id"]
        if document_id not in locked:
            continue
        open_count = 0
        if document_id in current:
            try:
                open_count = sum(1 for a in alerts_for_document(record, _pages(user_id, record), today, now_iso)
                                 if a.id not in done_ids)
            except Exception:
                logger.exception("Could not read alerts from document_id=%s (user_id=%s)",
                                 document_id, user_id)
        open_count += sum(1 for entry in reminders if entry["document_id"] == document_id
                          and entry["id"] not in done_ids
                          and custom_reminders.build_alert(entry, record, today, now_iso) is not None)
        completed = done_per_document.get(document_id, 0)
        if open_count or completed:
            rows.append({"document_id": document_id, "filename": record.get("filename", ""),
                         "category": record.get("category", ""), "open": open_count,
                         "completed": completed})
    return sorted(rows, key=lambda row: (-row["open"], row["filename"].lower()))


def summarize(alerts: list[Alert]) -> dict:
    """Counts for badges: `attention` is what needs acting on soon (critical +
    warning); `count` is everything listed."""
    counts = {severity: sum(1 for a in alerts if a.severity == severity) for severity in SEVERITIES}
    return {"count": len(alerts), **counts, "attention": counts["critical"] + counts["warning"],
            "highest": next((s for s in SEVERITIES if counts[s]), None)}


def get_summary(user_id: str, today: date | None = None) -> dict:
    return summarize(get_alerts(user_id, today))

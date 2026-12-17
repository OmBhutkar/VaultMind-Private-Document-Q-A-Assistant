"""
Storage of the Recycle bin.

    move_in(user_id, record)        called by document_manager.delete_document
    entries(user_id)                what is in the bin, newest first (expired ones erased first)
    count(user_id) / get(user_id, document_id) / pages(user_id, document_id)
    restore(user_id, document_id)   back into My Documents, searchable in chat again
    erase(user_id, document_id)     gone for good: the file, its text, its chat, its reminders
    erase_expired(user_id) / erase_expired_everywhere()
    days_left(entry) / expires_on(entry) / is_locked(entry)

On disk, per user (data/users/<user>/documents/_recycle_bin/):

    index.json                      [{...the document's own record..., "deleted_at"}]
    <document_id><.ext>             the original upload (its stored_name is in the entry)
    <document_id>.ocr.json          its extracted text

Short, flat names on purpose: Windows refuses paths over 260 characters, and a
document's own stored name is already long (<uuid>_<original name>). A bin path is
never longer than the document's own path was.

While a document is in the bin it is out of the user's index and the owner registry
and has no vectors, so nothing else in the app (chat, search, alerts, sharing,
duplicate checks) can see it. Its saved chat and its custom reminders stay where they
are; nothing can reach them while the document doesn't exist, so a restore brings
them back and erasing removes them.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timedelta, timezone

import config
from modules import access_control, document_categories, document_manager
from utils import file_utils

logger = logging.getLogger(__name__)

RETENTION_DAYS = getattr(config, "RECYCLE_BIN_DAYS", 30)
_DOCUMENT_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_EXTENSION = re.compile(r"\.[A-Za-z0-9]{1,10}")
_lock = threading.Lock()


class RestoreError(RuntimeError):
    """The document can't be put back (shown to the user)."""


# --------------------------------------------------------------------------- #
# paths and the index
# --------------------------------------------------------------------------- #

def bin_dir(user_id: str) -> str:
    return os.path.join(file_utils.user_documents_dir(user_id), "_recycle_bin")


def _index_path(user_id: str) -> str:
    return os.path.join(bin_dir(user_id), "index.json")


def kept_paths(user_id: str, entry: dict) -> tuple[str, str]:
    """(the original file, its OCR text) of a document in the bin."""
    document_id = entry.get("document_id") or ""
    if not _DOCUMENT_ID.fullmatch(document_id):
        raise ValueError("bad document id")
    extension = os.path.splitext(entry.get("stored_name") or "")[1]
    extension = extension if _EXTENSION.fullmatch(extension) else ""
    folder = bin_dir(user_id)
    return os.path.join(folder, document_id + extension), os.path.join(folder, document_id + ".ocr.json")


def _read(user_id: str) -> list[dict]:
    try:
        with open(_index_path(user_id), encoding="utf-8") as f:
            items = json.load(f)
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        logger.exception("Recycle bin index unreadable for user_id=%s", user_id)
        return []
    return [item for item in items if isinstance(item, dict) and _DOCUMENT_ID.fullmatch(str(item.get("document_id")))]


def _write(user_id: str, items: list[dict]) -> None:
    path = _index_path(user_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{uuid.uuid4().hex[:8]}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# time
# --------------------------------------------------------------------------- #

def _now() -> datetime:
    return datetime.now(timezone.utc)


def _deleted_at(entry: dict) -> datetime:
    try:
        when = datetime.fromisoformat(entry["deleted_at"])
    except (KeyError, TypeError, ValueError):
        return _now()   # damaged: the full period, rather than erasing it by surprise
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def expires_at(entry: dict) -> datetime:
    return _deleted_at(entry) + timedelta(days=RETENTION_DAYS)


def expires_on(entry: dict) -> str:
    """The day it will be erased, in local time ("05 Nov 2026")."""
    return expires_at(entry).astimezone().strftime("%d %b %Y")


def days_left(entry: dict, now: datetime | None = None) -> int:
    """Whole days until it is erased, rounded up: 30 just after deleting, 1 on the last day."""
    seconds = (expires_at(entry) - (now or _now())).total_seconds()
    return max(0, math.ceil(seconds / 86400))


def is_locked(entry: dict) -> bool:
    """Private + password-protected when it was deleted: still needs the PIN to be read."""
    return access_control.is_protected(entry)


# --------------------------------------------------------------------------- #
# in
# --------------------------------------------------------------------------- #

def move_in(user_id: str, record: dict) -> dict:
    """`record` has just left the user's index (document_manager.delete_document):
    its file and text move into the bin and it gets its deleted_at."""
    document_id = record["document_id"]
    kept_file, kept_text = kept_paths(user_id, record)
    os.makedirs(bin_dir(user_id), exist_ok=True)
    original = os.path.join(file_utils.user_category_dir(user_id, record["category"]), record["stored_name"])
    if os.path.exists(original):
        shutil.move(original, kept_file)
    ocr_path = file_utils.document_ocr_path(user_id, document_id)
    if os.path.exists(ocr_path):
        shutil.move(ocr_path, kept_text)
    entry = {**record, "deleted_at": _now().isoformat(timespec="seconds")}
    with _lock:
        items = [item for item in _read(user_id) if item["document_id"] != document_id]
        _write(user_id, items + [entry])
    return entry


# --------------------------------------------------------------------------- #
# looking
# --------------------------------------------------------------------------- #

def entries(user_id: str) -> list[dict]:
    erase_expired(user_id)
    with _lock:
        items = _read(user_id)
    return sorted(items, key=lambda item: item.get("deleted_at") or "", reverse=True)


def count(user_id: str) -> int:
    now = _now()
    with _lock:
        return sum(1 for item in _read(user_id) if expires_at(item) > now)


def get(user_id: str, document_id: str) -> dict | None:
    if not _DOCUMENT_ID.fullmatch(document_id or ""):
        return None
    with _lock:
        item = next((item for item in _read(user_id) if item["document_id"] == document_id), None)
    if item is None or expires_at(item) <= _now():
        return None
    return dict(item)


def pages(user_id: str, document_id: str) -> list[dict] | None:
    """Its stored OCR pages, or None when it isn't in the bin."""
    entry = get(user_id, document_id)
    if entry is None:
        return None
    try:
        with open(kept_paths(user_id, entry)[1], encoding="utf-8") as f:
            return json.load(f).get("pages", [])
    except (OSError, ValueError):
        return []


# --------------------------------------------------------------------------- #
# out
# --------------------------------------------------------------------------- #

def restore(user_id: str, document_id: str) -> dict | None:
    """Back into My Documents exactly as it was (same id, name, category, Private
    or Public), re-indexed for chat. None when it isn't in the bin."""
    with _lock:
        items = _read(user_id)
        entry = next((item for item in items if item["document_id"] == document_id), None)
        if entry is None or expires_at(entry) <= _now():
            return None
        if document_manager.get_document(user_id, document_id) is not None:
            raise RestoreError("This document is already in My Documents.")
        record = {key: value for key, value in entry.items() if key != "deleted_at"}
        categories = document_categories.list_categories(user_id)
        if record.get("category") not in categories:   # a custom category removed since
            record["category"] = config.DEFAULT_CATEGORY if config.DEFAULT_CATEGORY in categories else categories[0]

        kept, kept_text = kept_paths(user_id, entry)
        category_dir = file_utils.user_category_dir(user_id, record["category"])
        os.makedirs(category_dir, exist_ok=True)
        target = os.path.join(category_dir, record["stored_name"])
        if os.path.exists(target):
            record["stored_name"] = file_utils.unique_stored_filename(record["filename"])
            target = os.path.join(category_dir, record["stored_name"])
        if os.path.exists(kept):
            shutil.move(kept, target)
        if os.path.exists(kept_text):
            os.makedirs(file_utils.user_ocr_dir(user_id), exist_ok=True)
            shutil.move(kept_text, file_utils.document_ocr_path(user_id, document_id))

        document_manager._append_record(user_id, record)
        _write(user_id, [item for item in items if item["document_id"] != document_id])

    # Searchable in chat again (a few seconds on CPU; if it fails, startup's
    # index_missing_documents retries).
    document_manager._index_document(user_id, record)
    return document_manager.get_document(user_id, document_id)


def erase(user_id: str, document_id: str) -> bool:
    """Gone for good. False when it isn't in the bin."""
    if not _DOCUMENT_ID.fullmatch(document_id or ""):
        return False
    with _lock:
        items = _read(user_id)
        entry = next((item for item in items if item["document_id"] == document_id), None)
        if entry is None:
            return False
        _write(user_id, [item for item in items if item["document_id"] != document_id])
    _erase_leftovers(user_id, entry)
    return True


def _erase_leftovers(user_id: str, entry: dict) -> None:
    for path in kept_paths(user_id, entry):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    document_id = entry["document_id"]
    from alerts import custom_reminders                 # here: these import document_manager
    from answer_cache import service as answer_cache
    from chat_history import store as chat_history
    chat_history.clear(user_id, document_id)
    answer_cache.forget_document(user_id, document_id)
    custom_reminders.remove_for_document(user_id, document_id)


def erase_all(user_id: str) -> int:
    with _lock:
        items = _read(user_id)
        _write(user_id, [])
    for item in items:
        _erase_leftovers(user_id, item)
    return len(items)


def erase_expired(user_id: str) -> int:
    now = _now()
    with _lock:
        items = _read(user_id)
        expired = [item for item in items if expires_at(item) <= now]
        if expired:
            _write(user_id, [item for item in items if expires_at(item) > now])
    for item in expired:
        _erase_leftovers(user_id, item)
    return len(expired)


def erase_expired_everywhere() -> int:
    """At startup: every user's documents whose 30 days are over."""
    if not os.path.isdir(config.USERS_DIR):
        return 0
    erased = 0
    for user_id in os.listdir(config.USERS_DIR):
        if os.path.isdir(bin_dir(user_id)):
            try:
                erased += erase_expired(user_id)
            except Exception:
                logger.exception("Recycle bin cleanup failed for user_id=%s", user_id)
    return erased

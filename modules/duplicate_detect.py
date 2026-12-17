"""
"You already uploaded this file on 3 Oct" — spotting a re-upload of the exact same file
BEFORE any OCR runs, by the SHA-256 of its bytes.

    file_hash(path) / stream_hash(stream)   the SHA-256 of a file on disk / an upload
    find_duplicate(user_id, digest)         the user's earliest document with those bytes
    check(user_id, digest)                  the same, as the warning the upload route
                                            returns: {document_id, filename, uploaded_at,
                                            message}, or None

Only the signed-in user's own documents are compared — another user having the same
file is none of their business — and that includes Private / locked ones (its name is
on their own document list anyway; nothing of its content is revealed).

Each record keeps its hash ("file_hash", stored by document_manager.upload_document).
A document uploaded before this existed gets it the first time it is needed: hashed
once from its stored file, then saved on the record.

Exact bytes only: the same page scanned twice, or a PDF saved again by another
program, is a different file and is not flagged.
"""

from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime

from utils import file_utils

logger = logging.getLogger(__name__)

_CHUNK = 1024 * 1024


def file_hash(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def stream_hash(stream) -> str:
    """The SHA-256 of an uploaded file's stream (werkzeug FileStorage.stream), which
    is rewound afterwards so it can still be saved."""
    digest = hashlib.sha256()
    stream.seek(0)
    for block in iter(lambda: stream.read(_CHUNK), b""):
        digest.update(block)
    stream.seek(0)
    return digest.hexdigest()


def _record_hash(user_id: str, record: dict) -> str | None:
    """The record's stored hash, computing (and saving) it from the stored file for a
    document uploaded before hashes were kept. None if that file is gone."""
    if record.get("file_hash"):
        return record["file_hash"]
    path = os.path.join(file_utils.user_category_dir(user_id, record["category"]), record.get("stored_name") or "")
    if not record.get("stored_name") or not os.path.isfile(path):
        return None
    try:
        digest = file_hash(path)
    except OSError:
        logger.exception("Could not hash %s", path)
        return None
    from modules import document_manager  # here: document_manager imports this module

    document_manager._update_record(user_id, record["document_id"], file_hash=digest)
    return digest


def find_duplicate(user_id: str, digest: str) -> dict | None:
    """The user's earliest-uploaded document whose file has exactly these bytes."""
    from modules import document_manager

    matches = [record for record in document_manager.list_documents(user_id)
               if _record_hash(user_id, record) == digest]
    return min(matches, key=lambda record: record.get("uploaded_at") or "") if matches else None


def _when(uploaded_at: str) -> str:
    """"3 Oct 2026", in this computer's time zone (uploads are stored in UTC)."""
    try:
        moment = datetime.fromisoformat(uploaded_at).astimezone()
    except (TypeError, ValueError):
        return "earlier"
    return f"on {moment.day} {moment:%b %Y}"


def describe(record: dict) -> str:
    return f'You already uploaded this file {_when(record.get("uploaded_at"))} as "{record["filename"]}".'


def check(user_id: str, digest: str) -> dict | None:
    """The duplicate warning for an upload with this hash, or None when it is new."""
    record = find_duplicate(user_id, digest)
    if record is None:
        return None
    return {"document_id": record["document_id"], "filename": record["filename"],
            "uploaded_at": record.get("uploaded_at"), "message": describe(record)}

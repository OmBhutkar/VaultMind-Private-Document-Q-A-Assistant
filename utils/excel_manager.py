"""
Thread-safe reader/writer for users.xlsx.

This is intentionally the *only* place that touches the workbook. Everything
above it (modules/auth.py) works with plain dicts, so swapping this file out
for a SQLite/Postgres-backed repository later never requires touching the
auth logic or the routes.

Columns: user_id | username | password_hash | created_at | doc_password_hash

doc_password_hash is the account-wide 4-digit "document password" (Public/
Private sharing): one PIN per user, hashed the same way password_hash is,
that gates every one of that user's documents which has the per-document
"require a password" toggle turned on (modules/document_manager.
set_document_auth). Older rows written before this column existed simply
don't have it — _load_rows() pads them to None, which auth.
has_document_password()/verify_document_password() treat as "not set".
"""

from __future__ import annotations

import os
import threading

from openpyxl import Workbook, load_workbook

import config

HEADERS = ["user_id", "username", "password_hash", "created_at", "doc_password_hash"]

# openpyxl has no concept of concurrent writers; Flask serves requests on
# multiple threads (see ocr/processor.py's _predict_lock for the same
# concern), so every read-modify-write cycle below is serialized through one
# lock instead of racing two registrations into a corrupt file.
_lock = threading.Lock()


def _ensure_workbook() -> None:
    if os.path.exists(config.USERS_XLSX):
        return
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "users"
    sheet.append(HEADERS)
    workbook.save(config.USERS_XLSX)


def _load_rows() -> list[dict]:
    _ensure_workbook()
    workbook = load_workbook(config.USERS_XLSX, read_only=True)
    try:
        sheet = workbook.active
        rows = []
        for row in sheet.iter_rows(min_row=2, values_only=True):
            if row[0] is None:
                continue
            # Rows written before a column existed (e.g. doc_password_hash)
            # are shorter than HEADERS — pad with None rather than silently
            # dropping the trailing field from the dict.
            values = list(row) + [None] * (len(HEADERS) - len(row))
            rows.append(dict(zip(HEADERS, values)))
        return rows
    finally:
        workbook.close()


def get_all_users() -> list[dict]:
    with _lock:
        return _load_rows()


def get_user_by_username(username: str) -> dict | None:
    target = (username or "").strip().lower()
    with _lock:
        for row in _load_rows():
            if str(row["username"]).strip().lower() == target:
                return row
    return None


def get_user_by_id(user_id: str) -> dict | None:
    with _lock:
        for row in _load_rows():
            if row["user_id"] == user_id:
                return row
    return None


def add_user(user_id: str, username: str, password_hash: str, created_at: str) -> None:
    """
    Appends a new user row.

    Raises ValueError if the username is already taken. The existence check
    and the append happen under the same lock so two near-simultaneous
    registrations for the same username can't both succeed.
    """
    target = (username or "").strip().lower()
    with _lock:
        rows = _load_rows()
        if any(str(r["username"]).strip().lower() == target for r in rows):
            raise ValueError("Username already exists")

        workbook = load_workbook(config.USERS_XLSX)
        try:
            sheet = workbook.active
            sheet.append([user_id, username, password_hash, created_at, None])
            workbook.save(config.USERS_XLSX)
        finally:
            workbook.close()


def set_doc_password_hash(user_id: str, password_hash: str | None) -> bool:
    """
    Sets (or, with None, clears) this user's account-wide document password
    hash. Returns False if user_id doesn't exist. A plain cell write rather
    than a full read-modify-write of every row, so it also works on rows
    written before this column existed (openpyxl just extends that row).
    """
    column = HEADERS.index("doc_password_hash") + 1  # openpyxl columns are 1-based
    with _lock:
        _ensure_workbook()
        workbook = load_workbook(config.USERS_XLSX)
        try:
            sheet = workbook.active
            for row_idx, row in enumerate(sheet.iter_rows(min_row=2, values_only=True), start=2):
                if row[0] == user_id:
                    sheet.cell(row=row_idx, column=column, value=password_hash)
                    workbook.save(config.USERS_XLSX)
                    return True
            return False
        finally:
            workbook.close()

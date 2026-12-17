"""
User registration and authentication.

Backed today by utils/excel_manager.py (users.xlsx). Nothing outside this
module knows that — register()/authenticate()/get_user() are the whole
interface, so switching the backing store to SQLite/Postgres later means
rewriting utils/excel_manager.py's functions, not this file or the routes
that call it.

Passwords are never stored or compared in plain text (werkzeug's PBKDF2-based
generate_password_hash / check_password_hash).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from werkzeug.security import check_password_hash, generate_password_hash

from modules import access_control
from utils import excel_manager

MIN_PASSWORD_LENGTH = 8


class AuthError(ValueError):
    """Raised for any registration/login input the caller should show to the user."""


def register(username: str, password: str, confirm_password: str) -> dict:
    """
    Creates a new user. Returns the public user dict (no password hash).

    Raises AuthError for: empty fields, mismatched confirmation, a too-short
    password, or a username that's already taken.
    """
    username = (username or "").strip()
    if not username:
        raise AuthError("Username is required.")
    if not password:
        raise AuthError("Password is required.")
    if password != confirm_password:
        raise AuthError("Passwords do not match.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AuthError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")

    user_id = uuid.uuid4().hex
    password_hash = generate_password_hash(password)
    created_at = datetime.now(timezone.utc).isoformat()

    try:
        excel_manager.add_user(user_id, username, password_hash, created_at)
    except ValueError as exc:
        raise AuthError(str(exc)) from exc

    return {"user_id": user_id, "username": username, "created_at": created_at}


def authenticate(username: str, password: str) -> dict | None:
    """Returns the public user dict on success, None on any failure."""
    row = excel_manager.get_user_by_username(username or "")
    if row is None:
        return None
    if not check_password_hash(str(row["password_hash"]), password or ""):
        return None
    return {"user_id": row["user_id"], "username": row["username"], "created_at": row["created_at"]}


def get_user(user_id: str) -> dict | None:
    row = excel_manager.get_user_by_id(user_id)
    if row is None:
        return None
    return {"user_id": row["user_id"], "username": row["username"], "created_at": row["created_at"]}


# --------------------------------------------------------------------------- #
# Account-wide document password (Public/Private sharing)
#
# One 4-digit PIN per user — set ONCE, here — gates every one of that
# user's documents that has the per-document "require a password" toggle on
# (modules/document_manager.set_document_auth). Hashed with the same
# werkzeug PBKDF2 helper as the login password, never stored in plain text.
# Deliberately set-once, not updatable afterwards: anyone the owner has
# already given this PIN to unlock a document would otherwise be able to
# change it for every one of the owner's other locked documents too.
# --------------------------------------------------------------------------- #

def set_document_password(user_id: str, pin: str) -> None:
    if has_document_password(user_id):
        raise AuthError("Document password is already set and cannot be changed.")
    if not access_control.verify_pin(pin or ""):
        raise AuthError("Document password must be exactly 4 digits.")
    if not excel_manager.set_doc_password_hash(user_id, generate_password_hash(pin)):
        raise AuthError("User not found.")


def has_document_password(user_id: str) -> bool:
    row = excel_manager.get_user_by_id(user_id)
    return bool(row and row.get("doc_password_hash"))


def verify_document_password(user_id: str, pin: str) -> bool:
    row = excel_manager.get_user_by_id(user_id)
    if row is None or not row.get("doc_password_hash"):
        return False
    return check_password_hash(str(row["doc_password_hash"]), pin or "")

"""
The answer cache's storage: one SQLite file per user,

    data/users/<user_id>/cache/answers.sqlite3

so one user's cached answers can never be read in another's request — the file is
chosen by the session's user before any row is looked at. One row per question per
chat ("slot"); a row is only used while its fingerprint still matches (answer_cache.
keys), and a newer answer for the same slot replaces it, so stale rows do not pile up.
Rows unused for config.ANSWER_CACHE_TTL_DAYS, or beyond MAX_ROWS, are dropped.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from contextlib import closing

import config

logger = logging.getLogger(__name__)

MAX_ROWS = 2000   # per user

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    slot        TEXT PRIMARY KEY,   -- which question in which chat (hashed)
    fingerprint TEXT NOT NULL,      -- the documents + pipeline it was answered from (hashed)
    chat        TEXT NOT NULL,      -- "main", or "document:<document_id>"
    result      TEXT NOT NULL,      -- the answer, its sources, method and pipeline (JSON)
    created_at  REAL NOT NULL,
    used_at     REAL NOT NULL,
    hits        INTEGER NOT NULL DEFAULT 0
)"""


def db_path(user_id: str) -> str:
    return os.path.join(config.USERS_DIR, user_id, "cache", "answers.sqlite3")


def _connect(user_id: str, create: bool) -> sqlite3.Connection | None:
    path = db_path(user_id)
    if not os.path.exists(path):
        # Only a real account (it has a folder) gets a cache; a script or test calling
        # the pipeline directly must not create folders in the vault.
        if not create or not os.path.isdir(os.path.join(config.USERS_DIR, user_id)):
            return None
        os.makedirs(os.path.dirname(path), exist_ok=True)
    connection = sqlite3.connect(path, timeout=5)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(_SCHEMA)
    return connection


def get(user_id: str, slot: str, fingerprint: str) -> dict | None:
    """The cached result for this slot, if it was answered from exactly this state."""
    connection = _connect(user_id, create=False)
    if connection is None:
        return None
    with closing(connection), connection:
        row = connection.execute("SELECT result FROM answers WHERE slot = ? AND fingerprint = ?",
                                 (slot, fingerprint)).fetchone()
        if row is None:
            return None
        connection.execute("UPDATE answers SET used_at = ?, hits = hits + 1 WHERE slot = ?", (time.time(), slot))
    return json.loads(row[0])


def put(user_id: str, slot: str, fingerprint: str, chat: str, result: dict) -> bool:
    connection = _connect(user_id, create=True)
    if connection is None:
        return False
    now = time.time()
    with closing(connection), connection:
        connection.execute(
            "INSERT OR REPLACE INTO answers (slot, fingerprint, chat, result, created_at, used_at, hits) "
            "VALUES (?, ?, ?, ?, ?, ?, 0)",
            (slot, fingerprint, chat, json.dumps(result, ensure_ascii=False), now, now))
        connection.execute("DELETE FROM answers WHERE used_at < ?", (now - config.ANSWER_CACHE_TTL_DAYS * 86400,))
        connection.execute("DELETE FROM answers WHERE slot NOT IN "
                           "(SELECT slot FROM answers ORDER BY used_at DESC LIMIT ?)", (MAX_ROWS,))
    return True


def forget(user_id: str, chats: list[str] | None = None) -> int:
    """Drops cached answers: those of `chats` ("main", "document:<id>"), or all."""
    connection = _connect(user_id, create=False)
    if connection is None:
        return 0
    with closing(connection), connection:
        if chats is None:
            return connection.execute("DELETE FROM answers").rowcount
        marks = ",".join("?" * len(chats))
        return connection.execute(f"DELETE FROM answers WHERE chat IN ({marks})", chats).rowcount


def forget_all_except(user_id: str, keep: list[str]) -> int:
    """Drops every cached answer except those of the chats in `keep` ("document:<id>")."""
    connection = _connect(user_id, create=False)
    if connection is None:
        return 0
    with closing(connection), connection:
        if not keep:
            return connection.execute("DELETE FROM answers").rowcount
        marks = ",".join("?" * len(keep))
        return connection.execute(f"DELETE FROM answers WHERE chat NOT IN ({marks})", keep).rowcount


def count(user_id: str) -> int:
    connection = _connect(user_id, create=False)
    if connection is None:
        return 0
    with closing(connection):
        return connection.execute("SELECT COUNT(*) FROM answers").fetchone()[0]

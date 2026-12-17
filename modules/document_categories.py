"""
Per-user custom document categories, on top of the fixed built-in set
(config.CATEGORIES: Insurance, Warranty, Medical, ...).

Every user starts with the same built-in categories. add_category() lets a
user add their own on top — stored as a plain JSON list of labels in
data/users/<user_id>/documents/categories.json, in the order they were
added. A category's folder is always utils.file_utils.slugify(label),
computed from the label itself rather than looked up in a fixed table —
that's what lets an arbitrary user-typed label ("Tax Documents") get a safe,
dedicated folder ("tax_documents") without pre-registering it anywhere.

Every function here takes user_id as a required argument and only ever
reads/writes that user's own categories.json, the same isolation invariant
modules/document_manager.py follows for documents.
"""

from __future__ import annotations

import json
import os
import threading

import config
from utils import file_utils

_lock = threading.Lock()

MAX_LABEL_LENGTH = 40


class CategoryError(RuntimeError):
    """Raised for any invalid add/remove-category request the route should show the user."""


def _path(user_id: str) -> str:
    return os.path.join(file_utils.user_documents_dir(user_id), "categories.json")


def _read(user_id: str) -> list[str]:
    path = _path(user_id)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write(user_id: str, labels: list[str]) -> None:
    path = _path(user_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + f".tmp{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)
    os.replace(tmp_path, path)


def list_custom_categories(user_id: str) -> list[str]:
    with _lock:
        return _read(user_id)


def list_categories(user_id: str) -> list[str]:
    """Every category label this user can file a document under: the
    built-in ones (always first, always present) followed by this user's
    own custom ones, in the order they were added."""
    return list(config.CATEGORIES.keys()) + list_custom_categories(user_id)


def is_builtin(label: str) -> bool:
    return label in config.CATEGORIES


def ensure_all_category_dirs(user_id: str) -> None:
    """Creates the folder for every category (built-in + this user's own
    custom ones) — called at register/login, since a custom category's
    folder must exist even before its first document is filed into it."""
    file_utils.ensure_user_category_dirs(user_id)
    for label in list_custom_categories(user_id):
        os.makedirs(file_utils.user_category_dir(user_id, label), exist_ok=True)


def add_category(user_id: str, label: str) -> list[str]:
    """
    Adds a new custom category for this user and creates its folder.
    Returns the full updated category list (list_categories' shape).

    Raises CategoryError for an empty/too-long label, or one that already
    exists — checked case-insensitively against BOTH the built-in
    categories and this user's existing custom ones, so "insurance" can't
    shadow "Insurance" and two custom categories can't collide either.
    """
    label = (label or "").strip()
    if not label:
        raise CategoryError("Category name is required.")
    if len(label) > MAX_LABEL_LENGTH:
        raise CategoryError(f"Category name must be at most {MAX_LABEL_LENGTH} characters.")

    with _lock:
        existing = _read(user_id)
        taken = {c.lower() for c in list(config.CATEGORIES.keys()) + existing}
        if label.lower() in taken:
            raise CategoryError(f'A category named "{label}" already exists.')
        existing.append(label)
        _write(user_id, existing)

    os.makedirs(file_utils.user_category_dir(user_id, label), exist_ok=True)
    return list(config.CATEGORIES.keys()) + existing


def remove_category(user_id: str, label: str) -> list[str]:
    """
    Removes one of this user's own custom categories — built-in ones can't
    be removed. Every document currently filed under it is moved to
    config.DEFAULT_CATEGORY first (modules/document_manager.change_category),
    so nothing is ever left in a category that no longer exists; the
    (now-empty) folder is then removed too.

    Raises CategoryError for a built-in category or one that isn't in this
    user's custom list.
    """
    from modules import document_manager  # local import: avoids a module cycle
                                          # (document_manager imports this module)

    if is_builtin(label):
        raise CategoryError("Built-in categories can't be removed.")
    with _lock:
        existing = _read(user_id)
        if label not in existing:
            raise CategoryError("Category not found.")
        remaining = [c for c in existing if c != label]
        _write(user_id, remaining)

    for record in document_manager.list_documents(user_id, category=label):
        document_manager.change_category(user_id, record["document_id"], config.DEFAULT_CATEGORY)

    try:
        os.rmdir(file_utils.user_category_dir(user_id, label))  # only succeeds once empty
    except OSError:
        pass  # already gone, or (shouldn't happen) not empty — never fatal
    return list(config.CATEGORIES.keys()) + remaining

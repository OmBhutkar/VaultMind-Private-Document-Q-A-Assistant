"""
Filesystem safety helpers for the per-user document store.

Every path built for a user's documents goes through these functions so that
no path segment (category, filename) can ever come from unsanitised user
input — a category's folder name is always slugify()'d (never the raw label)
and filenames are stripped with werkzeug's secure_filename plus a uuid
prefix, the same pattern app.py's original /ocr route already used.
"""

from __future__ import annotations

import os
import re
import uuid

from werkzeug.utils import secure_filename

import config

_SLUG_UNSAFE = re.compile(r"[^a-z0-9]+")


def slugify(label: str) -> str:
    """
    A safe, lowercase, filesystem-friendly slug for a category label —
    e.g. "Tax Documents!" -> "tax_documents". Every built-in category
    (config.CATEGORIES) already slugifies to its own existing folder name,
    so this is also what a user's own custom category (modules/
    document_categories.py) gets, without needing to be pre-registered
    anywhere. Falls back to the default category's own slug when nothing
    alphanumeric is left in the label.
    """
    slug = _SLUG_UNSAFE.sub("_", (label or "").strip().lower()).strip("_")
    return slug or config.CATEGORIES[config.DEFAULT_CATEGORY]


def file_extension(filename: str) -> str:
    """"Policy.DOCX" -> "docx"; "" when the name has no extension."""
    if not filename or "." not in filename:
        return ""
    return filename.rsplit(".", 1)[1].strip().lower()


def allowed_document_file(filename: str) -> bool:
    return file_extension(filename) in config.ALLOWED_DOCUMENT_EXTENSIONS


def supported_formats_text() -> str:
    """The uploadable formats as a sentence fragment for an error message:
    "Images (JPG, PNG, ...), PDF, Word & documents (DOCX, ODT, ...), ..."."""
    return ", ".join(
        label if label == "PDF" else f"{label} ({', '.join(e.upper() for e in extensions)})"
        for label, extensions in config.UPLOAD_FORMATS.items())


def is_pdf(filename: str) -> bool:
    return file_extension(filename) == "pdf"


def unique_stored_filename(original_filename: str) -> str:
    """A collision-proof, filesystem-safe name derived from an upload."""
    safe_name = secure_filename(original_filename) or "file"
    return f"{uuid.uuid4().hex}_{safe_name}"


def category_folder_name(category_label: str) -> str:
    """
    Maps a category label (built-in or a user's own custom one) to its
    folder name. Never pass a category straight from a request into a
    filesystem path without going through this first.
    """
    return slugify(category_label)


def user_documents_dir(user_id: str) -> str:
    return os.path.join(config.USERS_DIR, user_id, "documents")


def user_category_dir(user_id: str, category_label: str) -> str:
    return os.path.join(user_documents_dir(user_id), category_folder_name(category_label))


def user_index_path(user_id: str) -> str:
    return os.path.join(user_documents_dir(user_id), "index.json")


def user_completed_alerts_path(user_id: str) -> str:
    """The alerts this user has marked as read (alerts/completion_store.py)."""
    return os.path.join(user_documents_dir(user_id), "alerts_completed.json")


def user_custom_reminders_path(user_id: str) -> str:
    """The user's own reminders on their documents (alerts/custom_reminders.py)."""
    return os.path.join(user_documents_dir(user_id), "alerts_custom.json")


def user_snoozed_alerts_path(user_id: str) -> str:
    """The alerts this user has snoozed, and until when (alerts/snooze_store.py)."""
    return os.path.join(user_documents_dir(user_id), "alerts_snoozed.json")


def user_ocr_dir(user_id: str) -> str:
    """Where each document's extracted OCR text (per page) is stored as JSON."""
    return os.path.join(user_documents_dir(user_id), "_ocr")


def document_ocr_path(user_id: str, document_id: str) -> str:
    return os.path.join(user_ocr_dir(user_id), f"{document_id}.json")


def ensure_user_category_dirs(user_id: str) -> None:
    """Creates data/users/<user_id>/documents/<category>/ for every known category."""
    for label in config.CATEGORIES:
        os.makedirs(user_category_dir(user_id, label), exist_ok=True)
    os.makedirs(user_ocr_dir(user_id), exist_ok=True)

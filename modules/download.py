"""
Downloading the original uploaded file, exactly as it was uploaded.

    original_file(user_id, document_id, password=None) -> (path, download_name, mimetype) | None

The owner only — a document that is not this user's own is None (the route 404s,
having looked at nothing else). The file comes back under the document's CURRENT name
(after a rename), with its original file type.

A Private (password-protected) document follows the same lock as viewing it
(modules/access_control.can_view): while it is unlocked in this session — on its own
pages — it downloads as is; otherwise it needs the owner's 4-digit document password,
which unlocks nothing else (the download only). The route counts wrong passwords toward
the same lockout as unlocking (app.py).
"""

from __future__ import annotations

import mimetypes
import os

from modules import access_control, auth, document_manager
from utils import file_utils


class DownloadLocked(document_manager.DocumentError):
    """The document is locked and no password was given."""


def _is_protected(record: dict) -> bool:
    return record.get("visibility") == "private" and bool(record.get("auth_enabled"))


def original_file(user_id: str, document_id: str, password: str | None = None) -> tuple[str, str, str] | None:
    """
    (path on disk, name to download it as, MIME type) of `user_id`'s own document.
    Raises DownloadLocked (locked, no password), DocumentError (badly formed password,
    or the stored file is missing) or WrongPasswordError.
    """
    record = document_manager.get_document(user_id, document_id)
    if record is None:
        return None
    if _is_protected(record) and not access_control.can_view(user_id, user_id, record):
        if not password:
            raise DownloadLocked("This document is locked. Enter its 4-digit document password to download it.")
        if not access_control.verify_pin(password):
            raise document_manager.DocumentError("The document password must be exactly 4 digits.")
        if not auth.verify_document_password(user_id, password):
            raise document_manager.WrongPasswordError("Incorrect password.")

    path = os.path.join(file_utils.user_category_dir(user_id, record["category"]), record["stored_name"])
    if not os.path.isfile(path):
        raise document_manager.DocumentError("The original file of this document is missing.")
    mimetype = mimetypes.guess_type(record["filename"])[0] or "application/octet-stream"
    return path, record["filename"], mimetype

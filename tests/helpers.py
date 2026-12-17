"""
Test helpers: build a user's vault WITHOUT running OCR.

add_document() leaves a document exactly as upload_document() does once OCR
has finished — stored file, OCR JSON, index record, owner-registry entry,
Chroma chunks — but from the text you pass in. A test that only cares about
chat / retrieval / catalog behaviour then costs milliseconds instead of the
~10 s PaddleOCR takes per uploaded image, and the text is exactly what you
wrote (real OCR on a synthetic image can garble it).

Needs the storage paths monkeypatched to a temp dir first — see the `client`
fixture in tests/conftest.py.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone

from indicbert import processor as indic_stage
from modules import auth, document_categories, document_manager, text_processing, vector_store
from utils import excel_manager, file_utils


def register(client, username: str, password: str = "password123") -> str:
    """Registers + logs in `username` through the real /register route and
    returns that user's user_id."""
    resp = client.post("/register", json={
        "username": username, "password": password, "confirm_password": password})
    assert resp.status_code == 200, resp.get_json()
    return excel_manager.get_user_by_username(username)["user_id"]


def add_record(user_id: str, filename: str, category: str = "Other", *, uploaded_at: str | None = None,
               page_count: int = 1, languages: list[str] | None = None,
               visibility: str = "public", auth_enabled: bool = False) -> dict:
    """
    An index record ONLY — no stored file, OCR text or vectors — and so no
    embedding model: enough for anything that reads the document LIST
    (resolving a name, catalog answers, scope catalogs), and far faster than
    add_document(). Needs the `vault_dir` or `client` fixture first.
    `category` must be a built-in or one of the user's custom categories.
    """
    document_categories.ensure_all_category_dirs(user_id)
    document_id = uuid.uuid4().hex
    document_manager._append_record(user_id, {
        "document_id": document_id,
        "filename": filename,
        "stored_name": file_utils.unique_stored_filename(filename),
        "category": category,
        "uploaded_at": uploaded_at or datetime.now(timezone.utc).isoformat(),
        "page_count": page_count,
        "ocr_status": "success",
        "confidence": 0.99,
        "indexed": True,
        "chunk_count": 1,
        "visibility": visibility,
        "auth_enabled": auth_enabled,
        "languages": languages if languages is not None else ["English"],
    })
    return document_manager.get_document(user_id, document_id)


def add_document(user_id: str, filename: str, text: str, category: str = "Other",
                 pages: list[str] | None = None) -> dict:
    """
    Creates one Public document for `user_id` and returns its index record.
    `text` is one page; pass `pages=[...]` for a multi-page document.
    `category` must be a built-in or one of the user's custom categories.
    """
    document_categories.ensure_all_category_dirs(user_id)
    document_id = uuid.uuid4().hex

    page_texts = pages if pages is not None else [text]
    page_dicts = [{"page_number": i, "text": indic_stage.normalize(t), "confidence": 0.99}
                  for i, t in enumerate(page_texts, start=1)]
    text_processing.clean_pages(page_dicts)

    stored_name = file_utils.unique_stored_filename(filename)
    category_dir = file_utils.user_category_dir(user_id, category)
    os.makedirs(category_dir, exist_ok=True)
    with open(os.path.join(category_dir, stored_name), "wb") as f:
        f.write(b"test document")

    os.makedirs(file_utils.user_ocr_dir(user_id), exist_ok=True)
    with open(file_utils.document_ocr_path(user_id, document_id), "w", encoding="utf-8") as f:
        json.dump({"pages": page_dicts}, f)

    document_manager._append_record(user_id, {
        "document_id": document_id,
        "filename": filename,
        "stored_name": stored_name,
        "category": category,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "page_count": len(page_dicts),
        "ocr_status": "success",
        "confidence": 0.99,
        "indexed": False,
        "chunk_count": 0,
        "visibility": "public",
        "auth_enabled": False,
        "languages": indic_stage.process_document_text("\n".join(page_texts))["languages"],
    })
    chunks = text_processing.chunk_pages(page_dicts, document_id, filename, category)
    vector_store.add_document_chunks(user_id, document_id, filename, category, chunks)
    return document_manager._update_record(
        user_id, document_id, indexed=True, chunk_count=len(chunks))


def lock_document(user_id: str, document_id: str, pin: str = "1234") -> dict:
    """Makes the document Private + password-protected, like the
    /documents/<id>/make-private route: sets the user's account-wide document
    password to `pin` the first time (afterwards it must already match)."""
    if not auth.has_document_password(user_id):
        auth.set_document_password(user_id, pin)
    return document_manager._update_record(
        user_id, document_id, visibility="private", auth_enabled=True)

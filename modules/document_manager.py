"""
Per-user document storage + the upload orchestration pipeline:

    validate -> save temp -> OCR (modules/ocr_pipeline) ->
    classify (modules/document_classifier) -> move into category folder ->
    store OCR text -> chunk + embed + store in Chroma (modules/rag,
    modules/vector_store)

DocumentRepository lives here as a small set of module-level functions over a
per-user JSON index (data/users/<user_id>/documents/index.json), guarded by
a lock the same way utils/excel_manager.py guards users.xlsx. Swapping this
for SQLite/Postgres later means rewriting the _read_index/_write_index pair,
not document_manager's callers.

Every function here takes user_id as a required argument and only ever reads
or writes that user's own index file / folder — there is no code path that
can return or touch another user's documents — with ONE deliberate
exception: Public/Private sharing (spec: "Public/Private Document Access &
Authentication"). find_owner()/get_any_document() resolve a document_id
across every user via a small global registry (data/document_owners.json)
so a document can be looked up before its owner is known. The actual
view/query decision for that cross-user case is never made here — it's
delegated to modules/access_control.can_view(), the single chokepoint for
that rule.

Every document is Public by default (upload_document). Making one Private
is the single combined action make_private() — it doubles as where the
owner's account-wide 4-digit document password gets set, the first time
they ever do this (modules/auth.set_document_password, in users.xlsx); any
document after the first just verifies the same password instead. The
password itself is never stored here at all, only on the user's account.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import threading
import uuid
from datetime import datetime, timezone

import config

logger = logging.getLogger(__name__)
from indicbert import processor as indic_stage
from indicbert.scripts import detect_languages
from ocr import engine as ocr_engine
from modules import (access_control, auth, document_categories, document_classifier,
                    duplicate_detect, embeddings, ocr_pipeline, text_processing, vector_store)
from utils import file_utils

_lock = threading.Lock()


class DocumentError(RuntimeError):
    """Raised for any upload/validation failure the route should show the user."""


class WrongPasswordError(DocumentError):
    """The 4-digit document password didn't match. Routes count these toward
    the same wrong-attempt lockout as unlocking (modules/access_control), so
    the Private/Public switch can't be used to guess the PIN."""


# --------------------------------------------------------------------------- #
# Repository (JSON index)
# --------------------------------------------------------------------------- #

# Fields added after some documents were already stored on disk (Public/
# Private sharing) — back-filled onto every record as it's read so older
# documents behave exactly like new ones (Public, no password) rather than
# raising a KeyError the first time they're touched.
_DOC_FIELD_DEFAULTS = {"visibility": "public", "auth_enabled": False}


def _normalize(record: dict) -> dict:
    for key, default in _DOC_FIELD_DEFAULTS.items():
        record.setdefault(key, default)
    # "Private" always means password-protected now (make_private() sets
    # both together). A record that's private WITHOUT the password
    # requirement predates that, from when documents defaulted to private —
    # it's treated as the Public document it would be today, instead of
    # being labelled "Private" while not actually protected by anything.
    if record["visibility"] == "private" and not record["auth_enabled"]:
        record["visibility"] = "public"
    return record


def _read_index(user_id: str) -> list[dict]:
    path = file_utils.user_index_path(user_id)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    return [_normalize(r) for r in records]


def _write_index(user_id: str, records: list[dict]) -> None:
    path = file_utils.user_index_path(user_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + f".{uuid.uuid4().hex[:8]}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    os.replace(tmp_path, path)


def list_documents(user_id: str, category: str | None = None) -> list[dict]:
    with _lock:
        records = _read_index(user_id)
    if category:
        records = [r for r in records if r["category"] == category]
    return sorted(records, key=lambda r: r["uploaded_at"], reverse=True)


def get_document(user_id: str, document_id: str) -> dict | None:
    """Returns None if the document doesn't exist for THIS user — including
    when it belongs to someone else, which structurally can't appear in this
    user's own index file."""
    with _lock:
        for record in _read_index(user_id):
            if record["document_id"] == document_id:
                return dict(record)
    return None


# --------------------------------------------------------------------------- #
# Global owner registry (document_id -> user_id) — the one place a document
# can be resolved before its owner is known, for Public/Private sharing.
# --------------------------------------------------------------------------- #

def _read_owners() -> dict:
    path = config.DOCUMENT_OWNERS_PATH
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_owners(owners: dict) -> None:
    path = config.DOCUMENT_OWNERS_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + f".{uuid.uuid4().hex[:8]}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(owners, f, indent=2)
    os.replace(tmp_path, path)


def find_owner(document_id: str) -> str | None:
    """Which user owns this document_id, or None if it doesn't exist."""
    with _lock:
        return _read_owners().get(document_id)


def backfill_owner_registry() -> int:
    """
    Populates data/document_owners.json for documents that were uploaded
    before this registry existed (older per-user index.json files, from
    before Public/Private sharing was added) — otherwise those documents
    would be invisible to find_owner()/get_any_document() forever. Called
    once at app startup, the same way document_manager.reindex_all()
    backfills the vector store after a pipeline change. Returns how many
    entries were added.
    """
    if not os.path.isdir(config.USERS_DIR):
        return 0
    added = 0
    with _lock:
        owners = _read_owners()
        for user_id in os.listdir(config.USERS_DIR):
            if not os.path.isdir(os.path.join(config.USERS_DIR, user_id)):
                continue
            for record in _read_index(user_id):
                document_id = record["document_id"]
                if document_id not in owners:
                    owners[document_id] = user_id
                    added += 1
        if added:
            _write_owners(owners)
    return added


def get_any_document(document_id: str) -> tuple[str, dict] | None:
    """
    Resolves a document_id across every user — the one lookup that isn't
    scoped to a single user's own index. Used only by the Shared Documents
    routes; it does NOT decide whether the caller may view the result, see
    modules/access_control.can_view() for that. Returns (owner_id, record).
    """
    owner_id = find_owner(document_id)
    if owner_id is None:
        return None
    record = get_document(owner_id, document_id)
    if record is None:
        return None
    return owner_id, record


def _append_record(user_id: str, record: dict) -> None:
    with _lock:
        records = _read_index(user_id)
        records.append(record)
        _write_index(user_id, records)
        owners = _read_owners()
        owners[record["document_id"]] = user_id
        _write_owners(owners)


def _update_record(user_id: str, document_id: str, **fields) -> dict | None:
    with _lock:
        records = _read_index(user_id)
        updated = None
        for record in records:
            if record["document_id"] == document_id:
                record.update(fields)
                updated = dict(record)
                break
        if updated is not None:
            _write_index(user_id, records)
        return updated


def _pop_record(user_id: str, document_id: str) -> dict | None:
    with _lock:
        records = _read_index(user_id)
        target, remaining = None, []
        for record in records:
            if record["document_id"] == document_id and target is None:
                target = record
            else:
                remaining.append(record)
        if target is not None:
            _write_index(user_id, remaining)
            owners = _read_owners()
            owners.pop(document_id, None)
            _write_owners(owners)
        return target


def category_counts(user_id: str) -> dict[str, int]:
    counts = {label: 0 for label in document_categories.list_categories(user_id)}
    for record in list_documents(user_id):
        counts[record["category"]] = counts.get(record["category"], 0) + 1
    return counts


# --------------------------------------------------------------------------- #
# Upload pipeline
# --------------------------------------------------------------------------- #

def _log_ingestion_debug(user_id: str, filename: str, pages: list[dict],
                         chunks: list[dict], insert_result: dict) -> None:
    """Spec section 2's ingestion debug printout. Contains private document
    text, so it's gated behind RAG_DEBUG (off by default outside dev)."""
    if not config.RAG_DEBUG:
        return
    lines = ["", "=" * 70, "DOCUMENT INGESTION DEBUG", "=" * 70,
             f"Filename: {filename}", f"User ID: {user_id}",
             f"OCR characters: {sum(len(p.get('text') or '') for p in pages)}",
             f"Chunks: {len(chunks)}",
             f"Embedding dimension: {insert_result.get('dimension')}",
             f"Vectors inserted: {insert_result.get('inserted')}"]
    for i, chunk in enumerate(chunks[:3], 1):
        preview = chunk["text"].strip().replace("\n", " / ")[:200]
        lines.append(f"Chunk {i}: {preview!r}")
    lines.append("=" * 70)
    logger.info("\n".join(lines))


def _ocr_record(summary: dict) -> dict:
    """What is kept on the document about how its text was read (shown on the
    documents page and the document view)."""
    return {key: summary[key] for key in (
        "status", "language_labels", "scripts", "pages", "characters", "low_confidence_regions",
        "suspicious_regions", "unreliable_pages", "engines", "models", "warnings")} | {
        "language_codes": [e["code"] for e in summary["languages"]]}


def _indexable(pages: list[dict]) -> list[dict]:
    """The pages that go into the search index. A page the OCR engine reported as
    unreliable — mostly unreadable, e.g. a script no local model covers — is kept
    and shown but not indexed: chat would otherwise answer from junk and present it
    as the document's content. OCR_INDEX_UNRELIABLE=1 indexes them anyway."""
    if os.environ.get("OCR_INDEX_UNRELIABLE", "0") == "1":
        return pages
    kept = [page for page in pages if not page.get("unsupported_script_suspected")]
    if len(kept) != len(pages):
        logger.warning("[OCR] %d page(s) flagged unreliable were left out of the search index",
                       len(pages) - len(kept))
    return kept


def validate_upload_filename(filename: str) -> None:
    """Raises DocumentError (with the message to show) for a file type that
    can't be uploaded. Also run by the upload route before it starts a
    background job, so a wrong file is rejected at once."""
    if not file_utils.allowed_document_file(filename or ""):
        extension = file_utils.file_extension(filename or "")
        if extension in config.LEGACY_FORMAT_HINTS:
            raise DocumentError(config.LEGACY_FORMAT_HINTS[extension])
        raise DocumentError(
            f"Unsupported file type{f' (.{extension})' if extension else ''}. "
            f"Supported: {file_utils.supported_formats_text()}.")


def upload_document(user_id: str, file_storage, progress=None, category: str | None = None) -> dict:
    """
    Runs the full pipeline for one uploaded file and returns its new index
    record:

        validate -> save temp -> OCR (modules/ocr_pipeline) -> reject if
        empty -> clean text (modules/text_processing) -> classify
        (modules/document_classifier) -> move into category folder ->
        store OCR text -> chunk (modules/text_processing) -> embed + store
        in Chroma (modules/vector_store)

    Raises DocumentError for anything the route should show the user as a
    friendly message (bad file type, empty/failed OCR, ...) — spec section
    2: "Do not silently continue if OCR returns empty text."

    `progress(stage, fraction, detail)`, if given, is told what is really
    happening: stage "reading" (OCR; fraction = pages finished / pages, detail
    "page 2 of 5") and then "indexing" (cleaning, classifying, embedding).
    It never affects the upload: a failing callback is logged and ignored.

    `category`: the category the user picked at upload time (one of their
    categories), used instead of the classifier's guess — so the document is
    chunked and embedded once, under its final "Category: ..." header, rather
    than embedded and then embedded again by a change_category afterwards. An
    unknown category is ignored and the classifier decides.
    """
    def report(stage: str, fraction: float = 0.0, detail: str = "") -> None:
        if progress is None:
            return
        try:
            progress(stage, fraction, detail)
        except Exception:
            logger.exception("Upload progress callback failed")

    filename = file_storage.filename or ""
    validate_upload_filename(filename)

    file_utils.ensure_user_category_dirs(user_id)

    document_id = uuid.uuid4().hex
    work_dir = tempfile.mkdtemp(prefix="upload_")
    tmp_path = os.path.join(work_dir, file_utils.unique_stored_filename(filename))

    try:
        try:
            file_storage.save(tmp_path)
        except Exception as exc:
            raise DocumentError(f"Could not save the upload: {exc}") from exc
        file_hash = duplicate_detect.file_hash(tmp_path)  # spots a re-upload of these bytes later

        report("reading")
        try:
            ocr_result = ocr_engine.extract(
                tmp_path, filename,
                on_page=lambda done, total: report("reading", done / total, f"page {done + 1} of {total}"))
        except ocr_pipeline.OcrPipelineError as exc:
            raise DocumentError(str(exc)) from exc
        except Exception as exc:  # OCR must never 500 the upload route
            raise DocumentError(f"OCR failed: {exc}") from exc
        pages, ocr_summary = ocr_result["pages"], ocr_result["summary"]
        report("indexing")

        # IndicBERT stage (indicbert/processor.py): one Unicode form for the
        # OCR'd text before it's cleaned, chunked and embedded, and the
        # document's languages.
        for page in pages:
            page["text"] = indic_stage.normalize(page.get("text") or "")
        full_text = "\n\n".join(p["text"] for p in pages if p.get("text"))
        languages = indic_stage.process_document_text(full_text)["languages"]
        if not full_text.strip():
            raise DocumentError(
                "No text could be extracted from this document. Try a clearer "
                "scan/photo, or a different file.")

        text_processing.clean_pages(pages)
        full_clean_text = "\n\n".join(p.get("clean_text") or "" for p in pages)
        if not (category and category in document_categories.list_categories(user_id)):
            category, _confidence = document_classifier.classify(full_clean_text or full_text)

        stored_name = file_utils.unique_stored_filename(filename)
        stored_path = os.path.join(file_utils.user_category_dir(user_id, category), stored_name)
        os.makedirs(os.path.dirname(stored_path), exist_ok=True)     # a custom category's folder
        shutil.move(tmp_path, stored_path)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    # (a page read by PaddleOCR-VL has no confidence: None)
    confidences = [p["confidence"] for p in pages if p.get("text") and p.get("confidence") is not None]
    mean_confidence = round(sum(confidences) / len(confidences), 4) if confidences else 0.0

    with open(file_utils.document_ocr_path(user_id, document_id), "w", encoding="utf-8") as f:
        json.dump({"pages": pages}, f, indent=2)

    record = {
        "document_id": document_id,
        "filename": filename,
        "stored_name": stored_name,
        "file_hash": file_hash,
        "category": category,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "page_count": len(pages),
        # "needs_review": most of a page could not be read (a script no local model
        # covers) — see ocr/result_formatter.summarize.
        "ocr_status": "needs_review" if ocr_summary["status"] == "unreliable" else "success",
        "ocr": _ocr_record(ocr_summary),
        "confidence": mean_confidence,
        "indexed": False,
        "chunk_count": 0,
        "visibility": "public",
        "auth_enabled": False,
        "languages": languages,
    }
    _append_record(user_id, record)

    try:
        # Chunking is inside this try too — a chunking failure is just as
        # much an "indexing failed, but the document is still saved and
        # viewable" case (spec section 22) as an embedding/ChromaDB one.
        chunks = text_processing.chunk_pages(_indexable(pages), document_id, filename, category)
        result = vector_store.add_document_chunks(user_id, document_id, filename, category, chunks)
    except Exception:
        logger.exception(
            "Indexing failed for document_id=%s (user_id=%s) — saved but not searchable",
            document_id, user_id)
        record = _update_record(user_id, document_id, ocr_status="indexing_failed") or record
    else:
        record = _update_record(
            user_id, document_id, indexed=True, chunk_count=len(chunks)) or record
        _log_ingestion_debug(user_id, filename, pages, chunks, result)

    report("indexing", 1.0)
    return record


def reindex_all() -> dict:
    """
    Rebuilds every user's vectors from their already-stored OCR text — no
    re-OCR needed. Called at startup when modules/vector_store.needs_rebuild()
    says the embedding model or chunking/cleaning logic changed since the
    vectors were built (config.EMBEDDING_MODEL / config.INDEX_VERSION), so an
    upgrade to this pipeline doesn't require every user to re-upload.

    The collection is left stamped "in progress" (vector_store.reset_
    collection(mark_ready=False)) until every document has actually been
    attempted — finalize_rebuild() only runs at the very end. If this
    process crashes or is killed partway through (re-embedding every user's
    documents with a CPU model at startup is exactly the kind of thing that
    can happen with), the next startup's needs_rebuild() still reports "not
    done" and retries, instead of a half-populated collection silently
    passing as complete. One bad document (a corrupt stored-OCR JSON, a
    chunking failure) is logged and skipped — it doesn't stop every other
    document's reindex, and doesn't crash the app at startup.

    The embedding model is loaded BEFORE the collection is touched. If it can't
    be (embeddings.EmbeddingUnavailable — a broken or half-finished export),
    every document would "fail" one by one and the empty collection would then
    be stamped up to date: chat would find nothing and the rebuild would never
    be retried. Instead nothing is reset, the old vectors keep answering, and
    {"error": ...} is returned — needs_rebuild() still reports, so the next
    start tries again.
    """
    try:
        embeddings.get_embedding_model()
    except Exception as exc:
        logger.error("Reindex skipped — the embedding model could not be loaded: %s", exc)
        return {"users": 0, "documents": 0, "chunks": 0, "error": str(exc)}

    vector_store.reset_collection(mark_ready=False)
    if not os.path.isdir(config.USERS_DIR):
        vector_store.finalize_rebuild()
        return {"users": 0, "documents": 0, "chunks": 0}

    user_ids = _all_user_ids()
    total_docs = total_chunks = 0
    for user_id in user_ids:
        for record in list_documents(user_id):
            count = _index_document(user_id, record)
            if count:
                total_docs += 1
                total_chunks += count

    vector_store.finalize_rebuild()
    logger.info("Reindexed %d documents (%d chunks) across %d users",
               total_docs, total_chunks, len(user_ids))
    return {"users": len(user_ids), "documents": total_docs, "chunks": total_chunks}


def index_missing_documents() -> dict:
    """
    Re-chunks and re-embeds (from stored OCR text, no re-OCR) every document
    that has NO chunks in the vector store — its indexing failed during
    upload ("indexing_failed"), or the vector store was cleared — so every
    document always ends up searchable in chat. Called at startup; cheap
    when nothing's missing (one count query per document).
    """
    fixed_docs = fixed_chunks = 0
    for user_id in _all_user_ids():
        for record in list_documents(user_id):
            if vector_store.count_document_chunks(user_id, record["document_id"]) > 0:
                continue
            count = _index_document(user_id, record)
            if count:
                fixed_docs += 1
                fixed_chunks += count
    return {"documents": fixed_docs, "chunks": fixed_chunks}


def backfill_languages() -> int:
    """Tags documents uploaded before language detection existed with the
    languages found in their stored OCR text (indicbert/scripts.py — rule
    based, instant). Called once at startup; a no-op once every document has
    a "languages" field. Returns how many documents were tagged."""
    tagged = 0
    for user_id in _all_user_ids():
        for record in list_documents(user_id):
            if "languages" in record:
                continue
            pages = get_document_text(user_id, record["document_id"]) or []
            languages = detect_languages("\n".join(p.get("text") or "" for p in pages))
            _update_record(user_id, record["document_id"], languages=languages)
            tagged += 1
    return tagged


def _all_user_ids() -> list[str]:
    if not os.path.isdir(config.USERS_DIR):
        return []
    return [d for d in os.listdir(config.USERS_DIR)
            if os.path.isdir(os.path.join(config.USERS_DIR, d))]


def _status_after_indexing(record: dict) -> str:
    """The ocr_status a document has once it is indexed. Its own status says how
    well its text was READ ("needs_review" from upload stays until the user acts on
    it — a reindex re-embeds the same text, it doesn't read it any better), so it is
    kept; only "indexing_failed" is a statement about the index, and that one is now
    resolved — back to what upload would have set (see upload_document)."""
    status = record.get("ocr_status")
    if status and status != "indexing_failed":
        return status
    return "needs_review" if (record.get("ocr") or {}).get("status") == "unreliable" else "success"


def _index_document(user_id: str, record: dict) -> int:
    """Cleans, chunks and embeds one document from its stored OCR text.
    Returns the number of chunks indexed, or 0 if there was nothing to index
    or it failed — one bad document is logged and skipped, never allowed to
    stop the others (or crash the app at startup)."""
    try:
        pages = get_document_text(user_id, record["document_id"])
        if not pages:
            return 0
        text_processing.clean_pages(pages)
        chunks = text_processing.chunk_pages(
            _indexable(pages), record["document_id"], record["filename"], record["category"])
        if not chunks:
            return 0
        vector_store.add_document_chunks(
            user_id, record["document_id"], record["filename"], record["category"], chunks)
    except Exception:
        logger.exception("Indexing failed for document_id=%s (user_id=%s)",
                         record["document_id"], user_id)
        return 0
    _update_record(user_id, record["document_id"], indexed=True,
                   chunk_count=len(chunks), ocr_status=_status_after_indexing(record))
    return len(chunks)


def reembed_document(user_id: str, record: dict) -> bool:
    """
    Re-chunks and re-embeds an indexed document from its stored OCR text (no OCR)
    under the record's CURRENT filename and category — every chunk is embedded with a
    "Document: <name> | Category: <category>" header (text_processing.chunk_pages), so
    after a rename or a category change the old vectors would keep pointing at the old
    name/category until the next full rebuild. add_document_chunks replaces the
    document's whole chunk set, so nothing stale is left behind.

    Returns False — after logging — when there was nothing to embed or it failed; the
    caller then falls back to correcting the chunks' metadata only (modules/rename,
    change_category). The record itself is not touched.
    """
    try:
        pages = get_document_text(user_id, record["document_id"]) or []
        text_processing.clean_pages(pages)
        chunks = text_processing.chunk_pages(
            _indexable(pages), record["document_id"], record["filename"], record["category"])
        if not chunks:
            return False
        vector_store.add_document_chunks(
            user_id, record["document_id"], record["filename"], record["category"], chunks)
    except Exception:
        logger.exception("Re-embedding document_id=%s (user_id=%s) failed", record["document_id"], user_id)
        return False
    return True


def get_document_text(user_id: str, document_id: str) -> list[dict] | None:
    """The stored per-page OCR text for one of this user's documents."""
    if get_document(user_id, document_id) is None:
        return None
    path = file_utils.document_ocr_path(user_id, document_id)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("pages", [])


def delete_document(user_id: str, document_id: str, password: str | None = None) -> bool:
    """
    Moves the document to the Recycle bin (recycle_bin/store.py): its file and
    stored OCR text go there for 30 days, it leaves the index and the owner
    registry, and its Chroma chunks are dropped, so nothing in the app can see
    it until it is restored. Returns False when the document isn't in this
    user's own index — the caller should 404 in that case without ever having
    looked at anyone else's data.

    A Private (password-protected) document is only deleted with the owner's
    4-digit document password, whether or not it happens to be unlocked right
    now: deleting is at least as destructive as opening it, and without this
    anyone at a logged-in session could remove a document they cannot read.
    Raises DocumentError for a missing/malformed PIN and WrongPasswordError
    for a wrong one (routes count those toward the same lockout as unlocking);
    nothing is deleted in either case.
    """
    record = get_document(user_id, document_id)
    if record is None:
        return False
    if record["visibility"] == "private" and record["auth_enabled"]:
        if not access_control.verify_pin(password or ""):
            raise DocumentError("Enter the 4-digit document password to delete this document.")
        if not auth.verify_document_password(user_id, password):
            raise WrongPasswordError("Incorrect password.")

    record = _pop_record(user_id, document_id)
    if record is None:
        return False

    from answer_cache import service as answer_cache   # here: these import this module
    from recycle_bin import store as recycle_bin
    recycle_bin.move_in(user_id, record)
    vector_store.delete_document(user_id, document_id)
    # Cached answers that may have come from it go now. Its own saved chat and the
    # user's reminders on it stay (unreachable while it is in the bin) so a restore
    # brings them back; erasing it from the bin removes them.
    answer_cache.forget_document(user_id, document_id)
    return True


def change_category(user_id: str, document_id: str, new_category: str, *, reembed: bool = True) -> dict | None:
    """Moves the file between category folders (built-in or one of this
    user's own custom ones) and updates the index record and its Chroma
    chunks: an indexed document is re-embedded under the new category
    (reembed_document — the category is part of every chunk's embedded
    header), falling back to rewriting only the chunks' category metadata
    if that fails. reembed=False goes straight to the metadata, for a caller
    that re-embeds the document itself right afterwards (knowledge/notes.
    create_note renames the new note next) — not embedding it twice."""
    if new_category not in document_categories.list_categories(user_id):
        raise DocumentError("Unknown category.")

    record = get_document(user_id, document_id)
    if record is None:
        return None
    if record["category"] == new_category:
        return record

    old_path = os.path.join(
        file_utils.user_category_dir(user_id, record["category"]), record["stored_name"])
    new_category_dir = file_utils.user_category_dir(user_id, new_category)
    new_path = os.path.join(new_category_dir, record["stored_name"])
    if os.path.exists(old_path):
        os.makedirs(new_category_dir, exist_ok=True)
        shutil.move(old_path, new_path)

    updated = _update_record(user_id, document_id, category=new_category)
    if not (reembed and updated is not None and updated.get("indexed") and reembed_document(user_id, updated)):
        vector_store.update_document_category(user_id, document_id, new_category)
    return updated


# --------------------------------------------------------------------------- #
# Public/Private sharing + document authentication
# --------------------------------------------------------------------------- #

def make_private(user_id: str, document_id: str, password: str) -> dict | None:
    """
    Owner-only: the single "make this Private" action — turns the document
    Private AND password-protected in one step, using `password` as the
    owner's account-wide 4-digit document password (modules/auth.
    set_document_password): the FIRST time the owner ever does this (on any
    document), it SETS that password; every time after (on this or any
    other document), it must instead match the one already set — the
    account password is never updatable, so every document the owner ever
    locks shares the same one.

    Raises DocumentError for a bad PIN format or (once a password already
    exists) a wrong one — the toggle does not flip in either case.
    """
    if get_document(user_id, document_id) is None:
        return None
    if not access_control.verify_pin(password or ""):
        raise DocumentError("Document password must be exactly 4 digits.")
    if auth.has_document_password(user_id):
        if not auth.verify_document_password(user_id, password):
            raise WrongPasswordError("Incorrect password.")
    else:
        try:
            auth.set_document_password(user_id, password)
        except auth.AuthError as exc:
            raise DocumentError(str(exc)) from exc
    return _update_record(user_id, document_id, visibility="private", auth_enabled=True)


def make_public(user_id: str, document_id: str, password: str) -> dict | None:
    """
    Owner-only: turns a Private document back to Public — which needs the
    owner's 4-digit document password, exactly like making it Private.
    Removing a document's protection is at least as sensitive as adding it:
    without this, anyone using a logged-in session (a shared computer, an
    unattended laptop) could open a locked document just by flipping the
    switch. Clears auth_enabled too, since a Public document is never
    password-gated.

    Already Public: nothing to remove, returned as-is. Raises DocumentError
    for a bad PIN format, WrongPasswordError for a wrong PIN — the switch
    doesn't flip in either case.
    """
    record = get_document(user_id, document_id)
    if record is None:
        return None
    if record["visibility"] != "private":
        return record
    if not access_control.verify_pin(password or ""):
        raise DocumentError("Document password must be exactly 4 digits.")
    if not auth.verify_document_password(user_id, password):
        raise WrongPasswordError("Incorrect password.")
    return _update_record(user_id, document_id, visibility="public", auth_enabled=False)


def verify_document_password(owner_id: str, document_id: str, password: str) -> bool:
    """
    Whether `password` unlocks this document — true only if the document
    actually requires one (Private + auth_enabled) AND it matches the
    owner's account-wide document password (modules/auth.
    verify_document_password). The PIN itself lives on the user account in
    users.xlsx, not on the document record.
    """
    record = get_document(owner_id, document_id)
    if record is None or record.get("visibility") != "private" or not record.get("auth_enabled"):
        return False
    return auth.verify_document_password(owner_id, password)
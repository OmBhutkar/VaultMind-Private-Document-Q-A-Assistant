"""
Flask app: multi-user private document vault + RAG chatbot, built on top of
the original OCR Extractor.

Flow (new):
    Register/Login -> Dashboard -> Upload -> OCR (existing engine) ->
    Classify -> Chunk -> Embed -> ChromaDB (user-scoped) ->
    Chat with My Documents (retrieval always filtered by the session's
    user_id — see modules/security.py, modules/vector_store.py)

The original single-page OCR tester is still reachable at /ocr-tool (local
PaddleOCR only; ocr/processor.py gained two-tier multilingual routing — see
ocr/README.md — and the /ocr route works as before).

Run:
    py app.py           # Windows
    python3 app.py      # macOS / Linux
    # then open http://127.0.0.1:5000
"""

import logging
import os
import re
import secrets
import shutil
import tempfile
import time
import uuid

# Keep the terminal readable. The model libraries print download progress bars
# and "already downloaded" notices on every start; these are read when each
# library is first imported, so they are set before anything below imports one.
# Warnings and errors are NOT silenced — those are real.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from flask import (Flask, abort, jsonify, redirect, render_template, request,
                    send_file, send_from_directory, session, url_for)
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_dotenv(path: str) -> None:
    """
    Loads KEY=VALUE lines from a local .env file into the environment.

    Exists so settings and secrets (SECRET_KEY, ...) can be set once in
    a file next to app.py instead of in a shell session — a `$env:X = ...`
    only lasts for that one terminal, which is a common source of "I set
    it but the app still says it's missing". Values already present in the
    real environment take priority and are not overwritten.
    """
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(os.path.join(BASE_DIR, ".env"))


class _OnlyFailedRequests(logging.Filter):
    """Keeps the terminal readable: Flask's dev server prints a line for every request
    (each page's styles, scripts, icons, the alert-bell checks...). Only requests that
    failed (4xx/5xx) are shown; each chat question gets its own [PERF] block instead."""

    _STATUS = re.compile(r'"\s(\d{3})\s')

    def filter(self, record: logging.LogRecord) -> bool:
        match = self._STATUS.search(record.getMessage())
        return match is None or int(match.group(1)) >= 400


logging.getLogger("werkzeug").addFilter(_OnlyFailedRequests())

import config
from alerts import alert_routes
from chat_history import routes as chat_history_routes
from chat_history import store as chat_history_store
from pdf_export import routes as pdf_export_routes
from source_preview import routes as source_preview_routes
from recycle_bin import routes as recycle_bin_routes
from recycle_bin import store as recycle_bin_store
from voice import routes as voice_routes
from chat_actions import routes as chat_actions_routes
from knowledge import routes as knowledge_routes
from modules import (access_control, auth, chat_scope, document_categories, document_manager, download,
                    duplicate_detect, embeddings, llm, rag, rename, reranker, retrieval, security, translation, upload_jobs,
                    vector_store)
from ocr import languages
from ocr.processor import extract_text, warmup, engine_info

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"}
MAX_CONTENT_LENGTH = config.MAX_UPLOAD_BYTES

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
config.ensure_directories()

# Public/Private sharing (see modules/document_manager.backfill_owner_registry):
# populate the cross-user document_id -> owner_id registry for any document
# uploaded before that registry existed, so old documents are reachable by
# the Shared Documents routes just like new ones (defaulting to Private).
try:
    _backfilled = document_manager.backfill_owner_registry()
    if _backfilled:
        print(f"[app] Backfilled the document owner registry for {_backfilled} "
              f"document(s) uploaded before Public/Private sharing was added.")
    _tagged = document_manager.backfill_languages()
    if _tagged:
        print(f"[app] Tagged {_tagged} existing document(s) with their detected languages.")
    # Recycle bin: documents deleted more than RECYCLE_BIN_DAYS ago are erased for good.
    _erased = recycle_bin_store.erase_expired_everywhere()
    if _erased:
        print(f"[app] Recycle bin: erased {_erased} document(s) older than {config.RECYCLE_BIN_DAYS} days.")
except Exception as exc:
    print(f"[app] WARNING: document metadata backfill failed, continuing without it: {exc}")

print(f"[app] Models folder: {config.MODELS_DIR}")
if embeddings.primary_ready():
    print(f"[app] Embeddings: {config.EMBEDDING_MODEL} (primary, "
          f"{'ONNX Runtime from ' + config.EMBEDDING_ONNX_DIR if config.EMBEDDING_BACKEND == 'onnx' else 'PyTorch'}).")
elif config.EMBEDDING_FALLBACK_MODEL:
    print(f"[app] Embeddings: {config.EMBEDDING_FALLBACK_MODEL} (secondary) — {config.EMBEDDING_MODEL} is not "
          f"exported yet. Set it up once with: py tools/export_bge_m3.py  (the index is rebuilt "
          f"with it at the next start).")
else:
    print(f"[app] WARNING: Embeddings: {config.EMBEDDING_MODEL} is not exported and no fallback is set — "
          f"run: py tools/export_bge_m3.py")

# Vector store startup check (spec section 4): verify the persistent
# collection is usable, and rebuild it from each document's stored OCR text
# — no re-OCR — if the embedding model or chunking logic changed since it
# was built (config.INDEX_VERSION / config.EMBEDDING_MODEL). Guarded at this
# top level too: reindex_all() already isolates per-document failures, but
# an unexpected error here (e.g. Chroma itself unavailable) must not stop
# the whole app from starting — chat just runs unindexed until fixed.
try:
    _rebuild_reason = vector_store.needs_rebuild()
    if _rebuild_reason:
        print(f"[app] Vector index needs rebuilding ({_rebuild_reason}) — reindexing "
              f"from stored OCR text...")
        print(f"[app] Reindex result: {document_manager.reindex_all()}")
    # Any document with no chunks in the index (its indexing failed at
    # upload, or the index was cleared) is re-chunked from its stored OCR
    # text now, so every document ends up searchable in chat.
    _healed = document_manager.index_missing_documents()
    if _healed["documents"]:
        print(f"[app] Indexed {_healed['documents']} document(s) that were missing from "
              f"the vector store ({_healed['chunks']} chunks).")
    _stats = vector_store.get_vector_store_stats()
    print(f"[app] Vector store: {_stats['total_chunks']} chunks, "
          f"{_stats['total_documents']} documents, {_stats['total_users']} users "
          f"(model={_stats['embedding_model']}, path={_stats['path']})")
except Exception as exc:
    print(f"[app] WARNING: vector store startup check failed, continuing without "
          f"it: {exc}")

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Document Alerts & Action Tracking (alerts/): /api/alerts*, and the
# `alert_summary` the app bar's bell reads in every template.
app.register_blueprint(alert_routes.bp)
# Saved chat history (chat_history/: /api/chat/history, /api/chat/clear) and its
# PDF download (pdf_export/: /api/chat/export/pdf).
app.register_blueprint(chat_history_routes.bp)
app.register_blueprint(pdf_export_routes.bp)
# Clickable chat sources (source_preview/): POST /api/chat/source, the page + highlights.
app.register_blueprint(source_preview_routes.bp)
# Recycle bin (recycle_bin/): /recycle-bin, and `recycle_bin_count` for the username menu.
app.register_blueprint(recycle_bin_routes.bp)
# Voice questions (voice/): the chat's mic, speech to text on this PC.
app.register_blueprint(voice_routes.bp)
# Actions from chat (chat_actions/): /api/chat/actions/<token>/confirm | cancel.
app.register_blueprint(chat_actions_routes.bp)
# Teach the bot (knowledge/): "Add info" in both chats — /api/info...
app.register_blueprint(knowledge_routes.bp)

if config.SECRET_KEY:
    app.secret_key = config.SECRET_KEY
else:
    # Sessions still work, but everyone is logged out on every restart.
    # Set SECRET_KEY in .env to avoid that (see .env.example).
    app.secret_key = secrets.token_hex(32)
    print("[app] WARNING: SECRET_KEY not set in .env — sessions will not "
          "survive an app restart. See .env.example.")


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# Pages that belong to one specific document (the URL's document_id):
# moving between them — view <-> chat, or reloading after an unlock — keeps
# that document unlocked.
_DOCUMENT_PAGE_ENDPOINTS = {"document_view", "shared_document_view", "shared_document_chat_page"}
# Every other full page. Opening one counts as leaving whatever document was
# unlocked. API calls, static files and JSON endpoints are in neither set,
# so they never relock anything. (The Alerts page unlocks documents in place —
# alerts.js unlocks, then asks /api/alerts/panel for the new content — so it
# never needs to be reloaded to show them; reloading it, like any other page,
# locks them again.)
_OTHER_PAGE_ENDPOINTS = {"index", "dashboard", "documents", "chat_page", "ocr_tool",
                         "login", "register", "alerts.alerts_page", "recycle_bin.recycle_bin_page"}


@app.before_request
def _relock_documents_on_navigation():
    """Document authentication is temporary: a password-protected document
    stays unlocked only while the user remains on its own pages, and asks
    again once they go anywhere else (and after the next login — /logout
    clears the session). Done server-side on each page request so there's
    no browser-timing race with the reload that follows an unlock."""
    if request.method != "GET":
        return
    if request.endpoint in _DOCUMENT_PAGE_ENDPOINTS:
        access_control.relock_all_except((request.view_args or {}).get("document_id"))
    elif request.endpoint in _OTHER_PAGE_ENDPOINTS:
        access_control.relock_all_except(None)


# --------------------------------------------------------------------------- #
# Auth routes
# --------------------------------------------------------------------------- #

@app.route("/")
def index():
    if security.current_user_id():
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        if security.current_user_id():
            return redirect(url_for("dashboard"))
        return render_template("register.html")

    data = security.json_body()
    try:
        user = auth.register(
            data.get("username", ""), data.get("password", ""),
            data.get("confirm_password", ""))
    except auth.AuthError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

    document_categories.ensure_all_category_dirs(user["user_id"])
    session.clear()
    session["user_id"] = user["user_id"]
    session["username"] = user["username"]
    return jsonify({"success": True})


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        if security.current_user_id():
            return redirect(url_for("dashboard"))
        return render_template("login.html")

    data = security.json_body()
    user = auth.authenticate(data.get("username", ""), data.get("password", ""))
    if user is None:
        return jsonify({"success": False, "error": "Invalid username or password"}), 401

    document_categories.ensure_all_category_dirs(user["user_id"])
    session.clear()
    session["user_id"] = user["user_id"]
    session["username"] = user["username"]
    return jsonify({"success": True})


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #

@app.route("/dashboard")
@security.login_required
def dashboard():
    user_id = security.current_user_id()
    records = document_manager.list_documents(user_id)
    return render_template(
        "dashboard.html",
        username=security.current_username(),
        active="dashboard",
        categories=document_categories.list_categories(user_id),
        builtin_categories=set(config.CATEGORIES.keys()),
        category_counts=document_manager.category_counts(user_id),
        total_documents=len(records),
        private_documents=sum(1 for r in records if r["visibility"] == "private"),
        max_upload_mb=config.MAX_UPLOAD_MB,
        upload_formats=config.UPLOAD_FORMATS,
        legacy_formats=config.LEGACY_FORMAT_HINTS,
        alerts=alert_routes.safe_alerts(user_id),
    )


# --------------------------------------------------------------------------- #
# Document upload / management
#
# Every route below derives the acting user from the session (never from a
# request parameter) and only ever touches that user's own index/files — see
# modules/security.py and modules/document_manager.py.
# --------------------------------------------------------------------------- #

@app.route("/upload", methods=["POST"])
@security.api_login_required
def upload():
    user_id = security.current_user_id()

    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"}), 400
    file_storage = request.files["file"]
    if file_storage.filename == "":
        return jsonify({"success": False, "error": "No file selected"}), 400

    requested_category = (request.form.get("category") or "").strip()
    # The exact same file again (modules/duplicate_detect) is refused with 409 and
    # the original's name and date, before any OCR runs — unless the user said
    # "upload it anyway" (allow_duplicate=1).
    allow_duplicate = request.form.get("allow_duplicate") == "1"

    # The dashboard asks for a background upload (async=1): the file is
    # stored, the work runs in a thread, and the browser polls /api/upload/<id>
    # for the REAL stage — instead of waiting on one request that says nothing
    # for as long as reading a scan takes.
    if request.form.get("async"):
        try:
            document_manager.validate_upload_filename(file_storage.filename)
        except document_manager.DocumentError as exc:
            return jsonify({"success": False, "error": str(exc)}), 400
        work_dir = tempfile.mkdtemp(prefix="upload_job_")
        saved = _SavedUpload(os.path.join(work_dir, "upload.bin"), file_storage.filename)
        file_storage.save(saved.path)
        duplicate = None if allow_duplicate else duplicate_detect.check(
            user_id, duplicate_detect.file_hash(saved.path))
        if duplicate:
            shutil.rmtree(work_dir, ignore_errors=True)
            return _duplicate_response(duplicate)

        def run(progress):
            try:
                record = document_manager.upload_document(user_id, saved, progress,
                                                          category=requested_category or None)
            except document_manager.DocumentError as exc:
                raise upload_jobs.JobError(str(exc)) from exc
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
            return _apply_requested_category(user_id, record, requested_category)

        return jsonify({"success": True, "job_id": upload_jobs.start(user_id, run)}), 202

    # Saved to disk first and hashed there: an upload's stream cannot always be read
    # twice (hashing it in place left the PDF empty when it could not be rewound).
    work_dir = tempfile.mkdtemp(prefix="upload_")
    saved = _SavedUpload(os.path.join(work_dir, "upload.bin"), file_storage.filename)
    try:
        file_storage.save(saved.path)
        duplicate = None if allow_duplicate else duplicate_detect.check(
            user_id, duplicate_detect.file_hash(saved.path))
        if duplicate:
            return _duplicate_response(duplicate)
        record = document_manager.upload_document(user_id, saved, category=requested_category or None)
    except document_manager.DocumentError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception:
        app.logger.exception("Upload failed")
        return jsonify({"success": False, "error": "Upload failed. Please try again."}), 500
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return jsonify({"success": True,
                    "document": _apply_requested_category(user_id, record, requested_category)})


def _duplicate_response(duplicate: dict):
    """409: this exact file is already in the vault. The browser offers "Upload anyway",
    which sends it again with allow_duplicate=1."""
    return jsonify({"success": False, "error": duplicate["message"], "duplicate": duplicate}), 409


class _SavedUpload:
    """An upload already written to disk, shaped like the file object
    document_manager.upload_document expects (a .filename and a .save())."""

    def __init__(self, path: str, filename: str):
        self.path, self.filename = path, filename

    def save(self, destination: str) -> None:
        shutil.copyfile(self.path, destination)


def _apply_requested_category(user_id: str, record: dict, requested_category: str) -> dict:
    """Optional manual category override at upload time (spec section 6 also
    allows changing it later from the documents page). Any of this user's
    categories — built-in or their own custom one — is a valid target.
    upload_document already files and embeds the document under it, so this is
    only a safety net (a category that changed meanwhile) and normally does nothing."""
    if (requested_category and requested_category in document_categories.list_categories(user_id)
            and requested_category != record["category"]):
        try:
            return document_manager.change_category(
                user_id, record["document_id"], requested_category) or record
        except document_manager.DocumentError:
            pass
    return record


@app.route("/api/upload/<job_id>")
@security.api_login_required
def upload_status(job_id):
    """Where a background upload is: status reading | indexing | done | error,
    the progress within it, and the document (done) or the message (error).
    404 for a job that isn't this user's, exactly as for one that doesn't exist."""
    snapshot = upload_jobs.status(security.current_user_id(), job_id)
    if snapshot is None:
        return jsonify({"success": False, "error": "Not found"}), 404
    return jsonify({"success": True, **snapshot})


@app.route("/documents")
@security.login_required
def documents():
    user_id = security.current_user_id()
    categories = document_categories.list_categories(user_id)
    active_category = request.args.get("category") or None
    if active_category not in categories:
        active_category = None

    records = document_manager.list_documents(user_id, category=active_category)
    groups: dict[str, list] = {label: [] for label in categories}
    for record in records:
        groups.setdefault(record["category"], []).append(record)

    return render_template(
        "documents.html",
        username=security.current_username(),
        active="documents",
        categories=categories,
        builtin_categories=set(config.CATEGORIES.keys()),
        active_category=active_category,
        groups=groups,
        any_documents=bool(records),
        has_document_password=auth.has_document_password(user_id),
    )


@app.route("/documents/<document_id>")
@security.login_required
def document_view(document_id):
    user_id = security.current_user_id()
    doc = document_manager.get_document(user_id, document_id)
    if doc is None:
        # Same response whether the document doesn't exist or belongs to
        # someone else — existence is never revealed (spec section 21).
        abort(404)

    # Locking a document (Private + the password requirement on) locks it
    # for its own owner too, not just other users — modules/access_control.
    # can_view() is the same check the Shared Documents routes use.
    if not access_control.can_view(user_id, user_id, doc):
        return render_template(
            "document_view.html",
            username=security.current_username(),
            active="documents",
            doc=doc,
            locked=True,
            pages=[],
        )

    pages = document_manager.get_document_text(user_id, document_id) or []
    return render_template(
        "document_view.html",
        username=security.current_username(),
        active="documents",
        doc=doc,
        locked=False,
        pages=pages,
    )


@app.route("/documents/<document_id>/ocr")
@security.api_login_required
def document_ocr_route(document_id):
    """
    The raw OCR result of one of the signed-in user's documents, for inspecting it:
    the summary (languages, scripts, flags, engines, models) and, per page, the text
    exactly as stored plus every region with its confidence, language, script and
    low-confidence / suspicious flags. Same rule as the document page: nothing for a
    document that is locked, 404 for one that is not the user's own.
    """
    user_id = security.current_user_id()
    doc = document_manager.get_document(user_id, document_id)
    if doc is None:
        return jsonify({"success": False, "error": "Not found"}), 404
    if not access_control.can_view(user_id, user_id, doc):
        return jsonify({"success": False, "locked": True,
                        "error": "This document is password-protected."}), 403
    return jsonify({"success": True, "document_id": document_id, "filename": doc["filename"],
                    "ocr_status": doc.get("ocr_status"), "ocr": doc.get("ocr"),
                    "pages": document_manager.get_document_text(user_id, document_id) or []})


@app.route("/documents/<document_id>", methods=["DELETE"])
@security.api_login_required
def delete_document_route(document_id):
    """
    Owner-only. A Private document needs the 4-digit document password in the
    JSON body ({"password": "1234"}) — see document_manager.delete_document —
    under the same wrong-attempt lockout as unlocking it (modules/
    access_control): 5 wrong PINs lock that document for a minute, so
    deleting can't be used to guess the PIN. A Public one needs no body.
    """
    user_id = security.current_user_id()
    if access_control.is_locked_out(user_id, document_id):
        wait = access_control.lockout_seconds_remaining(user_id, document_id)
        return jsonify({"success": False,
                        "error": f"Too many incorrect attempts. Try again in {wait} seconds."}), 429

    data = security.json_body()
    # Deleting a Private document always checks its PIN; a Public one checks none, so
    # deleting it must not clear the wrong-PIN count (it was never checked).
    pin_checked = access_control.is_protected(document_manager.get_document(user_id, document_id))
    try:
        deleted = document_manager.delete_document(user_id, document_id, str(data.get("password") or ""))
    except document_manager.WrongPasswordError as exc:
        access_control.record_failed_attempt(user_id, document_id)
        return jsonify({"success": False, "error": str(exc)}), 400
    except document_manager.DocumentError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    if not deleted:
        return jsonify({"success": False, "error": "Not found"}), 404
    if pin_checked:
        access_control.reset_failed_attempts(user_id, document_id)
    return jsonify({"success": True})


@app.route("/documents/<document_id>/category", methods=["POST"])
@security.api_login_required
def change_document_category_route(document_id):
    user_id = security.current_user_id()
    data = security.json_body()
    new_category = (data.get("category") or "").strip()
    if new_category not in document_categories.list_categories(user_id):
        return jsonify({"success": False, "error": "Unknown category"}), 400

    try:
        updated = document_manager.change_category(user_id, document_id, new_category)
    except document_manager.DocumentError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    if updated is None:
        return jsonify({"success": False, "error": "Not found"}), 404
    return jsonify({"success": True, "document": updated})


@app.route("/documents/<document_id>/download", methods=["GET", "POST"])
@security.api_login_required
def download_document_route(document_id):
    """
    Owner-only: the original uploaded file (modules/download). GET for a Public
    document, or a Private one unlocked in this session; a locked one answers 403
    {"locked": true} and is downloaded with POST {"password": "1234"} — under the same
    wrong-attempt lockout as unlocking it. Not a page, so it relocks nothing.
    """
    user_id = security.current_user_id()
    if access_control.is_locked_out(user_id, document_id):
        wait = access_control.lockout_seconds_remaining(user_id, document_id)
        return jsonify({"success": False,
                        "error": f"Too many incorrect attempts. Try again in {wait} seconds."}), 429

    data = security.json_body()
    # Only a locked document's download checks the PIN (an unlocked or Public one needs none).
    pin_checked = access_control.needs_password(user_id, user_id, document_manager.get_document(user_id, document_id))
    try:
        found = download.original_file(user_id, document_id, str(data.get("password") or "") or None)
    except download.DownloadLocked as exc:
        return jsonify({"success": False, "locked": True, "error": str(exc)}), 403
    except document_manager.WrongPasswordError as exc:
        access_control.record_failed_attempt(user_id, document_id)
        return jsonify({"success": False, "error": str(exc)}), 400
    except document_manager.DocumentError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    if found is None:
        return jsonify({"success": False, "error": "Not found"}), 404
    if pin_checked:                                  # it was checked, and it was right
        access_control.reset_failed_attempts(user_id, document_id)

    path, name, mimetype = found
    response = send_file(path, mimetype=mimetype, as_attachment=True, download_name=name)
    response.headers["Cache-Control"] = "no-store"  # a private file must not linger in a cache
    return response


@app.route("/documents/<document_id>/rename", methods=["POST"])
@security.api_login_required
def rename_document_route(document_id):
    """
    Owner-only: {"name": "Car policy 2026", "password": "1234"} — see modules/rename.
    The extension is kept; a Private document needs its 4-digit document password,
    under the same wrong-attempt lockout as unlocking or deleting it.
    """
    user_id = security.current_user_id()
    if access_control.is_locked_out(user_id, document_id):
        wait = access_control.lockout_seconds_remaining(user_id, document_id)
        return jsonify({"success": False,
                        "error": f"Too many incorrect attempts. Try again in {wait} seconds."}), 429

    data = security.json_body()
    # Renaming a Private document always checks its PIN; a Public one checks none.
    pin_checked = access_control.is_protected(document_manager.get_document(user_id, document_id))
    try:
        updated = rename.rename_document(user_id, document_id, str(data.get("name") or ""),
                                         str(data.get("password") or ""))
    except document_manager.WrongPasswordError as exc:
        access_control.record_failed_attempt(user_id, document_id)
        return jsonify({"success": False, "error": str(exc)}), 400
    except document_manager.DocumentError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    if updated is None:
        return jsonify({"success": False, "error": "Not found"}), 404
    if pin_checked:
        access_control.reset_failed_attempts(user_id, document_id)
    return jsonify({"success": True, "document": updated})


# --------------------------------------------------------------------------- #
# Custom categories — every user starts with the built-in set
# (config.CATEGORIES) and can add their own on top (modules/document_categories).
# --------------------------------------------------------------------------- #

@app.route("/categories", methods=["POST"])
@security.api_login_required
def add_category_route():
    user_id = security.current_user_id()
    data = security.json_body()
    try:
        updated = document_categories.add_category(user_id, data.get("label") or "")
    except document_categories.CategoryError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    return jsonify({"success": True, "categories": updated})


@app.route("/categories/<label>", methods=["DELETE"])
@security.api_login_required
def delete_category_route(label):
    """Owner-only by construction: document_categories.remove_category only
    ever reads/writes the acting user's own categories.json and reassigns
    only that user's own documents (modules/document_manager.list_documents
    is itself user-scoped)."""
    user_id = security.current_user_id()
    try:
        updated = document_categories.remove_category(user_id, label)
    except document_categories.CategoryError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    return jsonify({"success": True, "categories": updated})


@app.route("/documents/<document_id>/make-private", methods=["POST"])
@security.api_login_required
def make_document_private_route(document_id):
    """
    Owner-only: the single "make this Private" action (spec: "Public/
    Private Document Access & Authentication") — every document starts
    Public; this is the only way to lock one, and it takes the 4-digit
    password right here rather than requiring it to be set separately
    beforehand. See document_manager.make_private for what happens on the
    first call ever (sets the owner's account password) vs. every one
    after (must match it).
    """
    return _switch_privacy(document_id, document_manager.make_private)


@app.route("/documents/<document_id>/make-public", methods=["POST"])
@security.api_login_required
def make_document_public_route(document_id):
    """Owner-only: turns a Private document back to Public — which needs
    the document password too (see document_manager.make_public for why)."""
    return _switch_privacy(document_id, document_manager.make_public)


def _switch_privacy(document_id, action):
    """
    Runs make_private/make_public with the "password" from the request,
    under the same wrong-attempt lockout as unlocking a document
    (modules/access_control): 5 wrong PINs lock that document for a
    minute, so switching Private <-> Public can't be used to guess it.
    """
    user_id = security.current_user_id()
    if access_control.is_locked_out(user_id, document_id):
        wait = access_control.lockout_seconds_remaining(user_id, document_id)
        return jsonify({"success": False,
                        "error": f"Too many incorrect attempts. Try again in {wait} seconds."}), 429

    data = security.json_body()
    try:
        updated = action(user_id, document_id, str(data.get("password") or ""))
    except document_manager.WrongPasswordError as exc:
        access_control.record_failed_attempt(user_id, document_id)
        return jsonify({"success": False, "error": str(exc)}), 400
    except document_manager.DocumentError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    if updated is None:
        return jsonify({"success": False, "error": "Not found"}), 404
    access_control.reset_failed_attempts(user_id, document_id)
    return jsonify({"success": True, "document": updated})


# --------------------------------------------------------------------------- #
# Chat with My Documents
# --------------------------------------------------------------------------- #

@app.route("/chat")
@security.login_required
def chat_page():
    """Chat with My Documents. ?document=<id> or ?category=<label> opens it
    already scoped to that document/category (validated against the user's own
    — anything else falls back to all documents)."""
    user_id = security.current_user_id()
    wanted = {"type": "all"}
    if request.args.get("document"):
        wanted = {"type": "document", "document_id": request.args["document"]}
    elif request.args.get("category"):
        wanted = {"type": "category", "label": request.args["category"]}
    scope, _problem = chat_scope.parse_scope(user_id, wanted)
    return render_template(
        "chat.html",
        username=security.current_username(),
        active="chat",
        scope_catalog=chat_scope.scope_catalog(user_id),
        initial_scope=chat_scope.describe_scope(user_id, scope),
    )


@app.route("/api/chat/scopes")
@security.api_login_required
def api_chat_scopes():
    """Fresh picker data (categories with counts, documents with lock state) —
    the browser re-fetches it after unlocking a document."""
    return jsonify({"success": True, "catalog": chat_scope.scope_catalog(security.current_user_id())})


@app.route("/api/chat/scope", methods=["POST"])
@security.api_login_required
def api_chat_scope():
    """
    Switch the chat's scope by picking it (as opposed to typing "switch to
    ..."). Body: {"scope": {...}}. The scope is validated against the session
    user's own documents and categories.
      200 {"success": true,  "scope": <described scope>, "message": "..."}
      200 {"success": false, "locked": true, "document_id", "name", "error"}
          — the document is password-protected: unlock it first (POST
          /shared/<id>/unlock), then pick it again
      400 {"success": false, "error": "..."} — not one of the user's own
    """
    user_id = security.current_user_id()
    data = security.json_body()
    scope, problem = chat_scope.parse_scope(user_id, data.get("scope"))
    if problem:
        return jsonify({"success": False, "error": "That document or category is no longer available.",
                        "scope": chat_scope.describe_scope(user_id, scope)}), 400
    info = chat_scope.describe_scope(user_id, scope)
    if info["type"] == "document" and info["locked"]:
        return jsonify({"success": False, "locked": True, "document_id": info["document_id"],
                        "name": info["name"],
                        "error": f"{info['name']} is password-protected. Enter its password to chat with it."})
    return jsonify({"success": True, "scope": info, "message": chat_scope.switch_message(info)})


def _apply_edit(user_id: str, data: dict, document_id: str | None = None) -> None:
    """An edited question ({"edit": {"turn": n, "original": "..."}} beside the new
    "question"): the saved chat is cut back to before the question that was edited, so
    the edited one — answered and saved like any new question — takes its place, and
    nothing after it stays (chat_history.store.truncate_at_question)."""
    edit = data.get("edit")
    if not isinstance(edit, dict) or not isinstance(edit.get("original"), str):
        return
    if document_id and chat_history_store.document_access(user_id, document_id):
        return      # locked (or not readable): its chat is not touched, exactly as its history isn't served
    try:
        turn = int(edit.get("turn", -1))
    except (TypeError, ValueError):
        turn = -1
    try:
        chat_history_store.truncate_at_question(user_id, turn, edit["original"], document_id=document_id)
    except Exception:   # the history can't be cut: the edited question is still answered
        app.logger.exception("Could not replace the edited question in the chat history")


@app.route("/api/chat", methods=["POST"])
@security.api_login_required
def api_chat():
    # CRITICAL: user_id comes from the session only — never from the
    # request body — so this endpoint can't be pointed at another user's
    # documents by editing the JSON payload.
    user_id = security.current_user_id()

    data = security.json_body()
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"success": False, "error": "Please enter a question."}), 400

    # "Not helpful" on an earlier answer: the browser resends the SAME question with
    # regenerate=true and that answer's own "sources" list, exactly as this route
    # returned it the first time — see rag.answer_question's docstring for what that
    # buys (never the same deterministic answer twice, a real chance at different
    # evidence, a fuller token budget).
    regenerate = bool(data.get("regenerate"))
    previous_sources = data.get("previous_sources") if regenerate else None
    if not isinstance(previous_sources, list):
        previous_sources = None
    if not regenerate:
        _apply_edit(user_id, data)

    try:
        result = rag.answer_question(user_id, question, data.get("scope"),
                                     regenerate=regenerate, previous_sources=previous_sources)
    except Exception:
        app.logger.exception("Chat failed")
        return jsonify({"success": False, "error": "Chat failed. Please try again."}), 500

    return jsonify({
        "success": True, "answer": result["answer"], "sources": result["sources"],
        "pipeline": result.get("pipeline"),
        # An unclear question: the questions to offer as buttons (modules/fuzzy_query).
        "clarify": result.get("clarify") or [],
        # A command from chat (chat_actions/): its confirmation card, or links once done.
        "action": result.get("action"), "links": result.get("links") or [],
        # The scope AFTER this turn — a typed "switch to ..." changes it — and
        # what happened (see rag.answer_question). Always present, so the UI
        # never has to guess.
        "scope": result.get("scope") or chat_scope.describe_scope(user_id, chat_scope.ALL),
        "event": result.get("event"),
    })


@app.route("/api/debug/retrieve", methods=["POST"])
@security.api_login_required
def api_debug_retrieve():
    """
    Development-only retrieval inspector (spec section 20): shows exactly
    what semantic search, keyword search and the merged re-rank returned for
    a question, scoped to the logged-in user. Gated by
    ENABLE_DEBUG_ENDPOINTS — never enable this in production.
    """
    if not config.ENABLE_DEBUG_ENDPOINTS:
        abort(404)

    user_id = security.current_user_id()
    data = security.json_body()
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"success": False, "error": "Please enter a question."}), 400

    trace = retrieval.debug_retrieval(question, user_id)
    return jsonify({
        "question": question,
        "user_id": user_id,
        "category_signal": trace["category"],
        "results": [{
            "filename": c["filename"], "page": c["page_number"], "category": c["category"],
            "score": c["score"], "text": c["text"],
        } for c in trace["context_chunks"]],
    })


# --------------------------------------------------------------------------- #
# Shared Documents — Public/Private access + document authentication
#
# There's no browse/list page: a document (Public or Private) is only ever
# reached by its exact link/ID, shared out of band by the owner. Every
# route still requires its own login (security.login_required /
# api_login_required) and still derives the ACTING user only from the
# session — but the TARGET document's owner comes from
# document_manager.find_owner()/get_any_document() (the one place a
# document_id can be resolved across every user). The permission decision
# itself always goes through modules/access_control.can_view() — see that
# module for the exact rule (owner AND unlocked, or Public, or Private +
# unlocked this session — locking now applies to the owner too, not just
# other users) — so it's made the same way here as it is inside
# rag.answer_question_for_document(), never duplicated ad hoc.
# --------------------------------------------------------------------------- #

@app.route("/shared/<document_id>")
@security.login_required
def shared_document_view(document_id):
    user_id = security.current_user_id()
    found = document_manager.get_any_document(document_id)
    if found is None:
        abort(404)
    owner_id, doc = found

    if owner_id == user_id:
        return redirect(url_for("document_view", document_id=document_id))

    if not access_control.can_view(user_id, owner_id, doc):
        if doc["visibility"] == "private" and doc["auth_enabled"]:
            owner = auth.get_user(owner_id)
            return render_template(
                "shared_document_view.html",
                username=security.current_username(),
                active="shared",
                doc=doc,
                owner_username=owner["username"] if owner else "unknown",
                locked=True,
                pages=[],
            )
        # Private with authentication not configured — no path in for
        # anyone but the owner (spec section 3). Same 404 as "doesn't
        # exist" — existence is never revealed to someone who can't see it.
        abort(404)

    owner = auth.get_user(owner_id)
    pages = document_manager.get_document_text(owner_id, document_id) or []
    return render_template(
        "shared_document_view.html",
        username=security.current_username(),
        active="shared",
        doc=doc,
        owner_username=owner["username"] if owner else "unknown",
        locked=False,
        pages=pages,
    )


@app.route("/shared/<document_id>/unlock", methods=["POST"])
@security.api_login_required
def unlock_shared_document(document_id):
    # Deliberately no owner_id == user_id shortcut: locking a document now
    # locks it for its own owner too (modules/access_control.can_view), so
    # the owner unlocks it through this exact same endpoint as anyone else.
    found = document_manager.get_any_document(document_id)
    if found is None:
        return jsonify({"success": False, "error": "Not found"}), 404
    owner_id, doc = found

    if doc["visibility"] != "private" or not doc["auth_enabled"]:
        # Nothing to unlock: there is no authentication configured for it.
        return jsonify({"success": False, "error": "Not found"}), 404

    if access_control.is_locked_out(owner_id, document_id):
        wait = access_control.lockout_seconds_remaining(owner_id, document_id)
        return jsonify({
            "success": False,
            "error": f"Too many incorrect attempts. Try again in {wait} seconds.",
        }), 429

    data = security.json_body()
    password = str(data.get("password") or "")
    if not document_manager.verify_document_password(owner_id, document_id, password):
        access_control.record_failed_attempt(owner_id, document_id)
        return jsonify({"success": False, "error": "Incorrect password"}), 401

    access_control.mark_unlocked(owner_id, document_id)
    return jsonify({"success": True})


@app.route("/shared/<document_id>/chat")
@security.login_required
def shared_document_chat_page(document_id):
    user_id = security.current_user_id()
    found = document_manager.get_any_document(document_id)
    if found is None:
        abort(404)
    owner_id, doc = found

    # Password-protected and not unlocked yet (by anyone, including the
    # owner — see modules/access_control.can_view): show the same password
    # prompt the view route does, not a bare 404, so there's actually a way
    # to unlock it from here rather than a dead end.
    if not access_control.can_view(user_id, owner_id, doc):
        if doc["visibility"] == "private" and doc["auth_enabled"]:
            return render_template(
                "shared_chat.html",
                username=security.current_username(),
                active="shared",
                doc=doc,
                locked=True,
            )
        abort(404)

    return render_template(
        "shared_chat.html",
        username=security.current_username(),
        active="shared",
        doc=doc,
        locked=False,
        # "Add info" (knowledge/) only in the chat of the user's own document.
        can_add_info=owner_id == user_id,
    )


@app.route("/api/shared/<document_id>/chat", methods=["POST"])
@security.api_login_required
def api_shared_chat(document_id):
    # CRITICAL: exactly like /api/chat, the ACTING user_id comes only from
    # the session. document_id names the target document; whether that user
    # may actually query it is re-verified from scratch inside
    # rag.answer_question_for_document (modules/access_control.can_view) —
    # this route never trusts that the caller already passed the view/unlock
    # screens, so it can't be bypassed by calling this endpoint directly.
    user_id = security.current_user_id()
    owner_id = document_manager.find_owner(document_id)
    if owner_id is None:
        return jsonify({"success": False, "error": "Not found"}), 404

    data = security.json_body()
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"success": False, "error": "Please enter a question."}), 400

    # "Not helpful" retry — see /api/chat's identical handling just above.
    regenerate = bool(data.get("regenerate"))
    previous_sources = data.get("previous_sources") if regenerate else None
    if not isinstance(previous_sources, list):
        previous_sources = None
    if not regenerate:
        _apply_edit(user_id, data, document_id=document_id)

    try:
        result = rag.answer_question_for_document(user_id, owner_id, document_id, question,
                                                  regenerate=regenerate, previous_sources=previous_sources)
    except Exception:
        app.logger.exception("Shared document chat failed")
        return jsonify({"success": False, "error": "Chat failed. Please try again."}), 500

    if result["method"] == "access_denied":
        return jsonify({"success": False, "error": "You don't have access to this document."}), 403

    return jsonify({"success": True, "answer": result["answer"], "sources": result["sources"],
                    "pipeline": result.get("pipeline"), "clarify": result.get("clarify") or [],
                    "action": result.get("action"), "links": result.get("links") or []})


# --------------------------------------------------------------------------- #
# Original OCR tester (unchanged functionality, moved from "/" to "/ocr-tool")
# --------------------------------------------------------------------------- #

@app.route("/ocr-tool")
def ocr_tool():
    return render_template("index.html", username=security.current_username(), active="ocr")


@app.route("/health")
def health():
    """Reports whether the OCR engine loaded successfully."""
    return jsonify(engine_info())


@app.route("/engines")
def engine_list():
    """The engine menu: the local PaddleOCR pipeline — images never leave this computer."""
    return jsonify({"engines": [{"code": "paddleocr", "label": "PaddleOCR"}], "default": "paddleocr"})


@app.route("/languages")
def language_list():
    """
    The language menu, built server-side so the UI and the engine can never
    disagree about what is actually recognisable.
    """
    info = engine_info()
    return jsonify({
        "languages": languages.catalogue(),
        "default": info["default_lang"],
        "auto_langs": info["auto_langs"],
    })


@app.route("/ocr", methods=["POST"])
def ocr():
    """
    Accepts multipart/form-data with:
        image        : the file           (required)
        engine       : "paddleocr" (optional — the only engine)
        lang         : language code or "auto"  (optional, default auto)
        preprocess   : "true" / "false"   (optional, default true)
        visualize    : "true" / "false"   (optional, default false)

    Returns JSON:
        { success, text, lines[], confidence, languages[], processing_time,
          overlay_url, engine, detected_language }
    """
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image uploaded"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": "Unsupported file type. Allowed: %s"
                     % ", ".join(sorted(ALLOWED_EXTENSIONS)),
        }), 400

    # Unique name so concurrent uploads never collide.
    safe_name = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{safe_name}"
    saved_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(saved_path)

    engine = (request.form.get("engine") or "paddleocr").strip() or "paddleocr"
    if engine != "paddleocr":
        return jsonify({"success": False, "error": "Unsupported engine: %s" % engine}), 400

    lang = (request.form.get("lang") or "").strip() or None
    if lang and lang != "auto" and not languages.is_supported(lang):
        return jsonify({
            "success": False,
            "error": "Unsupported language: %s" % lang,
        }), 400

    do_preprocess = request.form.get("preprocess", "true").lower() != "false"
    do_visualize = request.form.get("visualize", "false").lower() == "true"

    started = time.time()
    try:
        result = extract_text(
            saved_path,
            lang=lang,
            preprocess=do_preprocess,
            visualize=do_visualize,
            output_dir=app.config["OUTPUT_FOLDER"],
        )
        result["engine"] = "paddleocr"
    except Exception as exc:  # OCR must never 500 the whole app
        app.logger.exception("OCR failed")
        return jsonify({"success": False, "error": f"OCR failed: {exc}"}), 500

    result["processing_time"] = round(time.time() - started, 2)
    result["success"] = True

    if result.get("overlay_file"):
        result["overlay_url"] = "/outputs/" + result.pop("overlay_file")

    return jsonify(result)


@app.route("/outputs/<path:filename>")
def serve_output(filename):
    """Serves bounding-box overlay images."""
    return send_from_directory(app.config["OUTPUT_FOLDER"], filename)


@app.errorhandler(404)
def not_found(_):
    return jsonify({"success": False, "error": "Not found"}), 404


@app.errorhandler(413)
def too_large(_):
    return jsonify({
        "success": False,
        "error": "File too large (limit %d MB)" % (MAX_CONTENT_LENGTH // (1024 * 1024)),
    }), 413


@app.errorhandler(500)
def server_error(_exc):
    app.logger.exception("Unhandled server error")
    return jsonify({"success": False, "error": "Something went wrong. Please try again."}), 500


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def _quiet_ocr_notices() -> None:
    """PaddleX logs "Model files already exist. Using cached files..." at INFO
    for every OCR model on every start. Warnings and errors still show."""
    try:
        from paddlex.utils import logging as paddlex_logging
        paddlex_logging.setup_logging("WARNING")
    except Exception:
        pass    # a different PaddleX: just a little more output


if __name__ == "__main__":
    _quiet_ocr_notices()
    # Load the models before serving so the first request isn't slow.
    warmup()
    llm.warmup()  # loads in a background thread — OCR warmup above is the blocking one
    translation.warmup()  # likewise: the first Marathi question shouldn't wait ~20 s for the model
    embeddings.warmup()   # likewise: the first upload shouldn't spend ~6 s loading it
    reranker.warmup()     # likewise: the cross-encoder (when RERANKER_ENABLED=1)
    # Browsers allow the chat's mic only on localhost or https://, so say which address to open.
    ssl_context = None
    if config.APP_HTTPS:
        ssl_context = ((config.SSL_CERT_FILE, config.SSL_KEY_FILE)
                       if config.SSL_CERT_FILE and config.SSL_KEY_FILE else "adhoc")
        print("[app] HTTPS is on: open https://localhost:5000 here, or https://<this PC's IP>:5000 "
              "from another device (with a self-signed certificate the browser warns once: "
              "Advanced -> Proceed). The chat's mic works on both.")
    else:
        print("[app] Open http://localhost:5000 on this computer — the chat's mic works there. "
              "(Browsers block the mic on http://<IP address> links; set APP_HTTPS=1 in .env "
              "to use voice from a phone or another computer.)")
    # debug=False: the reloader would load the OCR models twice.
    app.run(host="0.0.0.0", port=5000, debug=False, ssl_context=ssl_context)

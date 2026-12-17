"""
"Add info" (both chats) — the user's own information for the bot.

    GET    /api/info?document_id=<id>   what has been added (to that document's chat, or all)
    GET    /api/info/targets            the categories and documents it can be added to
    POST   /api/info                    {"title"?, "text" (the details), "document_id"?, "source": "typed"|"voice"}
                                        -> {"item", "events": [...]}   a note, saved and indexed
    PUT    /api/info/<id>               {"title", "text"} -> {"item", "events"}
                                        a note's title and details, or a file's name and note
    DELETE /api/info/<id>               {"password"?} -> to the Recycle bin
    POST   /api/info/upload             multipart "file", "title"?, "details"?, "document_id"?, "allow_duplicate"?
                                        -> 202 {"job_id"}; poll GET /api/upload/<job_id>
                                        (the dashboard's own background upload)
    GET    /api/info/<id>/events        the alerts its dates made -> Add to Calendar / .ics

Signed-in users only; everything is looked up in the user's OWN index, so another user's
information can't be read, linked to, edited or deleted (404). "document_id" — the chat it
is added in — must be the user's own document too.
"""

from __future__ import annotations

import os
import shutil
import tempfile

from flask import Blueprint, jsonify, request, url_for

import config
from knowledge import events, notes
from modules import document_manager, duplicate_detect, security, upload_jobs

bp = Blueprint("knowledge", __name__)


def _error(message: str, status: int = 400, **extra):
    return jsonify({"success": False, "error": message, **extra}), status


def _item(user_id: str, record: dict) -> dict:
    found = next((i for i in notes.list_info(user_id) if i["document_id"] == record["document_id"]), None)
    item = found or {"document_id": record["document_id"], "title": record["filename"]}
    item["view_url"] = url_for("document_view", document_id=record["document_id"])
    return item


def _asset_version() -> int:
    """Changes whenever the panel's script or styles change, so the pages ask for the
    new files (?v=...) instead of a copy the browser kept."""
    static = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static")
    try:
        return int(max(os.path.getmtime(os.path.join(static, p)) for p in ("js/add_info.js", "css/add_info.css")))
    except OSError:
        return 0


@bp.app_context_processor
def inject_info_formats() -> dict:
    extensions = [e for group in config.UPLOAD_FORMATS.values() for e in group]
    return {"info_accept": ",".join(f".{e}" for e in extensions),
            "info_max_mb": config.MAX_UPLOAD_MB,
            "info_version": _asset_version()}


@bp.route("/api/info")
@security.api_login_required
def list_info():
    user_id = security.current_user_id()
    linked = request.args.get("document_id") or None
    items = notes.list_info(user_id, linked)
    for item in items:
        item["view_url"] = url_for("document_view", document_id=item["document_id"])
    return jsonify({"success": True, "items": items})


@bp.route("/api/info/targets")
@security.api_login_required
def info_targets():
    """The categories and documents "Add info" in the main chat can attach information to."""
    return jsonify({"success": True, "categories": notes.targets(security.current_user_id())})


@bp.route("/api/info", methods=["POST"])
@security.api_login_required
def add_note():
    user_id = security.current_user_id()
    data = security.json_body()
    try:
        record = notes.create_note(user_id, str(data.get("text") or ""), title=str(data.get("title") or ""),
                                   linked_document_id=data.get("document_id") or None,
                                   source=str(data.get("source") or "typed"))
    except notes.InfoError as exc:
        return _error(str(exc))
    return jsonify({"success": True, "item": _item(user_id, record), "events": events.for_document(user_id, record)})


@bp.route("/api/info/<document_id>", methods=["PUT"])
@security.api_login_required
def edit_note(document_id):
    user_id = security.current_user_id()
    if document_manager.get_document(user_id, document_id) is None:
        return _error("Not found", 404)
    try:
        data = security.json_body()
        record = notes.update_note(user_id, document_id, str(data.get("text") or ""), title=str(data.get("title") or ""))
    except notes.InfoError as exc:
        return _error(str(exc))
    return jsonify({"success": True, "item": _item(user_id, record), "events": events.for_document(user_id, record)})


@bp.route("/api/info/<document_id>", methods=["DELETE"])
@security.api_login_required
def delete_note(document_id):
    user_id = security.current_user_id()
    if document_manager.get_document(user_id, document_id) is None:
        return _error("Not found", 404)
    try:
        notes.delete_info(user_id, document_id, str(security.json_body().get("password") or "") or None)
    except notes.InfoError as exc:
        return _error(str(exc))
    return jsonify({"success": True})


@bp.route("/api/info/<document_id>/events")
@security.api_login_required
def info_events(document_id):
    user_id = security.current_user_id()
    record = document_manager.get_document(user_id, document_id)
    if record is None:
        return _error("Not found", 404)
    return jsonify({"success": True, "item": _item(user_id, record), "events": events.for_document(user_id, record)})


class _SavedUpload:
    """An upload already on disk, shaped like the file object upload_document expects."""

    def __init__(self, path: str, filename: str):
        self.path, self.filename = path, filename

    def save(self, destination: str) -> None:
        shutil.copyfile(self.path, destination)


@bp.route("/api/info/upload", methods=["POST"])
@security.api_login_required
def upload_info():
    user_id = security.current_user_id()
    file_storage = request.files.get("file")
    if file_storage is None or not file_storage.filename:
        return _error("Choose a file to add.")
    title, details = request.form.get("title") or "", request.form.get("details") or ""
    try:
        linked = notes.check_link(user_id, request.form.get("document_id") or None)
        document_manager.validate_upload_filename(file_storage.filename)
        notes.clean_title(title)                       # refused now, not after reading the file
        notes.clean_details(details, required=False)
    except (notes.InfoError, document_manager.DocumentError) as exc:
        return _error(str(exc))
    work_dir = tempfile.mkdtemp(prefix="info_upload_")
    saved = _SavedUpload(os.path.join(work_dir, "upload.bin"), file_storage.filename)
    file_storage.save(saved.path)
    if request.form.get("allow_duplicate") != "1":
        duplicate = duplicate_detect.check(user_id, duplicate_detect.file_hash(saved.path))
        if duplicate:
            shutil.rmtree(work_dir, ignore_errors=True)
            return _error(duplicate["message"], 409, duplicate=duplicate)

    def run(progress):
        try:
            record = document_manager.upload_document(user_id, saved, progress)
        except document_manager.DocumentError as exc:
            raise upload_jobs.JobError(str(exc)) from exc
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
        try:
            return notes.mark_added(user_id, record, linked, title, details)
        except notes.InfoError as exc:
            raise upload_jobs.JobError(str(exc)) from exc

    return jsonify({"success": True, "job_id": upload_jobs.start(user_id, run)}), 202

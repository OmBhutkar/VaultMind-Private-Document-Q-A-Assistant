"""
Uploads that report what they are really doing (modules/upload_jobs, the
async mode of POST /upload, GET /api/upload/<id>, and the stage callback of
document_manager.upload_document).

The dashboard used to wait on one request and guess the middle of the progress
bar from a timer. Now the upload runs as a background job whose real stage
(reading -> indexing) and page count the browser polls.
"""

from __future__ import annotations

import io
import threading
import time

import pymupdf
import pytest

from modules import document_manager, ocr_pipeline, upload_jobs, vector_store
from tests import helpers


def wait_for(predicate, timeout=60.0, interval=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("timed out waiting for the condition")


# --------------------------------------------------------------------------- #
# The job store
# --------------------------------------------------------------------------- #

def test_a_job_reports_each_stage_as_it_happens_then_finishes():
    to_indexing, to_end = threading.Event(), threading.Event()

    def run(progress):
        progress("reading", 0.5, "page 2 of 4")
        to_indexing.wait(5)
        progress("indexing", 0.0)
        to_end.wait(5)
        return {"document_id": "d1"}

    job = upload_jobs.start("alice", run)
    seen = wait_for(lambda: (s := upload_jobs.status("alice", job))["detail"] and s)
    assert (seen["status"], seen["fraction"], seen["detail"]) == ("reading", 0.5, "page 2 of 4")
    assert seen["document"] is None and seen["error"] is None

    to_indexing.set()
    assert wait_for(lambda: upload_jobs.status("alice", job)["status"] == "indexing")
    to_end.set()
    done = wait_for(lambda: (s := upload_jobs.status("alice", job))["status"] == "done" and s)
    assert done["document"] == {"document_id": "d1"} and done["fraction"] == 1.0 and done["error"] is None


def test_a_job_error_the_user_should_read_is_passed_on():
    def run(progress):
        raise upload_jobs.JobError("No text could be extracted from this document.")

    job = upload_jobs.start("alice", run)
    result = wait_for(lambda: (s := upload_jobs.status("alice", job))["status"] == "error" and s)
    assert result["error"] == "No text could be extracted from this document."


def test_an_unexpected_failure_shows_a_generic_message_never_the_internals(caplog):
    def run(progress):
        raise RuntimeError("secret path C:\\Users\\x\\data and a stack of internals")

    job = upload_jobs.start("alice", run)
    result = wait_for(lambda: (s := upload_jobs.status("alice", job))["status"] == "error" and s)
    assert result["error"] == upload_jobs.GENERIC_ERROR and "secret" not in str(result)
    assert "secret path" in caplog.text            # ...but it is logged for the developer


def test_a_job_is_visible_only_to_the_user_who_started_it():
    job = upload_jobs.start("alice", lambda progress: {"document_id": "d"})
    wait_for(lambda: upload_jobs.status("alice", job)["status"] == "done")
    assert upload_jobs.status("bob", job) is None          # looks exactly like a job that doesn't exist
    assert upload_jobs.status("alice", "no-such-job") is None


def test_reported_progress_is_kept_between_zero_and_one():
    gate = threading.Event()

    def run(progress):
        progress("reading", 7.0)
        gate.wait(5)
        return {}

    job = upload_jobs.start("alice", run)
    assert wait_for(lambda: upload_jobs.status("alice", job)["fraction"] == 1.0)
    gate.set()


def test_old_finished_jobs_are_forgotten(monkeypatch):
    first = upload_jobs.start("alice", lambda progress: {})
    wait_for(lambda: upload_jobs.status("alice", first)["status"] == "done")
    monkeypatch.setattr(upload_jobs, "_KEEP_FINISHED_SECONDS", -1)
    upload_jobs.start("alice", lambda progress: {})           # starting one prunes the stale ones
    assert upload_jobs.status("alice", first) is None


# --------------------------------------------------------------------------- #
# What upload_document reports (no OCR, no embeddings: both replaced)
# --------------------------------------------------------------------------- #

class _Upload:
    filename = "policy.pdf"

    def save(self, path):
        open(path, "wb").write(b"%PDF-fake")


@pytest.fixture()
def fake_pipeline(monkeypatch, vault_dir):
    def process(path, filename, on_page=None):
        for done in range(3):
            if on_page:
                on_page(done, 3)
        return [{"page_number": n, "text": f"Policy Number: HI-{n}", "confidence": 0.9} for n in (1, 2, 3)]

    monkeypatch.setattr(ocr_pipeline, "process_document", process)
    monkeypatch.setattr(vector_store, "add_document_chunks", lambda *a, **k: {"dimension": 1, "inserted": 1})
    return vault_dir


def test_upload_document_reports_reading_each_page_then_indexing(fake_pipeline):
    events = []
    document_manager.upload_document(fake_pipeline, _Upload(), lambda *event: events.append(event))
    assert events == [
        ("reading", 0.0, ""),
        ("reading", 0.0, "page 1 of 3"),
        ("reading", 1 / 3, "page 2 of 3"),
        ("reading", 2 / 3, "page 3 of 3"),
        ("indexing", 0.0, ""),
        ("indexing", 1.0, ""),
    ]


def test_a_failing_progress_callback_never_breaks_the_upload(fake_pipeline, caplog):
    def broken(*event):
        raise RuntimeError("the browser went away")

    record = document_manager.upload_document(fake_pipeline, _Upload(), broken)
    assert record["ocr_status"] == "success" and record["page_count"] == 3
    assert "Upload progress callback failed" in caplog.text


def test_upload_document_works_without_a_callback(fake_pipeline):
    assert document_manager.upload_document(fake_pipeline, _Upload())["page_count"] == 3


def test_the_file_type_check_can_run_on_its_own():
    for good in ("scan.PDF", "notes.txt", "Policy.DOCX", "page.html", "sheet.xlsx", "photo.WEBP"):
        document_manager.validate_upload_filename(good)
    for bad in ("virus.exe", "photo.heic", "", "noextension"):
        with pytest.raises(document_manager.DocumentError, match="Unsupported file type"):
            document_manager.validate_upload_filename(bad)


# --------------------------------------------------------------------------- #
# The routes (the real app)
# --------------------------------------------------------------------------- #

FIELDS = [("Insurance Provider", "Metro Shield Insurance Ltd."), ("Policy Number", "MSI/MOT/2026/220987"),
          ("Policy Holder", "Om Bhutkar"), ("Vehicle", "Maruti Suzuki Baleno Zeta"),
          ("Registration Number", "MH 12 QR 4488"), ("Start Date", "10-Feb-2026"),
          ("Expiry Date", "09-Feb-2027"), ("Premium", "Rs. 14,780")]


def _pdf_bytes() -> bytes:
    """A born-digital PDF: read from its text layer, so no OCR model is needed."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    y = 60
    for label, value in FIELDS:
        page.insert_text((50, y), f"{label}:", fontsize=11)
        page.insert_text((260, y), value, fontsize=11)
        y += 22
    data = doc.tobytes()
    doc.close()
    return data


def _post(client, name, data, **fields):
    form = {"file": (io.BytesIO(data), name), "async": "1", **fields}
    return client.post("/upload", data=form, content_type="multipart/form-data")


def _finished(client, job_id):
    def check():
        body = client.get(f"/api/upload/{job_id}").get_json()
        return body if body["status"] in ("done", "error") else None
    return wait_for(check)


def test_a_background_upload_returns_at_once_then_reports_the_finished_document(client):
    helpers.register(client, "uploader")
    response = _post(client, "car_insurance.pdf", _pdf_bytes())
    assert response.status_code == 202
    job_id = response.get_json()["job_id"]

    result = _finished(client, job_id)
    assert result["status"] == "done" and result["success"] is True
    document = result["document"]
    assert document["filename"] == "car_insurance.pdf" and document["indexed"] is True
    assert document["page_count"] == 1 and document["chunk_count"] > 0
    assert [d["document_id"] for d in client.get("/api/chat/scopes").get_json()["catalog"]["documents"]] == [
        document["document_id"]]


def test_a_background_upload_honours_the_requested_category(client):
    helpers.register(client, "categorizer")
    result = _finished(client, _post(client, "x.pdf", _pdf_bytes(), category="Bank").get_json()["job_id"])
    assert result["document"]["category"] == "Bank"


def test_a_wrong_file_type_is_refused_before_any_job_starts(client):
    helpers.register(client, "wrongtype")
    response = _post(client, "virus.exe", b"MZ")
    assert response.status_code == 400
    assert "Unsupported file type" in response.get_json()["error"] and "job_id" not in response.get_json()


def test_a_file_that_cannot_be_read_reports_a_clear_error_not_a_crash(client):
    helpers.register(client, "corrupt")
    result = _finished(client, _post(client, "broken.pdf", b"this is not a pdf").get_json()["job_id"])
    assert result["status"] == "error" and result["document"] is None
    assert "Could not open PDF" in result["error"]


def test_one_user_cannot_watch_anothers_upload(client):
    helpers.register(client, "alice_up")
    job_id = _post(client, "a.pdf", _pdf_bytes()).get_json()["job_id"]
    _finished(client, job_id)

    helpers.register(client, "bob_up")
    assert client.get(f"/api/upload/{job_id}").status_code == 404
    assert client.get("/api/upload/no-such-job").status_code == 404


def test_the_progress_endpoint_needs_a_login(client):
    response = client.get("/api/upload/anything")
    assert response.status_code == 401 and response.get_json()["success"] is False


def test_the_original_blocking_upload_still_works(client):
    helpers.register(client, "classic")
    response = client.post("/upload", data={"file": (io.BytesIO(_pdf_bytes()), "classic.pdf")},
                           content_type="multipart/form-data")
    assert response.status_code == 200
    assert response.get_json()["document"]["filename"] == "classic.pdf"
    bad = client.post("/upload", data={"file": (io.BytesIO(b"x"), "x.exe")}, content_type="multipart/form-data")
    assert bad.status_code == 400 and "Unsupported file type" in bad.get_json()["error"]

"""
Uploads that report what they are really doing.

Reading a scanned page takes seconds to minutes, so the upload route can run
the work in a background thread and let the browser ask how far along it is:

    POST /upload (async)  ->  {"job_id"}            start(user_id, run)
    GET  /api/upload/<id> ->  stage, fraction, ...  status(user_id, job_id)

`run(progress)` does the work and returns the finished document record;
it calls progress(stage, fraction, detail) as it goes (modules/document_
manager.upload_document does exactly that). Raise JobError(message) for a
failure the user should read; anything else is logged and shown as a generic
message, so internals never reach the browser.

Jobs live in memory only — they matter for the minutes an upload runs — and a
job is only ever visible to the user who started it.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

GENERIC_ERROR = "Upload failed. Please try again."
_KEEP_FINISHED_SECONDS = 3600
_MAX_JOBS = 200


class JobError(RuntimeError):
    """A failure whose message is safe and useful to show the user."""


@dataclass
class Job:
    id: str
    user_id: str
    status: str = "reading"          # reading -> indexing -> done | error
    fraction: float = 0.0            # progress within the current stage, 0..1
    detail: str = ""                 # "page 2 of 5"
    document: dict | None = None
    error: str | None = None
    started: float = field(default_factory=time.monotonic)
    finished: float | None = None


_jobs: dict[str, Job] = {}
_lock = threading.Lock()


def _prune() -> None:
    """Called with the lock held: forget old finished jobs, and the oldest ones
    beyond a cap, so a long-running server doesn't collect them forever."""
    now = time.monotonic()
    for job_id in [j.id for j in _jobs.values()
                   if j.finished is not None and now - j.finished > _KEEP_FINISHED_SECONDS]:
        del _jobs[job_id]
    excess = len(_jobs) - _MAX_JOBS
    if excess > 0:
        for job in sorted((j for j in _jobs.values() if j.finished is not None),
                          key=lambda j: j.finished)[:excess]:
            del _jobs[job.id]


def _work(job: Job, run) -> None:
    def progress(stage: str, fraction: float = 0.0, detail: str = "") -> None:
        with _lock:
            job.status, job.fraction, job.detail = stage, max(0.0, min(1.0, fraction)), detail

    try:
        document = run(progress)
    except JobError as exc:
        outcome = {"status": "error", "error": str(exc)}
    except Exception:
        logger.exception("Upload job %s failed", job.id)
        outcome = {"status": "error", "error": GENERIC_ERROR}
    else:
        outcome = {"status": "done", "document": document, "fraction": 1.0, "detail": ""}
    with _lock:
        for name, value in outcome.items():
            setattr(job, name, value)
        job.finished = time.monotonic()


def start(user_id: str, run) -> str:
    """Runs `run(progress)` in the background; returns the job's id."""
    job = Job(id=uuid.uuid4().hex, user_id=user_id)
    with _lock:
        _prune()
        _jobs[job.id] = job
    threading.Thread(target=_work, args=(job, run), name=f"upload-{job.id[:8]}", daemon=True).start()
    return job.id


def status(user_id: str, job_id: str) -> dict | None:
    """A snapshot of the job, or None when there is no such job FOR THIS USER
    (someone else's job id looks exactly like one that doesn't exist)."""
    with _lock:
        job = _jobs.get(job_id)
        if job is None or job.user_id != user_id:
            return None
        return {"status": job.status, "fraction": round(job.fraction, 3), "detail": job.detail,
                "document": job.document, "error": job.error,
                "elapsed": round((job.finished or time.monotonic()) - job.started, 1)}

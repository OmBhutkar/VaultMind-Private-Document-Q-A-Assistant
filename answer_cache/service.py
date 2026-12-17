"""
The answer cache as modules/rag uses it — a thin layer in front of the expensive work:

    probe = service.probe_main(user_id, question, scope)       # or probe_document(...)
    if probe.hit:                       # CACHE HIT: the stored answer, no RAG, no LLM
        return probe.hit
    result = ...the normal pipeline...
    probe.save(result, scope_after)     # CACHE MISS: answered normally, then stored

What is stored, and returned on a hit: the answer text exactly as it was generated,
its sources, its method and its pipeline note (marked "from cache"). Only answers that
are the same every time they are asked are stored: document answers, summaries and
"not found" — never a scope switch, small talk, a library listing or an unlock prompt
(those are instant anyway, and some change the chat's state).

Logs one line per question: "[CACHE] HIT ... 0.004s" or "[CACHE] MISS ... answered in
21.40s, saved".
"""

from __future__ import annotations

import logging
import time

import config
from answer_cache import keys, store

log = logging.getLogger("cache")
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)

# rag methods whose answers are worth storing and safe to repeat.
CACHEABLE = {"field", "llm", "llm_verified", "llm_verifier", "llm_not_found", "extractive", "summary", "summary_extractive",
             "llm_general", "no_context"}


class Probe:
    def __init__(self, user_id: str, chat: str, slot: str | None, fingerprint: str | None,
                 hit: dict | None, started: float, label: str):
        self.user_id, self.chat, self.slot, self.fingerprint = user_id, chat, slot, fingerprint
        self.hit, self.started, self.label = hit, started, label

    def save(self, result: dict, scope_after: dict | None = None, scope_before: dict | None = None) -> None:
        """Stores a freshly made answer (CACHE MISS), when it is one worth storing."""
        if self.slot is None:
            return
        elapsed = time.perf_counter() - self.started
        why_not = None
        if result.get("method") not in CACHEABLE or not (result.get("answer") or "").strip():
            why_not = f"not stored ({result.get('method')})"
        elif result.get("event"):
            why_not = "not stored (the chat changed state)"
        elif scope_before is not None and scope_after is not None and scope_after != scope_before:
            why_not = "not stored (scope changed)"
        if why_not is None:
            stored = {k: result[k] for k in ("answer", "sources", "method", "pipeline") if k in result}
            try:
                saved = store.put(self.user_id, self.slot, self.fingerprint, self.chat, stored)
            except Exception:
                _log_failure("save")
                saved = False
            why_not = "saved" if saved else "not stored (no account folder)"
        log.info("[CACHE] MISS | %s | answered in %.2fs | %s", self.label, elapsed, why_not)


def _log_failure(action: str) -> None:
    log.exception("[CACHE] could not %s an answer; the chat goes on without the cache", action)


def _hit(result: dict) -> dict:
    """A cached result as the pipeline returns one, marked as coming from the cache."""
    result = dict(result)
    result["cached"] = True
    if isinstance(result.get("pipeline"), dict):
        answered_by = result["pipeline"].get("answered_by") or ""
        result["pipeline"] = {**result["pipeline"],
                              "answered_by": f"{answered_by} — saved answer, from cache".lstrip(" —")}
    return result


def _probe(user_id: str, chat: str, label: str, question: str, slot_parts, fingerprint_of) -> Probe:
    """Looks the question up. `fingerprint_of()` is only called when the cache is on
    and there is a question; anything going wrong (no request session in a script, a
    damaged file) is a plain miss — the cache never breaks the chat."""
    started = time.perf_counter()
    off = Probe(user_id, chat, None, None, None, started, label)
    if not config.ANSWER_CACHE_ENABLED:
        return off
    normalized = keys.normalize_question(question)
    if not normalized:
        return off
    try:
        slot = keys.slot(*slot_parts, normalized)
        fingerprint = keys.slot(fingerprint_of(), keys.pipeline_version())
        cached = store.get(user_id, slot, fingerprint)
    except Exception:
        _log_failure("look up")
        return off
    if cached is not None:
        log.info("[CACHE] HIT  | %s | %.3fs | no retrieval, no LLM", label, time.perf_counter() - started)
        return Probe(user_id, chat, None, None, _hit(cached), started, label)
    return Probe(user_id, chat, slot, fingerprint, None, started, label)


def probe_main(user_id: str, question: str, scope: dict) -> Probe:
    """The main chat ("Chat with My Documents"): this question, in this scope, over
    every document this user has, as they stand right now."""
    scope_key = [scope.get("type", "all"), scope.get("label") or "", scope.get("document_id") or ""]
    return _probe(user_id, "main", "main chat", question, ["main", *scope_key],
                  lambda: keys.main_fingerprint(user_id))


def probe_document(user_id: str, owner_id: str, record: dict, question: str) -> Probe:
    """One document's own chat: this question about this document as it stands now.
    (Access to it has already been checked by the caller.)"""
    chat = f"document:{record['document_id']}"
    return _probe(user_id, chat, "document chat", question, [chat],
                  lambda: keys.document_fingerprint(owner_id, record))


def forget_document(user_id: str, document_id: str) -> None:
    """A document was deleted: its own chat's answers, and the main chat's (any of
    which may have come from it), are dropped rather than left to expire."""
    try:
        store.forget(user_id, ["main", f"document:{document_id}"])
    except Exception:
        _log_failure("forget")

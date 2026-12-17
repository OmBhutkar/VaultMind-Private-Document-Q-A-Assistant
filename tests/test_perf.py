"""
The [PERF] timing log (modules/perf.py): it must report, never change an answer, never
print document text, and cost nothing when switched off.
"""

from __future__ import annotations

import logging
import re

import pytest

import config
from modules import perf, rag


class FakeLLM:
    name = "fake"

    def __init__(self, answer="The fee is Rs. 5,000."):
        self.answer = answer
        self.calls = 0

    def generate(self, system_prompt, user_prompt, max_new_tokens=None):
        self.calls += 1
        return self.answer


@pytest.fixture()
def perf_lines(caplog, monkeypatch):
    monkeypatch.setattr(config, "RAG_PERF_LOG", True)
    caplog.set_level(logging.INFO, logger="perf")
    caplog.handler.setFormatter(logging.Formatter("%(message)s"))

    def lines():
        return [line for record in caplog.records if record.name == "perf"
                for line in record.getMessage().splitlines()]
    return lines


def _text(lines):
    return "\n".join(lines)


def test_llm_answer_logs_every_stage(perf_lines):
    llm = perf.timed(FakeLLM("The fee is Rs. 5,000."))
    perf.begin()
    with perf.stage("retrieval"):
        pass
    with perf.stage("answer"):
        llm.generate("system", "USER QUESTION:\nfee?\n\nDOCUMENT CONTEXT:\nFee: Rs. 5,000\n\nANSWER:")
    perf.finish("llm")
    lines = perf_lines()
    assert len(lines) == 4                                  # short: head, stages, the model, RAM
    assert re.match(r"\[PERF\] ── \d+\.\d\ds ── answered by: llm ── model: fake$", lines[0])
    assert re.match(r"\[PERF\]    retrieval \d+\.\d\ds · prep \d+\.\d\ds · generation \d+\.\d\ds$", lines[1])
    assert re.match(r"\[PERF\]    fake \d+\.\d\ds, ~?[1-9]\d* tokens", lines[2])
    assert lines[2].endswith(f"context {len('Fee: Rs. 5,000')} chars")
    assert lines[3].startswith("[PERF]    RAM")


def test_answer_without_the_llm_is_the_fast_path(perf_lines):
    perf.begin()
    with perf.stage("retrieval"):
        pass
    with perf.stage("answer"):
        pass
    perf.finish("field")
    lines = perf_lines()
    assert len(lines) == 2 and lines[0].endswith("answered by: field ── no LLM (fast path)")
    assert "generation" not in _text(lines) and "tokens" not in _text(lines)


def test_log_has_numbers_not_document_text(perf_lines):
    secret = "POLICY-998877-CONFIDENTIAL"
    llm = perf.timed(FakeLLM(f"Your number is {secret}"))
    perf.begin()
    llm.generate("system", f"USER QUESTION:\nnumber?\n\nDOCUMENT CONTEXT:\n{secret}\n\nANSWER:")
    perf.finish("llm")
    assert secret not in "\n".join(perf_lines())


def test_the_wrapper_does_not_change_the_answer(perf_lines):
    fake = FakeLLM("exactly this")
    assert perf.timed(fake).generate("s", "u") == "exactly this"
    assert fake.calls == 1


def test_generation_errors_still_propagate(perf_lines):
    class Boom(FakeLLM):
        def generate(self, *a, **k):
            raise RuntimeError("model failed")

    perf.begin()
    with pytest.raises(RuntimeError, match="model failed"):
        perf.timed(Boom()).generate("s", "u")


def test_switched_off_it_wraps_nothing_and_logs_nothing(caplog, monkeypatch):
    monkeypatch.setattr(config, "RAG_PERF_LOG", False)
    caplog.set_level(logging.INFO, logger="perf")
    fake = FakeLLM()
    assert perf.timed(fake) is fake
    assert perf.timed(None) is None
    perf.begin()
    perf.finish("llm")
    assert not [r for r in caplog.records if r.name == "perf"]


def test_nothing_happens_without_begin(perf_lines):
    perf.finish("llm")                      # no trace: silently nothing
    with perf.stage("retrieval"):
        pass
    assert perf_lines() == []


def test_rag_get_llm_is_timed_and_none_stays_none(monkeypatch):
    monkeypatch.setattr(config, "RAG_PERF_LOG", True)
    monkeypatch.setattr(rag, "_load_llm", lambda: None)
    assert rag.get_llm() is None
    fake = FakeLLM()
    monkeypatch.setattr(rag, "_load_llm", lambda: fake)
    assert rag.get_llm().generate("s", "u") == fake.answer


def test_answer_question_logs_one_block(client, perf_lines, monkeypatch):
    """Through the real pipeline: a question with no documents still ends in one log block."""
    monkeypatch.setattr(rag, "get_llm", lambda: None)
    with client.application.test_request_context():
        rag.answer_question("nobody", "hello there")
    lines = perf_lines()
    assert sum(line.startswith("[PERF] ──") for line in lines) == 1
    assert "no LLM (fast path)" in lines[0]


def test_the_terminal_shows_only_failed_requests(client):
    """Flask's request lines: a page's styles, scripts and icons are hidden; errors stay."""
    import app as app_module

    keep = app_module._OnlyFailedRequests()

    def line(text):
        return logging.LogRecord("werkzeug", logging.INFO, __file__, 1, text, None, None)

    assert not keep.filter(line('127.0.0.1 - - [09/Oct/2026 18:20:01] "GET /static/css/chat.css HTTP/1.1" 200 -'))
    assert not keep.filter(line('127.0.0.1 - - [09/Oct/2026 18:20:01] "POST /api/chat HTTP/1.1" 200 -'))
    assert not keep.filter(line('127.0.0.1 - - [09/Oct/2026 18:20:01] "GET /chat HTTP/1.1" 304 -'))
    assert keep.filter(line('127.0.0.1 - - [09/Oct/2026 18:20:01] "POST /api/chat HTTP/1.1" 500 -'))
    assert keep.filter(line('127.0.0.1 - - [09/Oct/2026 18:20:01] "GET /nope HTTP/1.1" 404 -'))
    assert keep.filter(line(" * Running on http://127.0.0.1:5000"))      # startup lines stay


# --------------------------------------------------------------------------- #
# IndicBERT re-ranking: noted on the trace, never printed (the user asked for no
# IndicBERT output in the terminal)
# --------------------------------------------------------------------------- #

HINDI = "मेरी पॉलिसी संख्या क्या है?"
CHUNKS = [{"text": "पॉलिसी संख्या: P-1", "score": 0.9}, {"text": "बिजली बिल: 1200", "score": 0.8}]


class _Scorer:
    def match_scores(self, question, passages, ignore=frozenset(), layer=None):
        return [0.5] * len(passages)


def _indicbert_note(perf_lines, question, chunks=CHUNKS):
    """What IndicBERT noted for this question — read from the trace, since the [PERF]
    block must not show it (asserted here for every case)."""
    from modules import retrieval
    perf.begin()
    retrieval.indicbert_rerank(question, chunks)
    note = perf._current.get().indicbert
    perf.finish("llm")
    printed = perf_lines()
    assert printed and not [line for line in printed if "IndicBERT" in line]
    return note


def test_indicbert_note_for_an_english_question(perf_lines):
    assert _indicbert_note(perf_lines, "what is my policy number?") == "not used — English question"


def test_indicbert_note_when_the_local_model_reranks(perf_lines, monkeypatch):
    from modules import retrieval
    monkeypatch.setattr(retrieval, "get_indicbert", lambda: _Scorer())
    assert re.search(r"re-ranked 2 chunks with the local model in \d+\.\d\ds$", _indicbert_note(perf_lines, HINDI))


def test_a_hindi_question_reranked_locally_prints_nothing_about_indicbert(perf_lines, capfd):
    """Regression: the [PERF] block used to end every Hindi answer with an "IndicBERT
    re-ranking: ..." line. With the real local model the re-ranking still happens; only
    the output is gone — from the log records and from what reaches the terminal (capfd:
    the file descriptors, so a handler bound to the real stderr is caught too)."""
    import indicbert
    from modules import retrieval
    if not indicbert.is_downloaded():
        pytest.skip("the local IndicBERT model is not installed")
    llm = perf.timed(FakeLLM("P-1"))
    perf.begin()
    with perf.stage("retrieval"):
        ranked = retrieval.indicbert_rerank(HINDI, CHUNKS)
    with perf.stage("answer"):
        llm.generate("system", "USER QUESTION:\nq\n\nDOCUMENT CONTEXT:\nपॉलिसी संख्या: P-1\n\nANSWER:")
    perf.finish("llm")
    assert all("indicbert_score" in chunk for chunk in ranked)        # IndicBERT did re-rank
    lines = perf_lines()
    assert lines[0].startswith("[PERF] ──")
    assert "IndicBERT" not in _text(lines)
    captured = capfd.readouterr()
    assert "IndicBERT" not in captured.out + captured.err


def test_app_startup_prints_nothing_about_indicbert():
    """Regression: app.py used to print an "[app] IndicBERT: ..." line at every start."""
    import os
    with open(os.path.join(config.BASE_DIR, "app.py"), encoding="utf-8") as f:
        source = f.read()
    assert "[app] IndicBERT" not in source
    assert "_indicbert_api" not in source


def test_indicbert_note_when_the_hosted_api_reranks_or_fails_over(perf_lines, monkeypatch):
    from indicbert.api_client import IndicBERTAPIError
    from indicbert.service import APIFirst
    from modules import retrieval

    class API:
        def __init__(self, fail):
            self.fail = fail

        def match_scores(self, question, passages, ignore=frozenset()):
            if self.fail:
                raise IndicBERTAPIError("timed out")
            return [0.5] * len(passages)

        def mark_unhealthy(self):
            pass

    monkeypatch.setattr(retrieval, "get_indicbert", lambda: APIFirst(API(False), _Scorer()))
    assert re.search(r"re-ranked 2 chunks via the hosted API in \d+\.\d\ds$", _indicbert_note(perf_lines, HINDI))
    monkeypatch.setattr(retrieval, "get_indicbert", lambda: APIFirst(API(True), _Scorer()))
    assert "hosted API failed → local model re-ranked 2 chunks" in _indicbert_note(perf_lines, HINDI)


def test_indicbert_note_when_the_documents_are_english(perf_lines):
    english = [{"text": "Policy Number: P-1", "score": 0.9}, {"text": "Bill: 1200", "score": 0.8}]
    assert "not in an Indian language" in _indicbert_note(perf_lines, HINDI, english)

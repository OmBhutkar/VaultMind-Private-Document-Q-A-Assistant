"""
"Was this helpful?" / "No" -> regenerate (modules/rag.answer_question regenerate=True,
chat_history.store.replace_last_assistant, app.py's /api/chat and /api/shared/<id>/chat):

  - the deterministic verbatim-field match is skipped on a regenerate â€” it would
    return the exact same value the user just rejected;
  - the chunks already cited (previous_sources, exactly what the API returned as
    "sources") are tried LAST instead of first, so the model gets a genuine chance
    at different evidence â€” but never ends up with less context than before;
  - the answer cache is never read (only written) on a regenerate;
  - the saved chat history gets the new answer IN PLACE of the rejected one, not a
    second copy of the question.
"""

from __future__ import annotations

import os

import pytest

import config
from chat_history import store
from chat_history.models import Message
from modules import rag
from tests.helpers import add_document, register

BILL = """Sharma Auto Care
Invoice No.: SAC/2026-27/0742
Grand Total: 6,231.00
Next service due: 28-Mar-2027"""

TWO_PAGE = [
    "Sharma Auto Care â€” Service Record\nCustomer: Rahul Sharma\nVehicle: MH 12 AB 1234",
    "Sharma Auto Care â€” Service Record\nNext service due: 28-Mar-2027\nTechnician notes: brakes checked, oil changed",
]


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    """The deterministic paths only (field / extractive) â€” fast, repeatable, and
    enough to prove the fast path is skipped and different evidence is picked."""
    monkeypatch.setattr(rag, "get_llm", lambda: None)


def _ask(client, question, scope=None, regenerate=False, previous_sources=None):
    body = {"question": question}
    if scope:
        body["scope"] = scope
    if regenerate:
        body["regenerate"] = True
        body["previous_sources"] = previous_sources or []
    response = client.post("/api/chat", json=body)
    assert response.status_code == 200, response.get_json()
    return response.get_json()


def _history(client):
    response = client.get("/api/chat/history")
    assert response.status_code == 200
    return response.get_json()["messages"]


# --------------------------------------------------------------------------- #
# chat_history.store: replacing the last message in place
# --------------------------------------------------------------------------- #

def test_replace_last_assistant_swaps_only_the_last_message(vault_dir):
    store.append(vault_dir, Message("user", "What is the total?"))
    store.append(vault_dir, Message("assistant", "Rs. 1,000"))
    assert store.replace_last_assistant(vault_dir, Message("assistant", "Rs. 6,231.00")) is True
    rows = store.load(vault_dir)
    assert [(r["role"], r["text"]) for r in rows] == [("user", "What is the total?"), ("assistant", "Rs. 6,231.00")]


def test_replace_last_assistant_refuses_when_the_last_message_is_not_an_answer(vault_dir):
    store.append(vault_dir, Message("user", "What is the total?"))
    assert store.replace_last_assistant(vault_dir, Message("assistant", "Rs. 6,231.00")) is False
    assert [r["role"] for r in store.load(vault_dir)] == ["user"]


def test_replace_last_assistant_on_an_empty_history_does_nothing(vault_dir):
    assert store.replace_last_assistant(vault_dir, Message("assistant", "x")) is False
    assert store.load(vault_dir) == []


def test_record_turn_regenerate_replaces_in_place_not_appends(vault_dir):
    os.makedirs(os.path.join(config.USERS_DIR, vault_dir), exist_ok=True)
    rag.chat_history.record_turn(vault_dir, "total?", {"answer": "Rs. 1,000", "sources": [], "method": "field"})
    rag.chat_history.record_turn(vault_dir, "total?", {"answer": "Rs. 6,231.00", "sources": [], "method": "extractive"},
                                 regenerate=True)
    rows = store.load(vault_dir)
    assert len(rows) == 2 and [r["text"] for r in rows] == ["total?", "Rs. 6,231.00"]


def test_record_turn_regenerate_falls_back_to_append_with_nothing_to_replace(vault_dir):
    os.makedirs(os.path.join(config.USERS_DIR, vault_dir), exist_ok=True)
    # regenerate=True but there is no prior turn at all â€” never silently drops it
    rag.chat_history.record_turn(vault_dir, "total?", {"answer": "Rs. 6,231.00", "sources": [], "method": "field"},
                                 regenerate=True)
    assert [r["text"] for r in store.load(vault_dir)] == ["total?", "Rs. 6,231.00"]


# --------------------------------------------------------------------------- #
# modules/rag._reselect_for_regenerate
# --------------------------------------------------------------------------- #

def _chunk(chunk_id, document_id, page):
    return {"chunk_id": chunk_id, "document_id": document_id, "page_number": page, "text": chunk_id}


def test_reselect_prefers_chunks_from_pages_not_already_shown(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT_CHUNKS", 1)
    ranked = [_chunk("a", "doc1", 1), _chunk("b", "doc1", 2)]
    trace = {"ranked": ranked, "context_chunks": ranked[:1]}
    rag._reselect_for_regenerate(trace, [{"document_id": "doc1", "page_number": 1}])
    assert [c["chunk_id"] for c in trace["context_chunks"]] == ["b"]


def test_reselect_fills_the_gap_from_already_shown_chunks_rather_than_giving_less(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT_CHUNKS", 2)
    ranked = [_chunk("a", "doc1", 1), _chunk("b", "doc1", 2)]
    trace = {"ranked": ranked, "context_chunks": ranked}
    rag._reselect_for_regenerate(trace, [{"document_id": "doc1", "page_number": 1}])
    # only page 2 is fresh, but a regenerate must never end up with FEWER chunks
    assert {c["chunk_id"] for c in trace["context_chunks"]} == {"a", "b"}
    assert trace["context_chunks"][0]["chunk_id"] == "b"      # the fresh one comes first


def test_reselect_leaves_context_alone_when_everything_was_already_shown(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT_CHUNKS", 1)
    ranked = [_chunk("a", "doc1", 1)]
    trace = {"ranked": ranked, "context_chunks": ranked}
    rag._reselect_for_regenerate(trace, [{"document_id": "doc1", "page_number": 1}])
    assert trace["context_chunks"] == ranked       # nothing to gain â€” unchanged, not emptied


def test_reselect_does_nothing_without_previous_sources():
    trace = {"ranked": [_chunk("a", "doc1", 1)], "context_chunks": [_chunk("a", "doc1", 1)]}
    before = trace["context_chunks"]
    rag._reselect_for_regenerate(trace, None)
    assert trace["context_chunks"] is before
    rag._reselect_for_regenerate(trace, [])
    assert trace["context_chunks"] is before


# --------------------------------------------------------------------------- #
# through the real chat route
# --------------------------------------------------------------------------- #

def test_a_plain_field_question_is_answered_the_same_way_twice_without_regenerate(client):
    user = register(client, "regen_plain")
    add_document(user, "bill.pdf", BILL, "Other")
    first = _ask(client, "What is the invoice no?")
    second = _ask(client, "What is the invoice no?")
    assert "SAC/2026-27/0742" in first["answer"] and "SAC/2026-27/0742" in second["answer"]
    assert second["pipeline"]["answered_by"] == first["pipeline"]["answered_by"] == rag._ANSWERED_BY["field"]


def test_not_helpful_skips_the_verbatim_field_match(client):
    user = register(client, "regen_field")
    add_document(user, "bill.pdf", BILL, "Other")
    first = _ask(client, "What is the invoice no?")
    assert first["pipeline"]["answered_by"] == rag._ANSWERED_BY["field"]

    second = _ask(client, "What is the invoice no?", regenerate=True, previous_sources=first["sources"])
    # the field fast path is skipped on a regenerate â€” with no LLM loaded, the only
    # path left is the document's-own-words fallback, never the same field lookup
    assert second["pipeline"]["answered_by"] == rag._ANSWERED_BY["extractive"]
    assert second["answer"]       # still answered, just not via the skipped fast path


class _FakeLLM:
    """Like tests/test_translation.py's: records the exact (system, user) prompt for
    each call — always returns the SAME canned reply, exactly like the real model's
    deterministic (temperature 0) generation would if it were ever given the exact
    same prompt twice, so the only thing that can prove a regenerate asks for
    something different is the PROMPT itself, not the (fake) output."""

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []       # [(system_prompt, user_prompt), ...]
        self.temperatures = []

    def generate(self, system_prompt, user_prompt, max_new_tokens=None, temperature=0.0):
        self.prompts.append((system_prompt, user_prompt))
        self.temperatures.append(temperature)
        return self.reply


def test_regenerate_shows_the_model_a_page_not_already_cited_first(client, monkeypatch):
    """The reselected context only changes which evidence the LLM reads FIRST (and,
    on a longer document, gets more of the context budget) — the deterministic
    extractive path scores every candidate itself regardless of order, so this is
    checked at the LLM prompt, built from retrieval.build_context's "DOCUMENT N /
    Page: n" blocks, in the order _answer_from_trace hands it the chunks."""
    user = register(client, "regen_llm_order")
    add_document(user, "service.pdf", TWO_PAGE[0], "Other", pages=TWO_PAGE)
    fake = _FakeLLM("Brakes checked, oil changed.")
    monkeypatch.setattr(rag, "get_llm", lambda: fake)

    first = _ask(client, "service record")
    assert first["sources"]
    cited_page = first["sources"][0]["page_number"]
    other_page = 2 if cited_page == 1 else 1

    second = _ask(client, "service record", regenerate=True, previous_sources=first["sources"])
    assert second["sources"]
    assert len(fake.prompts) == 2
    (first_system, _), (second_system, second_user) = fake.prompts
    # the not-yet-cited page's "Page: n" block now comes before the cited one's —
    # reordered, not dropped: a regenerate must never read with LESS context
    assert second_user.index(f"Page: {other_page}") < second_user.index(f"Page: {cited_page}")
    # AND the instruction itself changed — the one thing that still makes the second
    # generation different from the first even when a document is too short to offer
    # different evidence (the model's own generation is deterministic: same prompt in,
    # same words back out)
    assert second_system != first_system
    assert "not helpful" in second_system.lower() and "not helpful" not in first_system.lower()


def test_regenerate_asks_for_a_different_answer_even_with_nothing_else_to_change(client, monkeypatch):
    """A single-page document: _reselect_for_regenerate has no alternative evidence to
    offer (every chunk was already shown), so the system prompt is the ONLY thing that
    can still make the second generation different from the first."""
    user = register(client, "regen_single_page")
    add_document(user, "bill.pdf", BILL, "Other")
    fake = _FakeLLM("Rs. 6,231.00, due 28-Mar-2027.")
    monkeypatch.setattr(rag, "get_llm", lambda: fake)

    question = "What kind of business issued this invoice?"
    first = _ask(client, question)
    second = _ask(client, question, regenerate=True, previous_sources=first["sources"])
    assert second["answer"]
    (first_system, first_user), (second_system, second_user) = fake.prompts
    assert second_user == first_user            # the context genuinely couldn't change
    assert second_system == rag._system_prompt(regenerate=True)
    assert first_system == rag.SYSTEM_PROMPT
    assert second_system != first_system         # ...but the instruction still did
    # and the real lever: sampling instead of greedy decoding, main-model only
    assert fake.temperatures == [0.0, config.LLM_REGENERATE_TEMPERATURE]


def test_regenerate_does_not_read_the_answer_cache(client, monkeypatch):
    user = register(client, "regen_cache")
    add_document(user, "bill.pdf", BILL, "Other")
    monkeypatch.setattr(config, "ANSWER_CACHE_ENABLED", True)
    first = _ask(client, "What is the invoice no?")
    assert first["pipeline"]["answered_by"] == rag._ANSWERED_BY["field"]
    # a plain re-ask now hits the cache (same field method, "from cache")
    cached = _ask(client, "What is the invoice no?")
    assert "from cache" in cached["pipeline"]["answered_by"]
    # but a regenerate must NOT just hand back that same cached, rejected answer
    second = _ask(client, "What is the invoice no?", regenerate=True, previous_sources=first["sources"])
    assert "from cache" not in second["pipeline"]["answered_by"]
    assert second["pipeline"]["answered_by"] == rag._ANSWERED_BY["extractive"]


def test_regenerate_replaces_the_saved_turn_instead_of_adding_a_second_one(client):
    user = register(client, "regen_history")
    add_document(user, "bill.pdf", BILL, "Other")
    first = _ask(client, "What is the invoice no?")
    assert len(_history(client)) == 2      # one user + one assistant message

    second = _ask(client, "What is the invoice no?", regenerate=True, previous_sources=first["sources"])
    history = _history(client)
    assert len(history) == 2               # still one pair, not two
    assert history[0]["text"] == "What is the invoice no?"
    assert history[1]["text"] == second["answer"]


def test_unrelated_previous_sources_are_ignored_not_errored(client):
    """A stale/garbage previous_sources list (e.g. the document was deleted and
    re-uploaded between asks) must never break the regenerate â€” it just finds
    nothing to demote and answers normally."""
    user = register(client, "regen_stale")
    add_document(user, "bill.pdf", BILL, "Other")
    result = _ask(client, "What is the invoice no?", regenerate=True,
                  previous_sources=[{"document_id": "does-not-exist", "page_number": 99}])
    assert result["answer"]


def test_regenerate_is_rejected_silently_when_malformed(client):
    """previous_sources sent as something other than a list (a bug on the client, or
    tampering) is just ignored â€” the route still answers, it doesn't 400 or 500."""
    user = register(client, "regen_malformed")
    add_document(user, "bill.pdf", BILL, "Other")
    response = client.post("/api/chat", json={"question": "What is the invoice no?",
                                               "regenerate": True, "previous_sources": "not-a-list"})
    assert response.status_code == 200
    assert response.get_json()["success"] is True


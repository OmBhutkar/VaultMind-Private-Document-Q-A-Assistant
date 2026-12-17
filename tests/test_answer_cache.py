"""
The answer cache (answer_cache/): the same question about the same, unchanged documents
is answered from storage — no retrieval, no ChromaDB, no LLM — and never once anything
it was answered from has changed, never across users, never past a document's lock.
"""

from __future__ import annotations

import logging
import os
import time

import pytest

import config
from answer_cache import keys, store
from chat_history import store as chat_history
from modules import document_manager, llm, rag, rename, retrieval, vector_store
from tests.helpers import add_document, register

BILL = """Sharma Auto Care service bill
Invoice No.: SAC/2026-27/0742
The front brake pads are at 70% life and should be inspected again at the next service."""
QUESTION = "what does the bill say about the brake pads"
ANSWER = "The front brake pads are at 70% life and should be inspected again at the next service."


class FakeLLM:
    name = "fake"

    def __init__(self, answer=ANSWER):
        self.answer, self.calls = answer, 0

    def generate(self, system_prompt, user_prompt, max_new_tokens=None):
        self.calls += 1
        return self.answer


@pytest.fixture()
def cached(monkeypatch):
    """The cache on, a counting fake LLM, and counters on retrieval and ChromaDB."""
    monkeypatch.setattr(config, "ANSWER_CACHE_ENABLED", True)
    fake = FakeLLM()
    monkeypatch.setattr(rag, "get_llm", lambda: fake)
    calls = {"retrieval": 0, "chroma": 0}
    real_retrieve, real_collection = retrieval.hybrid_retrieve, vector_store._get_collection

    def counting_retrieve(*a, **k):
        calls["retrieval"] += 1
        return real_retrieve(*a, **k)

    def counting_collection(*a, **k):
        calls["chroma"] += 1
        return real_collection(*a, **k)

    monkeypatch.setattr(retrieval, "hybrid_retrieve", counting_retrieve)
    monkeypatch.setattr(vector_store, "_get_collection", counting_collection)
    return fake, calls


def _ask(client, question=QUESTION, scope=None):
    body = {"question": question} | ({"scope": scope} if scope else {})
    response = client.post("/api/chat", json=body)
    assert response.status_code == 200, response.get_json()
    return response.get_json()


# --------------------------------------------------------------------------- #
# normalising the question
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("variant", ["What does the BILL say about the brake pads?", "  what  does the bill say about the brake pads ",
                                     "what does the bill say, about the brake pads!!"])
def test_case_whitespace_and_punctuation_do_not_matter(variant):
    assert keys.normalize_question(variant) == keys.normalize_question(QUESTION)


def test_identifiers_keep_their_inner_punctuation():
    assert keys.normalize_question("Is SAC/2026-27/0742 paid?") == "is sac/2026-27/0742 paid"
    assert keys.normalize_question("SAC/2026-27/0742") != keys.normalize_question("SAC 2026 27 0742")


@pytest.mark.parametrize("question", ["வில்லிசைக் கலைஞர் யார்?", "भारताच्या उत्तरेला कोणता पर्वत आहे?",
                                      "मेरी पॉलिसी संख्या क्या है?"])
def test_indian_scripts_keep_every_mark(question):
    normalized = keys.normalize_question(question)
    assert normalized == question.rstrip("?").strip()  # only the question mark goes
    assert keys.normalize_question(question + " ") == normalized


def test_different_questions_stay_different():
    assert keys.normalize_question("policy number") != keys.normalize_question("policy date")


# --------------------------------------------------------------------------- #
# miss, then hit
# --------------------------------------------------------------------------- #

def test_the_second_ask_is_a_hit_with_no_llm_retrieval_or_chromadb(client, cached, caplog):
    fake, calls = cached
    user_id = register(client, "cache_user")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")

    with caplog.at_level(logging.INFO, logger="cache"):
        first = _ask(client)
    assert first["answer"] == ANSWER and fake.calls == 1 and calls["retrieval"] == 1
    assert "[CACHE] MISS" in caplog.text and "saved" in caplog.text

    calls.update(retrieval=0, chroma=0)
    caplog.clear()
    started = time.perf_counter()
    with caplog.at_level(logging.INFO, logger="cache"):
        second = _ask(client, "What does the BILL say about the brake pads?")
    elapsed = time.perf_counter() - started

    assert second["answer"] == first["answer"]            # exactly as stored
    assert second["sources"] == first["sources"]
    assert fake.calls == 1                                 # no LLM call
    assert calls == {"retrieval": 0, "chroma": 0}          # no retrieval, no ChromaDB
    assert "[CACHE] HIT" in caplog.text
    assert elapsed < 1.0
    assert "from cache" in second["pipeline"]["answered_by"]


def test_a_hit_is_still_recorded_in_the_chat_history(client, cached):
    user_id = register(client, "cache_history")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    _ask(client)
    _ask(client)
    assert [m["role"] for m in chat_history.load(user_id)] == ["user", "assistant"] * 2


def test_each_scope_has_its_own_answers(client, cached):
    fake, _ = cached
    user_id = register(client, "cache_scope")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    _ask(client)
    _ask(client, scope={"type": "category", "label": "Warranty"})
    assert fake.calls == 2


# --------------------------------------------------------------------------- #
# invalidation: any change to what the answer came from
# --------------------------------------------------------------------------- #

def test_a_new_upload_invalidates(client, cached):
    fake, _ = cached
    user_id = register(client, "cache_upload")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    _ask(client)
    add_document(user_id, "another.pdf", "Another document", category="Other")
    _ask(client)
    assert fake.calls == 2


def test_a_rename_or_move_invalidates(client, cached):
    fake, _ = cached
    user_id = register(client, "cache_rename")
    record = add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    _ask(client)
    rename.rename_document(user_id, record["document_id"], "Sharma bill")
    _ask(client)
    document_manager.change_category(user_id, record["document_id"], "Other")
    _ask(client)
    assert fake.calls == 3


def test_deleting_a_document_drops_the_answers_it_may_have_given(client, cached):
    user_id = register(client, "cache_delete")
    record = add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    _ask(client)
    assert store.count(user_id) == 1
    document_manager.delete_document(user_id, record["document_id"])
    assert store.count(user_id) == 0


def test_a_settings_change_invalidates(client, cached, monkeypatch):
    fake, _ = cached
    user_id = register(client, "cache_settings")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    _ask(client)
    monkeypatch.setattr(config, "LLM_CONTEXT_CHARS", config.LLM_CONTEXT_CHARS + 1)
    _ask(client)
    assert fake.calls == 2


def test_an_answer_made_while_the_llm_was_down_is_not_served_once_it_is_back(client, cached, monkeypatch):
    fake, _ = cached
    user_id = register(client, "cache_llm_down")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    monkeypatch.setattr(llm, "_load_error", "model missing")
    _ask(client)
    monkeypatch.setattr(llm, "_load_error", None)
    _ask(client)
    assert fake.calls == 2


# --------------------------------------------------------------------------- #
# privacy
# --------------------------------------------------------------------------- #

def test_users_never_share_answers(client, cached):
    fake, _ = cached
    alice = register(client, "cache_alice")
    add_document(alice, "service_bill.pdf", BILL, category="Warranty")
    _ask(client)
    client.get("/logout")
    bob = register(client, "cache_bob")
    add_document(bob, "service_bill.pdf", BILL, category="Warranty")
    _ask(client)
    assert fake.calls == 2
    assert store.db_path(alice) != store.db_path(bob)
    assert os.path.dirname(store.db_path(bob)).startswith(os.path.join(config.USERS_DIR, bob))


def test_an_answer_from_an_unlocked_document_is_not_served_once_it_locks_again(client, cached):
    fake, _ = cached
    user_id = register(client, "cache_locker")
    record = add_document(user_id, "secret_bill.pdf", BILL, category="Warranty")
    document_manager.make_private(user_id, record["document_id"], "1234")
    client.post(f"/shared/{record['document_id']}/unlock", json={"password": "1234"})
    unlocked = _ask(client)
    assert unlocked["answer"] == ANSWER

    assert unlocked["sources"] == [{"filename": "secret_bill.pdf", "page_number": 1,
                                    "document_id": record["document_id"]}]

    client.get("/dashboard")  # leaving relocks it
    locked = _ask(client)
    assert not locked.get("cached")   # the stored answer from the unlocked document is NOT served
    assert locked["sources"] == []    # ... and nothing of the locked document is read
    assert fake.calls == 1            # nothing readable is left, so the model isn't even asked
    assert "password-protected" in locked["answer"]


# --------------------------------------------------------------------------- #
# what is never cached
# --------------------------------------------------------------------------- #

def test_scope_switches_small_talk_and_library_questions_are_not_cached(client, cached):
    user_id = register(client, "cache_skip")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    _ask(client, "hello")
    _ask(client, "switch to Warranty")
    _ask(client, "what documents do I have")
    assert store.count(user_id) == 0


def test_the_cache_can_be_turned_off(client, cached, monkeypatch):
    fake, _ = cached
    monkeypatch.setattr(config, "ANSWER_CACHE_ENABLED", False)
    user_id = register(client, "cache_off")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    _ask(client)
    _ask(client)
    assert fake.calls == 2 and not os.path.exists(store.db_path(user_id))


# --------------------------------------------------------------------------- #
# a document's own chat
# --------------------------------------------------------------------------- #

def _ask_document(client, document_id, question=QUESTION):
    return client.post(f"/api/shared/{document_id}/chat", json={"question": question})


def test_a_document_chat_hits_too(client, cached):
    fake, _ = cached
    user_id = register(client, "cache_doc")
    record = add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    first = _ask_document(client, record["document_id"]).get_json()
    second = _ask_document(client, record["document_id"], "What does the bill say about the BRAKE pads?").get_json()
    assert first["answer"] == second["answer"] == ANSWER
    assert fake.calls == 1


def test_a_locked_document_chat_is_refused_even_with_a_cached_answer(client, cached):
    user_id = register(client, "cache_doc_lock")
    record = add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    assert _ask_document(client, record["document_id"]).status_code == 200
    document_manager.make_private(user_id, record["document_id"], "1234")
    assert _ask_document(client, record["document_id"]).status_code == 403  # access first, cache after

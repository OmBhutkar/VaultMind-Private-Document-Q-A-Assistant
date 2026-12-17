"""Smoke test for tests/helpers.py — a document made without OCR must be fully
usable: listed, indexed, searchable, answerable, and lockable."""

from __future__ import annotations

from modules import document_manager, rag, vector_store
from tests import helpers


def test_add_document_builds_a_searchable_document_without_ocr(client, no_llm):
    user_id = helpers.register(client, "helper_user")
    doc = helpers.add_document(user_id, "car_insurance.pdf",
                               "Policy Number: MSI/MOT/2026/220987\nExpiry Date: 09-Feb-2027",
                               category="Insurance")

    assert doc["indexed"] is True and doc["chunk_count"] >= 1
    assert document_manager.find_owner(doc["document_id"]) == user_id
    assert vector_store.count_document_chunks(user_id, doc["document_id"]) >= 1
    assert b"car_insurance.pdf" in client.get("/documents").data

    answer = rag.answer_question(user_id, "What is my policy number?")
    assert "MSI/MOT/2026/220987" in answer["answer"]


def test_lock_document_hides_it_from_chat_until_unlocked(client, no_llm):
    user_id = helpers.register(client, "helper_locker")
    doc = helpers.add_document(user_id, "secret.pdf", "Account Number: 99887766", category="Bank")
    helpers.lock_document(user_id, doc["document_id"], "4321")

    resp = client.post("/api/chat", json={"question": "What is my account number?"})
    assert "99887766" not in resp.get_json()["answer"]

    assert client.post(f"/shared/{doc['document_id']}/unlock", json={"password": "4321"}).status_code == 200
    resp = client.post("/api/chat", json={"question": "What is my account number?"})
    assert "99887766" in resp.get_json()["answer"]

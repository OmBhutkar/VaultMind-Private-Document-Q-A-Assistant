"""
Chat scope data layer + the scope endpoints (modules/chat_scope.py, /chat,
/api/chat, /api/chat/scope, /api/chat/scopes).

Pins the contract the rest of the feature is built on:
  - a scope from the browser is validated against the session user's OWN
    documents/categories: another user's document id, a deleted document or
    an unknown category can never become a scope
  - a locked document can't be picked as a scope until it's unlocked
  - /api/chat always answers with the effective scope and an event field

Documents are built without OCR (tests/helpers.py), so this runs in seconds.
"""

from __future__ import annotations

import pytest

from modules import chat_scope
from tests import helpers

CAR = "Policy Number: MSI/MOT/2026/220987\nExpiry Date: 09-Feb-2027"
BANK = "Account Number: 50100123456789\nIFSC Code: HDFC0001234"


@pytest.fixture()
def vault(client, no_llm):
    user_id = helpers.register(client, "scoper")
    car = helpers.add_document(user_id, "car_insurance.pdf", CAR, category="Insurance")
    bank = helpers.add_document(user_id, "hdfc_statement.pdf", BANK, category="Bank")
    secret = helpers.add_document(user_id, "passport.pdf", "Passport Number: Z1234567", category="Identity")
    helpers.lock_document(user_id, secret["document_id"], "1234")
    return {"client": client, "user_id": user_id, "car": car, "bank": bank, "secret": secret}


# --------------------------------------------------------------------------- #
# parse_scope
# --------------------------------------------------------------------------- #

def test_parse_scope_accepts_the_users_own_documents_and_categories(vault):
    uid = vault["user_id"]
    with vault["client"].application.test_request_context():
        assert chat_scope.parse_scope(uid, None) == ({"type": "all"}, None)
        assert chat_scope.parse_scope(uid, {"type": "all"}) == ({"type": "all"}, None)
        doc = {"type": "document", "document_id": vault["car"]["document_id"]}
        assert chat_scope.parse_scope(uid, doc) == (doc, None)
        # category labels match case-insensitively and come back canonical
        assert chat_scope.parse_scope(uid, {"type": "category", "label": "insurance"}) == (
            {"type": "category", "label": "Insurance"}, None)


@pytest.mark.parametrize("raw,problem", [
    ({"type": "document", "document_id": "nope"}, "document_missing"),
    ({"type": "document"}, "document_missing"),
    ({"type": "category", "label": "Nonexistent"}, "category_missing"),
    ({"type": "category", "label": 7}, "category_missing"),
    ({"type": "galaxy"}, "invalid"),
    ("all", "invalid"),
    (["document"], "invalid"),
])
def test_parse_scope_falls_back_to_all_for_anything_else(vault, raw, problem):
    with vault["client"].application.test_request_context():
        assert chat_scope.parse_scope(vault["user_id"], raw) == ({"type": "all"}, problem)


def test_another_users_document_can_never_become_a_scope(vault):
    client = vault["client"]
    client.get("/logout")
    other_id = helpers.register(client, "other_user")
    with client.application.test_request_context():
        foreign = {"type": "document", "document_id": vault["car"]["document_id"]}
        assert chat_scope.parse_scope(other_id, foreign) == ({"type": "all"}, "document_missing")
    resp = client.post("/api/chat/scope", json={"scope": foreign})
    assert resp.status_code == 400
    assert "car_insurance" not in resp.get_data(as_text=True)


# --------------------------------------------------------------------------- #
# describe_scope / scope_catalog
# --------------------------------------------------------------------------- #

def test_describe_scope_counts_only_searchable_documents(vault):
    uid = vault["user_id"]
    with vault["client"].application.test_request_context():
        everything = chat_scope.describe_scope(uid, {"type": "all"})
        assert (everything["name"], everything["count"], everything["total"],
                everything["locked_count"]) == ("All documents", 2, 3, 1)
        identity = chat_scope.describe_scope(uid, {"type": "category", "label": "Identity"})
        assert (identity["count"], identity["total"], identity["locked_count"]) == (0, 1, 1)
        doc = chat_scope.describe_scope(uid, {"type": "document", "document_id": vault["secret"]["document_id"]})
        assert doc["locked"] is True and doc["name"] == "passport.pdf" and doc["category"] == "Identity"


def test_scope_catalog_lists_categories_and_documents_with_lock_state(vault):
    resp = vault["client"].get("/api/chat/scopes")
    catalog = resp.get_json()["catalog"]
    assert catalog["total"] == 3 and catalog["accessible"] == 2
    labels = [c["label"] for c in catalog["categories"]]
    assert labels[:3] == ["Insurance", "Warranty", "Medical"]          # built-ins first
    assert {c["label"]: c["count"] for c in catalog["categories"]}["Insurance"] == 1
    by_name = {d["name"]: d for d in catalog["documents"]}
    assert by_name["passport.pdf"]["locked"] is True
    assert by_name["car_insurance.pdf"]["locked"] is False
    assert [d["name"] for d in catalog["documents"]] == sorted(by_name, key=str.casefold)


# --------------------------------------------------------------------------- #
# /api/chat/scope
# --------------------------------------------------------------------------- #

def test_picking_a_document_switches_the_scope(vault):
    resp = vault["client"].post("/api/chat/scope", json={
        "scope": {"type": "document", "document_id": vault["car"]["document_id"]}})
    data = resp.get_json()
    assert resp.status_code == 200 and data["success"] is True
    assert data["scope"]["name"] == "car_insurance.pdf" and data["scope"]["category"] == "Insurance"
    assert "Switched to car_insurance.pdf" in data["message"]


def test_picking_a_category_and_all(vault):
    client = vault["client"]
    data = client.post("/api/chat/scope", json={"scope": {"type": "category", "label": "Bank"}}).get_json()
    assert data["scope"]["count"] == 1 and "Switched to the Bank category" in data["message"]
    data = client.post("/api/chat/scope", json={"scope": {"type": "all"}}).get_json()
    assert data["scope"]["count"] == 2 and "locked and skipped" in data["message"]


def test_a_locked_document_cannot_be_picked_until_unlocked(vault):
    client, doc_id = vault["client"], vault["secret"]["document_id"]
    picked = {"scope": {"type": "document", "document_id": doc_id}}

    data = client.post("/api/chat/scope", json=picked).get_json()
    assert data["success"] is False and data["locked"] is True
    assert data["document_id"] == doc_id and data["name"] == "passport.pdf"

    assert client.post(f"/shared/{doc_id}/unlock", json={"password": "1234"}).status_code == 200
    data = client.post("/api/chat/scope", json=picked).get_json()
    assert data["success"] is True and data["scope"]["locked"] is False


def test_invalid_scope_is_a_400_that_resets_to_all(vault):
    resp = vault["client"].post("/api/chat/scope", json={"scope": {"type": "category", "label": "Nope"}})
    assert resp.status_code == 400
    assert resp.get_json()["scope"]["type"] == "all"


# --------------------------------------------------------------------------- #
# /api/chat + /chat
# --------------------------------------------------------------------------- #

def test_api_chat_always_returns_scope_and_event(vault):
    resp = vault["client"].post("/api/chat", json={"question": "What is my policy number?"})
    data = resp.get_json()
    assert resp.status_code == 200 and "MSI/MOT/2026/220987" in data["answer"]
    assert data["scope"]["type"] == "all" and data["event"] is None


def test_api_chat_ignores_a_scope_that_is_not_the_users(vault):
    resp = vault["client"].post("/api/chat", json={
        "question": "What is my policy number?", "scope": {"type": "document", "document_id": "bogus"}})
    assert resp.status_code == 200
    assert resp.get_json()["scope"]["type"] == "all"


def test_chat_page_accepts_a_deep_link_scope(vault):
    client = vault["client"]
    assert client.get("/chat").status_code == 200
    assert client.get(f"/chat?document={vault['car']['document_id']}").status_code == 200
    assert client.get("/chat?category=Bank").status_code == 200
    assert client.get("/chat?document=not-a-document").status_code == 200   # falls back to all


def test_switch_message_reads_naturally():
    doc = {"type": "document", "name": "a.pdf", "category": "Bank", "count": 1, "total": 1, "locked_count": 0}
    assert chat_scope.switch_message(doc) == (
        'Switched to a.pdf (Bank). Ask me anything about it. Say "all documents" to go back.')
    empty = {"type": "category", "name": "Tax", "count": 0, "total": 0, "locked_count": 0}
    assert "no documents that can be searched yet" in chat_scope.switch_message(empty)
    everything = {"type": "all", "name": "All documents", "count": 1, "total": 2, "locked_count": 1}
    assert chat_scope.switch_message(everything) == (
        "Switched to all documents — I can answer from 1 document. 1 document locked and skipped until unlocked.")

"""
Renaming a document (modules/rename): a new display name without uploading again,
picked up everywhere the name is shown or searched; the file type stays; a Private
document needs its 4-digit document password, under the usual wrong-PIN lockout.
"""

from __future__ import annotations

import pytest

from modules import document_manager, rag, rename, vector_store
from tests.helpers import add_document, register

BILL = """Sharma Auto Care
Invoice No.: SAC/2026-27/0742
Grand Total: 6,231.00"""


def _rename(client, document_id, name, password=None):
    body = {"name": name} | ({"password": password} if password is not None else {})
    return client.post(f"/documents/{document_id}/rename", json=body)


# --------------------------------------------------------------------------- #
# clean_name
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("typed, expected", [
    ("Car policy 2026", "Car policy 2026.pdf"),        # extension added back
    ("Car policy 2026.pdf", "Car policy 2026.pdf"),    # ... or kept when typed
    ("Car policy 2026.PDF", "Car policy 2026.pdf"),    # the original's case wins
    ("  Car   policy  ", "Car policy.pdf"),            # spaces tidied
    ("Policy v1.2", "Policy v1.2.pdf"),                # a dot in the name is not a file type
    ("बीमा पॉलिसी", "बीमा पॉलिसी.pdf"),                 # any language
])
def test_clean_name_keeps_the_file_type(typed, expected):
    assert rename.clean_name(typed, "Car_Insurance_2026.pdf") == expected


@pytest.mark.parametrize("typed, message", [
    ("", "Enter a name"),
    ("   ", "Enter a name"),
    (".pdf", "Enter a name"),
    ("policy.docx", "file type can't be changed"),
    ("a/b", "can't contain"),
    ('bad:name', "can't contain"),
    ("x" * 200, "under 120"),
])
def test_clean_name_refuses(typed, message):
    with pytest.raises(document_manager.DocumentError, match=message):
        rename.clean_name(typed, "Car_Insurance_2026.pdf")


# --------------------------------------------------------------------------- #
# the route
# --------------------------------------------------------------------------- #

def test_renaming_updates_the_record_and_its_chunks(client):
    user_id = register(client, "renamer")
    record = add_document(user_id, "scan_0042.pdf", BILL, category="Warranty")
    response = _rename(client, record["document_id"], "Sharma service bill")
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["document"]["filename"] == "Sharma service bill.pdf"
    assert document_manager.get_document(user_id, record["document_id"])["filename"] == "Sharma service bill.pdf"
    chunks = vector_store.get_document_chunks(user_id, record["document_id"])
    assert chunks and {c["filename"] for c in chunks} == {"Sharma service bill.pdf"}


def test_the_file_on_disk_and_the_id_do_not_change(client):
    user_id = register(client, "renamer_disk")
    record = add_document(user_id, "scan.pdf", BILL, category="Warranty")
    _rename(client, record["document_id"], "Bill")
    after = document_manager.get_document(user_id, record["document_id"])
    assert after["stored_name"] == record["stored_name"] and after["category"] == record["category"]


def test_the_chat_finds_it_by_its_new_name(client, monkeypatch):
    monkeypatch.setattr(rag, "get_llm", lambda: None)
    user_id = register(client, "renamer_chat")
    record = add_document(user_id, "scan_0042.pdf", BILL, category="Warranty")
    _rename(client, record["document_id"], "Sharma service bill")
    names = [d["name"] for d in client.get("/api/chat/scopes").get_json()["catalog"]["documents"]]
    assert names == ["Sharma service bill.pdf"]
    reply = client.post("/api/chat", json={"question": "what is the invoice no in Sharma service bill"}).get_json()
    assert "SAC/2026-27/0742" in reply["answer"]
    assert {s["filename"] for s in reply["sources"]} == {"Sharma service bill.pdf"}


def test_the_same_name_is_a_no_op(client):
    user_id = register(client, "renamer_same")
    record = add_document(user_id, "bill.pdf", BILL, category="Warranty")
    assert _rename(client, record["document_id"], "bill").get_json()["document"]["filename"] == "bill.pdf"


def test_a_name_already_in_use_is_refused(client):
    user_id = register(client, "renamer_taken")
    add_document(user_id, "Car Policy.pdf", BILL, category="Insurance")
    other = add_document(user_id, "scan.pdf", BILL, category="Insurance")
    response = _rename(client, other["document_id"], "car policy")
    assert response.status_code == 400 and "already have a document called" in response.get_json()["error"]


def test_a_bad_name_is_refused_with_its_reason(client):
    user_id = register(client, "renamer_bad")
    record = add_document(user_id, "scan.pdf", BILL, category="Warranty")
    response = _rename(client, record["document_id"], "scan.jpg")
    assert response.status_code == 400 and "file type" in response.get_json()["error"]


def test_only_the_owner_can_rename(client):
    owner = register(client, "renamer_owner")
    record = add_document(owner, "bill.pdf", BILL, category="Warranty")
    client.get("/logout")
    register(client, "renamer_stranger")
    assert _rename(client, record["document_id"], "mine now").status_code == 404
    assert document_manager.get_document(owner, record["document_id"])["filename"] == "bill.pdf"


def test_renaming_needs_a_login(client):
    assert client.post("/documents/whatever/rename", json={"name": "x"}).status_code == 401


# --------------------------------------------------------------------------- #
# Private (password-protected) documents
# --------------------------------------------------------------------------- #

def test_a_private_document_needs_its_password(client):
    user_id = register(client, "renamer_private")
    record = add_document(user_id, "secret.pdf", BILL, category="Warranty")
    document_manager.make_private(user_id, record["document_id"], "1234")

    missing = _rename(client, record["document_id"], "renamed")
    assert missing.status_code == 400 and "4-digit document password" in missing.get_json()["error"]
    wrong = _rename(client, record["document_id"], "renamed", "9999")
    assert wrong.status_code == 400 and wrong.get_json()["error"] == "Incorrect password."
    assert document_manager.get_document(user_id, record["document_id"])["filename"] == "secret.pdf"

    right = _rename(client, record["document_id"], "renamed", "1234")
    assert right.status_code == 200 and right.get_json()["document"]["filename"] == "renamed.pdf"
    assert right.get_json()["document"]["visibility"] == "private"  # still locked


def test_even_an_unlocked_private_document_needs_the_password(client):
    user_id = register(client, "renamer_unlocked")
    record = add_document(user_id, "secret.pdf", BILL, category="Warranty")
    document_manager.make_private(user_id, record["document_id"], "1234")
    assert client.post(f"/shared/{record['document_id']}/unlock", json={"password": "1234"}).status_code == 200
    assert _rename(client, record["document_id"], "renamed").status_code == 400


def test_wrong_passwords_lock_renaming_out(client):
    user_id = register(client, "renamer_lockout")
    record = add_document(user_id, "secret.pdf", BILL, category="Warranty")
    document_manager.make_private(user_id, record["document_id"], "1234")
    for _ in range(5):
        _rename(client, record["document_id"], "renamed", "0000")
    blocked = _rename(client, record["document_id"], "renamed", "1234")
    assert blocked.status_code == 429 and "Too many incorrect attempts" in blocked.get_json()["error"]


# --------------------------------------------------------------------------- #
# the page
# --------------------------------------------------------------------------- #

def test_my_documents_offers_rename(client):
    user_id = register(client, "renamer_page")
    add_document(user_id, "bill.pdf", BILL, category="Warranty")
    html = client.get("/documents").get_data(as_text=True)
    assert 'class="dl-pop-item rename-btn"' in html and 'class="lock-panel rename-panel"' in html

"""
Public/Private Document Access & Authentication tests.

Two users, Alice and Bob. Every document starts Public. Alice makes one
Private via the single combined action POST /documents/<id>/make-private —
which takes the 4-digit password right there: the FIRST time she ever does
this (on any document), it SETS her account's one document password
(modules/auth.set_document_password, in users.xlsx, never changeable after
that); every time after, on this or any other document, it must instead
match that same password. Bob is the "other user" trying to reach her
documents. There's no browse/list page — a document is only ever reached
by its exact link/ID. Asserts:
  - a Public document (the default) is visible and chattable by another
    user, without ever becoming reachable from that user's own whole-vault
    chat/list
  - making a document Private requires a valid 4-digit password, sets the
    account password on the first use and verifies it on every use after
  - a Private document requires the correct password before any content or
    chat answer is returned — even for the document's own owner
  - a legacy "Private but not password-protected" record (never creatable
    through the API) is treated as Public
  - locking a document also hides its content from "Chat with My
    Documents", which says so when that leaves a question unanswered
  - the per-document chat never answers from general knowledge
  - turning a document back to Public needs the password too, under the
    same wrong-attempt lockout as unlocking
  - unlocking is temporary: it survives reloading and moving between the
    document's own view/chat pages, but opening any other page or logging
    back in requires the password again
  - repeated wrong passwords lock the session out for a cooldown
  - the password/its hash never appears in any JSON response

Same fixture pattern as tests/test_isolation.py: real OCR/embedding
pipeline, config's storage paths monkeypatched to a temp directory.
"""

from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw, ImageFont

import config


def _font(size: int = 30):
    for candidate in (r"C:\Windows\Fonts\arial.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _sample_image_bytes(lines: list[str]) -> bytes:
    font = _font(30)
    width, height = 900, 80 + 50 * len(lines)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        draw.text((30, 30 + i * 50), line, fill="black", font=font)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


@pytest.fixture()
def client(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    monkeypatch.setattr(config, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(config, "USERS_DIR", str(data_dir / "users"))
    monkeypatch.setattr(config, "CHROMA_DIR", str(data_dir / "chroma"))
    monkeypatch.setattr(config, "USERS_XLSX", str(tmp_path / "users.xlsx"))
    monkeypatch.setattr(config, "DOCUMENT_OWNERS_PATH", str(data_dir / "document_owners.json"))
    config.ensure_directories()

    from modules import vector_store
    vector_store.reset_cache()

    import app as app_module
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as test_client:
        yield test_client


def _register(client, username, password="password123"):
    response = client.post("/register", json={
        "username": username, "password": password, "confirm_password": password,
    })
    assert response.status_code == 200, response.get_json()
    return response


def _login(client, username, password="password123"):
    response = client.post("/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.get_json()
    return response


def _upload(client, filename, lines):
    data = {"file": (io.BytesIO(_sample_image_bytes(lines)), filename)}
    resp = client.post("/upload", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200, resp.get_json()
    return resp.get_json()["document"]


def _make_private(client, document_id, password):
    return client.post(f"/documents/{document_id}/make-private", json={"password": password})


def test_new_document_defaults_to_public(client):
    _register(client, "alice")
    doc = _upload(client, "a_default.png", ["Policy Number: DEFAULT001"])
    assert doc["visibility"] == "public"
    assert doc["auth_enabled"] is False


def test_public_document_is_viewable_and_chattable_by_another_user(client):
    _register(client, "alice")
    doc = _upload(client, "a_public.png", [
        "Insurance Company: Alice Insurers", "Policy Number: PUB001",
    ])
    client.get("/logout")

    _register(client, "bob")

    resp = client.get(f"/shared/{doc['document_id']}")
    assert resp.status_code == 200
    assert b"PUB001" in resp.data

    resp = client.post(f"/api/shared/{doc['document_id']}/chat",
                       json={"question": "What is the policy number?"})
    assert resp.status_code == 200, resp.get_json()
    data = resp.get_json()
    assert "PUB001" in data["answer"]
    assert data["sources"][0]["filename"] == "a_public.png"

    # Bob's own whole-vault chat/list must never surface Alice's document.
    resp = client.get("/documents")
    assert b"a_public.png" not in resp.data
    resp = client.post("/api/chat", json={"question": "What is the policy number PUB001 for?"})
    assert resp.status_code == 200
    assert "PUB001" not in resp.get_json()["answer"]


def test_make_private_requires_a_valid_4digit_password(client):
    _register(client, "alice")
    doc = _upload(client, "a_needs_pw.png", ["Policy Number: NEEDSPW001"])

    resp = _make_private(client, doc["document_id"], "abcd")
    assert resp.status_code == 400
    assert "4 digits" in resp.get_json()["error"]

    resp = _make_private(client, doc["document_id"], "9012")
    assert resp.status_code == 200, resp.get_json()
    updated = resp.get_json()["document"]
    assert updated["visibility"] == "private"
    assert updated["auth_enabled"] is True
    assert "password_hash" not in updated


def test_second_document_must_use_the_same_password_as_the_first(client):
    """The document password is ONE per account, set on the first
    make-private call ever and never changeable after — a different
    password on a second document must be rejected, and the original still
    works on both documents."""
    _register(client, "alice")
    doc1 = _upload(client, "a_first.png", ["Policy Number: FIRST001"])
    doc2 = _upload(client, "a_second.png", ["Policy Number: SECOND001"])

    resp = _make_private(client, doc1["document_id"], "1111")
    assert resp.status_code == 200, resp.get_json()

    resp = _make_private(client, doc2["document_id"], "2222")
    assert resp.status_code == 400
    assert "incorrect password" in resp.get_json()["error"].lower()

    resp = _make_private(client, doc2["document_id"], "1111")
    assert resp.status_code == 200, resp.get_json()

    client.get("/logout")
    _register(client, "bob")
    for doc in (doc1, doc2):
        resp = client.post(f"/shared/{doc['document_id']}/unlock", json={"password": "1111"})
        assert resp.status_code == 200, resp.get_json()


def test_legacy_private_without_password_is_treated_as_public(client):
    """A "Private but not password-protected" record can't be created
    through the API anymore (make_private always sets both together) — it
    only exists in data saved back when documents defaulted to private.
    Documents are Public unless password-protected, so such a record is read
    back as Public (not mislabelled "Private" while protected by nothing)."""
    _register(client, "alice")
    doc = _upload(client, "a_legacy_private.png", ["Policy Number: LEGACY001"])

    from modules import document_manager
    owner_id = document_manager.find_owner(doc["document_id"])
    document_manager._update_record(owner_id, doc["document_id"], visibility="private")
    assert document_manager.get_document(owner_id, doc["document_id"])["visibility"] == "public"

    client.get("/logout")
    _register(client, "bob")
    resp = client.get(f"/shared/{doc['document_id']}")
    assert resp.status_code == 200
    assert b"LEGACY001" in resp.data


def test_private_document_requires_correct_password_for_anyone(client):
    _register(client, "alice")
    doc = _upload(client, "a_locked.png", ["Policy Number: LOCK001"])
    document_id = doc["document_id"]

    resp = _make_private(client, document_id, "4821")
    assert resp.status_code == 200, resp.get_json()
    client.get("/logout")

    _register(client, "bob")

    # Locked: the view route shows a password prompt (not the OCR text),
    # and the chat API refuses to answer.
    resp = client.get(f"/shared/{document_id}")
    assert resp.status_code == 200
    assert b"LOCK001" not in resp.data

    resp = client.post(f"/api/shared/{document_id}/chat", json={"question": "policy number?"})
    assert resp.status_code == 403

    # Wrong password is rejected and never echoes the real one back.
    resp = client.post(f"/shared/{document_id}/unlock", json={"password": "0000"})
    assert resp.status_code == 401
    assert "4821" not in resp.get_data(as_text=True)

    # Correct password unlocks it for this session.
    resp = client.post(f"/shared/{document_id}/unlock", json={"password": "4821"})
    assert resp.status_code == 200, resp.get_json()

    resp = client.get(f"/shared/{document_id}")
    assert resp.status_code == 200
    assert b"LOCK001" in resp.data

    resp = client.post(f"/api/shared/{document_id}/chat", json={"question": "What is the policy number?"})
    assert resp.status_code == 200, resp.get_json()
    assert "LOCK001" in resp.get_json()["answer"]


def _make_public(client, document_id, password=None):
    body = {} if password is None else {"password": password}
    return client.post(f"/documents/{document_id}/make-public", json=body)


def test_making_a_document_public_again_requires_the_password(client):
    """Turning Private off needs the document password too — without it,
    anyone using a logged-in session could unlock a document by flipping
    the switch."""
    _register(client, "alice")
    doc = _upload(client, "a_toggle.png", ["Policy Number: TOGGLE001"])
    document_id = doc["document_id"]
    _make_private(client, document_id, "6677")

    for bad in (None, "12", "0000"):                  # missing, malformed, wrong
        resp = _make_public(client, document_id, bad)
        assert resp.status_code == 400, (bad, resp.get_json())
        assert "6677" not in resp.get_data(as_text=True)
    resp = client.get(f"/documents/{document_id}")
    assert b"TOGGLE001" not in resp.data              # still locked

    resp = _make_public(client, document_id, "6677")
    assert resp.status_code == 200, resp.get_json()
    updated = resp.get_json()["document"]
    assert updated["visibility"] == "public"
    assert updated["auth_enabled"] is False

    client.get("/logout")
    _register(client, "bob")
    resp = client.get(f"/shared/{document_id}")
    assert resp.status_code == 200
    assert b"TOGGLE001" in resp.data


def test_switch_shares_the_wrong_password_lockout(client):
    """Guessing the PIN through the Private/Public switch hits the same
    5-attempt lockout as the unlock screen — even the right PIN is refused
    until the cooldown passes."""
    _register(client, "alice")
    doc = _upload(client, "a_switch_lock.png", ["Policy Number: SWITCH001"])
    document_id = doc["document_id"]
    _make_private(client, document_id, "2580")

    for _ in range(5):
        assert _make_public(client, document_id, "1111").status_code == 400
    resp = _make_public(client, document_id, "2580")
    assert resp.status_code == 429
    resp = client.get(f"/documents/{document_id}")
    assert b"SWITCH001" not in resp.data


def test_owner_is_locked_out_of_their_own_document_until_unlocked(client):
    """Locking a document (Private, via make-private) locks it for its own
    owner too, not just other users — "My Documents" list metadata is fine,
    but its content and chat are not, until the owner enters the password."""
    _register(client, "alice")
    doc = _upload(client, "a_own_lock.png", ["Policy Number: OWNLOCK001"])
    document_id = doc["document_id"]
    _make_private(client, document_id, "3344")

    # Still logged in as Alice (the owner) — viewing her own locked
    # document now asks for the password instead of showing it.
    resp = client.get(f"/documents/{document_id}")
    assert resp.status_code == 200
    assert b"OWNLOCK001" not in resp.data
    assert b"Unlock" in resp.data

    # Her whole-vault chat must not use the locked document's content
    # either — and says why nothing was found, instead of a bare "not found".
    client.get("/chat")
    resp = client.post("/api/chat", json={"question": "What is the policy number OWNLOCK001 for?"})
    assert resp.status_code == 200
    answer = resp.get_json()["answer"]
    assert "OWNLOCK001" not in answer
    assert "password-protected" in answer

    # Unlocking with her own account password opens the document and its
    # own chat.
    resp = client.post(f"/shared/{document_id}/unlock", json={"password": "3344"})
    assert resp.status_code == 200, resp.get_json()

    resp = client.get(f"/documents/{document_id}")
    assert b"OWNLOCK001" in resp.data

    resp = client.get(f"/shared/{document_id}/chat")
    assert b"questionInput" in resp.data
    resp = client.post(f"/api/shared/{document_id}/chat", json={"question": "What is my policy number?"})
    assert resp.status_code == 200, resp.get_json()
    assert "OWNLOCK001" in resp.get_json()["answer"]


def test_unlock_survives_moving_between_the_documents_own_pages(client):
    """Regression test for the unlock-then-reload race: entering the
    password, reloading, and moving between the document's view and chat
    pages must all keep it unlocked — only leaving the document relocks."""
    _register(client, "alice")
    doc = _upload(client, "a_flow.png", ["Policy Number: FLOW001"])
    document_id = doc["document_id"]
    _make_private(client, document_id, "2468")
    client.get("/logout")

    _register(client, "bob")
    client.get(f"/shared/{document_id}")
    client.post(f"/shared/{document_id}/unlock", json={"password": "2468"})

    resp = client.get(f"/shared/{document_id}")           # the reload after unlocking
    assert b"FLOW001" in resp.data
    resp = client.get(f"/shared/{document_id}/chat")      # "Chat about this document"
    assert b"questionInput" in resp.data
    resp = client.post(f"/api/shared/{document_id}/chat", json={"question": "What is the policy number?"})
    assert resp.status_code == 200, resp.get_json()
    assert "FLOW001" in resp.get_json()["answer"]
    resp = client.get(f"/shared/{document_id}")           # back to the view page
    assert b"FLOW001" in resp.data


def test_unlock_is_temporary_and_forgotten_after_leaving_the_document(client):
    """Document authentication is temporary: opening any page other than the
    document's own requires the password again on the next visit, on top of
    it already resetting at the next login."""
    _register(client, "alice")
    doc = _upload(client, "a_temp.png", ["Policy Number: TEMP001"])
    document_id = doc["document_id"]
    _make_private(client, document_id, "5566")
    client.get("/logout")

    _register(client, "bob")
    client.post(f"/shared/{document_id}/unlock", json={"password": "5566"})
    resp = client.get(f"/shared/{document_id}")
    assert b"TEMP001" in resp.data

    client.get("/dashboard")  # left the document

    resp = client.get(f"/shared/{document_id}")
    assert resp.status_code == 200
    assert b"TEMP001" not in resp.data
    resp = client.post(f"/api/shared/{document_id}/chat", json={"question": "policy number?"})
    assert resp.status_code == 403

    # And a fresh login always starts locked.
    client.post(f"/shared/{document_id}/unlock", json={"password": "5566"})
    client.get("/logout")
    _login(client, "bob")
    resp = client.get(f"/shared/{document_id}")
    assert b"TEMP001" not in resp.data


def test_document_chat_never_answers_from_general_knowledge(client):
    """The per-document chat answers ONLY from that document — an unrelated
    question gets "not in this document", not the model's own guess."""
    _register(client, "alice")
    doc = _upload(client, "a_scope.png", ["Policy Number: SCOPE001"])

    resp = client.post(f"/api/shared/{doc['document_id']}/chat",
                       json={"question": "What is the capital of France?"})
    assert resp.status_code == 200, resp.get_json()
    data = resp.get_json()
    assert "paris" not in data["answer"].lower()
    assert data["answer"] == "Information not found in the provided document."


def test_my_documents_chat_link_targets_the_documents_own_chat_page(client):
    """Regression test: the per-document "Chat" button on My Documents must
    link to THIS document's own chat page (which enforces the password
    gate), not the generic whole-vault "Chat with My Documents" — which
    would otherwise silently skip the password prompt entirely for a
    locked document reached this way."""
    _register(client, "alice")
    doc = _upload(client, "a_list_chat.png", ["Policy Number: LISTCHAT001"])
    document_id = doc["document_id"]
    _make_private(client, document_id, "7799")

    resp = client.get("/documents")
    assert f"/shared/{document_id}/chat".encode() in resp.data

    # Still logged in as Alice, locked out until she unlocks — following
    # that exact link must show the password prompt, not silently answer
    # from the whole vault (which would omit LISTCHAT001 without saying why).
    resp = client.get(f"/shared/{document_id}/chat")
    assert resp.status_code == 200
    assert b"Unlock" in resp.data
    assert b"questionInput" not in resp.data

    # The document's own view page also offers the same targeted chat link
    # once it's unlocked.
    client.post(f"/shared/{document_id}/unlock", json={"password": "7799"})
    resp = client.get(f"/documents/{document_id}")
    assert f"/shared/{document_id}/chat".encode() in resp.data


def test_chat_page_prompts_for_password_when_locked_instead_of_404(client):
    """The dedicated single-document chat page must behave like the view
    page when the document is locked: show a password prompt, not a bare
    404 with no way to unlock it from there."""
    _register(client, "alice")
    doc = _upload(client, "a_chat_locked.png", ["Policy Number: CHATLOCK001"])
    document_id = doc["document_id"]
    _make_private(client, document_id, "9988")
    client.get("/logout")

    _register(client, "bob")

    resp = client.get(f"/shared/{document_id}/chat")
    assert resp.status_code == 200
    assert b"Unlock" in resp.data
    assert b"questionInput" not in resp.data

    resp = client.post(f"/api/shared/{document_id}/chat", json={"question": "policy number?"})
    assert resp.status_code == 403

    resp = client.post(f"/shared/{document_id}/unlock", json={"password": "9988"})
    assert resp.status_code == 200, resp.get_json()

    resp = client.get(f"/shared/{document_id}/chat")
    assert resp.status_code == 200
    assert b"questionInput" in resp.data

    resp = client.post(f"/api/shared/{document_id}/chat", json={"question": "What is the policy number?"})
    assert resp.status_code == 200, resp.get_json()
    assert "CHATLOCK001" in resp.get_json()["answer"]


def test_repeated_wrong_passwords_lock_out_the_session(client):
    _register(client, "alice")
    doc = _upload(client, "a_lockout.png", ["Policy Number: LOCKOUT001"])
    document_id = doc["document_id"]
    _make_private(client, document_id, "1234")
    client.get("/logout")

    _register(client, "bob")

    for _ in range(5):
        resp = client.post(f"/shared/{document_id}/unlock", json={"password": "0000"})
        assert resp.status_code == 401

    # Even the correct password is now refused until the cooldown passes.
    resp = client.post(f"/shared/{document_id}/unlock", json={"password": "1234"})
    assert resp.status_code == 429
    assert resp.get_json()["success"] is False

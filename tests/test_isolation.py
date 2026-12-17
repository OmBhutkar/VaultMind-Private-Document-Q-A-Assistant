"""
Multi-user privacy tests (spec section 21).

Two users, A and B, each upload their own "insurance" document (a synthetic
image with clear printed text, so OCR is fast and deterministic). The tests
assert:
  - a user can't view or delete another user's document by ID (404, not 403,
    so existence is never revealed)
  - the chat endpoint for one user never surfaces another user's content,
    even when asked directly by a value only that other user's document
    contains
  - registration hashes passwords and rejects duplicate usernames
  - protected pages redirect to /login when not authenticated

Runs against the real OCR/embedding pipeline (nothing is mocked) but with
config's storage paths monkeypatched to a temp directory per test, so it
never touches the project's real users.xlsx/data/.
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

    # modules/vector_store.py caches one Chroma client/collection at first
    # use; force a fresh one per test so it picks up this test's CHROMA_DIR.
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
    return client.post("/upload", data=data, content_type="multipart/form-data")


def test_login_required_redirects_to_login(client):
    response = client.get("/dashboard")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_registration_hashes_password_and_rejects_duplicates(client):
    _register(client, "dave")

    from utils import excel_manager
    row = excel_manager.get_user_by_username("dave")
    assert row is not None
    assert row["password_hash"] != "password123"
    assert row["password_hash"].startswith(("pbkdf2:", "scrypt:"))

    client.get("/logout")
    response = client.post("/register", json={
        "username": "dave", "password": "password123", "confirm_password": "password123",
    })
    assert response.status_code == 400


def test_documents_page_renders_when_empty(client):
    _register(client, "erin")
    response = client.get("/documents")
    assert response.status_code == 200
    assert b"No documents yet" in response.data


def test_cross_user_document_and_chat_isolation(client):
    # --- Alice uploads her own insurance document ---
    _register(client, "alice")
    resp = _upload(client, "a_insurance.png", [
        "Insurance Company: Test Insurers",
        "Policy Number: ABC123",
        "Policy Period expires 15 March 2027",
    ])
    assert resp.status_code == 200, resp.get_json()
    alice_doc = resp.get_json()["document"]
    assert alice_doc["category"] == "Insurance"
    client.get("/logout")

    # --- Bob uploads his own, unrelated insurance document ---
    _register(client, "bob")
    resp = _upload(client, "b_insurance.png", [
        "Insurance Company: Bob Insurers",
        "Policy Number: ZZZ999",
    ])
    assert resp.status_code == 200, resp.get_json()

    # Bob must not be able to view or delete Alice's document by ID.
    resp = client.get(f"/documents/{alice_doc['document_id']}")
    assert resp.status_code == 404

    resp = client.delete(f"/documents/{alice_doc['document_id']}")
    assert resp.status_code == 404

    # Bob's chat must never surface Alice's policy details, even asked
    # directly for a value that only Alice's document contains.
    resp = client.post("/api/chat", json={"question": "What is the policy number ABC123 for?"})
    assert resp.status_code == 200
    answer = resp.get_json()["answer"]
    assert "ABC123" not in answer
    assert "Test Insurers" not in answer

    # --- Alice can still reach her own document ---
    client.get("/logout")
    _login(client, "alice")
    resp = client.get(f"/documents/{alice_doc['document_id']}")
    assert resp.status_code == 200

    resp = client.post("/api/chat", json={"question": "What is my policy number?"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert "ABC123" in data["answer"]
    assert data["sources"]
    assert data["sources"][0]["filename"] == "a_insurance.png"


def test_chat_reports_when_document_field_is_absent(client):
    """A question that's clearly ABOUT the user's documents (names their own
    category) but asks for a field that isn't in them must say so, not
    invent one."""
    _register(client, "frank")
    _upload(client, "f_insurance.png", ["Insurance Company: Frank Insurers", "Policy Number: FR001"])

    resp = client.post("/api/chat", json={"question": "What is my insurance premium amount?"})
    assert resp.status_code == 200
    assert resp.get_json()["answer"] == "Information not found in the provided document."


def test_chat_answers_unrelated_general_question(client):
    """A question with nothing to do with the user's documents gets the one
    not-found sentence, and never leaks the user's own document content."""
    _register(client, "frank")
    _upload(client, "f_insurance.png", ["Insurance Company: Frank Insurers", "Policy Number: FR001"])

    resp = client.post("/api/chat", json={"question": "What is the boiling point of mercury?"})
    assert resp.status_code == 200
    answer = resp.get_json()["answer"]
    assert answer == "Information not found in the provided document."
    assert "FR001" not in answer
    assert "Frank Insurers" not in answer

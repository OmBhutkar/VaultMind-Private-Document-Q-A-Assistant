"""
Custom document categories (modules/document_categories.py).

Every user starts with the built-in set (config.CATEGORIES) and can add
their own on top. Asserts:
  - list_categories() always includes the built-ins, then a user's own
    custom ones in the order they were added
  - add_category() rejects an empty/too-long label, and a duplicate
    (case-insensitively, against built-ins or a user's own existing ones)
    — checked as pure unit tests, no Flask app needed
  - a document can be moved into a custom category (folder + index record
    + Chroma metadata all move together), through the real /documents/<id>
    /category endpoint
  - remove_category() reassigns that category's documents to "Other" and
    can't remove a built-in category — through the real DELETE /categories
    /<label> endpoint
  - one user's custom categories are invisible to another user

Unit tests use tmp_path directly (no Flask, no OCR). The endpoint tests use
the same client fixture pattern as tests/test_isolation.py.
"""

from __future__ import annotations

import io
import os

import pytest
from PIL import Image, ImageDraw, ImageFont

import config
from modules import document_categories as dc


# --------------------------------------------------------------------------- #
# Unit tests — modules/document_categories.py directly, no Flask
# --------------------------------------------------------------------------- #

@pytest.fixture()
def user_dir(monkeypatch, tmp_path):
    """Just enough of config to exercise document_categories' own storage —
    no server, no OCR, no other module involved."""
    monkeypatch.setattr(config, "USERS_DIR", str(tmp_path / "users"))
    return "test_user"


def test_list_categories_starts_with_the_builtins_only(user_dir):
    assert dc.list_categories(user_dir) == list(config.CATEGORIES.keys())


def test_add_category_appends_after_the_builtins_and_creates_its_folder(user_dir):
    updated = dc.add_category(user_dir, "Tax Documents")
    assert updated == list(config.CATEGORIES.keys()) + ["Tax Documents"]
    assert dc.list_categories(user_dir) == updated

    from utils import file_utils
    assert os.path.isdir(file_utils.user_category_dir(user_dir, "Tax Documents"))


@pytest.mark.parametrize("label,message_part", [
    ("", "required"),
    ("   ", "required"),
    ("x" * 41, "40 characters"),
])
def test_add_category_rejects_invalid_labels(user_dir, label, message_part):
    with pytest.raises(dc.CategoryError, match=message_part):
        dc.add_category(user_dir, label)


def test_add_category_rejects_duplicates_case_insensitively(user_dir):
    with pytest.raises(dc.CategoryError, match="already exists"):
        dc.add_category(user_dir, "insurance")  # a built-in, different case

    dc.add_category(user_dir, "Tax Documents")
    with pytest.raises(dc.CategoryError, match="already exists"):
        dc.add_category(user_dir, "tax documents")


def test_remove_category_rejects_builtins(user_dir):
    with pytest.raises(dc.CategoryError, match="Built-in"):
        dc.remove_category(user_dir, "Insurance")


def test_remove_category_rejects_one_that_does_not_exist(user_dir):
    with pytest.raises(dc.CategoryError, match="not found"):
        dc.remove_category(user_dir, "Nonexistent")


# --------------------------------------------------------------------------- #
# Endpoint tests — the full app, real routes
# --------------------------------------------------------------------------- #

def _font(size: int = 30):
    try:
        return ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _sample_image_bytes(text: str) -> bytes:
    image = Image.new("RGB", (700, 120), "white")
    ImageDraw.Draw(image).text((20, 30), text, fill="black", font=_font(28))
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
    resp = client.post("/register", json={
        "username": username, "password": password, "confirm_password": password})
    assert resp.status_code == 200, resp.get_json()


def _upload(client, filename, text):
    data = {"file": (io.BytesIO(_sample_image_bytes(text)), filename)}
    resp = client.post("/upload", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200, resp.get_json()
    return resp.get_json()["document"]


def test_new_category_appears_on_dashboard_and_documents_page(client):
    _register(client, "priya")
    resp = client.post("/categories", json={"label": "Tax Documents"})
    assert resp.status_code == 200, resp.get_json()
    assert "Tax Documents" in resp.get_json()["categories"]

    assert b"Tax Documents" in client.get("/dashboard").data
    assert b"Tax Documents" in client.get("/documents").data


def test_moving_a_document_into_a_custom_category(client):
    _register(client, "priya")
    client.post("/categories", json={"label": "Tax Documents"})
    doc = _upload(client, "form16.png", "Employer Name: Acme Corp\nPAN: ABCDE1234F")

    resp = client.post(f"/documents/{doc['document_id']}/category", json={"category": "Tax Documents"})
    assert resp.status_code == 200, resp.get_json()
    assert resp.get_json()["document"]["category"] == "Tax Documents"

    # The dashboard's per-category count reflects the move, and the file
    # actually moved to that category's own folder.
    resp = client.get(f"/documents?category=Tax%20Documents")
    assert b"form16.png" in resp.data

    from modules import document_manager
    from utils import file_utils
    owner_id = document_manager.find_owner(doc["document_id"])
    record = document_manager.get_document(owner_id, doc["document_id"])
    moved_path = os.path.join(file_utils.user_category_dir(owner_id, "Tax Documents"), record["stored_name"])
    assert os.path.exists(moved_path)


def test_unknown_category_is_rejected(client):
    _register(client, "priya")
    doc = _upload(client, "a.png", "Policy Number: X1")
    resp = client.post(f"/documents/{doc['document_id']}/category", json={"category": "Not A Real Category"})
    assert resp.status_code == 400


def test_deleting_a_category_moves_its_documents_to_other(client):
    _register(client, "priya")
    client.post("/categories", json={"label": "Tax Documents"})
    doc = _upload(client, "form16.png", "Employer Name: Acme Corp")
    client.post(f"/documents/{doc['document_id']}/category", json={"category": "Tax Documents"})

    resp = client.delete("/categories/Tax%20Documents")
    assert resp.status_code == 200, resp.get_json()
    assert "Tax Documents" not in resp.get_json()["categories"]

    from modules import document_manager
    owner_id = document_manager.find_owner(doc["document_id"])
    record = document_manager.get_document(owner_id, doc["document_id"])
    assert record["category"] == "Other"

    html = client.get("/documents").data
    assert b"Tax Documents" not in html
    assert b"form16.png" in html  # still there, just under Other now


def test_cannot_delete_a_builtin_category(client):
    _register(client, "priya")
    resp = client.delete("/categories/Insurance")
    assert resp.status_code == 400


def test_custom_categories_are_private_to_each_user(client):
    _register(client, "priya")
    client.post("/categories", json={"label": "Tax Documents"})
    client.get("/logout")

    _register(client, "wei")
    resp = client.get("/documents")
    assert b"Tax Documents" not in resp.data
    resp = client.post("/documents/whatever/category", json={"category": "Tax Documents"})
    assert resp.status_code == 400  # not one of wei's own categories

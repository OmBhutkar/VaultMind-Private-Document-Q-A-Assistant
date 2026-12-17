"""
Every page renders, in every state, and shares the common head/scripts
(templates/_head.html, _scripts.html) — a fast guard to run after any
template, nav or stylesheet change (seconds: documents are built without OCR).
"""

from __future__ import annotations

import re

import pytest

from tests import helpers

SHARED_ASSETS = ("css/style.css", "css/ui.css", "js/theme.js", "js/ui.js")
UNRENDERED_JINJA = re.compile(r"\{\{|\{%")


def _assert_page(resp, what: str) -> str:
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200, (what, resp.status_code, html[:300])
    for asset in SHARED_ASSETS:
        assert asset in html, (what, "missing shared asset", asset)
    assert not UNRENDERED_JINJA.search(html), (what, "unrendered template syntax")
    return html


@pytest.fixture()
def vault(client, no_llm):
    user_id = helpers.register(client, "renderer")
    public = helpers.add_document(user_id, "car_insurance.pdf", "Policy Number: MSI/1", category="Insurance")
    locked = helpers.add_document(user_id, "passport.pdf", "Passport Number: Z1", category="Identity")
    helpers.lock_document(user_id, locked["document_id"], "1234")
    return {"client": client, "public": public["document_id"], "locked": locked["document_id"]}


def test_logged_out_pages(client):
    _assert_page(client.get("/login"), "login")
    _assert_page(client.get("/register"), "register")
    _assert_page(client.get("/ocr-tool"), "ocr playground (logged out)")


def test_logged_in_pages(vault):
    c = vault["client"]
    for path in ("/dashboard", "/documents", "/documents?category=Insurance", "/chat",
                 "/chat?category=Insurance", f"/chat?document={vault['public']}", "/ocr-tool",
                 "/alerts"):
        _assert_page(c.get(path), path)


def test_document_pages_unlocked_and_locked(vault):
    c = vault["client"]
    html = _assert_page(c.get(f"/documents/{vault['public']}"), "document view")
    assert "Policy Number" in html
    html = _assert_page(c.get(f"/documents/{vault['locked']}"), "document view (locked)")
    assert "Unlock" in html and "Passport Number" not in html
    _assert_page(c.get(f"/shared/{vault['public']}/chat"), "document chat")
    html = _assert_page(c.get(f"/shared/{vault['locked']}/chat"), "document chat (locked)")
    assert "Unlock" in html and "questionInput" not in html


def test_shared_view_as_another_user(vault):
    c = vault["client"]
    c.get("/logout")
    helpers.register(c, "visitor")
    _assert_page(c.get(f"/shared/{vault['public']}"), "shared view")
    html = _assert_page(c.get(f"/shared/{vault['locked']}"), "shared view (locked)")
    assert "Unlock" in html and "Passport Number" not in html

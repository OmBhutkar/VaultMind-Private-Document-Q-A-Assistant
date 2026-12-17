"""
Exporting a document's extracted text from its page (pdf_export/text_export.py and
the export_text route): .txt and .pdf, page by page, in any script; the same rule as
viewing — a locked document's text never leaves until it is unlocked.
"""

from __future__ import annotations

import fitz  # PyMuPDF, already used to read PDFs

from modules import document_manager
from pdf_export import text_export
from tests.helpers import add_document, register

PAGES = ["Policy Number: HSP-2024-88213\nInsured: Ravi Kumar\n\n  Expiry Date: 12-Mar-2027",
         "Premium: Rs. 12,400\nAgent: Meena"]
TAMIL = "காப்பீட்டு எண்: HSP-77"


def _export(client, document_id, fmt):
    return client.get(f"/documents/{document_id}/export/{fmt}")


def _pdf_text(data: bytes) -> str:
    with fitz.open(stream=data, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc)


def _owner_with_document(client, name, **kwargs):
    user_id = register(client, name)
    record = add_document(user_id, "Health_Policy.pdf", PAGES[0], category="Insurance",
                          pages=kwargs.get("pages", PAGES))
    return user_id, record


# --------------------------------------------------------------------------- #
# the files
# --------------------------------------------------------------------------- #

def test_the_text_file_holds_every_page_in_order(client):
    _user, record = _owner_with_document(client, "tx_txt")
    response = _export(client, record["document_id"], "txt")
    assert response.status_code == 200
    assert response.mimetype == "text/plain" and response.mimetype_params["charset"] == "utf-8"
    assert response.headers["Content-Disposition"].startswith("attachment;")
    assert "Health_Policy_text.txt" in response.headers["Content-Disposition"]
    assert response.headers["Cache-Control"] == "no-store"
    text = response.data.decode("utf-8-sig")
    assert text.startswith("Health_Policy.pdf\nInsurance · 2 pages")
    assert text.index("--- Page 1 ---") < text.index("HSP-2024-88213") < text.index("--- Page 2 ---") \
        < text.index("Premium: Rs. 12,400")
    assert "Insured: Ravi Kumar" in text and "Agent: Meena" in text


def test_the_pdf_holds_every_page_in_order(client):
    _user, record = _owner_with_document(client, "tx_pdf")
    response = _export(client, record["document_id"], "pdf")
    assert response.status_code == 200 and response.mimetype == "application/pdf"
    assert response.data.startswith(b"%PDF")
    assert "Health_Policy_text.pdf" in response.headers["Content-Disposition"]
    assert response.headers["Cache-Control"] == "no-store"
    text = _pdf_text(response.data)
    assert "Extracted text" in text and "Health_Policy.pdf" in text and "2 pages" in text
    assert text.index("Page 1") < text.index("HSP-2024-88213") < text.index("Page 2") < text.index("Agent: Meena")
    assert "Page 1 of 1" in text  # the footer


def test_indian_scripts_come_out_intact(client):
    user_id = register(client, "tx_tamil")
    record = add_document(user_id, "தமிழ் ஆவணம்.pdf", TAMIL, category="Insurance")
    txt = _export(client, record["document_id"], "txt")
    assert TAMIL in txt.data.decode("utf-8-sig")
    assert "filename*=UTF-8''" in txt.headers["Content-Disposition"]  # the Tamil name survives
    assert text_export.download_name(record, "txt") == "தமிழ்_ஆவணம்_text.txt"
    pdf = _export(client, record["document_id"], "pdf")
    assert "HSP-77" in _pdf_text(pdf.data)


def test_a_long_document_spreads_over_several_sheets(client):
    long_page = "\n".join(f"Line {n}: " + "word " * 30 for n in range(200))
    _user, record = _owner_with_document(client, "tx_long", pages=[long_page, "The last page"])
    data = _export(client, record["document_id"], "pdf").data
    with fitz.open(stream=data, filetype="pdf") as doc:
        assert doc.page_count > 3
    text = _pdf_text(data)
    assert "Line 199:" in text and "The last page" in text


def test_a_document_with_no_text_still_exports(client):
    _user, record = _owner_with_document(client, "tx_empty", pages=["   "])
    assert "No text was extracted" in _export(client, record["document_id"], "txt").data.decode("utf-8-sig")
    assert "No text was extracted" in _pdf_text(_export(client, record["document_id"], "pdf").data)


def test_markup_in_the_text_is_printed_not_obeyed(client):
    _user, record = _owner_with_document(client, "tx_markup", pages=["<b>Total</b> & <font size=40>tax</font>"])
    assert "<b>Total</b> & <font size=40>tax</font>" in _pdf_text(_export(client, record["document_id"], "pdf").data)


def test_unsafe_file_names_are_cleaned():
    assert text_export.download_name({"filename": 'a/b\\c:d*e?"f<g>h|i j.pdf'}, "txt") == "a_b_c_d_e_f_g_h_i_j_text.txt"
    assert text_export.download_name({"filename": "?*.pdf"}, "pdf") == "document_text.pdf"
    assert text_export.download_name({}, "txt") == "document_text.txt"


def test_only_txt_and_pdf_are_offered(client):
    _user, record = _owner_with_document(client, "tx_formats")
    assert _export(client, record["document_id"], "docx").status_code == 404
    assert _export(client, record["document_id"], "TXT").status_code == 404


# --------------------------------------------------------------------------- #
# who may export
# --------------------------------------------------------------------------- #

def test_exporting_needs_a_login(client):
    response = client.get("/documents/whatever/export/txt")
    assert response.status_code == 302 and "/login" in response.headers["Location"]


def test_a_missing_document_is_not_found(client):
    register(client, "tx_missing")
    assert _export(client, "0" * 32, "txt").status_code == 404
    assert _export(client, "not-an-id", "pdf").status_code == 404


def test_another_users_public_document_exports(client):
    _owner, record = _owner_with_document(client, "tx_sharer")
    client.get("/logout")
    register(client, "tx_reader")
    response = _export(client, record["document_id"], "txt")
    assert response.status_code == 200 and "HSP-2024-88213" in response.data.decode("utf-8-sig")


def _locked(client, name):
    user_id, record = _owner_with_document(client, name)
    document_manager.make_private(user_id, record["document_id"], "1234")
    return user_id, record["document_id"]


def test_a_locked_document_sends_you_to_its_password_form(client):
    _user, doc_id = _locked(client, "tx_locked")
    for fmt in ("txt", "pdf"):
        response = _export(client, doc_id, fmt)
        assert response.status_code == 302 and f"/shared/{doc_id}" in response.headers["Location"]
        assert b"HSP-2024-88213" not in response.data
    # ... which, for the owner, is the document's own page with the lock form.
    page = client.get(f"/documents/{doc_id}/export/txt", follow_redirects=True).get_data(as_text=True)
    assert "HSP-2024-88213" not in page and "4-digit document password" in page


def test_an_unlocked_document_exports_until_you_leave_it(client):
    _user, doc_id = _locked(client, "tx_unlocked")
    assert client.post(f"/shared/{doc_id}/unlock", json={"password": "1234"}).status_code == 200
    assert _export(client, doc_id, "txt").status_code == 200
    assert _export(client, doc_id, "pdf").status_code == 200
    client.get("/documents")  # leaving its pages locks it again
    assert _export(client, doc_id, "txt").status_code == 302


def test_someone_elses_private_document_never_exports(client):
    _owner, doc_id = _locked(client, "tx_private_owner")
    client.get("/logout")
    register(client, "tx_private_reader")
    response = _export(client, doc_id, "txt")
    assert response.status_code == 302 and b"HSP-2024-88213" not in response.data
    assert client.post(f"/shared/{doc_id}/unlock", json={"password": "1234"}).status_code == 200
    assert "HSP-2024-88213" in _export(client, doc_id, "txt").data.decode("utf-8-sig")


# --------------------------------------------------------------------------- #
# the pages
# --------------------------------------------------------------------------- #

def test_the_document_page_offers_the_export_menu(client):
    _user, record = _owner_with_document(client, "tx_page")
    doc_id = record["document_id"]
    html = client.get(f"/documents/{doc_id}").get_data(as_text=True)
    assert 'id="exportTextBtn"' in html and "Export text" in html
    assert f'href="/documents/{doc_id}/export/txt"' in html and f'href="/documents/{doc_id}/export/pdf"' in html
    assert "js/export_menu.js" in html


def test_the_shared_page_offers_it_too(client):
    _owner, record = _owner_with_document(client, "tx_shared_page")
    client.get("/logout")
    register(client, "tx_shared_viewer")
    html = client.get(f"/shared/{record['document_id']}").get_data(as_text=True)
    assert 'id="exportTextBtn"' in html and f"/documents/{record['document_id']}/export/pdf" in html


def test_a_locked_page_has_no_export_menu(client):
    _user, doc_id = _locked(client, "tx_locked_page")
    html = client.get(f"/documents/{doc_id}").get_data(as_text=True)
    assert "exportTextBtn" not in html and "/export/txt" not in html and "export_menu.js" not in html

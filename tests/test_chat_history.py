"""
Saved chat history (chat_history/) and its PDF export (pdf_export/): every answered
question is kept per user, comes back on the next visit, is cleared on request, never
leaks across users or out from under a document's password, and exports as a PDF.
"""

from __future__ import annotations

import json
import os

import pytest

from chat_history import store
from chat_history.models import Message
from modules import document_manager, rag
from pdf_export import chat_pdf
from tests.helpers import add_document, register

BILL = """Sharma Auto Care
Invoice No.: SAC/2026-27/0742
Grand Total: 6,231.00
Next service due: 28-Mar-2027"""


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    monkeypatch.setattr(rag, "get_llm", lambda: None)


def _ask(client, question, scope=None):
    body = {"question": question} | ({"scope": scope} if scope else {})
    response = client.post("/api/chat", json=body)
    assert response.status_code == 200, response.get_json()
    return response.get_json()


def _history(client):
    response = client.get("/api/chat/history")
    assert response.status_code == 200
    return response.get_json()["messages"]


# --------------------------------------------------------------------------- #
# store
# --------------------------------------------------------------------------- #

def test_messages_are_saved_in_order_and_survive_a_reload(vault_dir):
    store.append(vault_dir, Message("user", "What is the total?"))
    store.append(vault_dir, Message("assistant", "6,231.00", sources=[{"filename": "bill.pdf", "page_number": 2}]))
    rows = store.load(vault_dir)
    assert [(r["role"], r["text"]) for r in rows] == [("user", "What is the total?"), ("assistant", "6,231.00")]
    assert rows[1]["sources"] == [{"filename": "bill.pdf", "page_number": 2}]
    assert store.history_path(vault_dir).endswith(os.path.join(vault_dir, "chat", "history.json"))


def test_clear_forgets_everything(vault_dir):
    store.append(vault_dir, Message("user", "hi"))
    store.clear(vault_dir)
    assert store.load(vault_dir) == []
    store.clear(vault_dir)  # clearing nothing is fine


def test_a_damaged_file_starts_afresh(vault_dir):
    os.makedirs(os.path.dirname(store.history_path(vault_dir)), exist_ok=True)
    with open(store.history_path(vault_dir), "w", encoding="utf-8") as f:
        f.write("{not json")
    assert store.load(vault_dir) == []
    store.append(vault_dir, Message("user", "still works"))
    assert [r["text"] for r in store.load(vault_dir)] == ["still works"]


def test_damaged_rows_are_skipped(vault_dir):
    os.makedirs(os.path.dirname(store.history_path(vault_dir)), exist_ok=True)
    with open(store.history_path(vault_dir), "w", encoding="utf-8") as f:
        json.dump([{"role": "user", "text": "ok"}, {"role": "hacker", "text": "x"}, "junk", {"role": "user"}], f)
    assert [r["text"] for r in store.load(vault_dir)] == ["ok"]


def test_nothing_is_dropped_until_cleared(vault_dir):
    store.append(vault_dir, *[Message("user", f"q{i}") for i in range(1500)])
    rows = store.load(vault_dir)
    assert len(rows) == 1500 and rows[0]["text"] == "q0" and rows[-1]["text"] == "q1499"


def test_unicode_is_kept_as_written(vault_dir):
    store.append(vault_dir, Message("user", "வில்லிசைக் கலைஞர் யார்? माझा भारत"))
    assert store.load(vault_dir)[0]["text"] == "வில்லிசைக் கலைஞர் யார்? माझा भारत"


def test_a_bad_role_is_refused():
    with pytest.raises(ValueError):
        Message("system", "no")


def test_a_user_without_a_folder_is_not_recorded(tmp_path, monkeypatch):
    """Scripts and tests calling rag directly must not create folders in the real vault."""
    import config
    monkeypatch.setattr(config, "USERS_DIR", str(tmp_path / "users"))
    store.record_turn("no-such-user", "q", {"answer": "a", "sources": []})
    assert not (tmp_path / "users").exists()


def test_a_failing_write_never_costs_the_answer(vault_dir, monkeypatch):
    import config
    os.makedirs(os.path.join(config.USERS_DIR, vault_dir), exist_ok=True)  # a real user has a folder

    def broken(*_a, **_k):
        raise OSError("disk full")
    monkeypatch.setattr(store, "_write", broken)
    store.record_turn(vault_dir, "q", {"answer": "a", "sources": []})  # no exception


# --------------------------------------------------------------------------- #
# through the real chat
# --------------------------------------------------------------------------- #

def test_every_answered_question_is_saved(client):
    user_id = register(client, "history_owner")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    reply = _ask(client, "What is the invoice no?")
    rows = _history(client)
    assert [r["role"] for r in rows] == ["user", "assistant"]
    assert rows[0]["text"] == "What is the invoice no?"
    assert rows[1]["text"] == reply["answer"]
    assert rows[1]["sources"] == reply["sources"]
    assert rows[0]["timestamp"] <= rows[1]["timestamp"]


def test_the_question_is_saved_as_typed(client):
    register(client, "as_typed")
    _ask(client, "   hello there   ")
    assert _history(client)[0]["text"] == "hello there"


def test_a_scope_switch_is_saved_as_a_switch(client):
    user_id = register(client, "switcher")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    reply = _ask(client, "switch to Warranty")
    assert reply["event"] == {"type": "switched"}
    assert _history(client)[-1]["kind"] == "switch"


def test_clear_route_empties_the_history(client):
    register(client, "clearer")
    _ask(client, "hello")
    assert client.post("/api/chat/clear").get_json() == {"success": True}
    assert _history(client) == []


def test_users_never_see_each_others_history(client):
    register(client, "alice")
    _ask(client, "alice's secret question")
    client.get("/logout")
    register(client, "bob")
    assert _history(client) == []
    _ask(client, "bob asks")
    assert [r["text"] for r in _history(client) if r["role"] == "user"] == ["bob asks"]


def test_history_routes_need_a_login(client):
    assert client.get("/api/chat/history").status_code == 401
    assert client.post("/api/chat/clear").status_code == 401
    assert client.get("/api/chat/export/pdf").status_code == 401


def _protect(user_id, record, password="1234"):
    document_manager.make_private(user_id, record["document_id"], password)


def _unlock(client, document_id, password="1234"):
    response = client.post(f"/shared/{document_id}/unlock", json={"password": password})
    assert response.status_code == 200, response.get_json()


def _locked_result(record):
    return {"answer": "Grand Total: 6,231.00", "sources": [{"filename": record["filename"], "page_number": 1}],
            "scope": {"type": "all"}, "event": None}


def test_a_locked_documents_answer_is_kept_but_shown_locked_in_the_main_chat(client):
    user_id = register(client, "locker")
    record = add_document(user_id, "private_bill.pdf", BILL, category="Warranty")
    _protect(user_id, record)
    store.record_turn(user_id, "what is the grand total", _locked_result(record))

    # stored in full, under the document's lock
    assert store.load(user_id)[1]["text"] == "Grand Total: 6,231.00"
    assert store.load(user_id)[1]["locked_by"] == [record["document_id"]]

    shown = _history(client)
    assert shown[0]["text"] == "what is the grand total"
    assert shown[1]["locked"] is True and "private_bill.pdf" in shown[1]["text"]
    assert "6,231.00" not in json.dumps(shown) and "locked_by" not in shown[1]

    _unlock(client, record["document_id"])
    assert _history(client)[1]["text"] == "Grand Total: 6,231.00"
    assert "locked" not in _history(client)[1]

    client.get("/dashboard")  # leaving: everything relocks (app.py)
    assert _history(client)[1]["locked"] is True


def test_an_answer_inside_a_locked_documents_scope_is_kept_under_its_lock(client):
    user_id = register(client, "locker2")
    record = add_document(user_id, "private_bill.pdf", BILL, category="Warranty")
    _protect(user_id, record)
    store.record_turn(user_id, "anything?", {"answer": "Not in it.", "sources": [],
                                             "scope": {"type": "document", "document_id": record["document_id"]},
                                             "event": None})
    assert _history(client)[1]["locked"] is True


def test_the_unlock_prompt_itself_is_never_locked(client):
    user_id = register(client, "locker3")
    record = add_document(user_id, "private_bill.pdf", BILL, category="Warranty")
    _protect(user_id, record)
    prompt = "private_bill.pdf is password-protected. Enter its 4-digit password below to chat with it."
    store.record_turn(user_id, "summarize private_bill.pdf", {
        "answer": prompt, "sources": [], "scope": {"type": "document", "document_id": record["document_id"]},
        "event": {"type": "locked", "document_id": record["document_id"], "name": "private_bill.pdf"}})
    shown = _history(client)[1]
    assert shown["text"] == prompt and "locked" not in shown


def test_the_main_chat_pdf_keeps_locked_answers_locked(client):
    user_id = register(client, "pdf_locker")
    record = add_document(user_id, "private_bill.pdf", BILL, category="Warranty")
    _protect(user_id, record)
    store.record_turn(user_id, "what is the grand total", _locked_result(record))
    text, _ = _text_of(client.get("/api/chat/export/pdf").data)
    assert "6,231.00" not in text and "Locked" in text
    _unlock(client, record["document_id"])
    text, _ = _text_of(client.get("/api/chat/export/pdf").data)
    assert "6,231.00" in text


# --------------------------------------------------------------------------- #
# a document's own chat
# --------------------------------------------------------------------------- #

def _ask_document(client, document_id, question):
    response = client.post(f"/api/shared/{document_id}/chat", json={"question": question})
    assert response.status_code == 200, response.get_json()
    return response.get_json()


def _document_history(client, document_id):
    return client.get(f"/api/chat/documents/{document_id}/history")


def test_a_documents_chat_is_saved_on_its_own(client):
    user_id = register(client, "doc_chatter")
    record = add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    reply = _ask_document(client, record["document_id"], "What is the invoice no?")
    rows = _document_history(client, record["document_id"]).get_json()["messages"]
    assert [(r["role"], r["text"]) for r in rows] == [("user", "What is the invoice no?"),
                                                      ("assistant", reply["answer"])]
    assert _history(client) == []  # not mixed into the main chat
    assert os.path.exists(store.history_path(user_id, record["document_id"]))


def test_a_documents_small_talk_is_saved_too(client):
    user_id = register(client, "doc_hi")
    record = add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    _ask_document(client, record["document_id"], "hi")
    assert len(_document_history(client, record["document_id"]).get_json()["messages"]) == 2


def test_clearing_a_documents_chat_leaves_the_others(client):
    user_id = register(client, "doc_clear")
    one = add_document(user_id, "one.pdf", BILL, category="Warranty")
    two = add_document(user_id, "two.pdf", BILL, category="Warranty")
    _ask_document(client, one["document_id"], "hi")
    _ask_document(client, two["document_id"], "hi")
    _ask(client, "hello")
    assert client.post(f"/api/chat/documents/{one['document_id']}/clear").get_json() == {"success": True}
    assert _document_history(client, one["document_id"]).get_json()["messages"] == []
    assert len(_document_history(client, two["document_id"]).get_json()["messages"]) == 2
    assert len(_history(client)) == 2


def test_a_locked_documents_chat_stays_behind_its_password(client):
    user_id = register(client, "doc_locker")
    record = add_document(user_id, "private_bill.pdf", BILL, category="Warranty")
    doc_id = record["document_id"]
    _ask_document(client, doc_id, "What is the invoice no?")  # chatted while it was public
    _protect(user_id, record)

    # locked: no history, no clear, no PDF
    for response in (_document_history(client, doc_id), client.post(f"/api/chat/documents/{doc_id}/clear"),
                     client.get(f"/api/chat/documents/{doc_id}/export/pdf")):
        assert response.status_code == 403 and response.get_json()["locked"] is True
    assert len(store.load(user_id, doc_id)) == 2  # ... and nothing was cleared

    # the password opens it, and the chat goes on in the same history
    _unlock(client, doc_id)
    assert client.get(f"/shared/{doc_id}/chat").status_code == 200  # its own page keeps it open
    _ask_document(client, doc_id, "What is the grand total?")
    assert len(_document_history(client, doc_id).get_json()["messages"]) == 4
    assert client.get(f"/api/chat/documents/{doc_id}/export/pdf").status_code == 200

    # leaving relocks it, history and all
    client.get("/documents")
    assert _document_history(client, doc_id).status_code == 403


def test_a_strangers_access_follows_the_document_chat_page(client):
    owner = register(client, "doc_owner")
    record = add_document(owner, "service_bill.pdf", BILL, category="Warranty")
    document_manager.make_private(owner, record["document_id"], "4321")
    client.get("/logout")
    register(client, "doc_stranger")
    assert _document_history(client, record["document_id"]).status_code == 403  # locked, like its page
    assert _document_history(client, "no-such-document").status_code == 404
    assert _document_history(client, "..%2F..%2Fsecrets").status_code == 404


def test_a_deleted_documents_chat_waits_in_the_recycle_bin_and_goes_when_it_is_erased(client):
    from recycle_bin import store as recycle_bin

    user_id = register(client, "doc_deleter")
    record = add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    _ask_document(client, record["document_id"], "hi")
    assert document_manager.delete_document(user_id, record["document_id"])
    assert _document_history(client, record["document_id"]).status_code == 404   # unreachable in the bin
    assert recycle_bin.restore(user_id, record["document_id"])
    assert len(_document_history(client, record["document_id"]).get_json()["messages"]) == 2  # back
    assert document_manager.delete_document(user_id, record["document_id"])
    assert recycle_bin.erase(user_id, record["document_id"])
    assert not os.path.exists(store.history_path(user_id, record["document_id"]))


def test_a_documents_chat_exports_its_own_pdf(client):
    user_id = register(client, "doc_exporter")
    record = add_document(user_id, "Service Bill (Oct).pdf", BILL, category="Warranty")
    _ask_document(client, record["document_id"], "What is the invoice no?")
    response = client.get(f"/api/chat/documents/{record['document_id']}/export/pdf")
    assert response.status_code == 200 and response.mimetype == "application/pdf"
    assert "chat_Service_Bill_Oct_" in response.headers["Content-Disposition"]
    text, _ = _text_of(response.data)
    assert "Chat about Service Bill (Oct).pdf" in text and "What is the invoice no?" in text


def test_the_document_chat_page_wires_history_clear_and_download(client):
    user_id = register(client, "doc_page")
    record = add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    html = client.get(f"/shared/{record['document_id']}/chat").get_data(as_text=True)
    doc_id = record["document_id"]
    assert f'data-history-url="/api/chat/documents/{doc_id}/history"' in html
    assert f'data-clear-url="/api/chat/documents/{doc_id}/clear"' in html
    assert f'href="/api/chat/documents/{doc_id}/export/pdf"' in html and "Download PDF" in html


def test_the_chat_page_wires_history_clear_and_download(client):
    register(client, "page_user")
    html = client.get("/chat").get_data(as_text=True)
    assert 'data-history-url="/api/chat/history"' in html
    assert 'data-clear-url="/api/chat/clear"' in html
    assert 'href="/api/chat/export/pdf"' in html and "Download PDF" in html


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #

def _text_of(pdf: bytes) -> tuple[str, int]:
    import fitz  # PyMuPDF, already used to read PDFs
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc), len(doc)


def test_export_downloads_a_pdf_of_the_conversation(client):
    user_id = register(client, "exporter")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    _ask(client, "What is the invoice no?")
    response = client.get("/api/chat/export/pdf")
    assert response.status_code == 200
    assert response.mimetype == "application/pdf"
    assert response.headers["Cache-Control"] == "no-store"
    disposition = response.headers["Content-Disposition"]
    assert disposition.startswith("attachment;") and "chat_history_" in disposition and ".pdf" in disposition
    text, pages = _text_of(response.data)
    assert response.data.startswith(b"%PDF")
    for expected in ("Document AI", "Chat history", "exporter", "You", "Assistant",
                     "What is the invoice no?", "Page 1 of 1"):
        assert expected in text, expected


def test_bullets_become_bullets_and_sources_are_listed():
    messages = [Message("user", "Summarize it").to_dict(),
                Message("assistant", "Summary:\n- Invoice No.: SAC/2026-27/0742\n  - nested point\n- Grand Total: 6,231.00",
                        sources=[{"filename": "bill.pdf", "page_number": 1}]).to_dict()]
    text, _ = _text_of(chat_pdf.build("u", messages, username="om").getvalue())
    assert "• " in text or "•\n" in text
    assert "- Invoice" not in text            # the raw "- " marker is gone ...
    assert "Invoice No.: SAC/2026-27/0742" in text  # ... the content is not
    assert "Sources: bill.pdf (p. 1)" in text


def test_a_long_history_runs_over_several_numbered_pages():
    long_answer = "\n".join(f"- Point {i}: " + "detail " * 30 for i in range(60))
    messages = [Message("user", "everything").to_dict(), Message("assistant", long_answer).to_dict()]
    text, pages = _text_of(chat_pdf.build("u", messages).getvalue())
    assert pages > 2
    assert f"Page {pages} of {pages}" in text
    assert "Point 59" in text


def test_markup_characters_are_text_not_markup():
    messages = [Message("user", "is <b>5 & 6</b> > 4?").to_dict()]
    text, _ = _text_of(chat_pdf.build("u", messages).getvalue())
    assert "<b>5 & 6</b> > 4?" in text


def test_an_empty_history_still_exports():
    text, pages = _text_of(chat_pdf.build("u", []).getvalue())
    assert pages == 1 and "No messages yet." in text


def test_indian_scripts_are_embedded_not_dropped():
    pdf = chat_pdf.build("u", [Message("user", "வில்லிசைக் கலைஞர் माझा भारत").to_dict()]).getvalue()
    text, _ = _text_of(pdf)
    if chat_pdf._fonts()[0] == "Helvetica":
        pytest.skip("no Unicode font on this machine")
    assert "வ" in text and "भ" in text


# --------------------------------------------------------------------------- #
# tables in the PDF: real tables, not "|---|" text
# --------------------------------------------------------------------------- #

COMPARISON = ("|NGAP|GAEP|\n|---|---|\n"
              "|To address workforce challenges and attract new talents|To align academic programs with industry needs|\n"
              "|Structured global strategy with four key focus areas|Alignment of academic programs with industry needs|")


def test_an_answers_table_is_drawn_as_a_table():
    messages = [Message("user", "difference between NGAP and GAEP in tabular format").to_dict(),
                Message("assistant", COMPARISON, sources=[{"filename": "wp03.pdf", "page_number": 1}]).to_dict()]
    pdf = chat_pdf.build("u", messages).getvalue()
    text, _ = _text_of(pdf)
    assert "|" not in text.replace("Page 1 of 1", "")          # no raw markdown left
    for cell in ("NGAP", "GAEP", "To address workforce challenges", "Alignment of academic programs"):
        assert cell in text, cell
    assert "Sources: wp03.pdf (p. 1)" in text


def test_a_tables_repeated_rows_are_printed_once_even_from_an_old_saved_answer():
    repeated = COMPARISON + "\n" + "\n".join(COMPARISON.splitlines()[2:] * 8)
    text, _ = _text_of(chat_pdf.build("u", [Message("assistant", repeated).to_dict()]).getvalue())
    assert text.count("Structured global strategy") == 1


def test_a_long_table_runs_over_pages_with_its_header_on_each():
    rows = "\n".join(f"| Row {i} | " + "detail " * 25 + "|" for i in range(70))
    text, pages = _text_of(chat_pdf.build("u", [Message("assistant", "| Item | Details |\n|---|---|\n" + rows)
                                                    .to_dict()]).getvalue())
    assert pages > 2 and "Row 69" in text
    assert text.count("Details") >= pages - 1                 # the header row is repeated


def test_numbered_lines_are_a_numbered_list():
    text, _ = _text_of(chat_pdf.build("u", [Message("assistant", "Steps:\n1. Call the insurer\n2. Send the bill")
                                            .to_dict()]).getvalue())
    assert "1." in text and "Call the insurer" in text and "2." in text and "Send the bill" in text


def test_the_pdf_has_a_summary_of_the_chat():
    messages = [Message("user", "q1").to_dict(),
                Message("assistant", "a1", sources=[{"filename": "a.pdf", "page_number": 1}]).to_dict(),
                Message("user", "q2").to_dict(),
                Message("assistant", "a2", sources=[{"filename": "b.pdf", "page_number": 2}]).to_dict()]
    text, _ = _text_of(chat_pdf.build("u", messages).getvalue())
    assert "Questions" in text and "Answers" in text and "Documents cited" in text


def test_the_pdf_dates_the_conversation_and_lists_its_documents():
    messages = [Message("user", "q1", timestamp="2026-10-20T10:14:00").to_dict(),
                Message("assistant", "a1", timestamp="2026-10-20T10:14:05",
                        sources=[{"filename": "policy.pdf", "page_number": 1}]).to_dict(),
                Message("user", "q2", timestamp="2026-10-21T09:00:00").to_dict(),
                Message("assistant", "Information not found in the provided document.",
                        timestamp="2026-10-21T09:00:02").to_dict()]
    text, _ = _text_of(chat_pdf.build("u", messages, username="om").getvalue())
    assert "TUESDAY, 20 OCTOBER 2026" in text and "WEDNESDAY, 21 OCTOBER 2026" in text
    assert "Documents in this chat" in text and "policy.pdf" in text
    assert "20 – 21 Oct 2026" in text and "4 messages" in text


def test_a_question_is_never_left_at_the_foot_of_a_page_without_its_answer():
    import fitz
    filler = "\n".join(f"- Point {i}: " + "detail " * 12 for i in range(38))
    messages = [Message("user", "first").to_dict(), Message("assistant", filler).to_dict(),
                Message("user", "the second question").to_dict(),
                Message("assistant", "the second answer\n" + "\n".join(f"- line {i}" for i in range(8))).to_dict()]
    with fitz.open(stream=chat_pdf.build("u", messages).getvalue(), filetype="pdf") as doc:
        pages = [page.get_text() for page in doc]
    asked = next(i for i, page in enumerate(pages) if "the second question" in page)
    assert "the second answer" in pages[asked]


# --------------------------------------------------------------------------- #
# editing a question already sent (chat.js startEdit -> "edit": {turn, original})
# --------------------------------------------------------------------------- #

def _texts(rows):
    return [(r["role"], r["text"]) for r in rows]


def test_store_cuts_the_chat_back_to_the_edited_question(vault_dir):
    store.append(vault_dir, Message("user", "q0"), Message("assistant", "a0"),
                 Message("user", "q1"), Message("assistant", "a1"), Message("user", "q2"), Message("assistant", "a2"))
    assert store.truncate_at_question(vault_dir, 1, "q1") is True
    assert _texts(store.load(vault_dir)) == [("user", "q0"), ("assistant", "a0")]


def test_store_finds_the_question_by_its_text_when_the_turn_is_off(vault_dir):
    """The browser may count a question that was never saved (a request that failed)."""
    store.append(vault_dir, Message("user", "q0"), Message("assistant", "a0"),
                 Message("user", "q1"), Message("assistant", "a1"))
    assert store.truncate_at_question(vault_dir, 2, "q1") is True
    assert _texts(store.load(vault_dir)) == [("user", "q0"), ("assistant", "a0")]


def test_store_changes_nothing_when_no_question_matches(vault_dir):
    store.append(vault_dir, Message("user", "q0"), Message("assistant", "a0"))
    assert store.truncate_at_question(vault_dir, 0, "never asked") is False
    assert len(store.load(vault_dir)) == 2


def test_an_edited_question_replaces_the_old_one_and_its_answer(client):
    user_id = register(client, "editor")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    _ask(client, "What is the invoice no?")
    _ask(client, "give me pointwise importance for phase I and phase 2")
    response = client.post("/api/chat", json={
        "question": "What is the grand total?",
        "edit": {"turn": 1, "original": "give me pointwise importance for phase I and phase 2"}})
    assert response.status_code == 200 and "6,231.00" in response.get_json()["answer"]
    rows = _history(client)
    assert [r["text"] for r in rows if r["role"] == "user"] == ["What is the invoice no?", "What is the grand total?"]
    assert len(rows) == 4 and "6,231.00" in rows[-1]["text"]


def test_editing_an_earlier_question_drops_the_turns_after_it(client):
    user_id = register(client, "editor2")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    for question in ("What is the invoice no?", "hi", "When is the next service due?"):
        _ask(client, question)
    client.post("/api/chat", json={"question": "What is the grand total?",
                                   "edit": {"turn": 0, "original": "What is the invoice no?"}})
    assert [r["text"] for r in _history(client) if r["role"] == "user"] == ["What is the grand total?"]


def test_an_edit_in_a_documents_own_chat(client):
    user_id = register(client, "doc_editor")
    record = add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    doc_id = record["document_id"]
    _ask_document(client, doc_id, "What is the invoice no?")
    response = client.post(f"/api/shared/{doc_id}/chat", json={
        "question": "What is the grand total?", "edit": {"turn": 0, "original": "What is the invoice no?"}})
    assert response.status_code == 200
    rows = _document_history(client, doc_id).get_json()["messages"]
    assert [r["text"] for r in rows if r["role"] == "user"] == ["What is the grand total?"]
    assert _history(client) == []


def test_a_bad_edit_is_ignored_and_the_question_still_answered(client):
    user_id = register(client, "editor3")
    add_document(user_id, "service_bill.pdf", BILL, category="Warranty")
    _ask(client, "hi")
    for edit in ({"turn": "x", "original": "nope"}, {"turn": 0}, "junk", {"turn": 0, "original": 5}):
        assert client.post("/api/chat", json={"question": "hello", "edit": edit}).status_code == 200
    assert [r["text"] for r in _history(client) if r["role"] == "user"][0] == "hi"   # nothing was cut


def test_a_locked_documents_chat_is_not_cut_by_an_edit(client):
    user_id = register(client, "doc_edit_locker")
    record = add_document(user_id, "private_bill.pdf", BILL, category="Warranty")
    doc_id = record["document_id"]
    _ask_document(client, doc_id, "What is the invoice no?")
    _protect(user_id, record)
    client.post(f"/api/shared/{doc_id}/chat", json={
        "question": "x", "edit": {"turn": 0, "original": "What is the invoice no?"}})
    assert store.load(user_id, doc_id)[0]["text"] == "What is the invoice no?"


def test_the_chat_page_ships_the_edit_control():
    with open(os.path.join(os.path.dirname(__file__), "..", "static", "js", "chat.js"), encoding="utf-8") as f:
        script = f.read()
    assert "function startEdit(" in script and "payload.edit = edit" in script

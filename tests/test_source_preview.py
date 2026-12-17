"""
Clickable chat sources (source_preview/): the page an answer came from, with the
answer's lines highlighted; the same access rule as viewing the document.
"""

from __future__ import annotations

from chat_history.models import Message
from modules import document_manager, rag
from source_preview.highlight import find_highlights
from tests.helpers import add_document, register

PAGE = "\n".join([
    "HEALTH INSURANCE POLICY",
    "Policy Number: HSP-2024-88213",
    "Insured: Ravi Kumar",
    "",
    "  Sum insured: Rs. 5,00,000",
    "Expiry Date: 12-Mar-2027",
    "Agent: Meena, Pune branch",
])
OTHER_PAGE = "Premium: Rs. 12,400 per year\nPaid by cheque"


def _marked(text: str, ranges) -> list[str]:
    return [text[start:end] for start, end in ranges]


# --------------------------------------------------------------------------- #
# which lines
# --------------------------------------------------------------------------- #

def test_the_line_with_the_answers_value_is_highlighted():
    assert _marked(PAGE, find_highlights(PAGE, "Your policy number is HSP-2024-88213.")) == \
        ["Policy Number: HSP-2024-88213"]


def test_a_reworded_date_still_finds_its_line():
    marked = _marked(PAGE, find_highlights(PAGE, "It expires on 12 March 2027.", "when does my policy expire?"))
    assert marked == ["Expiry Date: 12-Mar-2027"]


def test_amounts_match_with_or_without_commas():
    assert _marked(PAGE, find_highlights(PAGE, "The sum insured is ₹500000.")) == ["Sum insured: Rs. 5,00,000"]


def test_the_indent_is_not_highlighted():
    (start, _end), = find_highlights(PAGE, "Sum insured 5,00,000")
    assert PAGE[start:].startswith("Sum insured")


def test_neighbouring_lines_become_one_highlight():
    marked = _marked(PAGE, find_highlights(PAGE, "Policy HSP-2024-88213 is in the name of Ravi Kumar."))
    assert marked == ["Policy Number: HSP-2024-88213\nInsured: Ravi Kumar"]


def test_nothing_matching_means_no_highlight():
    assert find_highlights(PAGE, "I couldn't find that in your documents.") == []
    assert find_highlights(PAGE, "") == []
    assert find_highlights("", "HSP-2024-88213") == []


def test_a_single_common_word_is_not_enough():
    assert find_highlights(PAGE, "Pune") == []  # one plain word scores below the bar


def test_indian_scripts_match_whole_words():
    page = "पॉलिसी संख्या: HSP-77\nबीमा राशि: पाँच लाख\nகாப்பீட்டு எண்: TN-4410"
    assert _marked(page, find_highlights(page, "बीमा राशि पाँच लाख है")) == ["बीमा राशि: पाँच लाख"]
    assert _marked(page, find_highlights(page, "காப்பீட்டு எண் TN-4410")) == ["காப்பீட்டு எண்: TN-4410"]


def test_a_long_line_is_cut_into_sentences():
    page = ("The policy covers hospital stays. " * 8) + "The waiting period for pre-existing illness is 36 months. " \
        + ("Claims go to the TPA. " * 6)
    (marked,) = _marked(page, find_highlights(page, "The waiting period is 36 months."))
    assert marked == "The waiting period for pre-existing illness is 36 months."


def test_at_most_six_highlights():
    page = "\n\n".join(f"Invoice INV-{n:04d} total 1{n:03d}.00" for n in range(20))
    answer = " ".join(f"INV-{n:04d} 1{n:03d}.00" for n in range(20))
    assert len(find_highlights(page, answer)) <= 6


# --------------------------------------------------------------------------- #
# the endpoint
# --------------------------------------------------------------------------- #

def _owner(client, name):
    user_id = register(client, name)
    record = add_document(user_id, "Health_Policy.pdf", PAGE, category="Insurance", pages=[PAGE, OTHER_PAGE])
    return user_id, record


def _post(client, **body):
    return client.post("/api/chat/source", json=body)


def test_the_page_comes_back_with_its_highlights(client):
    _user, record = _owner(client, "sp_owner")
    response = _post(client, document_id=record["document_id"], page_number=1,
                     answer="Your policy number is HSP-2024-88213.", question="what is my policy number")
    data = response.get_json()
    assert response.status_code == 200 and data["success"]
    assert data["filename"] == "Health_Policy.pdf" and data["page_number"] == 1 and data["page_count"] == 2
    assert "Ravi Kumar" in data["text"]
    assert _marked(data["text"], data["highlights"]) == ["Policy Number: HSP-2024-88213"]
    assert data["view_url"] == f"/documents/{record['document_id']}"


def test_another_page_of_the_same_document(client):
    _user, record = _owner(client, "sp_page2")
    data = _post(client, document_id=record["document_id"], page_number=2, answer="The premium is Rs. 12,400.").get_json()
    assert data["text"].startswith("Premium") and _marked(data["text"], data["highlights"]) == ["Premium: Rs. 12,400 per year"]


def test_the_english_original_of_a_translated_answer_is_used(client):
    _user, record = _owner(client, "sp_translated")
    data = _post(client, document_id=record["document_id"], page_number=1,
                 answer="आपका पॉलिसी नंबर है", english="Your policy number is HSP-2024-88213.").get_json()
    assert _marked(data["text"], data["highlights"]) == ["Policy Number: HSP-2024-88213"]


def test_an_old_answer_without_an_id_finds_the_document_by_name(client):
    _user, record = _owner(client, "sp_by_name")
    data = _post(client, filename="Health_Policy.pdf", page_number="1", answer="HSP-2024-88213").get_json()
    assert data["success"] and data["document_id"] == record["document_id"]


def test_two_documents_with_that_name_are_not_guessed_between(client):
    user_id, _record = _owner(client, "sp_two_names")
    add_document(user_id, "Health_Policy.pdf", "another copy", category="Insurance")
    assert _post(client, filename="Health_Policy.pdf", page_number=1, answer="x").status_code == 404


def test_bad_requests(client):
    _user, record = _owner(client, "sp_bad")
    assert _post(client, document_id=record["document_id"]).status_code == 400
    assert _post(client, document_id=record["document_id"], page_number=0).status_code == 400
    assert _post(client, document_id=record["document_id"], page_number=True).status_code == 400
    assert _post(client, document_id=record["document_id"], page_number=9).status_code == 404
    assert _post(client, document_id="0" * 32, page_number=1).status_code == 404
    assert _post(client, document_id="../../etc", page_number=1).status_code == 404
    assert client.post("/api/chat/source", data="[1, 2]", content_type="application/json").status_code == 400


def test_it_needs_a_login(client):
    assert _post(client, document_id="x", page_number=1).status_code == 401


def test_another_users_public_document_opens_with_the_shared_link(client):
    _owner_id, record = _owner(client, "sp_sharer")
    client.get("/logout")
    register(client, "sp_reader")
    data = _post(client, document_id=record["document_id"], page_number=1, answer="HSP-2024-88213").get_json()
    assert data["success"] and data["view_url"] == f"/shared/{record['document_id']}"


def _locked(client, name):
    user_id, record = _owner(client, name)
    document_manager.make_private(user_id, record["document_id"], "1234")
    return user_id, record["document_id"]


def test_a_locked_document_shows_nothing(client):
    _user, doc_id = _locked(client, "sp_locked")
    response = _post(client, document_id=doc_id, page_number=1, answer="HSP-2024-88213")
    data = response.get_json()
    assert response.status_code == 403 and data["locked"] is True and "text" not in data
    assert "HSP-2024-88213" not in response.get_data(as_text=True)
    assert data["view_url"] == f"/shared/{doc_id}"


def test_it_opens_while_unlocked_and_asking_relocks_nothing(client):
    _user, doc_id = _locked(client, "sp_unlocked")
    assert client.post(f"/shared/{doc_id}/unlock", json={"password": "1234"}).status_code == 200
    assert _post(client, document_id=doc_id, page_number=1, answer="HSP-2024-88213").status_code == 200
    assert _post(client, document_id=doc_id, page_number=2, answer="12,400").status_code == 200  # still unlocked
    client.get("/chat")  # opening another page locks it again
    assert _post(client, document_id=doc_id, page_number=1, answer="HSP-2024-88213").status_code == 403


def test_someone_elses_private_document_is_not_found_by_name(client):
    _owner_id, _doc_id = _locked(client, "sp_private_owner")
    client.get("/logout")
    register(client, "sp_private_reader")
    assert _post(client, filename="Health_Policy.pdf", page_number=1, answer="x").status_code == 404


# --------------------------------------------------------------------------- #
# sources carry the document id
# --------------------------------------------------------------------------- #

def test_answer_sources_carry_the_document_id():
    chunks = [{"filename": "a.pdf", "page_number": 1, "document_id": "d1"},
              {"filename": "a.pdf", "page_number": 1, "document_id": "d1"},
              {"filename": "b.pdf", "page_number": 3}]
    assert rag._sources(chunks) == [{"filename": "a.pdf", "page_number": 1, "document_id": "d1"},
                                    {"filename": "b.pdf", "page_number": 3}]


def test_saved_history_keeps_the_document_id():
    message = Message("assistant", "x", sources=[{"filename": "a.pdf", "page_number": 2, "document_id": "d1"},
                                                 {"filename": "b.pdf", "page_number": 1}])
    assert message.to_dict()["sources"] == [{"filename": "a.pdf", "page_number": 2, "document_id": "d1"},
                                            {"filename": "b.pdf", "page_number": 1}]


def test_the_chat_pages_load_the_popup(client):
    _user, record = _owner(client, "sp_pages")
    for url in ("/chat", f"/shared/{record['document_id']}/chat"):
        html = client.get(url).get_data(as_text=True)
        assert "js/source_preview.js" in html and "css/source_preview.css" in html
        assert html.index("js/source_preview.js") < html.index("js/chat.js")

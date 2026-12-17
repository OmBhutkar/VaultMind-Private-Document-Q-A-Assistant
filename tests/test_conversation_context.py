"""
Follow-up questions in a chat (modules/conversation_context): "it", "that amount",
"what about grocery?", "and next month?", "explain more" read against the same chat's
earlier questions; a new topic answered on its own; one user's or one chat's history
never used in another; earlier answers never taken as facts.
"""

from __future__ import annotations

import pytest

import config
from chat_history import store as chat_history
from chat_history.models import Message
from modules import conversation_context as cc
from modules import document_manager, rag
from tests.helpers import add_document, register

BILLS = """MONTHLY BILLS - OCTOBER 2026
Bill          Amount     Status     Due Date
Electricity   ₹1,200     Pending    15-Oct-2026
Grocery       ₹2,500     Pending    20-Oct-2026
Internet      ₹800       Paid       05-Oct-2026
Total pending: ₹3,700"""

POLICY = """STAR HEALTH AND ALLIED INSURANCE CO. LTD.
Policy Number: P/171111/01/2026/004512
Sum Insured: Rs. 5,00,000
Annual Premium: Rs. 18,450 (due on or before 09-Feb-2027 for renewal)"""


# --------------------------------------------------------------------------- #
# reading one question against the previous one
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("previous, question, expected, kind", [
    # a slot: the same question with one part changed
    ("How much do I need to pay for electricity?", "what about grocery?",
     "How much do I need to pay for grocery?", "slot"),
    ("How much is due?", "what about next month?", "How much is due for next month?", "slot"),
    ("What is the total due in October?", "and next month?", "What is the total due for next month?", "slot"),
    ("How much total money is due?", "only the paid ones?", "How much total money is paid?", "slot"),
    ("How much do I need to pay for electricity?", "October?",
     "How much do I need to pay for electricity in October?", "slot"),
    ("What is the total of all expenses between 01-Sep-2026 and 30-Sep-2026?", "and for October?",
     "What is the total of all expenses in October?", "slot"),
    # a reference: "it" / "that amount" is what the last question was about
    ("What is my electricity bill amount?", "when is it due?", "when is the electricity bill due?", "reference"),
    ("How much do I need to pay for electricity?", "is it paid?", "is the electricity paid?", "reference"),
    ("What is the premium of my Star Health policy?", "what percentage of that amount has been paid?",
     "what percentage of the premium of my Star Health policy has been paid?", "reference"),
    ("What is the claim process?", "what documents are needed for it?",
     "what documents are needed for the claim process?", "reference"),
    # "it" is the thing asked about, not the attribute that was asked for
    ("What is the premium of my Star Health policy?", "and when does it expire?",
     "when does the Star Health policy expire?", "reference"),
    ("wat is my polcy numbr", "wen does it expir", "wen does the polcy expir?", "reference"),
    # more
    ("What is the premium of my Star Health policy?", "explain more",
     "What is the premium of my Star Health policy — in detail?", "more"),
    ("What is the premium of my Star Health policy?", "can you tell me more about it?",
     "What is the premium of my Star Health policy — in detail?", "more"),
    ("Is dental treatment covered?", "why?", "Is dental treatment covered — and why, in detail?", "more"),
])
def test_a_follow_up_becomes_a_standalone_question(previous, question, expected, kind):
    resolved = cc.resolve(question, previous)
    assert (resolved.text, resolved.kind, resolved.follow_up, resolved.previous) == (expected, kind, True, previous)


@pytest.mark.parametrize("question", [
    "explain", "explain more", "explain in detail", "Explain it in more detail please", "can you explain that?",
    "tell me more", "more details", "elaborate", "elaborate on that", "go on", "clarify", "break it down",
    "breakdown", "how did you calculate that?", "how did you get this?", "show me the calculation",
    "show the steps", "what do you mean?", "walk me through it", "how?", "and explain more"])
def test_every_way_of_asking_for_more_keeps_the_question_and_adds_no_subject(question):
    resolved = cc.resolve(question, "How much do I need to pay?")
    assert (resolved.kind, resolved.text) == ("more", "How much do I need to pay — in detail?")
    # nothing the answer could go looking for in the documents was added
    assert cc.topic(resolved.text) == cc.topic("How much do I need to pay?")


@pytest.mark.parametrize("previous, question", [
    ("What is the premium of my Star Health policy?", "what is my passport number?"),   # its own subject
    ("How much do I need to pay for electricity?", "When is the car loan EMI due?"),
    ("How much do I need to pay for electricity?", "how much is due"),                  # complete by itself
    ("What is the claim process?", "is it possible to claim for dental treatment?"),    # "it" is just grammar
    ("How much do I need to pay for electricity?", "thanks"),                           # small talk
    ("How much do I need to pay for electricity?", "list all my documents"),
    ("What is the policy number?", "tell me"),                                          # asks nothing yet
])
def test_a_new_topic_is_answered_on_its_own(previous, question):
    resolved = cc.resolve(question, previous)
    assert resolved == cc.Resolution(question)


def test_new_question_marker_drops_the_earlier_context():
    assert cc.resolve("new question: when is it due?", "What is my electricity bill amount?") == \
        cc.Resolution("when is it due?")
    assert cc.resolve("forget that. what about grocery?", "how much for electricity").text == "what about grocery?"


def test_without_a_previous_question_nothing_is_resolved():
    assert cc.resolve("when is it due?") == cc.Resolution("when is it due?")
    assert cc.resolve("what about grocery?", None).follow_up is False


def test_a_reference_with_nothing_to_refer_to_is_left_as_asked():
    # "how much is due?" names no subject: "it" can't be made more specific
    assert cc.resolve("when is it due?", "how much is due?") == cc.Resolution("when is it due?")


def test_a_short_reply_to_a_question_the_assistant_asked():
    resolved = cc.resolve("the August one", "what is the difference between rent and groceries", asked_back=True)
    assert resolved.kind == "reply" and resolved.text == "what is the difference between rent and groceries — the August one?"
    assert cc.resolve("the rent one", "what is the difference between rent and groceries", asked_back=True).kind == "reply"
    # the same words, when nothing was asked back, are not a reply
    assert cc.resolve("the August one", "what is the difference between rent and groceries").kind != "reply"
    # a new subject after a question asked back is a new question, not an answer to it
    assert cc.resolve("car insurance", "what is the number", asked_back=True) == cc.Resolution("car insurance")


def test_an_indian_language_question_is_left_to_the_translation_stage():
    assert cc.resolve("कुल कितना बकाया है", "How much do I need to pay for electricity?").follow_up is False


# --------------------------------------------------------------------------- #
# the chat it is asked in (history: only this user's, only this chat's)
# --------------------------------------------------------------------------- #

def _history(user_id, *turns, document_id=None):
    for question, answer, *kind in turns:
        chat_history.append(user_id, Message("user", question),
                            Message("assistant", answer, kind=kind[0] if kind else None), document_id=document_id)


def test_a_chain_of_follow_ups_keeps_its_context(vault_dir, tmp_path):
    user = vault_dir
    (tmp_path / "data" / "users" / user).mkdir(parents=True, exist_ok=True)
    _history(user, ("How much do I need to pay for electricity?", "Total due: ₹1,200"),
             ("what about grocery?", "Total due: ₹2,500"))
    resolved = cc.for_chat(user, "and in October?")
    assert resolved.text == "How much do I need to pay for grocery in October?"
    assert resolved.previous == "How much do I need to pay for grocery?"


def test_earlier_answers_are_never_taken_as_facts(vault_dir):
    _history(vault_dir, ("What is my electricity bill amount?", "Your electricity bill is ₹9,999 for Sharma."))
    resolved = cc.for_chat(vault_dir, "when is it due?")
    assert resolved.text == "when is the electricity bill due?"
    assert "9,999" not in resolved.text and "Sharma" not in resolved.text


def test_a_scope_switch_starts_a_new_topic(vault_dir):
    _history(vault_dir, ("How much do I need to pay for electricity?", "Total due: ₹1,200"),
             ("switch to insurance", "Now chatting with: Insurance", "switch"))
    assert cc.for_chat(vault_dir, "what about grocery?").follow_up is False


def test_one_documents_chat_and_the_main_chat_are_separate(vault_dir):
    _history(vault_dir, ("How much do I need to pay for electricity?", "Total due: ₹1,200"))
    assert cc.for_chat(vault_dir, "what about grocery?").follow_up is True
    assert cc.for_chat(vault_dir, "what about grocery?", document_id="doc1").follow_up is False
    _history(vault_dir, ("What is the policy premium?", "Rs. 18,450"), document_id="doc1")
    assert cc.for_chat(vault_dir, "when is it due?", document_id="doc1").text == "when is the policy due?"


def test_another_users_history_is_never_read(vault_dir):
    _history(vault_dir, ("How much do I need to pay for electricity?", "Total due: ₹1,200"))
    assert cc.for_chat("someone_else", "what about grocery?") == cc.Resolution("what about grocery?")


def test_a_regenerate_reads_the_question_before_the_one_being_retried(vault_dir):
    _history(vault_dir, ("How much do I need to pay for electricity?", "Total due: ₹1,200"),
             ("what about grocery?", "Total due: ₹2,500"))
    resolved = cc.for_chat(vault_dir, "what about grocery?", regenerate=True)
    assert resolved.text == "How much do I need to pay for grocery?"


def test_a_clarification_asked_back_is_answered_with_its_question(vault_dir):
    _history(vault_dir, ("what is the difference between rent and groceries",
                         "Which amount do you mean by “rent”? I found:\n- Rent: ₹10,000\nPlease name the one to compare."))
    assert cc.for_chat(vault_dir, "the August one").kind == "reply"


def test_an_unreadable_history_never_stops_an_answer(vault_dir, monkeypatch):
    monkeypatch.setattr(chat_history, "load", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    assert cc.for_chat(vault_dir, "what about grocery?") == cc.Resolution("what about grocery?")


# --------------------------------------------------------------------------- #
# in the real chat: retrieved and worked out again, every time
# --------------------------------------------------------------------------- #

def _ask(client, question, **extra):
    return client.post("/api/chat", json={"question": question, **extra}).get_json()


@pytest.fixture()
def chat(client, no_llm):
    user = register(client, "followup")
    docs = {"bills": add_document(user, "Monthly_Bills.pdf", BILLS, "Other"),
            "policy": add_document(user, "Star_Health_Policy.pdf", POLICY, "Insurance")}
    return {"client": client, "user": user, **{k: v["document_id"] for k, v in docs.items()}}


def test_a_follow_up_calculation_is_worked_out_again_from_the_documents(chat):
    first = _ask(chat["client"], "How much is pending for groceries?")
    assert "Total due: ₹2,500" in first["answer"] and "follow_up" not in (first["pipeline"] or {})
    second = _ask(chat["client"], "what about electricity?")
    assert "Total due: ₹1,200" in second["answer"] and "2,500" not in second["answer"]
    assert second["pipeline"]["follow_up"] == "How much is pending for electricity?"
    assert second["pipeline"]["follow_up_kind"] == "slot"
    assert second["pipeline"]["answered_by"] == rag._ANSWERED_BY["calculation"]


def test_the_history_keeps_what_the_user_typed(chat):
    _ask(chat["client"], "How much is pending for groceries?")
    _ask(chat["client"], "what about electricity?")
    questions = [m["text"] for m in chat_history.load(chat["user"]) if m["role"] == "user"]
    assert questions == ["How much is pending for groceries?", "what about electricity?"]


def test_switching_topic_answers_the_new_question_alone(chat):
    _ask(chat["client"], "How much is pending for groceries?")
    data = _ask(chat["client"], "What is the policy number?")
    assert "P/171111/01/2026/004512" in data["answer"] and "follow_up" not in (data["pipeline"] or {})
    assert "2,500" not in data["answer"]


def test_a_follow_up_about_a_document_locked_since_is_not_answered_from_it(chat):
    _ask(chat["client"], "What is the policy number?")
    document_manager.make_private(chat["user"], chat["policy"], "1234")
    data = _ask(chat["client"], "what about the sum insured?")
    assert "5,00,000" not in data["answer"] and "P/171111" not in data["answer"]


def test_another_users_follow_up_never_sees_this_chat(chat):
    _ask(chat["client"], "How much is pending for groceries?")
    chat["client"].get("/logout")
    other = register(chat["client"], "stranger")
    add_document(other, "Other_Bills.pdf", BILLS.replace("Electricity", "Water"), "Other")
    data = _ask(chat["client"], "what about electricity?")
    assert "follow_up" not in (data["pipeline"] or {})
    assert "1,200" not in data["answer"]


def test_the_cache_never_answers_a_follow_up_with_another_topics_answer(chat, monkeypatch):
    monkeypatch.setattr(config, "ANSWER_CACHE_ENABLED", True)
    _ask(chat["client"], "How much is pending for groceries?")
    assert "Total due: ₹1,200" in _ask(chat["client"], "what about electricity?")["answer"]
    _ask(chat["client"], "How much have I paid for internet?")
    again = _ask(chat["client"], "what about electricity?")       # same words, a different question now
    assert again["pipeline"]["follow_up"] == "How much have I paid for electricity?"
    assert "Total due: ₹1,200" not in again["answer"]


UTILITY_BILL = """ACME POWER DISTRIBUTION CO. LTD.
ELECTRICITY BILL
Bill Number ACME-2026-10-0048213 Bill Date 10-Oct-2026
Due Date 25-Oct-2026
Energy Charges: 1 - 100 units 100 3.50 350.00
Previous Balance / Arrears 0.00
Total Current Bill 2,176.72
NET AMOUNT PAYABLE 2,177.00
Amount Due by 25-Oct-2026 Rs. 2,177.00 Amount After Due Date Rs. 2,227.00
Last Payment Received Rs. 1,284.00 on 18-Sep-2026 Late Payment Fee Rs. 50.00"""


def test_the_reported_chat_explain_more_then_next_month(client, no_llm):
    """The chat a user exported: after "explain more" every answer was "I couldn't find
    any amounts for “explain”" — the word had been added to the question and then
    carried into every follow-up after it."""
    user = register(client, "billpayer")
    bill = add_document(user, "sample_electricity_bill.pdf", UTILITY_BILL, "Utility")["document_id"]
    ask = lambda q: client.post(f"/api/shared/{bill}/chat", json={"question": q}).get_json()

    assert "Total due: ₹2,177" in ask("How much do I need to pay?")["answer"]
    for again in ("explain more", "explain in detail"):
        data = ask(again)
        assert "explain" not in data["answer"].lower() and "Total due: ₹2,177" in data["answer"], data["answer"]
        assert data["pipeline"]["follow_up"] == "How much do I need to pay — in detail?"
    for _ in range(2):                                   # asked twice in the exported chat
        data = ask("what about next month?")
        assert "explain" not in data["answer"].lower(), data["answer"]
        assert data["pipeline"]["follow_up"] == "How much do I need to pay for next month?"
    assert "NET AMOUNT PAYABLE" in ask("What is the net amount payable?")["answer"]


def test_nothing_due_in_the_month_asked_says_what_is_due_and_when():
    from datetime import date
    from modules import calculate
    from modules import text_processing as tp
    page = tp.clean_pages([{"page_number": 1, "text": UTILITY_BILL, "confidence": 0.99}])[0]["clean_text"]
    chunks = [{"text": page, "filename": "sample_electricity_bill.pdf", "category": "Utility", "page_number": 1,
               "chunk_id": 0, "document_id": "d1"}]
    answer = calculate.calculate("How much do I need to pay for next month?", chunks, today=date(2026, 10, 16)).answer
    assert answer.startswith("Nothing is due in sample_electricity_bill.pdf")
    assert "Only amounts dated in November are counted. Not in November: Sample electricity bill Rs. 2,177.00 " \
           "(25-Oct-2026)." in answer


def test_a_documents_own_chat_follows_up_on_its_own_history(chat):
    client = chat["client"]
    first = client.post(f"/api/shared/{chat['bills']}/chat", json={"question": "How much is pending for groceries?"})
    assert "Total due: ₹2,500" in first.get_json()["answer"]
    second = client.post(f"/api/shared/{chat['bills']}/chat", json={"question": "what about electricity?"}).get_json()
    assert "Total due: ₹1,200" in second["answer"]
    # the main chat never had that conversation
    assert "follow_up" not in (_ask(client, "what about electricity?")["pipeline"] or {})


# --------------------------------------------------------------------------- #
# "in tabular format", "the second one"
# --------------------------------------------------------------------------- #

DIFFERENCE = "What is the difference between the purpose of NGAP and the purpose of GAEP?"
FOCUS_ANSWER = ("The four key focus areas are:\n1. **Workforce Monitoring & Forecasting** - Using data.\n"
                "2. **Education & Training** - Aligning education.\n3. Capacity Building: Providing expertise.\n"
                "4. Outreach & Knowledge Sharing - Promoting careers.")


@pytest.mark.parametrize("question, layout", [
    ("give me diffrence in proper tabular format", "in tabular format"),     # the exported chat, typo and all
    ("show it as a table", "in tabular format"), ("in tabular form please", "in tabular format"),
    ("make a table", "in tabular format"), ("in bullet points please", "as bullet points"),
    ("in short", "in short"), ("briefly", "in short")])
def test_a_layout_request_asks_the_previous_question_again_that_way(question, layout):
    resolved = cc.resolve(question, DIFFERENCE)
    assert (resolved.kind, resolved.text) == ("more", DIFFERENCE[:-1] + f" — {layout}?")


@pytest.mark.parametrize("question", ["what is the fee table?", "make a table of the OJT conclusions",
                                      "show the rate table for 2026"])
def test_a_question_about_a_table_is_not_a_layout_request(question):
    assert cc.resolve(question, DIFFERENCE) == cc.Resolution(question)


@pytest.mark.parametrize("question, item", [
    ("Explain the second one in more detail.", "Education & Training"),
    ("tell me about the first one", "Workforce Monitoring & Forecasting"),
    ("what about point 3?", "Capacity Building"), ("explain the last one", "Outreach & Knowledge Sharing")])
def test_the_nth_item_of_the_last_answer(question, item):
    resolved = cc.resolve(question, "What are the NGAP programme's four key focus areas?", last_answer=FOCUS_ANSWER)
    assert resolved.kind == "item" and f"“{item}”" in resolved.text and "NGAP" in resolved.text


def test_an_item_number_the_answer_does_not_have_is_left_alone():
    assert cc.resolve("explain the ninth one", "the four areas?", last_answer=FOCUS_ANSWER).kind != "item"


def test_an_answer_from_a_password_protected_document_is_never_read(vault_dir):
    chat_history.append(vault_dir, Message("user", "What are the four key focus areas?"),
                        Message("assistant", FOCUS_ANSWER, locked_by=["secret_doc"]))
    assert cc.for_chat(vault_dir, "Explain the second one in more detail.").kind != "item"
    chat_history.append(vault_dir, Message("user", "What are the four key focus areas?"),
                        Message("assistant", FOCUS_ANSWER))
    assert cc.for_chat(vault_dir, "Explain the second one in more detail.").kind == "item"

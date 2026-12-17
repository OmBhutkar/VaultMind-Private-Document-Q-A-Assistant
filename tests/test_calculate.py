"""
Document calculations in plain chat (modules/calculate): "How much total money is
due?", "Add all pending bills" — every amount read from the documents, its status
worked out, added up in code (never by the LLM), checked, with a short breakdown.
"""

from __future__ import annotations

from datetime import date

import pytest

from modules import calculate, document_manager, rag
from modules import query_processing as qp
from modules import text_processing as tp
from modules.extractive import NOT_FOUND_MESSAGE
from tests.helpers import add_document, register

TODAY = date(2026, 10, 8)

BILLS = """MONTHLY BILLS - OCTOBER 2026
Bill          Amount     Status     Due Date
Electricity   ₹1,200     Pending    15-Oct-2026
Grocery       ₹2,500     Pending    20-Oct-2026
Internet      ₹800       Paid       05-Oct-2026
Total pending: ₹3,700"""

ELECTRICITY = """MAHAVITARAN ELECTRICITY BILL
Consumer No: 1100
Energy Charges: Rs. 1,050.00
Fixed Charges: Rs. 100.00
Electricity Duty: Rs. 50.00
Total Amount Payable: Rs. 1,200.00
Due Date: 15-Oct-2026"""

POLICY = """STAR HEALTH AND ALLIED INSURANCE CO. LTD.
Policy Number: P/171111/01/2026/004512
Sum Insured: Rs. 5,00,000
Annual Premium: Rs. 18,450 (due on or before 09-Feb-2027 for renewal)"""

INVOICE = """DMART - TAX INVOICE
Toor Dal 1kg      ₹165.00
Basmati Rice 5kg  ₹540.00
Sunflower Oil 1L  ₹160.50
MRP Total: ₹950.00
Discount: ₹84.50
Total: ₹865.50
Paid via UPI"""


def _chunks(text: str, filename: str = "Monthly_Bills.pdf", document_id: str = "d1", page: int = 1) -> list[dict]:
    """A document as the vector store holds it: its cleaned text, in one chunk."""
    pages = tp.clean_pages([{"page_number": page, "text": text, "confidence": 0.99}])
    return [{"text": pages[0]["clean_text"], "filename": filename, "category": "Other", "page_number": page,
             "chunk_id": 0, "document_id": document_id}]


def _answer(question: str, *documents: list[dict], today: date = TODAY) -> str:
    return calculate.calculate(question, [c for d in documents for c in d], today=today).answer


# --------------------------------------------------------------------------- #
# asked in plain words
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("question", [
    "How much total money is due?", "Add all pending bills.", "How much do I need to pay?",
    "What is the total outstanding amount?", "how much have I spent on groceries", "how much did I pay for internet",
    "sum of all bills", "add up my expenses", "what do I owe", "how much money is overdue", "add up all the items",
    "कुल कितना बकाया है",
])
def test_calculation_requests_are_recognised(question):
    assert qp.wants_calculation(question)


@pytest.mark.parametrize("question", [
    "what is the total amount", "how much is my premium", "what is the total premium", "how much time is left",
    "how much does it cost", "when is the bill due", "how many bills do I have", "what is the sum insured",
    "what is the total amount payable",
    "make a date-wise plan", "how much is my electricity bill", "how much is the electricity bill amount?",
])
def test_one_stated_value_is_not_a_calculation(question):
    assert not qp.wants_calculation(question)


# --------------------------------------------------------------------------- #
# the sum
# --------------------------------------------------------------------------- #

def test_only_the_pending_bills_are_added_and_the_paid_one_is_named():
    assert _answer("How much total money is due?", _chunks(BILLS)) == (
        "From Monthly_Bills.pdf:\n"
        "- Electricity: ₹1,200 (due 15-Oct-2026)\n"
        "- Grocery: ₹2,500 (due 20-Oct-2026)\n"
        "Total due: ₹3,700\n\n"
        "✓ Same as the document's own total (Total pending: ₹3,700).\n"
        "Not counted: Internet ₹800 — paid.")


def test_the_documents_own_total_is_never_counted_as_one_more_bill():
    answer = _answer("Add all pending bills.", _chunks(BILLS))
    assert "Total due: ₹3,700" in answer and "7,400" not in answer


def test_a_bills_charges_are_not_counted_on_top_of_its_payable_total():
    answer = _answer("How much do I need to pay?", _chunks(ELECTRICITY, "electricity_bill.pdf"))
    assert "Total due: ₹1,200" in answer and "2,400" not in answer
    assert "✓ Same as the document's own total (Total Amount Payable: Rs. 1,200.00)." in answer


def test_the_same_bill_in_two_documents_is_counted_once():
    answer = _answer("How much do I need to pay?", _chunks(BILLS), _chunks(ELECTRICITY, "electricity_bill.pdf", "d2"))
    assert "Total due: ₹3,700" in answer
    assert "Counted once: ₹1,200 is in both Monthly_Bills.pdf and electricity_bill.pdf — the same bill." in answer


def test_a_line_repeated_by_overlapping_chunks_is_counted_once():
    doubled = _chunks(BILLS) + [dict(_chunks(BILLS)[0], chunk_id=1)]
    assert "Total due: ₹3,700" in _answer("How much is due?", doubled)


def test_sum_insured_is_not_money_owed_and_a_premium_due_later_is():
    answer = _answer("How much do I need to pay?", _chunks(POLICY, "Star_Health_Policy.pdf"))
    assert "Annual Premium: Rs. 18,450 (due 09-Feb-2027)" in answer and "Total due: ₹18,450" in answer
    assert "5,00,000" not in answer


def test_a_pending_bill_past_its_due_date_is_overdue():
    answer = _answer("how much is overdue?", _chunks(BILLS), today=date(2026, 10, 18))
    assert "- Electricity: ₹1,200 (overdue since 15-Oct-2026)" in answer and "Total overdue: ₹1,200" in answer
    assert "Grocery" not in answer.split("Total overdue")[0]


def test_nothing_overdue_says_what_is_still_to_pay():
    answer = _answer("how much is overdue?", _chunks(BILLS))
    assert answer.startswith("Nothing is overdue in Monthly_Bills.pdf.\nStill to pay, not overdue yet:")
    assert "- Grocery: ₹2,500 (due 20-Oct-2026)" in answer


def test_what_was_paid():
    answer = _answer("how much have I paid?", _chunks(BILLS))
    assert "Total paid: ₹800" in answer and "Not counted: Electricity ₹1,200 — pending; Grocery ₹2,500 — pending." in answer


def test_an_amount_with_no_status_is_never_assumed_to_be_due():
    plain = "HOUSEHOLD\nMilk ₹600 pending\nNewspaper ₹300 pending\nGym fee ₹1,500"
    answer = _answer("how much is due?", _chunks(plain, "household.pdf"))
    assert "Total due: ₹900" in answer
    assert "Not counted, because the document doesn't say whether they're paid: Gym fee ₹1,500." in answer


def test_rupees_and_dollars_are_never_added_together():
    mixed = "SUBSCRIPTIONS\nNetflix ₹649 pending\nGitHub $10 pending\nSpotify ₹119 pending"
    assert "Total due: ₹768 and $10" in _answer("how much is due?", _chunks(mixed, "subs.pdf"))


def test_paise_add_up_exactly_and_lakhs_are_grouped_the_indian_way():
    small = "CANTEEN\nTea ₹0.10 pending\nBiscuit ₹0.20 pending"
    assert "Total due: ₹0.30" in _answer("how much is due?", _chunks(small, "canteen.pdf"))
    big = "LOANS\nHome loan EMI ₹5,00,000 pending\nCar loan EMI ₹1,50,000 pending"
    assert "Total due: ₹6,50,000" in _answer("how much is due?", _chunks(big, "loans.pdf"))


def test_a_document_total_that_disagrees_with_its_items_is_pointed_out():
    wrong = BILLS.replace("Total pending: ₹3,700", "Total pending: ₹3,900")
    answer = _answer("how much is due?", _chunks(wrong))
    assert "Total due: ₹3,700" in answer
    assert ("Note: the document's own total (Total pending: ₹3,900) differs from what its items add up to "
            "(₹3,700) — worth checking.") in answer


def test_what_the_question_is_about_narrows_it_down():
    documents = (_chunks(BILLS), _chunks(POLICY, "Star_Health_Policy.pdf", "d3"))
    assert "Total due: ₹18,450" in _answer("how much do I have to pay for insurance", *documents)
    assert "Total due: ₹2,500" in _answer("how much is pending for groceries", *documents)
    assert _answer("how much do I need to pay for the car loan", *documents) == \
        "I couldn't find any amounts for “car loan” in your documents."


def test_an_invoices_items_are_listed_when_they_add_up_to_its_total():
    answer = _answer("add up all the items", _chunks(INVOICE, "dmart_invoice.pdf"))
    assert "- Toor Dal 1kg: ₹165.00 (paid)" in answer and "Total: ₹865.50" in answer
    assert "✓ Same as the document's own total (Total: ₹865.50)." in answer
    assert "950" not in answer and "84.50" not in answer           # MRP and discount are not bills


def test_no_amounts_at_all_is_not_found():
    assert calculate.calculate("how much is due?", _chunks("PASSPORT\nName: Anita Desai", "passport.pdf")).found is False


# --------------------------------------------------------------------------- #
# in the chat
# --------------------------------------------------------------------------- #

def _ask(client, question):
    return client.post("/api/chat", json={"question": question}).get_json()


def _ask_document(client, document_id, question):
    return client.post(f"/api/shared/{document_id}/chat", json={"question": question}).get_json()


@pytest.fixture()
def vault(client, no_llm):
    user = register(client, "payer")
    docs = {"bills": add_document(user, "Monthly_Bills.pdf", BILLS, "Other"),
            "power": add_document(user, "electricity_bill.pdf", ELECTRICITY, "Other"),
            "policy": add_document(user, "Star_Health_Policy.pdf", POLICY, "Insurance")}
    return {"client": client, "user": user, **{k: v["document_id"] for k, v in docs.items()}}


def test_a_documents_own_chat_adds_it_up_without_any_button(vault):
    data = _ask_document(vault["client"], vault["bills"], "How much total money is due?")
    assert data["pipeline"]["answered_by"] == rag._ANSWERED_BY["calculation"]
    assert "• Electricity: ₹1,200 (due 15-Oct-2026)\n• Grocery: ₹2,500 (due 20-Oct-2026)" in data["answer"]
    assert "Total due: ₹3,700" in data["answer"] and data["sources"][0]["filename"] == "Monthly_Bills.pdf"


def test_the_main_chat_adds_up_every_document_counting_each_bill_once(vault):
    answer = _ask(vault["client"], "How much do I need to pay?")["answer"]
    assert "Total due: ₹22,150" in answer           # 1,200 + 2,500 + 18,450 — the electricity bill once
    assert "Counted once:" in answer


def test_a_locked_document_is_left_out_and_the_answer_says_so(vault):
    document_manager.make_private(vault["user"], vault["policy"], "1234")
    answer = _ask(vault["client"], "How much do I need to pay?")["answer"]
    assert "Total due: ₹3,700" in answer and "18,450" not in answer
    assert "Not included: 1 of your documents is password-protected" in answer


def test_a_single_stated_total_is_still_the_documents_own_field(vault):
    data = _ask_document(vault["client"], vault["power"], "what is the total amount payable")
    assert "1,200.00" in data["answer"] and data["pipeline"]["answered_by"] != rag._ANSWERED_BY["calculation"]


def test_nothing_with_money_in_it_is_not_found(client, no_llm):
    user = register(client, "nomoney")
    passport = add_document(user, "passport.pdf", "PASSPORT\nName: Anita Desai\nPassport No: Z1234567", "Identity")
    assert _ask_document(client, passport["document_id"], "how much is due?")["answer"] == NOT_FOUND_MESSAGE

"""
Values that depend on a condition (modules/conditions) — for any kind of document: the
same plain-English grammar reads a bill's payment tiers, a fee notice's late fine, a rent
agreement's periods, a tariff's slabs, a refund policy and an EMI schedule. All the
arithmetic is done in code.
"""

from __future__ import annotations

from datetime import date

import pytest

from modules import conditions as cd
from modules import text_processing as tp
from tests.helpers import add_document, register

DOCS = {
    # the MSEDCL bill exactly as the app's OCR stored it (two fields share one line)
    "bill": """Consumer No: 0123456789012 Old Consumer No:; Bill Period: 12-DEC-16 to 12-JAN-2017
Name: | GOD | Rs. Ps.
Address: | A - 0001, HEAVEN | Due Date: | 10-JAN-2017 | 1735.00
If Paid by this Date: 09-JAN-2017: 1725.00
If Paid After this Date: 10-JAN-2017: 1745.00
*The above amount is being rounded up
Fixed Charges: 53.50
Energy Charges | 1381.35
Sequence: Phase; Electricity Duty: 146.22
Rounded Bill: 1735.00""",
    "school": """ST. MARY'S SCHOOL - FEE NOTICE 2026-27
Tuition fee: Rs. 25,000
Last date for payment: 30-Jun-2026
Late fine: Rs. 50 per day after 30-Jun-2026""",
    "rent": """RENT AGREEMENT
Monthly rent: Rs. 15,000 from 01-Apr-2026 to 31-Mar-2027
Monthly rent: Rs. 15,750 from 01-Apr-2027 to 31-Mar-2028""",
    "tariff": """ELECTRICITY TARIFF (LT Residential)
Units          Rate per unit
0-100 units    Rs. 3.46
101-300 units  Rs. 7.43
Above 300 units  Rs. 10.32""",
    "refunds": """CANCELLATION POLICY
More than 48 hours before departure: 75% refund
24 to 48 hours before departure: 50% refund
Less than 24 hours before departure: No refund
Ticket fare: Rs. 2,000""",
    "loan": """HOME LOAN SANCTION LETTER
EMI: Rs. 12,500 per month for 24 months
Processing fee: Rs. 2,000""",
    "insurance": """STAR HEALTH INSURANCE
Annual Premium: Rs. 18,450
Premium due date: 09-Feb-2027
Grace period: within 30 days of the due date""",
}


def _chunks(name):
    pages = [{"page_number": 1, "text": DOCS[name], "confidence": 0.99}]
    tp.clean_pages(pages)        # the text exactly as the app stores it
    return [{"text": pages[0]["clean_text"], "filename": f"{name}.pdf", "category": "Other", "page_number": 1,
             "chunk_id": 0, "document_id": name}]


def _answer(name, question):
    found = cd.answer(question, _chunks(name), today=date(2026, 10, 12))
    return found.answer if found else None


@pytest.mark.parametrize("name, question, expected", [
    # a bill's payment tiers: "paid by" includes the day, "after" doesn't, the due date in between
    ("bill", "If I pay my electricity bill on 10 January 2017, how much do I have to pay?", "is 1735.00"),
    ("bill", "At 10 jan 17 how much bill will pay", "is 1735.00"),
    ("bill", "how much if I pay on 9 jan 2017", "is 1725.00"),
    ("bill", "if I pay on 11-01-2017 how much", "is 1745.00"),
    ("bill", "what if I pay late?", "is 1745.00"),
    ("bill", "how much will I save if I pay on 8 January 2017?", "you save 10.00"),
    # a fee with a per-day fine after its last date
    ("school", "if I pay the fee on 5 July 2026 how much do I pay?", "is Rs. 25,250"),
    ("school", "how much if I pay on 28 June 2026?", "is Rs. 25,000"),
    ("school", "what if I pay 10 days late?", "is Rs. 25,500"),
    # amounts by period
    ("rent", "what is the rent in June 2027?", "is Rs. 15,750"),
    ("rent", "how much rent on 15 May 2026?", "is Rs. 15,000"),
    # per-unit slabs, charged slab by slab — or just the rate when that is asked
    ("tariff", "how much will 150 units cost?", "Rs. 717.50"),
    ("tariff", "how much for 350 units?", "Rs. 2,348.00"),
    ("tariff", "what is the rate for 250 units?", "Rs. 7.43"),
    # a percentage of the document's base amount
    ("refunds", "if I cancel 30 hours before departure how much refund will I get?", "50% — Rs. 1,000"),
    ("refunds", "refund if I cancel 72 hours before?", "75% — Rs. 1,500"),
    ("refunds", "what refund if I cancel 5 hours before", "No refund"),
    # a rate for a count
    ("loan", "how much will I pay in total for the EMI?", "Rs. 3,00,000"),
    # a window counted from another date ("within 30 days of the due date")
    ("insurance", "if I pay the premium on 5 March 2027 how much?", "is Rs. 18,450"),
])
def test_one_grammar_for_every_kind_of_document(name, question, expected):
    found = _answer(name, question)
    assert found and expected in found, found


def test_the_arithmetic_is_shown_from_the_documents_own_numbers():
    assert "Worked out: Rs. 25,000 (Tuition fee) + 5 days × Rs. 50 = Rs. 25,250" in \
        _answer("school", "if I pay the fee on 5 July 2026 how much?")
    assert "Worked out: 100 × Rs. 3.46 + 50 × Rs. 7.43 = Rs. 717.50" in _answer("tariff", "how much will 150 units cost?")


def test_the_conditions_read_are_listed_and_the_one_used_is_marked():
    lines = _answer("bill", "If I pay on 10 January 2017, how much?").splitlines()
    assert "- Due Date: 10-JAN-2017 1735.00  ← applies" in lines
    assert "- If Paid by this Date: 09-JAN-2017: 1725.00" in lines
    assert "- If Paid After this Date: 10-JAN-2017: 1745.00" in lines


def test_a_case_the_document_does_not_cover_is_said_and_nothing_is_invented():
    late = _answer("insurance", "how much if I pay on 20 March 2027?")
    assert "the document states no amount" in late and "11-Mar-2027" in late
    assert "doesn't say what applies after that" in late


def test_a_question_about_something_else_is_left_to_the_other_answers():
    assert _answer("rent", "how much is the medicine on 5 May 2026?") is None
    no_conditions = [{"text": "PRESCRIPTION\nTab. Pan-D 40 mg 1-0-0", "filename": "rx.pdf", "category": "Medical",
                      "page_number": 1, "chunk_id": 0, "document_id": "rx"}]
    assert cd.answer("how much if I pay on 10 Jan 2017?", no_conditions) is None


@pytest.mark.parametrize("question, asks", [
    ("If I pay my electricity bill on 10 January 2017, how much do I have to pay?", True),
    ("At 10 jan 17 how much bill will pay", True),
    ("how much will 150 units cost?", True),
    ("what is the rent in June 2027?", True),
    ("what if I pay late?", True),
    ("when is my bill due?", False),
    ("what is my policy number?", False),
])
def test_questions_with_a_case_to_resolve_are_recognised(question, asks):
    assert cd.asks(question) is asks


def test_in_the_main_chat_among_other_documents(client, no_llm):
    user = register(client, "conditions")
    add_document(user, "View-MSEDCL-Bill-Maharashtra-1280x720.jpg", DOCS["bill"], "Other")
    add_document(user, "rent_agreement.pdf", DOCS["rent"], "Property")
    add_document(user, "fee_notice.pdf", DOCS["school"], "Education")
    for question, expected, source in [
            ("If I pay my electricity bill on 10 January 2017, how much do I have to pay?", "1735.00",
             "View-MSEDCL-Bill-Maharashtra-1280x720.jpg"),
            ("what is the rent in June 2027?", "Rs. 15,750", "rent_agreement.pdf"),
            ("if I pay the school fee on 5 July 2026 how much?", "Rs. 25,250", "fee_notice.pdf")]:
        data = client.post("/api/chat", json={"question": question}).get_json()
        assert expected in data["answer"], (question, data["answer"])
        assert data["sources"][0]["filename"] == source

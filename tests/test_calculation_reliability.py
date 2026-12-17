"""
Calculations beyond a plain total, and the guards that keep every calculation honest
(modules/calculate.operation, grounding.unsupported_amounts): split, highest / lowest,
average, percentage, difference and grouped totals worked out in code; amounts OCR may
have misread, cancelled records, partial payments, taxes, quantities and date ranges
handled without guessing; and an LLM answer that states an amount the documents don't
write (a sum it added up itself) is not shown. Expected values are worked out in the
tests themselves, independently of the code under test.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from answer_cache import keys
from modules import calculate, grounding, rag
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
BILL_AMOUNTS = {"Electricity": Decimal(1200), "Grocery": Decimal(2500), "Internet": Decimal(800)}

PARTIAL = """SHARMA FURNITURE - INVOICE
Invoice No: SF/118
Total Amount: ₹10,000
Amount Paid: ₹4,000
Due Date: 30-Oct-2026"""

STATED = """SCHOOL FEES RECEIPT
Total Fees: ₹20,000
Amount Paid: ₹15,000
Balance Due: ₹5,000"""

EXPENSES = """EXPENSES 2026
Rent ₹10,000 paid 01-Aug-2026
Rent ₹10,000 paid 01-Sep-2026
Groceries ₹3,000 paid 12-Sep-2026
Rent ₹12,000 paid 01-Oct-2026"""


def _chunks(text: str, filename: str = "Monthly_Bills.pdf", document_id: str = "d1", page: int = 1,
            category: str = "Other") -> list[dict]:
    pages = tp.clean_pages([{"page_number": page, "text": text, "confidence": 0.99}])
    return [{"text": pages[0]["clean_text"], "filename": filename, "category": category, "page_number": page,
             "chunk_id": 0, "document_id": document_id}]


def _answer(question: str, *documents: list[dict], today: date = TODAY) -> str:
    return calculate.calculate(question, [c for d in documents for c in d], today=today).answer


# --------------------------------------------------------------------------- #
# which questions are which
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("question, op", [
    ("How much have I paid, and how much is still pending?", "split"),
    ("What is the highest bill amount?", "max"),
    ("Which is the cheapest bill?", "min"),
    ("What is the average monthly expense?", "average"),
    ("What percentage of the premium has been paid?", "percent"),
    ("What is the difference between the billed amount and the paid amount?", "difference"),
    ("Calculate the remaining balance after partial payments", "difference"),
    ("Compare the amounts in two documents", "difference"),
    ("Total expenses by month", "group"),
    ("How much is due?", "sum"),
    ("What is the sum of all unpaid invoices?", "sum"),
])
def test_the_operation_a_question_asks_for(question, op):
    assert calculate.operation(question) == op


@pytest.mark.parametrize("question", [
    "What is the highest bill amount?", "what is the lowest pending bill", "average monthly expense",
    "What is the difference between the billed amount and the paid amount?", "compare the bill amounts",
    "What percentage of the premium has been paid?", "what is the remaining balance",
    "month-wise total of expenses", "total spent by category",
])
def test_arithmetic_requests_are_recognised(question):
    assert qp.wants_arithmetic(question)


@pytest.mark.parametrize("question", [
    "what is the maximum cover amount", "what is the minimum balance", "what is the sum insured",
    "how much is my premium", "what is the total amount payable", "when is the bill due",
    "how many bills do I have", "what is the policy number",
])
def test_one_stated_value_is_not_arithmetic(question):
    assert not qp.wants_arithmetic(question)


# --------------------------------------------------------------------------- #
# split, highest / lowest, average, percentage
# --------------------------------------------------------------------------- #

def test_paid_and_still_to_pay_are_listed_and_add_up_to_everything():
    answer = _answer("How much have I paid, and how much is still pending?", _chunks(BILLS))
    paid, due = BILL_AMOUNTS["Internet"], BILL_AMOUNTS["Electricity"] + BILL_AMOUNTS["Grocery"]
    assert paid == 800 and due == 3700 and paid + due == sum(BILL_AMOUNTS.values())
    assert "Paid: ₹800\n- Internet: ₹800" in answer
    assert "Still to pay: ₹3,700\n- Electricity: ₹1,200 (due 15-Oct-2026)\n- Grocery: ₹2,500" in answer
    assert "Altogether: ₹4,500 = ₹800 paid + ₹3,700 still to pay" in answer


def test_the_highest_and_lowest_bill():
    assert max(BILL_AMOUNTS.values()) == 2500 and min(BILL_AMOUNTS.values()) == 800
    assert _answer("What is the highest bill amount?", _chunks(BILLS)).startswith(
        "Highest: Grocery ₹2,500 (pending, due 20-Oct-2026)\nCompared 3 amounts from Monthly_Bills.pdf:")
    assert _answer("What is the lowest bill?", _chunks(BILLS)).startswith("Lowest: Internet ₹800 (paid)")
    # "pending" narrows what is compared: the paid internet bill is not the lowest pending one
    assert _answer("What is the lowest pending bill?", _chunks(BILLS)).startswith("Lowest: Electricity ₹1,200")


def test_equal_highest_amounts_are_both_named():
    tied = "BILLS\nWater ₹500 pending\nGas ₹500 pending\nPhone ₹300 pending"
    assert "Highest: Water ₹500; Gas ₹500 (2 the same)" in _answer("which bill is the highest?", _chunks(tied, "t.pdf"))


def test_the_average_bill_shows_its_count():
    expected = sum(BILL_AMOUNTS.values()) / len(BILL_AMOUNTS)
    assert expected == 1500
    answer = _answer("What is the average bill?", _chunks(BILLS))
    assert "Average: ₹1,500" in answer and "Calculation: ₹4,500 ÷ 3 amounts = ₹1,500" in answer


def test_a_monthly_average_counts_each_month_once_and_keeps_two_equal_rents():
    # August's and September's rent are the same amount with the same name: still two records
    per_month = {"Aug 2026": Decimal(10000), "Sep 2026": Decimal(10000 + 3000), "Oct 2026": Decimal(12000)}
    total = sum(per_month.values())
    expected = (total / len(per_month)).quantize(Decimal("0.01"))
    assert total == 35000 and expected == Decimal("11666.67")
    answer = _answer("What is my average monthly expense?", _chunks(EXPENSES, "expenses.pdf"))
    assert "Average spent per month: ₹11,666.67 (rounded)" in answer
    assert "- Aug 2026: ₹10,000\n- Sep 2026: ₹13,000\n- Oct 2026: ₹12,000" in answer
    assert "Calculation: ₹35,000 ÷ 3 months = ₹11,666.67" in answer


def test_an_average_is_rounded_half_up_to_paise():
    # (0.10 + 0.15) / 2 = 0.125: half up gives 0.13 (banker's rounding would give 0.12)
    tea = "CANTEEN\nTea ₹0.10 pending\nBiscuit ₹0.15 pending"
    answer = _answer("what is the average bill", _chunks(tea, "canteen.pdf"))
    assert "Average: ₹0.13 (rounded)" in answer and "Calculation: ₹0.25 ÷ 2 amounts = ₹0.13" in answer


def test_the_share_of_bills_paid():
    share = (BILL_AMOUNTS["Internet"] / sum(BILL_AMOUNTS.values()) * 100).quantize(Decimal("0.01"))
    assert share == Decimal("17.78")
    answer = _answer("What percentage of my bills has been paid?", _chunks(BILLS))
    assert answer.startswith("Paid: 17.78% of the amount billed\n"
                             "Calculation: ₹800 paid ÷ ₹4,500 billed × 100 = 17.78%")


def test_the_share_of_a_part_paid_invoice():
    assert _answer("What percentage of the invoice has been paid?", _chunks(PARTIAL, "sharma_invoice.pdf")).startswith(
        "Paid: 40% of the amount billed\nCalculation: ₹4,000 paid ÷ ₹10,000 billed × 100 = 40%")
    assert "Still to pay: 60%" in _answer("what percentage is still pending?", _chunks(PARTIAL, "sharma_invoice.pdf"))


def test_no_percentage_without_both_billed_and_paid():
    unknown = "NOTES\nGym fee ₹1,500\nLocker ₹200"
    answer = _answer("what percentage has been paid?", _chunks(unknown, "gym.pdf"))
    assert answer.startswith("I can't work out a percentage") and "%" not in answer.split("\n")[0][-5:]


# --------------------------------------------------------------------------- #
# differences and balances
# --------------------------------------------------------------------------- #

def test_the_difference_between_two_named_bills():
    assert BILL_AMOUNTS["Grocery"] - BILL_AMOUNTS["Electricity"] == 1300
    answer = _answer("What is the difference between the electricity bill and the grocery bill?", _chunks(BILLS))
    assert answer.startswith("Difference: ₹1,300 (Grocery ₹2,500 is more than Electricity ₹1,200)\n"
                             "Calculation: ₹2,500 − ₹1,200 = ₹1,300")


def test_billed_minus_paid_on_a_part_paid_invoice():
    answer = _answer("What is the difference between the billed amount and the paid amount?",
                     _chunks(PARTIAL, "sharma_invoice.pdf"))
    assert answer.startswith("Difference: ₹6,000\nCalculation: ₹10,000 billed − ₹4,000 paid = ₹6,000")


def test_a_part_paid_bill_without_a_balance_is_billed_minus_paid():
    # before: the whole ₹10,000 was "due", the ₹4,000 already paid ignored
    answer = _answer("How much is still pending?", _chunks(PARTIAL, "sharma_invoice.pdf"))
    assert "Total due: ₹6,000" in answer and "10,000" not in answer.split("Total due")[0]
    assert "Worked out: Total Amount ₹10,000 − paid ₹4,000 = ₹6,000 still to pay" in answer


def test_a_stated_balance_is_used_as_written_and_never_subtracted_twice():
    answer = _answer("How much is due?", _chunks(STATED, "school_fees.pdf"))
    assert "Total due: ₹5,000" in answer and "₹0" not in answer and "-₹" not in answer
    assert "✓ Total Fees ₹20,000 − paid ₹15,000 = Balance Due ₹5,000, as the bill says." in answer


def test_a_stated_balance_that_does_not_reconcile_is_pointed_out():
    wrong = STATED.replace("Balance Due: ₹5,000", "Balance Due: ₹6,000")
    answer = _answer("How much is due?", _chunks(wrong, "school_fees.pdf"))
    assert "Total due: ₹6,000" in answer                       # the document's own balance, as written
    assert "= ₹5,000, but the bill says Balance Due ₹6,000 — worth checking." in answer


def test_two_partial_payments_are_both_subtracted():
    two = "CARPENTER BILL\nTotal: ₹9,000\nPayment received on 01-Sep-2026: ₹2,000\n" \
          "Payment received on 15-Sep-2026: ₹3,000"
    assert 9000 - 2000 - 3000 == 4000
    assert "Total due: ₹4,000" in _answer("how much do I still owe?", _chunks(two, "carpenter.pdf"))


def test_payments_covering_the_bill_leave_nothing_due():
    settled = "TAILOR BILL\nTotal: ₹1,500\nAmount Paid: ₹1,500"
    assert _answer("how much is due?", _chunks(settled, "tailor.pdf")).startswith("Nothing is due in tailor.pdf")


def test_two_documents_are_compared_like_with_like():
    answer = _answer("Compare the amounts in two documents", _chunks(BILLS), _chunks(PARTIAL, "sharma_invoice.pdf", "d2"))
    assert answer.startswith("Difference: ₹5,500 (sharma_invoice.pdf is more)\n"
                             "Calculation: ₹10,000 (sharma_invoice.pdf) − ₹4,500 (Monthly_Bills.pdf) = ₹5,500")


def test_an_unclear_comparison_is_asked_back_not_guessed():
    documents = (_chunks(BILLS), _chunks(PARTIAL, "sharma_invoice.pdf", "d2"), _chunks(STATED, "school_fees.pdf", "d3"))
    asked = _answer("compare the amounts", *documents)
    assert asked.startswith("Which two amounts should I compare? I found:")
    # the example is made of this user's own records, never fixed words
    assert "Please name both, for example “the difference between Electricity and Grocery”." in asked
    rent = _answer("compare the amounts", _chunks(EXPENSES, "expenses.pdf"), _chunks(PARTIAL, "inv.pdf", "d2"),
                   _chunks(STATED, "fees.pdf", "d3"))
    assert "electricity" not in rent.lower() and "grocery" not in rent.lower()
    rent = _chunks(EXPENSES, "expenses.pdf", "d4")
    assert _answer("what is the difference between rent and groceries", rent).startswith(
        "Which amount do you mean by “rent”? I found:")


def test_different_currencies_are_never_subtracted():
    mixed = "SUBSCRIPTIONS\nNetflix ₹649 pending\nGitHub $10 pending"
    answer = _answer("what is the difference between netflix and github", _chunks(mixed, "subs.pdf"))
    assert answer.startswith("I can't subtract these") and "no documented conversion rate" in answer


# --------------------------------------------------------------------------- #
# grouped totals, date ranges, exclusions
# --------------------------------------------------------------------------- #

def test_totals_by_month_reconcile_with_the_overall_total():
    answer = _answer("total expenses by month", _chunks(EXPENSES, "expenses.pdf"))
    assert "Total spent by month: ₹35,000" in answer
    assert "- Sep 2026: ₹13,000 — Rent ₹10,000, Groceries ₹3,000" in answer
    assert "✓ The groups add up to the overall total." in answer


def test_totals_by_status_and_by_document():
    by_status = _answer("total bills by status", _chunks(BILLS))
    assert "- pending: ₹3,700" in by_status and "- paid: ₹800" in by_status
    by_document = _answer("total by document", _chunks(BILLS), _chunks(EXPENSES, "expenses.pdf", "d2"))
    assert "- Monthly_Bills.pdf: ₹4,500" in by_document and "- expenses.pdf: ₹35,000" in by_document
    assert "₹39,500" in by_document


def test_a_date_range_uses_the_due_date_and_says_so():
    answer = _answer("How much do I need to pay between 10-Oct-2026 and 18-Oct-2026?", _chunks(BILLS))
    assert "- Electricity: ₹1,200" in answer and "Grocery" not in answer and "Total due: ₹1,200" in answer
    assert "Dates used: each amount's due date, or else the date on its own line — from 10-Oct-2026 to 18-Oct-2026." in answer


@pytest.mark.parametrize("question, total", [
    ("total expenses since 01-Sep-2026", "₹25,000"),        # 10,000 + 3,000 + 12,000 (inclusive)
    ("total expenses after 01-Sep-2026", "₹15,000"),        # 3,000 + 12,000
    ("total expenses before 01-Oct-2026", "₹23,000"),       # 10,000 + 10,000 + 3,000
])
def test_open_date_ranges(question, total):
    assert f"Total spent: {total}" in _answer(question, _chunks(EXPENSES, "expenses.pdf"))


def test_undated_amounts_are_named_when_a_date_range_is_asked():
    mixed = "HOUSEHOLD\nMilk ₹600 paid 02-Oct-2026\nGym fee ₹1,500 paid"
    answer = _answer("total expenses between 01-Oct-2026 and 31-Oct-2026", _chunks(mixed, "household.pdf"))
    assert "Total spent: ₹600" in answer and "Not counted, because they have no date to check: Gym fee ₹1,500." in answer


def test_next_month_is_the_calendar_month_after_today():
    answer = _answer("how much do I need to pay next month?", _chunks(BILLS), today=date(2026, 9, 20))
    assert "Total due: ₹3,700" in answer                     # October's bills, asked in September


def test_what_the_user_excludes_is_left_out_and_said():
    answer = _answer("total of all bills excluding grocery", _chunks(BILLS))
    assert "Total: ₹2,000" in answer and "Left out, as asked: Grocery ₹2,500." in answer
    assert "differs from what its items add up to" not in answer   # its own total covers the grocery bill too


# --------------------------------------------------------------------------- #
# what is never counted on a guess
# --------------------------------------------------------------------------- #

def test_amounts_ocr_may_have_misread_are_not_counted():
    ocr = "HOUSEHOLD\nMilk ₹6O0 pending\nNewspaper ₹300 pending\nCable 12,50 Rs pending\nRent ₹1,2O0 pending"
    answer = _answer("how much is due?", _chunks(ocr, "household.pdf"))
    assert "Total due: ₹300" in answer
    assert "Milk “Milk: ₹6O0 pending” (household.pdf, page 1) — some of its digits are unclear" in answer
    assert "Cable “Cable: 12,50 Rs pending” (household.pdf, page 1) — its digits are grouped unusually" in answer
    assert "Rent “Rent: ₹1,2O0 pending”" in answer
    assert "₹1\n" not in answer and "₹6\n" not in answer       # never read as ₹1 / ₹6


def test_nothing_readable_gives_no_total():
    answer = _answer("how much is due?", _chunks("BILL\nWater ₹4O0 pending\nGas ₹2O0 pending", "w.pdf"))
    assert answer.startswith("I can't give a total, because the amount can't be read reliably")
    assert "Total due" not in answer


def test_a_negative_amount_is_not_added_as_a_charge():
    credit = "STATEMENT\nWater ₹400 pending\nAdjustment -₹150 pending"
    answer = _answer("how much is due?", _chunks(credit, "statement.pdf"))
    assert "Total due: ₹400" in answer and "it is written as a negative amount" in answer


def test_well_formed_separators_are_read_exactly():
    big = "LOANS\nHome loan EMI ₹1,50,000 pending\nCar loan EMI ₹12,345.50 pending\nCard $1,250.75 pending"
    answer = _answer("how much is due?", _chunks(big, "loans.pdf"))
    assert Decimal("150000") + Decimal("12345.50") == Decimal("162345.50")
    assert "Total due: ₹1,62,345.50 and $1,250.75" in answer and "can't be read" not in answer


def test_cancelled_records_are_left_out_of_every_operation():
    orders = "ORDERS\nOrder A ₹500 pending\nOrder B ₹700 cancelled\nOrder C ₹300 pending"
    total = _answer("sum of all orders", _chunks(orders, "orders.pdf"))
    assert "Total: ₹800" in total and "Not counted: Order B ₹700 — cancelled." in total
    highest = _answer("what is the highest order amount", _chunks(orders, "orders.pdf"))
    assert highest.startswith("Highest: Order A ₹500") and "Not counted: Order B ₹700 — cancelled." in highest


def test_a_cancelled_invoice_is_not_due():
    void = "ACME INVOICE\nTotal Amount Payable: ₹5,000\nStatus: Cancelled"
    answer = _answer("how much do I need to pay?", _chunks(void, "acme.pdf"))
    assert "Total due" not in answer and "5,000 — cancelled" in answer


def test_quantity_times_price():
    stationery = "STATIONERY\nPen 2 x ₹10 pending\nBook 3 x ₹50 = ₹150 pending"
    assert 2 * 10 + 150 == 170
    answer = _answer("how much is due?", _chunks(stationery, "st.pdf"))
    assert "- Pen: ₹20" in answer and "- Book: ₹150" in answer and "Total due: ₹170" in answer
    assert "Worked out: 2 × ₹10 = ₹20." in answer


def test_a_quantity_times_price_that_does_not_match_is_not_counted():
    wrong = "STATIONERY\nPen 2 x ₹10 = ₹20 pending\nBag 2 x ₹100 = ₹250 pending"
    answer = _answer("how much is due?", _chunks(wrong, "st.pdf"))
    assert "Total due: ₹20" in answer and "2 × ₹100 doesn't come to ₹250" in answer


def test_a_table_rows_unit_price_is_not_added_on_top_of_its_amount():
    table = """INVOICE
Item   Qty   Price   Amount   Status
Pen    2     ₹10     ₹20      Pending
Book   3     ₹50     ₹150     Pending"""
    answer = _answer("how much is due?", _chunks(table, "inv.pdf"))
    assert "Total due: ₹170" in answer and "Price" not in answer


def test_taxes_and_discount_are_checked_against_the_bills_total():
    cafe = "CAFE BILL\nSub Total: ₹1,000.00\nCGST: ₹25.00\nSGST: ₹25.00\nDiscount: ₹50.00\nGrand Total: ₹1,000.00"
    assert Decimal("1000.00") + Decimal("25.00") + Decimal("25.00") - Decimal("50.00") == Decimal("1000.00")
    answer = _answer("How much do I need to pay?", _chunks(cafe, "cafe.pdf"))
    assert "Total due: ₹1,000" in answer and "2,000" not in answer and "1,050" not in answer
    assert ("✓ Sub Total ₹1,000.00 + CGST ₹25.00 + SGST ₹25.00 − Discount ₹50.00 = Grand Total ₹1,000.00, "
            "as the bill says.") in answer


UTILITY_BILL = """ACME POWER DISTRIBUTION CO. LTD.
ELECTRICITY BILL
Bill Number ACME-2026-10-0048213 Bill Date 10-Oct-2026
Due Date 25-Oct-2026
Energy Charges: 1 - 100 units 100 3.50 350.00
Fixed / Demand Charges 1 month 120.00 120.00
Previous Balance / Arrears 0.00
Total Current Bill 2,176.72
Rounding Adjustment +0.28
NET AMOUNT PAYABLE 2,177.00
Amount Due by 25-Oct-2026 Rs. 2,177.00 Amount After Due Date Rs. 2,227.00
Last Payment Received Rs. 1,284.00 on 18-Sep-2026 Late Payment Fee Rs. 50.00"""


def test_a_utility_bill_with_zero_arrears_and_last_months_payment_is_one_bill():
    # before: the 0.00 arrears and last month's payment made it "a list of two", and the
    # year of "25-Oct-2026 Rs. 2,177.00" was read as the amount "2026 Rs."
    answer = _answer("How much do I need to pay?", _chunks(UTILITY_BILL, "electricity_bill.pdf"), today=date(2026, 10, 16))
    assert "- Electricity bill: Rs. 2,177.00 (due 25-Oct-2026)\nTotal due: ₹2,177" in answer
    assert "2,026" not in answer and "1,284" not in answer and "Total due: 0" not in answer
    late = _answer("how much is overdue?", _chunks(UTILITY_BILL, "electricity_bill.pdf"), today=date(2026, 10, 30))
    assert "Total overdue: ₹2,177" in late


def test_the_year_of_a_date_is_never_read_as_an_amount():
    assert [shown for _, shown, _ in calculate._money("Due by 25-Oct-2026 Rs. 2,177.00")] == ["Rs. 2,177.00"]
    assert [shown for _, shown, _ in calculate._money("Paid 1200 Rs on 01/09/2026")] == ["1200 Rs"]


def test_a_large_record_set_is_added_exactly():
    rows = [(f"Item {n}", Decimal(n * 37 % 1000) + Decimal(n % 100) / 100) for n in range(1, 401)]
    text = "LEDGER\n" + "\n".join(f"{name} ₹{amount:.2f} pending" for name, amount in rows)
    expected = sum((amount for _, amount in rows), Decimal(0))
    answer = _answer("how much is due?", _chunks(text, "ledger.pdf"))
    assert f"Total due: {calculate.money_text(expected, 'INR')}" in answer
    assert answer.count("\n- Item") == len(rows)            # every one listed: none dropped, none twice


# --------------------------------------------------------------------------- #
# an LLM's own arithmetic is not a fact from the document
# --------------------------------------------------------------------------- #

CONTEXT = [{"text": BILLS, "filename": "Monthly_Bills.pdf", "category": "Other", "page_number": 1}]


def test_an_amount_the_document_does_not_write_is_unsupported():
    # 1,200 + 800 = 2,000: every digit group (2, 000) is "in" the context, the amount isn't
    grounded, details = grounding.check("The electricity and internet bills come to ₹2,000.",
                                        "what do electricity and internet cost", CONTEXT)
    assert not grounded and details["missing_amounts"] == ["2000"]


def test_the_documents_own_amount_is_supported_whatever_its_currency_sign_or_paise():
    grounded, details = grounding.check("The electricity bill is ₹1,200.", "how much is electricity", CONTEXT)
    assert grounded and details["missing_amounts"] == []
    assert grounding.unsupported_amounts("Premium: Rs. 18,450.00", "Annual Premium: ₹18,450") == []
    assert grounding.unsupported_amounts("Premium: ₹18450", "Annual Premium: Rs. 18,450") == []


def test_an_amount_the_user_gave_and_a_written_out_scale_are_not_flagged():
    assert grounding.unsupported_amounts("If you pay ₹500 extra", "Fee: ₹1,000", "what if I pay ₹500 extra") == []
    assert grounding.unsupported_amounts("Cover of ₹5 lakh", "Sum Insured: Rs. 5,00,000") == []


class FakeLLM:
    name = "fake"

    def __init__(self, answer):
        self.answer = answer

    def generate(self, system_prompt, user_prompt, max_new_tokens=None):
        return self.answer


@pytest.fixture()
def bills_vault(client, monkeypatch):
    user = register(client, "reckoner")
    document = add_document(user, "Monthly_Bills.pdf", BILLS, "Other")
    return {"client": client, "user": user, "bills": document["document_id"]}


def test_an_arithmetic_question_is_worked_out_in_code_not_by_the_model(bills_vault, monkeypatch):
    monkeypatch.setattr(rag, "get_llm", lambda: FakeLLM("The highest bill is Electricity at ₹9,999."))
    data = bills_vault["client"].post("/api/chat", json={"question": "What is the highest bill amount?"}).get_json()
    assert data["pipeline"]["answered_by"] == rag._ANSWERED_BY["calculation"]
    assert "Highest: Grocery ₹2,500" in data["answer"] and "9,999" not in data["answer"]
    assert data["sources"][0]["filename"] == "Monthly_Bills.pdf"


def test_a_model_answer_with_a_sum_it_made_up_is_not_shown(bills_vault, monkeypatch):
    monkeypatch.setattr(rag, "get_llm", lambda: FakeLLM("Electricity and internet together cost ₹2,000."))
    data = bills_vault["client"].post(
        "/api/chat", json={"question": "what are the electricity and internet bill amounts"}).get_json()
    assert "2,000" not in data["answer"]


def test_arithmetic_with_no_amounts_still_ends_in_the_exact_not_found_message(client, no_llm):
    user = register(client, "nobills")
    passport = add_document(user, "passport.pdf", "PASSPORT\nName: Anita Desai\nPassport No: Z1234567", "Identity")
    data = client.post(f"/api/shared/{passport['document_id']}/chat",
                       json={"question": "what is the highest bill amount?"}).get_json()
    assert data["answer"] == NOT_FOUND_MESSAGE


# --------------------------------------------------------------------------- #
# the answer cache
# --------------------------------------------------------------------------- #

def test_a_change_to_the_calculation_logic_changes_the_cache_key(monkeypatch):
    before = keys.pipeline_version()
    monkeypatch.setattr(calculate, "VERSION", calculate.VERSION + "-next")
    assert keys.pipeline_version() != before


def test_different_criteria_are_different_cached_questions():
    assert keys.normalize_question("total pending bills") != keys.normalize_question("total paid bills")
    assert keys.normalize_question("Total pending bills?") == keys.normalize_question("total pending bills")

"""
Answer accuracy across a whole vault — a deterministic benchmark.

One realistic family vault (15 documents, English and Hindi) in which several
documents are of the SAME kind and share field labels: three insurance
policies, two bank statements, two prescriptions, two electricity bills.
Every question below is asked through the real pipeline (modules/rag.answer_
question: retrieval, routing, extraction) with the local LLM switched off, so
the answers come only from the deterministic paths and are repeatable. A
case passes when the answer holds the expected text, none of the forbidden
text (the OTHER document's value), and cites the right file first.

The kinds of question that matter in a vault with look-alike documents:
  - a single fact, told apart only by a word like "health", "SBI" or "Sunita"
  - a question that names a file or a category ("...in car_insurance.pdf")
  - "which document has X" — the answer must name the document
  - questions in Hindi, and ones full of typos
  - yes/no answers where two documents give opposite answers
  - a scope (a category or one document) that must keep answers inside it
  - summaries inside a category scope

Questions that name a file or category are built so they pass whether
chat_scope.detect_mentions narrows the search to that file (the real thing)
or does nothing (its unfinished stub): retrieval and extraction must cope on
their own. Nothing here touches the project's real data.
"""

from __future__ import annotations

import pytest

import config
from modules import rag, vector_store
from tests import helpers

CAR = ["""Private Car Package Policy
Insurance Provider: Metro Shield Insurance Ltd.
Policy Number: MSI/MOT/2026/220987
Policy Holder: Om Bhutkar
Vehicle: Maruti Suzuki Baleno Zeta 1.2
Registration Number: MH 12 QR 4488
Start Date: 10-Feb-2026
Expiry Date: 09-Feb-2027
Premium: Rs. 14,780
IDV (Insured Declared Value): Rs. 6,45,000""",
       """Cover Details
Cover                      Included     Limit
Own damage                 Yes          Up to IDV
Third party liability      Yes          As per Motor Vehicles Act
Roadside assistance        Yes          Unlimited within 100 km
Engine protection          No           -"""]

BIKE = ["""Two Wheeler Package Policy
Insurance Provider: Metro Shield Insurance Ltd.
Policy Number: TW-2025-5521
Policy Holder: Om Bhutkar
Vehicle: Honda Activa 6G
Registration Number: MH 12 AB 7391
Start Date: 22-Nov-2025
Expiry Date: 21-Nov-2026
Premium: Rs. 2,140""",
        """Cover Details
Cover                      Included     Limit
Own damage                 Yes          Up to IDV
Third party liability      Yes          As per Motor Vehicles Act
Roadside assistance        No           -"""]

HEALTH = """Family Health Insurance Policy
Insurance Provider: Care Plus Health Insurance
Policy Number: HI-2026-7788
Policy Holder: Sunita Bhutkar
Sum Insured: Rs. 5,00,000
Start Date: 15-Aug-2026
Expiry Date: 14-Aug-2027
Premium: Rs. 18,250
Room Rent Limit: Rs. 5,000 per day"""

HDFC = """HDFC Bank Savings Account Statement
Account Holder: Om Bhutkar
Account Number: 50100123456789
IFSC Code: HDFC0001234
Branch: Kothrud, Pune
Opening Balance: Rs. 48,200
Closing Balance: Rs. 54,300

Date           Description            Debit        Credit       Balance
03-Sep-2026    Salary Credit          -            62,000       1,10,200
12-Sep-2026    Electricity Bill       1,845        -            1,08,355"""

SBI = """State Bank of India
Savings Account Statement
Account Holder: Sunita Bhutkar
Account Number: 32145678901
IFSC Code: SBIN0004321
Branch: Shivajinagar, Pune
Opening Balance: Rs. 20,150
Closing Balance: Rs. 27,890"""

RX_OM = """Prescription
Date: 12-Sep-2026
Patient Name: Om Bhutkar
Doctor: Dr. Anita Kulkarni
Diagnosis: Type 2 Diabetes
Medicine: Metformin 500 mg twice a day
Next Visit: 12-Dec-2026"""

RX_SUNITA = """Prescription
Date: 02-Oct-2026
Patient Name: Sunita Bhutkar
Doctor: Dr. Rahul Mehta
Diagnosis: Viral Fever
Medicine: Paracetamol 650 mg three times a day
Next Visit: 09-Oct-2026"""

ELECTRICITY = """Maharashtra State Electricity Bill
Consumer Number: 170204589
Bill Amount: Rs. 1,845
Due Date: 15-Oct-2026
Units Consumed: 312"""

WATER = """Pune Municipal Corporation Water Bill
Connection Number: PMC-W-558210
Bill Amount: Rs. 620
Due Date: 30-Oct-2026"""

PASSPORT = """Republic of India Passport
Passport Number: Z1234567
Surname: Bhutkar
Given Name: Om
Date of Birth: 14-Mar-1990
Date of Expiry: 11-Jun-2030
Place of Issue: Pune"""

FRIDGE = """LG Refrigerator Warranty Card
Product: LG Double Door Refrigerator 260 L
Serial Number: 410KWBX12345
Purchase Date: 05-Jan-2025
Warranty Period: 2 years
Compressor Warranty: 10 years
Dealer: Vijay Sales, Pune"""

FLAT = """Leave and License Agreement
This agreement is made on 01-Apr-2026 between Mr. Ramesh Patil (Licensor) and Mr. Om Bhutkar (Licensee).
The monthly rent of Rs. 22,000 is payable on or before the 5th of each month.
Security Deposit: Rs. 66,000
License Period: 11 months from 01-Apr-2026"""

DEGREE = """Savitribai Phule Pune University
Bachelor of Engineering (Computer Engineering)
Name: Om Bhutkar
Seat Number: T400512345
CGPA: 8.42
Year of Passing: 2012"""

HINDI_HEALTH = """स्वास्थ्य बीमा पॉलिसी
पॉलिसी संख्या: HIN-2026-3344
बीमाधारक: राम कुमार शर्मा
प्रीमियम: ₹ 12,400
समाप्ति तिथि: 30-Jun-2027"""

HINDI_ELECTRICITY = """बिजली बिल
उपभोक्ता संख्या: 5566778899
बिल राशि: ₹ 2,310
देय तिथि: 18-Oct-2026"""

VAULT = [  # (filename, category, pages)
    ("car_insurance.pdf", "Insurance", CAR),
    ("bike_insurance.pdf", "Insurance", BIKE),
    ("health_insurance.pdf", "Insurance", [HEALTH]),
    ("swasthya_bima.pdf", "Insurance", [HINDI_HEALTH]),
    ("hdfc_statement.pdf", "Bank", [HDFC]),
    ("sbi_statement.pdf", "Bank", [SBI]),
    ("prescription_om.pdf", "Medical", [RX_OM]),
    ("prescription_sunita.pdf", "Medical", [RX_SUNITA]),
    ("electricity_bill.pdf", "Other", [ELECTRICITY]),
    ("water_bill.pdf", "Other", [WATER]),
    ("bijli_bill.pdf", "Other", [HINDI_ELECTRICITY]),
    ("passport.pdf", "Identity", [PASSPORT]),
    ("fridge_warranty.pdf", "Warranty", [FRIDGE]),
    ("flat_agreement.pdf", "Property", [FLAT]),
    ("degree_certificate.pdf", "Education", [DEGREE]),
]


@pytest.fixture(scope="module")
def vault(tmp_path_factory):
    """The vault, built once for the whole module: embedding is the slow part.
    Storage is redirected to a short temp path first (no app import needed —
    none of these documents is private, so nothing touches a session)."""
    base = tmp_path_factory.mktemp("mv")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "DATA_DIR", str(base / "d"))
        mp.setattr(config, "USERS_DIR", str(base / "d" / "u"))
        mp.setattr(config, "CHROMA_DIR", str(base / "d" / "c"))
        mp.setattr(config, "USERS_XLSX", str(base / "u.xlsx"))
        mp.setattr(config, "DOCUMENT_OWNERS_PATH", str(base / "d" / "o.json"))
        config.ensure_directories()
        vector_store.reset_cache()
        user_id = "family_vault"
        records = {name: helpers.add_document(user_id, name, pages[0], category, pages=pages)
                   for name, category, pages in VAULT}
        yield {"user_id": user_id, "records": records}
        vector_store.reset_cache()


def _scope(vault, spec):
    if spec is None:
        return None
    kind, value = spec
    if kind == "category":
        return {"type": "category", "label": value}
    return {"type": "document", "document_id": vault["records"][value]["document_id"]}


# (question, scope, answer must contain, answer must NOT contain, first source / all sources)
CASES = {
    # -- a single fact, told apart by one identifying word ------------------ #
    "health policy number": (
        "What is my health insurance policy number?", None,
        ["HI-2026-7788"], ["MSI/MOT/2026/220987", "TW-2025-5521"], "health_insurance.pdf"),
    "car expiry": (
        "What is the expiry date of my car insurance?", None,
        ["09-Feb-2027"], ["21-Nov-2026"], "car_insurance.pdf"),
    "bike premium": (
        "What is the premium for my bike insurance?", None,
        ["Rs. 2,140"], ["14,780"], "bike_insurance.pdf"),
    "SBI ifsc": (
        "What is the IFSC code of my SBI account?", None,
        ["SBIN0004321"], ["HDFC0001234"], "sbi_statement.pdf"),
    "HDFC closing balance": (
        "What is the closing balance in my HDFC account?", None,
        ["Rs. 54,300"], ["27,890"], "hdfc_statement.pdf"),
    "Sunita's doctor": (
        "Who is the doctor in Sunita's prescription?", None,
        ["Dr. Rahul Mehta"], ["Anita Kulkarni"], "prescription_sunita.pdf"),
    "Om's medicine": (
        "What medicine was prescribed to Om?", None,
        ["Metformin"], ["Paracetamol"], "prescription_om.pdf"),
    "electricity consumer number": (
        "What is my electricity consumer number?", None,
        ["170204589"], [], "electricity_bill.pdf"),
    "water bill due date": (
        "When is the water bill due?", None,
        ["30-Oct-2026"], ["15-Oct-2026"], "water_bill.pdf"),
    "passport number": (
        "What is my passport number?", None,
        ["Z1234567"], [], "passport.pdf"),
    "fridge warranty": (
        "What is the warranty period of my refrigerator?", None,
        ["2 years"], [], "fridge_warranty.pdf"),
    "flat rent (prose)": (
        "What is the monthly rent in my flat agreement?", None,
        ["22,000"], [], "flat_agreement.pdf"),
    "CGPA": (
        "What is my CGPA?", None,
        ["8.42"], [], "degree_certificate.pdf"),
    "fridge serial": (
        "What is the serial number of my refrigerator?", None,
        ["410KWBX12345"], [], "fridge_warranty.pdf"),
    "flat deposit": (
        "How much is the security deposit for the flat?", None,
        ["66,000"], [], "flat_agreement.pdf"),
    "electricity bill amount": (
        "What is the electricity bill amount?", None,
        ["Rs. 1,845"], ["Rs. 620"], "electricity_bill.pdf"),

    # -- genuinely ambiguous: every candidate is listed, none invented ------ #
    "both registration numbers": (
        "What is my vehicle registration number?", None,
        ["MH 12 QR 4488", "MH 12 AB 7391"], [], ["car_insurance.pdf", "bike_insurance.pdf"]),
    "both account numbers": (
        "What is my account number?", None,
        ["50100123456789", "32145678901"], [], ["hdfc_statement.pdf", "sbi_statement.pdf"]),

    # -- the question names a file or a category ---------------------------- #
    "named car file": (
        "What is the policy number in car_insurance.pdf?", None,
        ["MSI/MOT/2026/220987"], ["HI-2026-7788", "TW-2025-5521"], "car_insurance.pdf"),
    "named health file": (
        "What is the expiry date in health_insurance.pdf?", None,
        ["14-Aug-2027"], ["09-Feb-2027"], "health_insurance.pdf"),
    "named hdfc file": (
        "What is the account number in hdfc_statement.pdf?", None,
        ["50100123456789"], ["32145678901"], "hdfc_statement.pdf"),
    "named file without extension": (
        "What is the premium in bike_insurance?", None,
        ["2,140"], ["14,780"], "bike_insurance.pdf"),
    "named category (Bank)": (
        "In my Bank documents, what is the IFSC code of the SBI account?", None,
        ["SBIN0004321"], ["HDFC0001234"], "sbi_statement.pdf"),
    "named category (Medical)": (
        "From the Medical documents, who is the doctor for Om?", None,
        ["Anita Kulkarni"], ["Rahul Mehta"], "prescription_om.pdf"),

    # -- "which document has X": the answer names the document -------------- #
    "which has health policy number": (
        "Which document has policy number HI-2026-7788?", None,
        ["health_insurance.pdf"], [], "health_insurance.pdf"),
    "which has SBI account number": (
        "Which file contains the account number 32145678901?", None,
        ["sbi_statement.pdf"], [], "sbi_statement.pdf"),
    "which mentions a doctor": (
        "Which document mentions Dr. Rahul Mehta?", None,
        ["prescription_sunita.pdf"], [], "prescription_sunita.pdf"),
    "which has consumer number": (
        "In which document is the consumer number 170204589?", None,
        ["electricity_bill.pdf"], [], "electricity_bill.pdf"),
    "Hindi: which has the policy number": (
        "किस दस्तावेज़ में पॉलिसी संख्या HIN-2026-3344 है?", None,
        ["swasthya_bima.pdf"], [], "swasthya_bima.pdf"),

    # -- Hindi --------------------------------------------------------------- #
    "Hindi health policy number": (
        "मेरी स्वास्थ्य बीमा पॉलिसी संख्या क्या है?", None,
        ["HIN-2026-3344"], ["HI-2026-7788"], "swasthya_bima.pdf"),
    "Hindi bill amount": (
        "बिजली बिल की राशि कितनी है?", None,
        ["2,310"], [], "bijli_bill.pdf"),
    "Hindi consumer number": (
        "उपभोक्ता संख्या क्या है?", None,
        ["5566778899"], [], "bijli_bill.pdf"),
    "Hindi policy expiry": (
        "राम कुमार शर्मा की पॉलिसी की समाप्ति तिथि क्या है?", None,
        ["30-Jun-2027"], [], "swasthya_bima.pdf"),

    # -- typos --------------------------------------------------------------- #
    "typos: health policy": (
        "wat is my helth insurence policy numbr", None,
        ["HI-2026-7788"], ["MSI/MOT/2026/220987"], "health_insurance.pdf"),
    "typos: car expiry": (
        "when does my car insurence expier", None,
        ["09-Feb-2027"], ["21-Nov-2026"], "car_insurance.pdf"),
    "typos: hdfc account": (
        "hdfc acount numbr", None,
        ["50100123456789"], ["32145678901"], "hdfc_statement.pdf"),

    # -- yes/no: two documents with opposite answers ------------------------ #
    "yes/no: car roadside": (
        "Do I have roadside assistance for my car?", None,
        ["Yes"], ["No —"], "car_insurance.pdf"),
    "yes/no: bike roadside": (
        "Is roadside assistance included in my bike insurance?", None,
        ["No —"], ["Yes"], "bike_insurance.pdf"),

    # -- a scope keeps every answer inside it ------------------------------- #
    "Bank scope: both IFSC codes": (
        "What is the IFSC code?", ("category", "Bank"),
        ["HDFC0001234", "SBIN0004321"], ["MSI/"], ["hdfc_statement.pdf", "sbi_statement.pdf"]),
    "SBI scope: only its IFSC": (
        "What is the IFSC code?", ("document", "sbi_statement.pdf"),
        ["SBIN0004321"], ["HDFC0001234"], "sbi_statement.pdf"),
    "Medical scope: both doctors": (
        "Who is the doctor?", ("category", "Medical"),
        ["Anita Kulkarni", "Rahul Mehta"], [], ["prescription_om.pdf", "prescription_sunita.pdf"]),
    "Bank scope: a doctor is not found": (
        "Who is the doctor?", ("category", "Bank"),
        ["Information not found in the provided document."], ["Kulkarni", "Mehta"], []),
    "car scope: an account number is not found": (
        "What is the account number?", ("document", "car_insurance.pdf"),
        ["Information not found in the provided document."], ["50100123456789"], []),

    # -- summaries inside a scope ------------------------------------------- #
    "Insurance summary": (
        "Summarize my documents", ("category", "Insurance"),
        ["MSI/MOT/2026/220987", "TW-2025-5521", "HI-2026-7788", "HIN-2026-3344"],
        ["50100123456789", "Metformin"], None),
    "Medical overview": (
        "Give me an overview", ("category", "Medical"),
        ["Metformin", "Paracetamol"], ["HDFC", "MSI/MOT"], None),
    "one document summary": (
        "What is this document about?", ("document", "car_insurance.pdf"),
        ["MSI/MOT/2026/220987"], ["HI-2026-7788", "TW-2025-5521"], "car_insurance.pdf"),

    # -- nothing in the vault answers it ------------------------------------ #
    "absent field": (
        "What is the colour of my car?", None,
        ["Information not found in the provided document."], [], []),
    "a serial number is not a warranty number": (
        "What is the warranty number of my refrigerator?", None,
        ["Information not found in the provided document."], ["410KWBX12345"], []),
}


@pytest.mark.parametrize("name", list(CASES))
def test_answer_is_right_and_from_the_right_document(vault, no_llm, name):
    question, scope_spec, expected, forbidden, source = CASES[name]
    result = rag.answer_question(vault["user_id"], question, _scope(vault, scope_spec))
    answer = result["answer"]
    cited = [s["filename"] for s in result["sources"]]

    for text in expected:
        assert text in answer, f"{question!r} -> {answer!r} is missing {text!r}"
    for text in forbidden:
        assert text not in answer, f"{question!r} -> {answer!r} must not contain {text!r}"
    if source == []:
        assert cited == [], f"{question!r} cites {cited}, it should cite nothing"
    elif isinstance(source, list):
        assert set(source) <= set(cited), f"{question!r} cites {cited}, expected {source}"
    elif source:
        assert cited and cited[0] == source, f"{question!r} cites {cited}, expected {source} first"

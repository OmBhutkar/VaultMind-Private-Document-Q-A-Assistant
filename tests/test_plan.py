"""
Plans asked for in plain chat (modules/plan): "create a plan from this document",
"make a date-wise plan", "organize this information", "make a timetable" ... — the
document turned into the fitting plan, nothing in it invented.
"""

from __future__ import annotations

import pytest

from modules import answer_format, document_manager, plan, rag
from modules import query_processing as qp
from modules.extractive import NOT_FOUND_MESSAGE
from modules.llm import Generated
from tests.helpers import add_document, register

PRESCRIPTION = """CITY CARE CLINIC
Dr. Meera Rao, MBBS, MD (General Medicine)
Patient: Sunil Verma   Age: 42   Date: 03-Oct-2026
Diagnosis: Acute bronchitis
Rx
1. Tab. Azithromycin 500 mg   1-0-0   After food   x 3 days
2. Tab. Montair LC   0-0-1   At bedtime   x 10 days
3. Syp. Ascoril LS 10 ml   1-1-1   After food   x 5 days
4. Tab. Pan-D 40 mg   1-0-0   Before breakfast   x 7 days
Advice: Steam inhalation twice daily. Drink warm water.
Review after 7 days with chest X-ray report."""

CRICKET = """PUNE CORPORATE CRICKET LEAGUE 2026
Fixtures - Group Stage
Match 3 | 15-Nov-2026 | 9:00 AM | TCS Titans vs Wipro Strikers | Venue: Deccan Gymkhana
Match 1 | 14-Nov-2026 | 9:00 AM | Infosys Warriors vs TCS Titans | Venue: PYC Gymkhana
Match 2 | 14-Nov-2026 | 2:00 PM | Wipro Strikers vs Persistent Panthers | Venue: PYC Gymkhana
Semi Final 1 | 21-Nov-2026 | 9:00 AM | Winner Group A vs Runner-up Group B | Venue: MCA Stadium, Gahunje
Final | 22-Nov-2026 | 3:00 PM | Winners of Semi Finals | Venue: MCA Stadium, Gahunje
Reporting time: 1 hour before each match. Each team must carry 15 players' ID cards."""

INSURANCE = """STAR HEALTH AND ALLIED INSURANCE CO. LTD.
Policy Number: P/171111/01/2026/004512
Plan Name: Family Health Optima
Insured: Ramesh Kulkarni and family (3 members)
Policy Period: 10-Feb-2026 to 09-Feb-2027
Sum Insured: Rs. 5,00,000
Annual Premium: Rs. 18,450 (due on or before 09-Feb-2027 for renewal)
Grace Period: 30 days from the due date
Claims helpline: 1800-425-2255
To renew, pay the premium online at www.starhealth.in or through your agent Mr. Dinesh Kumar (98765 43210)."""

TRAVEL = """GOA TRIP - BOOKING CONFIRMATION
Traveller: Anita Desai
Flight: IndiGo 6E 5321, Pune (PNQ) to Goa (GOI), 12-Dec-2026, departs 06:45, arrives 08:05
Hotel: Taj Holiday Village, Candolim. Check-in: 12-Dec-2026 after 2:00 PM. Check-out: 15-Dec-2026 before 11:00 AM
13-Dec-2026: North Goa sightseeing tour - pickup 9:30 AM from hotel lobby
14-Dec-2026: Dudhsagar Falls trip - pickup 7:00 AM
Return Flight: IndiGo 6E 6142, Goa (GOI) to Pune (PNQ), 15-Dec-2026, departs 13:20, arrives 14:35"""

STUDY = """CLASS 10 SCIENCE - TERM 2 SYLLABUS
Unit 1: Chemical Reactions and Equations - balancing equations, types of reactions
Unit 2: Acids, Bases and Salts - pH scale, common salts
Unit 3: Life Processes - nutrition, respiration, transportation, excretion
Practical file submission: 20-Feb-2027
Term 2 examination begins on 02-Mar-2027."""


def _chunks(text: str, filename: str = "doc.pdf", category: str = "Other", document_id: str = "d1") -> list[dict]:
    return [{"text": text, "filename": filename, "category": category, "page_number": 1, "chunk_id": 0,
             "document_id": document_id}]


class FakeLLM:
    """Writes the given plan, and remembers what it was asked."""

    def __init__(self, text: str, truncated: bool = False):
        self.text, self.truncated, self.calls = text, truncated, []

    def generate(self, system_prompt, user_prompt, max_new_tokens=None):
        self.calls.append((system_prompt, user_prompt, max_new_tokens))
        return Generated(self.text, truncated=self.truncated)


def _ask(client, question):
    return client.post("/api/chat", json={"question": question}).get_json()


def _ask_document(client, document_id, question):
    return client.post(f"/api/shared/{document_id}/chat", json={"question": question}).get_json()


def _by(data) -> str:
    """How the chat says it answered: "plan" (the local model), "plan_extractive" ..."""
    answered = (data.get("pipeline") or {}).get("answered_by")
    return next((method for method, text in rag._ANSWERED_BY.items() if text == answered), answered)


# --------------------------------------------------------------------------- #
# asked in plain words
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("question", [
    "Create a plan from this document", "Make a date-wise plan", "Create a schedule", "Organize this information",
    "Make a timetable", "Create an action plan", "prepare a study plan", "give me a day-wise itinerary",
    "make a medicine schedule", "list the matches date wise", "arrange the matches by date", "make a checklist",
    "what should I do and when", "convert this into a timetable", "turn this into a plan", "help me plan my trip",
    "can you make a shedule", "मेरे लिए योजना बनाओ", "मेरी समय सारणी बनाओ", "कार्यक्रम का शेड्यूल बना दीजिए",
    "मेरी दिनचर्या तैयार कीजिए",
])
def test_plan_requests_are_recognised(question):
    assert qp.wants_plan(question)


@pytest.mark.parametrize("question", [
    "what is my plan name", "which plan did I buy", "what is the plan premium", "give me the plan details",
    "what is my policy number", "sort my documents by date", "show my documents date wise",
    "what does the policy schedule say", "summarize this document", "show my insurance plan",
    "remind me to renew it tomorrow",
    # an ordinary Hindi question that merely NAMES a "योजना"/"कार्यक्रम" the document is
    # about (government scheme, programme) must not be redirected into building a plan —
    # regression for the exact question that triggered this (see conversation): a WH
    # question about a named programme answered with an English date-wise plan table
    # instead of a direct, Hindi, factual answer
    "NGAP कार्यक्रम के चार प्रमुख क्षेत्र कौन-कौन से हैं?",
    "आवास योजना क्या है", "यह कार्यक्रम किसके लिए है", "प्रधानमंत्री आवास योजना के तहत कितनी सब्सिडी मिलती है?",
    "इस योजना का उद्देश्य क्या है", "कार्यक्रम में कितने चरण हैं",
])
def test_questions_about_a_plan_or_the_library_are_not_plan_requests(question):
    assert not qp.wants_plan(question)


# --------------------------------------------------------------------------- #
# the right kind of plan
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text, category, kind", [
    (PRESCRIPTION, "Medical", "medicine"),
    (CRICKET, "Other", "matches"),
    (INSURANCE, "Insurance", "action"),
    (TRAVEL, "Other", "itinerary"),
    (STUDY, "Education", "study"),
])
def test_the_kind_of_plan_follows_the_document(text, category, kind):
    assert plan.choose_kind("Create a plan from this document", _chunks(text, category=category)).key == kind


def test_the_users_own_words_choose_the_format():
    assert plan.choose_kind("make a checklist", _chunks(INSURANCE, category="Insurance")).key == "checklist"
    assert plan.choose_kind("make a timetable", _chunks(TRAVEL)).key == "timetable"
    # a prescription's timetable is its medicine schedule (a table already)
    assert plan.choose_kind("make a timetable", _chunks(PRESCRIPTION, category="Medical")).key == "medicine"


# --------------------------------------------------------------------------- #
# what the model wrote, checked line by line
# --------------------------------------------------------------------------- #

def test_a_reformatted_date_and_time_are_put_back_as_the_document_writes_them():
    made = plan.tidy("| Date | Time | Match | Venue |\n"
                     "| 14 November 2026 | 9 AM | Infosys Warriors vs TCS Titans | PYC Gymkhana |", CRICKET)
    assert "| 14-Nov-2026 | 9:00 AM | Infosys Warriors vs TCS Titans | PYC Gymkhana |" in made


def test_a_date_without_its_year_gets_the_documents_full_date():
    made = plan.tidy("| Date | Match |\n| 22 Nov | Final |\n| 21 Nov | Winner Group A vs Runner-up Group B |",
                     CRICKET)
    assert made.splitlines()[1:] == ["| 21-Nov-2026 | Winner Group A vs Runner-up Group B |",
                                     "| 22-Nov-2026 | Final |"]


def test_a_row_with_a_date_the_document_does_not_have_is_dropped():
    made = plan.tidy("| Date | Match |\n| 14-Nov-2026 | Infosys Warriors vs TCS Titans |\n"
                     "| 16-Nov-2026 | TCS Titans vs Persistent Panthers |", CRICKET)
    assert "14-Nov-2026" in made and "16-Nov-2026" not in made


def test_a_row_naming_something_the_document_does_not_is_dropped():
    made = plan.tidy("| Medicine | Dose | When to take |\n| Azithromycin | 500 mg | 1-0-0 |\n"
                     "| Zorvexamide | 500 mg | 1-0-0 |", PRESCRIPTION)
    assert "Azithromycin" in made and "Zorvexamide" not in made


def test_a_weekday_the_document_never_states_is_removed():
    made = plan.tidy("| Date | Match |\n| Saturday, 14-Nov-2026 | Infosys Warriors vs TCS Titans |\n"
                     "| 15-Nov-2026 (Sun) | TCS Titans vs Wipro Strikers |", CRICKET)
    assert "| 14-Nov-2026 | Infosys Warriors vs TCS Titans |" in made
    assert "| 15-Nov-2026 | TCS Titans vs Wipro Strikers |" in made
    assert "Saturday" not in made and "Sun" not in made


def test_a_missing_detail_says_not_specified_in_the_document():
    made = plan.tidy("| Medicine | Dose | When to take | Food | Duration |\n"
                     "| Montair LC | - | 0-0-1 | N/A |  |", PRESCRIPTION)
    assert ("| Montair LC | Not specified in the document. | 0-0-1 | Not specified in the document. "
            "| Not specified in the document. |") in made


def test_rows_go_in_date_order_and_an_invented_serial_column_goes():
    made = plan.tidy("| # | Date | Match |\n| 1 | 15-Nov-2026 | TCS Titans vs Wipro Strikers |\n"
                     "| 2 | 14-Nov-2026 | Infosys Warriors vs TCS Titans |", CRICKET)
    assert made.splitlines() == ["| Date | Match |", "| 14-Nov-2026 | Infosys Warriors vs TCS Titans |",
                                 "| 15-Nov-2026 | TCS Titans vs Wipro Strikers |"]


def test_the_models_own_title_and_closing_words_go_and_checkboxes_are_ticked_boxes():
    made = plan.tidy("Here is your action plan:\n- [ ] Pay the premium online at www.starhealth.in\n"
                     "- [ ] Renew before 09-Feb-2027\nI hope this helps!", INSURANCE)
    assert made == "- ☐ Pay the premium online at www.starhealth.in\n- ☐ Renew before 09-Feb-2027"


def test_nothing_the_document_supports_means_no_plan():
    assert plan.tidy("| Date | Match |\n| 30-Nov-2026 | Zorvex United vs Qwilbor City |", CRICKET) == ""


# --------------------------------------------------------------------------- #
# from the document's own lines (no model)
# --------------------------------------------------------------------------- #

def test_a_prescription_becomes_a_medicine_schedule():
    kind, made = plan.extractive_plan(plan.KINDS["medicine"], _chunks(PRESCRIPTION, category="Medical"))
    lines = made.splitlines()
    assert kind.key == "medicine"
    assert lines[0] == "| Medicine | Dose | When to take | Food | Duration |"
    assert "| Azithromycin | 500 mg | 1-0-0 | After food | x 3 days |" in lines
    assert "| Montair LC | Not specified in the document. | 0-0-1 | Not specified in the document. | x 10 days |" in lines
    assert "| Pan-D | 40 mg | 1-0-0 | Before breakfast | x 7 days |" in lines
    assert "Other instructions:" in lines and "- Advice: Steam inhalation twice daily. Drink warm water." in lines


def test_a_tournament_becomes_a_date_wise_match_plan():
    kind, made = plan.extractive_plan(plan.KINDS["matches"], _chunks(CRICKET))
    rows = [line for line in made.splitlines() if line.startswith("| ")]
    assert rows[0] == "| Date | Time | Match | Details |"
    assert [r.split(" | ")[0] for r in rows[1:]] == ["| 14-Nov-2026", "| 14-Nov-2026", "| 15-Nov-2026",
                                                     "| 21-Nov-2026", "| 22-Nov-2026"]
    assert "| 21-Nov-2026 | 9:00 AM | Winner Group A vs Runner-up Group B | Semi Final 1, Venue: MCA Stadium, Gahunje |" in rows
    assert "| 22-Nov-2026 | 3:00 PM | Final | Winners of Semi Finals, Venue: MCA Stadium, Gahunje |" in rows
    assert "- Reporting time: 1 hour before each match. Each team must carry 15 players' ID cards." in made


def test_an_insurance_policy_becomes_an_action_plan_starting_with_its_renewal():
    kind, made = plan.extractive_plan(plan.KINDS["action"], _chunks(INSURANCE, category="Insurance"))
    lines = made.splitlines()
    assert kind.key == "action"
    assert lines[0] == "1. 09-Feb-2027: Policy Period: 10-Feb-2026 to 09-Feb-2027"
    assert any("To renew, pay the premium online at www.starhealth.in" in line for line in lines)


def test_a_booking_becomes_a_day_wise_itinerary():
    kind, made = plan.extractive_plan(plan.KINDS["itinerary"], _chunks(TRAVEL))
    assert "Day 1 - 12-Dec-2026:" in made and "Day 4 - 15-Dec-2026:" in made
    assert "- 14-Dec-2026: Dudhsagar Falls trip - pickup 7:00 AM" in made


def test_a_syllabus_becomes_a_study_plan_with_its_dates():
    kind, made = plan.extractive_plan(plan.KINDS["study"], _chunks(STUDY, category="Education"))
    assert made.startswith("1. Unit 1: Chemical Reactions and Equations - balancing equations, types of reactions\n"
                           "2. Unit 2: Acids, Bases and Salts - pH scale, common salts")
    assert "Important dates:\n- Practical file submission: 20-Feb-2027" in made


def test_the_answer_layout_leaves_a_table_row_as_it_is():
    row = "| 12-Dec-2026 | Flight: IndiGo 6E 5321, Pune to Goa, departs 06:45, arrives 08:05 |"
    assert row in answer_format.format_answer(f"Timetable:\n\n| Date | Details |\n{row}").splitlines()


# --------------------------------------------------------------------------- #
# in the chat
# --------------------------------------------------------------------------- #

@pytest.fixture()
def vault(client, no_llm):
    user = register(client, "planner")
    docs = {
        "rx": add_document(user, "Prescription_Dr_Rao.pdf", PRESCRIPTION, "Medical"),
        "cricket": add_document(user, "Pune_Cricket_League_2026.pdf", CRICKET, "Other"),
        "policy": add_document(user, "Star_Health_Policy.pdf", INSURANCE, "Insurance"),
    }
    return {"client": client, "user": user, **{k: v["document_id"] for k, v in docs.items()}}


def test_a_documents_own_chat_makes_the_plan_without_any_button(vault):
    data = _ask_document(vault["client"], vault["rx"], "Create a plan from this document")
    assert _by(data) == "plan_extractive"
    assert data["answer"].startswith("Medicine schedule from Prescription_Dr_Rao.pdf")
    assert "| Pan-D | 40 mg | 1-0-0 | Before breakfast | x 7 days |" in data["answer"]
    assert data["sources"][0]["filename"] == "Prescription_Dr_Rao.pdf"


def test_the_main_chat_asks_which_document_when_the_request_does_not_say(vault):
    data = _ask(vault["client"], "Make a date-wise plan")
    assert data["clarify"]
    choice = "Make a date-wise plan from Pune_Cricket_League_2026.pdf"
    assert choice in data["clarify"]
    again = _ask(vault["client"], choice)            # the button sends this
    assert _by(again) == "plan_extractive"
    assert again["answer"].startswith("Match schedule (date-wise) from Pune_Cricket_League_2026.pdf")


def test_the_main_chat_finds_the_document_the_request_is_about(vault):
    assert _ask(vault["client"], "make a medicine schedule")["answer"].startswith(
        "Medicine schedule from Prescription_Dr_Rao.pdf")
    assert _ask(vault["client"], "create a plan for the cricket league")["answer"].startswith(
        "Match schedule (date-wise) from Pune_Cricket_League_2026.pdf")


def test_a_medicine_schedule_without_a_prescription_is_not_made_up(client, no_llm):
    user = register(client, "noprescription")
    add_document(user, "Pune_Cricket_League_2026.pdf", CRICKET, "Other")
    add_document(user, "Star_Health_Policy.pdf", INSURANCE, "Insurance")
    assert _ask(client, "make a medicine schedule")["answer"].startswith(NOT_FOUND_MESSAGE)


def test_a_locked_document_is_never_planned_from(vault):
    document_manager.make_private(vault["user"], vault["rx"], "1234")
    data = _ask(vault["client"], "make a medicine schedule")
    assert data["answer"].startswith(NOT_FOUND_MESSAGE) and "password-protected" in data["answer"]
    assert "Pan-D" not in data["answer"]


def test_a_plan_request_naming_this_document_is_not_taken_as_opening_it(vault):
    data = _ask_document(vault["client"], vault["cricket"], "show me the match schedule from this document")
    assert _by(data) == "plan_extractive" and "| 22-Nov-2026 | 3:00 PM | Final |" in data["answer"]


def test_a_question_about_the_plan_name_is_still_answered_as_a_fact(vault):
    data = _ask_document(vault["client"], vault["policy"], "what is my plan name")
    assert "Family Health Optima" in data["answer"] and _by(data) not in ("plan", "plan_extractive")


def test_what_the_user_added_with_add_info_is_part_of_the_plan(vault):
    client = vault["client"]
    added = client.post("/api/info", json={"title": "Agent visit", "document_id": vault["policy"],
                                           "text": "Agent visit on 20-Jan-2027 to collect the renewal form."})
    assert added.status_code == 200
    data = _ask_document(client, vault["policy"], "Create an action plan")
    assert "20-Jan-2027" in data["answer"] and "09-Feb-2027" in data["answer"]


def test_rows_the_document_lays_out_cleanly_are_read_straight_off_it(vault, monkeypatch):
    fake = FakeLLM("| Date | Match |\n| 14-Nov-2026 | TCS Titans vs Infosys Warriors |")
    monkeypatch.setattr(rag, "get_llm", lambda: fake)
    data = _ask_document(vault["client"], vault["cricket"], "Make a date-wise plan")
    assert fake.calls == []                      # exact, and no minute-long wait for the model
    assert "| 14-Nov-2026 | 9:00 AM | Infosys Warriors vs TCS Titans | Match 1, Venue: PYC Gymkhana |" in data["answer"]


def test_an_invented_time_is_caught_even_when_its_digits_appear_elsewhere():
    # 8 and 30 are both in the booking (08:05, 9:30), 8:30 AM is not
    assert plan.tidy("| Date | Time | Activity |\n| 14-Dec-2026 | 8:30 AM | Visit Dudhsagar Falls |", TRAVEL) == ""


def test_a_list_line_keeps_its_content_without_a_date_the_model_made_up():
    made = plan.tidy("1. Session 1: Unit 1: Chemical Reactions and Equations (01-Jan-2027)\n"
                     "2. Session 2: Unit 2: Acids, Bases and Salts", STUDY)
    assert made == ("1. Session 1: Unit 1: Chemical Reactions and Equations\n"
                    "2. Session 2: Unit 2: Acids, Bases and Salts")


def test_the_local_model_writes_the_plan_and_every_line_is_checked(client, no_llm, monkeypatch):
    user = register(client, "traveller")
    trip = add_document(user, "Goa_Trip_Booking.pdf", TRAVEL, "Other")["document_id"]
    fake = FakeLLM("Timetable:\n| Date | Time | Activity | Details |\n|---|---|---|---|\n"
                   "| 13 December 2026 | 9:30 AM | North Goa sightseeing tour | Pickup from hotel lobby |\n"
                   "| Saturday, 12-Dec-2026 | 06:45 | Departure | IndiGo 6E 5321, Pune (PNQ) to Goa (GOI) |\n"
                   "| 16-Dec-2026 | 10:00 AM | Zorvex Beach Party | Not mentioned |\n"
                   "| 14-Dec-2026 | 8:30 AM | Visit Dudhsagar Falls | - |")
    monkeypatch.setattr(rag, "get_llm", lambda: fake)
    data = _ask_document(client, trip, "Make a timetable")
    lines = data["answer"].splitlines()
    assert _by(data) == "plan" and lines[0] == "Timetable from Goa_Trip_Booking.pdf:"
    assert lines[2:5] == ["| Date | Time | Activity | Details |",
                          "| 12-Dec-2026 | 06:45 | Departure | IndiGo 6E 5321, Pune (PNQ) to Goa (GOI) |",
                          "| 13-Dec-2026 | 9:30 AM | North Goa sightseeing tour | Pickup from hotel lobby |"]
    assert "Zorvex" not in data["answer"] and "8:30 AM" not in data["answer"]
    # what the model left out of a dated plan is still shown, word for word
    assert "Also in the document:" in data["answer"]
    assert "14-Dec-2026: Dudhsagar Falls trip - pickup 7:00 AM" in data["answer"]
    system_prompt, user_prompt, _ = fake.calls[0]
    assert system_prompt == plan.PLAN_SYSTEM_PROMPT
    assert plan.KINDS["timetable"].format in user_prompt and "Dudhsagar Falls trip" in user_prompt


def test_when_nothing_the_model_wrote_holds_up_the_documents_own_lines_are_used(client, no_llm, monkeypatch):
    user = register(client, "traveller2")
    trip = add_document(user, "Goa_Trip_Booking.pdf", TRAVEL, "Other")["document_id"]
    monkeypatch.setattr(rag, "get_llm", lambda: FakeLLM("| Date | Activity |\n| 30-Dec-2026 | Zorvex Beach Party |"))
    data = _ask_document(client, trip, "Make a timetable")
    assert _by(data) == "plan_extractive" and "Zorvex" not in data["answer"]
    assert "| 14-Dec-2026 | 7:00 AM | 14-Dec-2026: Dudhsagar Falls trip - pickup 7:00 AM |" in data["answer"]


def test_a_plan_cut_short_by_the_length_limit_says_so(client, no_llm, monkeypatch):
    user = register(client, "traveller3")
    trip = add_document(user, "Goa_Trip_Booking.pdf", TRAVEL, "Other")["document_id"]
    monkeypatch.setattr(rag, "get_llm", lambda: FakeLLM(
        "| Date | Time | Activity |\n| 13-Dec-2026 | 9:30 AM | North Goa sightseeing tour |\n| 14-Dec-2026 | 7:0",
        truncated=True))
    data = _ask_document(client, trip, "Make a timetable")
    assert "| 13-Dec-2026 | 9:30 AM | North Goa sightseeing tour |" in data["answer"]
    assert "| 14-Dec-2026 | 7:0" not in data["answer"] and "cut short" in data["answer"]


def test_an_action_plan_is_laid_out_as_numbered_steps_then_what_to_keep_ready():
    written = ("Before 09-Feb-2027: Renew the policy\n\n"
               "   Keep ready: Policy number, Sum Insured, Contact details of Mr. Dinesh Kumar (98765 43210)\n\n"
               "Before 09-Feb-2027: Pay the premium online at www.starhealth.in\n- or through your agent")
    assert plan._shape_steps(written) == (
        "1. Before 09-Feb-2027: Renew the policy\n"
        "2. Before 09-Feb-2027: Pay the premium online at www.starhealth.in\n"
        "   - or through your agent\n\n"
        "Keep ready:\n- Policy number\n- Sum Insured\n- Contact details of Mr. Dinesh Kumar (98765 43210)")


def test_a_dated_line_counts_as_left_out_when_its_times_are_missing():
    shown = "| 12-Dec-2026 | 06:45 | Departure |\n| 13-Dec-2026 | 9:30 AM | Pickup |\n| 14-Dec-2026 | 7:00 AM | Pickup |"
    missed = plan._missed_dates(shown, _chunks(TRAVEL))
    assert any(line.startswith("- Hotel: Taj Holiday Village") for line in missed)      # 2:00 PM, 11:00 AM
    assert any(line.startswith("- Return Flight") for line in missed)                   # 15-Dec-2026
    assert not any(line.startswith("- Flight:") for line in missed)                     # 06:45 is there


def test_a_plan_for_one_month_keeps_only_that_months_items(vault):
    data = _ask_document(vault["client"], vault["cricket"], "make the match plan for 21 and 22 November only")
    assert "| 21-Nov-2026 |" in data["answer"]
    month = plan._asked_months("show me the plan for March")
    assert month == {3} and plan._asked_months("may I have a plan") == set() and plan._asked_months("plan for May 2027") == {5}
    assert plan._only_months("| Date | Match |\n| 14-Nov-2026 | A vs B |\n| 02-Dec-2026 | C vs D |", {12}) == \
        "| Date | Match |\n| 02-Dec-2026 | C vs D |"
    nothing = _ask_document(vault["client"], vault["cricket"], "make the match plan for March")
    assert nothing["answer"] == "Nothing in Pune_Cricket_League_2026.pdf is dated in March."


def test_a_line_whose_point_was_an_invented_date_goes_altogether():
    made = plan.tidy("- Important Dates: Term starts on 01-Mar-2027\n- Practical file submission: 20-Feb-2027", STUDY)
    assert made == "- Practical file submission: 20-Feb-2027"


def test_a_syllabus_with_its_units_listed_is_read_straight_off_them(client, no_llm, monkeypatch):
    user = register(client, "student")
    syllabus = add_document(user, "Class10_Science_Syllabus.pdf", STUDY, "Education")["document_id"]
    fake = FakeLLM("Session 1: Introduction to chemistry")
    monkeypatch.setattr(rag, "get_llm", lambda: fake)
    data = _ask_document(client, syllabus, "Create a study plan")
    assert fake.calls == [] and data["answer"].startswith("Study plan from Class10_Science_Syllabus.pdf")
    assert "1. Unit 1: Chemical Reactions and Equations - balancing equations, types of reactions" in data["answer"]


def test_what_the_model_made_up_around_real_facts_goes():
    # the real local model's own inventions for the Goa booking
    made = plan.tidy("- 9:30 AM: Pickup from hotel lobby\n"
                     "- Dinner at local restaurant\n"
                     "- Movie screening at the airport\n"
                     "- 2:00 PM: Departure for North Goa sightseeing tour\n"
                     "- 7:00 AM: Pickup for the Dudhsagar Falls trip", TRAVEL)
    assert made == "- 9:30 AM: Pickup from hotel lobby\n- 7:00 AM: Pickup for the Dudhsagar Falls trip"


def test_a_booking_with_dated_lines_becomes_its_itinerary_without_the_model(client, no_llm, monkeypatch):
    user = register(client, "traveller4")
    trip = add_document(user, "Goa_Trip_Booking.pdf", TRAVEL, "Other")["document_id"]
    fake = FakeLLM("Day 1 - 12-Dec-2026:\n- Afternoon tea at the hotel")
    monkeypatch.setattr(rag, "get_llm", lambda: fake)
    data = _ask_document(client, trip, "Create a day-wise itinerary")
    assert fake.calls == [] and "Day 3 - 14-Dec-2026:" in data["answer"] and "tea" not in data["answer"]

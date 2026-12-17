"""
Spreadsheet questions answered from the sheet's own rows (modules/table_query) —
"How many male students are there?" is counted in code, not guessed by the LLM.
"""

from __future__ import annotations

import os
from datetime import datetime

import openpyxl
import pytest

from modules import document_manager, rag, table_query
from tests.helpers import add_document, register
from utils import file_utils

STUDENTS = [
    ("STU001", "Priya Chavan", "Female", "Information Technology", "Second Year", "Pune", "No"),
    ("STU002", "Tejas Chavan", "Male", "Information Technology", "Second Year", "Mumbai", "No"),
    ("STU003", "Kabir Sawant", "Male", "Mechanical Engineering", "Second Year", "Mumbai", "Yes"),
    ("STU004", "Gauri Gaikwad", "Female", "Computer Engineering", "Second Year", "Nashik", "No"),
    ("STU005", "Aniket Joshi", "Male", "Mechanical Engineering", "Third Year", "Nashik", "Yes"),
    ("STU006", "Om Bhutkar", "Male", "Mechanical Engineering", "Second Year", "Pune", "No"),
    ("STU007", "Om Bhutkar", "Male", "Information Technology", "Third Year", "Pune", "Yes"),
]
COURSES = [("IT201", "Web Technologies", "Information Technology", 3, "Prof. Anjali Kulkarni"),
           ("ME201", "Thermodynamics", "Mechanical Engineering", 4, "Prof. Vikram Patil"),
           ("ME202", "Fluid Mechanics", "Mechanical Engineering", 4, "Prof. Meera Iyer"),
           ("CE201", "Data Structures", "Computer Engineering", 4, "Prof. Kunal Shah")]
MARKS = [("STU001", "IT201", "Sem 3", 23, 40, 63, "B+"), ("STU002", "IT201", "Sem 3", 20, 21, 41, "F"),
         ("STU003", "ME201", "Sem 3", 38, 60, 98, "O"), ("STU003", "ME202", "Sem 3", 29, 43, 72, "A"),
         ("STU004", "CE201", "Sem 3", 30, 43, 73, "A"), ("STU005", "ME201", "Sem 5", 12, 21, 33, "F"),
         ("STU006", "ME201", "Sem 3", 28, 42, 70, "A"), ("STU007", "IT201", "Sem 5", 22, 42, 64, "B+")]
ATTENDANCE = [("STU001", "IT201", 40, 38), ("STU002", "IT201", 40, 20), ("STU003", "ME201", 40, 40)]


def _workbook(path: str) -> str:
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Students"
    sheet.append(["Student ID", "Full Name", "Gender", "Department", "Year", "City", "Scholarship"])
    for row in STUDENTS:
        sheet.append(row)
    for title, header, rows in (
            ("Courses", ["Course Code", "Course Name", "Department", "Credits", "Faculty"], COURSES),
            ("Marks", ["Student ID", "Course Code", "Semester", "Internal Marks", "External Marks", "Total Marks",
                       "Grade"], MARKS),
            ("Attendance", ["Student ID", "Course Code", "Classes Held", "Classes Attended"], ATTENDANCE)):
        sheet = book.create_sheet(title)
        sheet.append(header)
        for row in rows:
            sheet.append(row)
    book.save(path)
    return path


@pytest.fixture()
def tables(tmp_path):
    path = _workbook(str(tmp_path / "college_results.xlsx"))
    return table_query._xlsx_tables(path, "college_results.xlsx", "doc1")


def _ask(tables, question):
    found = table_query.answer(question, tables)
    return found.answer if found else None


# --------------------------------------------------------------------------- #
# counting, adding, averaging, ranking — in code
# --------------------------------------------------------------------------- #

def test_male_is_counted_without_the_females_in_it(tables):
    answer = _ask(tables, "How many male students are their ?")
    assert answer.startswith("There are 5 students where Gender is Male.")
    assert "Student ID counted once where Gender is Male, in college_results.xlsx, sheet “Students”" in answer
    assert _ask(tables, "how many female students").startswith("There are 2 students where Gender is Female.")


def test_several_conditions_and_a_short_name_for_a_value(tables):
    assert _ask(tables, "how many second year students in mechanical").startswith(
        "There are 2 students where Department is Mechanical Engineering and Year is Second Year.")
    assert _ask(tables, "how many 2nd year students from pune").startswith(
        "There are 2 students where Year is Second Year and City is Pune.")


def test_with_and_without_a_yes_no_column(tables):
    assert _ask(tables, "how many students got scholarship").startswith("There are 3 students where Scholarship is Yes.")
    assert _ask(tables, "how many students without scholarship").startswith("There are 4 students where Scholarship is No.")


def test_a_count_per_group(tables):
    answer = _ask(tables, "how many students per department")
    assert "| Mechanical Engineering | 3 |" in answer and "| Information Technology | 3 |" in answer
    assert "Total: 7 students" in answer


def test_an_average_over_rows_of_another_sheet_joined_by_student_id(tables):
    answer = _ask(tables, "average total marks of male students")
    # STU002 41, STU003 98 + 72, STU005 33, STU006 70, STU007 64 -> 378 / 6
    assert answer.startswith("The average Total Marks where Gender is Male is 63.")
    assert "6 rows, adding up to 378, divided by 6" in answer and "with Gender from sheet “Students”" in answer


def test_the_highest_names_the_student(tables):
    answer = _ask(tables, "who has the highest total marks")
    assert answer.startswith("The highest Total Marks is 98:\n- STU003 Kabir Sawant (ME201, Sem 3)")


def test_a_sum_of_a_number_column(tables):
    assert _ask(tables, "total credits of mechanical engineering courses").startswith(
        "The total Credits where Department is Mechanical Engineering is 8.")


def test_failed_means_grade_f_and_each_student_counts_once(tables):
    assert _ask(tables, "how many students failed").startswith("There are 2 students where Grade is F.")


def test_a_comparison_with_a_number_column(tables):
    assert _ask(tables, "how many students have total marks above 70").startswith(
        "There are 2 students with at least one record where Total Marks above 70.")   # 70 itself is not above
    assert _ask(tables, "how many students scored between 60 and 75 in total marks").startswith(
        "There are 5 students with at least one record where Total Marks between 60 and 75.")


def test_a_percentage(tables):
    assert _ask(tables, "what percentage of students are female").startswith(
        "28.57% of students have Gender is Female (2 of 7).")


def test_a_list(tables):
    answer = _ask(tables, "list male students in mechanical engineering")
    assert answer.startswith("3 students where Gender is Male and Department is Mechanical Engineering:")
    assert "- STU003 Kabir Sawant" in answer and "- STU006 Om Bhutkar" in answer


def test_a_lookup_by_id_and_by_name(tables):
    answer = _ask(tables, "total marks of STU003")
    assert "STU003 Kabir Sawant (ME201, Sem 3) — Internal Marks: 38; External Marks: 60; Total Marks: 98" in answer
    named = _ask(tables, "what is the grade of Om Bhutkar in ME201")
    assert "STU006 Om Bhutkar (ME201, Sem 3) — Grade: A" in named and "STU007" not in named


def test_attendance_is_worked_out_from_classes_held_and_attended(tables):
    # 38/40 = 95, 20/40 = 50, 40/40 = 100 -> average 81.67
    assert _ask(tables, "average attendance").startswith("The average Attendance % is 81.67.")
    assert _ask(tables, "how many students have attendance below 75").startswith(
        "There is 1 student where Attendance % below 75.")


def test_a_question_that_is_not_about_the_sheets_is_left_alone(tables):
    assert _ask(tables, "what is my policy number") is None
    assert _ask(tables, "how many pages does it have") is None
    assert _ask(tables, "summarize this document") is None


def test_a_csv_file_is_read_too(tmp_path):
    path = tmp_path / "staff.csv"
    path.write_text("Employee ID,Name,City,Salary\nE1,Asha,Pune,50000\nE2,Ravi,Mumbai,60000\nE3,Neha,Pune,55000\n",
                    encoding="utf-8")
    tables = table_query._csv_tables(str(path), "staff.csv", "doc2", "csv")
    assert _ask(tables, "average salary of employees in pune").startswith(
        "The average Salary where City is Pune is 52,500.")
    assert _ask(tables, "how many employees").startswith("There are 3 employees in total.")


# --------------------------------------------------------------------------- #
# in the chat
# --------------------------------------------------------------------------- #

@pytest.fixture()
def vault(client, no_llm):
    user = register(client, "registrar")
    record = add_document(user, "college_results.xlsx", "Sheet: Students\nStudent ID | Full Name | Gender", "Education")
    path = os.path.join(file_utils.user_category_dir(user, record["category"]), record["stored_name"])
    _workbook(path)
    return {"client": client, "user": user, "id": record["document_id"]}


def test_a_documents_chat_counts_from_the_sheet(vault):
    data = vault["client"].post(f"/api/shared/{vault['id']}/chat", json={"question": "How many male students are there?"}).get_json()
    assert data["answer"].startswith("There are 5 students where Gender is Male.")
    assert data["pipeline"]["answered_by"] == rag._ANSWERED_BY["table"]
    assert data["sources"][0]["filename"] == "college_results.xlsx"


def test_the_main_chat_counts_from_the_sheet_too(vault):
    data = vault["client"].post("/api/chat", json={"question": "how many female students"}).get_json()
    assert data["answer"].startswith("There are 2 students where Gender is Female.")


def test_a_locked_spreadsheet_is_never_read(vault):
    document_manager.make_private(vault["user"], vault["id"], "1234")
    data = vault["client"].post("/api/chat", json={"question": "how many female students"}).get_json()
    assert "Gender is Female" not in data["answer"]

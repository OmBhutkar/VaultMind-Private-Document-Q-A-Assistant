"""
Library questions (modules/catalog.py): deterministic answers about the
document LIBRARY itself — how many documents, what they're called, which
category or language, when uploaded, which are private or locked.

Pure unit tests: records are built inline, nothing touches the Flask app, the
models, the disk or the clock. They pin:
  - every intent in several phrasings (English, Hindi, Marathi), with the exact
    wording of the answer, singular and plural forms included
  - scope forms ("this document", "this category", "here"), and that a question
    with no explicit target is about the WHOLE library whatever the scope is
  - named-document lookups: with or without the extension, case- and
    punctuation-insensitive, ambiguous, missing
  - 100+ questions that must NOT be answered here because they are content or
    general questions — hijacking a real question is the worst failure
  - locked documents appear by metadata only, and no answer contains text that
    isn't from the records, the category labels or a fixed template
"""

from __future__ import annotations

import ast
import copy
import inspect
import random
import re
import unicodedata

import pytest

from modules import catalog
from modules.catalog import answer_library_question

LABELS = ["Insurance", "Warranty", "Medical", "Bank", "Property", "Education", "Identity", "Other",
          "Tax Documents"]


def record(document_id, filename, category, uploaded_at, *, pages=1, languages=("English",),
           private=False):
    return {"document_id": document_id, "filename": filename, "stored_name": f"stored_{document_id}.bin",
            "category": category, "uploaded_at": uploaded_at, "page_count": pages,
            "ocr_status": "success", "visibility": "private" if private else "public",
            "auth_enabled": private, "languages": list(languages)}


CAR = record("id-car", "car_insurance.pdf", "Insurance", "2026-09-30T10:11:12.123456+00:00")
HEALTH = record("id-health", "health_insurance.pdf", "Insurance", "2026-09-20T08:00:00+00:00", pages=3)
FRIDGE = record("id-fridge", "fridge_warranty.jpg", "Warranty", "2026-08-15T07:00:00+00:00")
RX = record("id-rx", "prescription.png", "Medical", "2026-09-10T07:00:00+00:00")
HDFC = record("id-hdfc", "hdfc_statement.pdf", "Bank", "2026-09-25T09:30:00+00:00", pages=4)
DEED = record("id-deed", "sale_deed.pdf", "Property", "2026-08-01T07:00:00+00:00", pages=12)
AADHAAR = record("id-aadhaar", "aadhaar_hindi.pdf", "Identity", "2026-09-01T07:00:00+00:00",
                 languages=("Hindi/Marathi",))
PASSPORT = record("id-passport", "passport_scan.pdf", "Identity", "2026-09-28T12:00:00+00:00",
                  pages=2, private=True)
GST = record("id-gst", "gst_return_2025.pdf", "Tax Documents", "2026-07-01T07:00:00+00:00", private=True)

LIBRARY = [CAR, HEALTH, FRIDGE, RX, HDFC, DEED, AADHAAR, PASSPORT, GST]
LOCKED = {"id-passport"}    # the GST return is private too, but unlocked for this session

DOCUMENT_SCOPE = {"type": "document", "document_id": "id-car"}
CATEGORY_SCOPE = {"type": "category", "label": "Insurance"}


def ask(question, records=None, *, locked=LOCKED, labels=LABELS, scope=None):
    return answer_library_question(question, LIBRARY if records is None else records,
                                   locked_ids=locked, category_labels=labels, scope=scope)


COUNT_ALL = ("You have 9 documents: 2 in Insurance, 1 in Warranty, 1 in Medical, 1 in Bank, "
             "1 in Property, 2 in Identity and 1 in Tax Documents (1 is locked).")
LIST_ALL = """Your documents (9):
- car_insurance.pdf - Insurance - 1 page - added 2026-09-30
- health_insurance.pdf - Insurance - 3 pages - added 2026-09-20
- fridge_warranty.jpg - Warranty - 1 page - added 2026-08-15
- prescription.png - Medical - 1 page - added 2026-09-10
- hdfc_statement.pdf - Bank - 4 pages - added 2026-09-25
- sale_deed.pdf - Property - 12 pages - added 2026-08-01
- aadhaar_hindi.pdf - Identity - 1 page - added 2026-09-01
- passport_scan.pdf - Identity - 2 pages - added 2026-09-28 - locked
- gst_return_2025.pdf - Tax Documents - 1 page - added 2026-07-01"""
LIST_INSURANCE = """Insurance (2 documents):
- car_insurance.pdf - 1 page - added 2026-09-30
- health_insurance.pdf - 3 pages - added 2026-09-20"""
NOTHING_YET = "You haven't uploaded any documents yet."


# --------------------------------------------------------------------------- #
# How many
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("question", [
    "how many documents do I have?",
    "How many files do I have",
    "how many docs do i have",
    "how many documents i have",
    "how many documents do you have",
    "how many documents",
    "how many documents are there",
    "how many documents are there in total",
    "how many documents do I have in total",
    "how many documents have I uploaded",
    "how many files have i uploaded so far",
    "how many documents do I currently have",
    "how many of my documents are there",
    "how many uploads do I have",
    "number of documents",
    "the number of documents I have",
    "what is the number of documents",
    "what's the total number of documents",
    "total number of files",
    "total documents",
    "total documents uploaded",
    "how many documents do I have in my vault",
    "how many documents do I have in each category",
    "how many documents per category",
    "can you please tell me how many documents I have?",
    "hey, how many documents do I have right now?",
    "I want to know how many documents I have",
    "tell me how many files I have, thanks",
    "HOW MANY DOCUMENTS DO I HAVE",
    "how many documents do I have ?!",
    "  how   many   documents   do I have  ",
])
def test_count_of_the_whole_library(question):
    assert ask(question) == COUNT_ALL


@pytest.mark.parametrize("question, expected", [
    ("how many documents are in Insurance", "You have 2 documents in Insurance."),
    ("how many Insurance documents do I have", "You have 2 documents in Insurance."),
    ("how many insurance documents are there", "You have 2 documents in Insurance."),
    ("how many documents do I have in the Insurance category", "You have 2 documents in Insurance."),
    ("how many documents are in my insurance folder", "You have 2 documents in Insurance."),
    ("how many files are in INSURANCE", "You have 2 documents in Insurance."),
    ("number of documents in Insurance", "You have 2 documents in Insurance."),
    ("total documents in insurance", "You have 2 documents in Insurance."),
    ("how many documents are in Bank", "You have 1 document in Bank."),
    ("how many bank documents do I have", "You have 1 document in Bank."),
    ("how many documents are in Identity", "You have 2 documents in Identity (1 is locked)."),
    ("how many documents are in Education", "There are no documents in Education yet."),
    ("how many education documents do I have", "There are no documents in Education yet."),
    ("how many documents are in Tax Documents", "You have 1 document in Tax Documents."),
    ("how many tax documents do I have", "You have 1 document in Tax Documents."),
    ("how many documents are in the tax-documents category", "You have 1 document in Tax Documents."),
])
def test_count_in_a_category(question, expected):
    assert ask(question) == expected


@pytest.mark.parametrize("question, expected", [
    ("how many private documents do I have", "You have 2 private documents (1 is locked)."),
    ("how many private documents", "You have 2 private documents (1 is locked)."),
    ("how many documents are private", "You have 2 private documents (1 is locked)."),
    ("how many of my documents are private", "You have 2 private documents (1 is locked)."),
    ("how many password protected documents do I have", "You have 2 private documents (1 is locked)."),
    ("how many public documents do I have", "You have 7 public documents."),
    ("how many documents are public", "You have 7 public documents."),
    ("how many locked documents do I have", "You have 1 locked document."),
    ("how many documents are locked", "You have 1 locked document."),
    ("how many files are currently locked", "You have 1 locked document."),
    ("how many locked identity documents do I have", "You have 1 locked document in Identity."),
    ("how many private insurance documents do I have", "You have no private documents in Insurance."),
    ("how many public insurance documents do I have", "You have 2 public documents in Insurance."),
])
def test_count_by_privacy(question, expected):
    assert ask(question) == expected


def test_count_of_categories_lists_them_in_display_order():
    expected = ("You have 9 categories: Insurance, Warranty, Medical, Bank, Property, Education, "
                "Identity, Other and Tax Documents.")
    for question in ("how many categories do I have", "how many categories are there",
                     "number of categories", "total number of categories", "how many categories",
                     "how many custom categories do I have", "how many folders do I have"):
        assert ask(question) == expected


@pytest.mark.parametrize("question, expected", [
    ("how many documents are in Hindi", "You have 1 document in Hindi."),
    ("how many Hindi documents do I have", "You have 1 document in Hindi."),
    ("how many documents are in Marathi", "You have 1 document in Marathi."),
    ("how many documents are in Hindi/Marathi", "You have 1 document in Hindi/Marathi."),
    ("how many documents are in English", "You have 8 documents in English (1 is locked)."),
    ("how many documents are in Tamil", "You have no documents in Tamil."),
])
def test_count_by_language(question, expected):
    assert ask(question) == expected


# --------------------------------------------------------------------------- #
# Lists
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("question", [
    "list my documents",
    "list all my documents",
    "list all documents",
    "list documents",
    "list the documents",
    "list my files",
    "list of my documents",
    "a list of all my documents",
    "give me a list of my documents",
    "show my documents",
    "show me my documents",
    "show me all my documents",
    "show all documents",
    "display my files",
    "what documents do I have",
    "what documents do I have?",
    "which documents do I have",
    "what files do I have",
    "what all documents do I have",
    "what are my documents",
    "what documents are there",
    "what documents have I uploaded",
    "what do I have",
    "what do I have uploaded",
    "what have I uploaded",
    "what did I upload",
    "what do you have",
    "what all do I have",
    "what's in my vault",
    "what is in my vault",
    "what is stored in my library",
    "list my documents by category",
    "show me the documents in each category",
    "can you show me my documents please",
    "could you list all my documents",
    "tell me what documents I have",
    "LIST MY DOCUMENTS",
    "what’s in my vault",
])
def test_list_of_the_whole_library(question):
    assert ask(question) == LIST_ALL


@pytest.mark.parametrize("question", [
    "list documents in Insurance",
    "list the documents in the Insurance category",
    "list insurance documents",
    "list my insurance documents",
    "list all my insurance files",
    "show documents in Insurance",
    "show me my insurance documents",
    "show me the documents in my insurance folder",
    "what is in the Insurance category",
    "what is in my insurance category",
    "what's in the Insurance folder",
    "what is in the insurance folder",
    "what's in Insurance",
    "what is in insurance",
    "what insurance documents do I have",
    "what documents do I have in Insurance",
    "which documents are in Insurance",
    "what do I have in Insurance",
    "what documents are in the insurance category",
    "which files are in insurance",
])
def test_list_of_one_category(question):
    assert ask(question) == LIST_INSURANCE


def test_list_of_a_category_with_a_locked_document_shows_it_by_metadata_only():
    assert ask("list documents in Identity") == (
        "Identity (2 documents):\n"
        "- aadhaar_hindi.pdf - 1 page - added 2026-09-01\n"
        "- passport_scan.pdf - 2 pages - added 2026-09-28 - locked")


def test_list_of_a_category_with_one_document_is_singular():
    assert ask("list bank documents") == "Bank (1 document):\n- hdfc_statement.pdf - 4 pages - added 2026-09-25"


def test_list_of_a_custom_category():
    expected = "Tax Documents (1 document):\n- gst_return_2025.pdf - 1 page - added 2026-07-01"
    for question in ("list tax documents", "what is in Tax Documents", "show documents in Tax Documents",
                     "what's in the tax documents folder", "list the documents in the tax documents category"):
        assert ask(question) == expected


def test_list_of_an_empty_category_says_so():
    for question in ("list education documents", "what's in Education", "what is in the Education category",
                     "show documents in Education"):
        assert ask(question) == "There are no documents in Education yet."


@pytest.mark.parametrize("question, expected", [
    ("which documents are private", "Private documents (2):\n"
     "- passport_scan.pdf - Identity - 2 pages - added 2026-09-28 - locked\n"
     "- gst_return_2025.pdf - Tax Documents - 1 page - added 2026-07-01"),
    ("list my private documents", "Private documents (2):\n"
     "- passport_scan.pdf - Identity - 2 pages - added 2026-09-28 - locked\n"
     "- gst_return_2025.pdf - Tax Documents - 1 page - added 2026-07-01"),
    ("what are my password protected documents", "Private documents (2):\n"
     "- passport_scan.pdf - Identity - 2 pages - added 2026-09-28 - locked\n"
     "- gst_return_2025.pdf - Tax Documents - 1 page - added 2026-07-01"),
    ("which documents are locked", "Locked documents (1):\n"
     "- passport_scan.pdf - Identity - 2 pages - added 2026-09-28 - locked"),
    ("list my locked documents", "Locked documents (1):\n"
     "- passport_scan.pdf - Identity - 2 pages - added 2026-09-28 - locked"),
    ("which of my documents are locked", "Locked documents (1):\n"
     "- passport_scan.pdf - Identity - 2 pages - added 2026-09-28 - locked"),
    ("show me my locked files", "Locked documents (1):\n"
     "- passport_scan.pdf - Identity - 2 pages - added 2026-09-28 - locked"),
    ("which documents are public", "Public documents (7):\n"
     "- car_insurance.pdf - Insurance - 1 page - added 2026-09-30\n"
     "- health_insurance.pdf - Insurance - 3 pages - added 2026-09-20\n"
     "- fridge_warranty.jpg - Warranty - 1 page - added 2026-08-15\n"
     "- prescription.png - Medical - 1 page - added 2026-09-10\n"
     "- hdfc_statement.pdf - Bank - 4 pages - added 2026-09-25\n"
     "- sale_deed.pdf - Property - 12 pages - added 2026-08-01\n"
     "- aadhaar_hindi.pdf - Identity - 1 page - added 2026-09-01"),
    ("list my private identity documents", "Private documents in Identity (1):\n"
     "- passport_scan.pdf - 2 pages - added 2026-09-28 - locked"),
])
def test_list_by_privacy(question, expected):
    assert ask(question) == expected


def test_list_with_nothing_to_show_says_so_plainly():
    everything_public = [CAR, HEALTH]
    assert ask("list my locked documents", everything_public, locked=set()) == "You have no locked documents."
    assert ask("which documents are private", everything_public, locked=set()) == "You have no private documents."
    assert ask("list my private insurance documents", everything_public, locked=set()) == (
        "You have no private documents in Insurance.")


def test_list_of_the_documents_in_a_language_shows_their_languages():
    hindi = "Documents in Hindi (1):\n- aadhaar_hindi.pdf - Identity - Hindi/Marathi - 1 page - added 2026-09-01"
    for question in ("which documents are in Hindi", "list my documents in Hindi", "list Hindi documents",
                     "show me the documents in hindi", "what documents do I have in Hindi",
                     "which documents are in Hindi/Marathi", "which files are in HINDI"):
        assert ask(question).splitlines()[1:] == hindi.splitlines()[1:]
    assert ask("which documents are in Hindi").startswith("Documents in Hindi (1):")
    assert ask("which documents are in Marathi").startswith("Documents in Marathi (1):")
    assert ask("which documents are in Hindi/Marathi").startswith("Documents in Hindi/Marathi (1):")
    assert ask("which documents are in Tamil") == "You have no documents in Tamil."
    english = ask("which documents are in English")
    assert english.startswith("Documents in English (8):") and "aadhaar_hindi.pdf" not in english
    assert "- passport_scan.pdf - Identity - English - 2 pages - added 2026-09-28 - locked" in english


def test_categories_are_listed_with_their_counts_including_empty_ones():
    expected = """Your categories (9):
- Insurance - 2 documents
- Warranty - 1 document
- Medical - 1 document
- Bank - 1 document
- Property - 1 document
- Education - no documents
- Identity - 2 documents
- Other - no documents
- Tax Documents - 1 document"""
    for question in ("what categories do I have", "which categories do I have", "list my categories",
                     "list categories", "show my categories", "show me all my categories",
                     "what are my categories", "what categories are there", "what folders do I have",
                     "can you list my categories please"):
        assert ask(question) == expected


def test_a_long_list_is_cut_with_a_pointer_to_ask_one_category_at_a_time():
    many = [record(f"id-{n}", f"scan_{n:03d}.pdf", "Bank", "2026-01-01T00:00:00+00:00") for n in range(70)]
    answer = ask("list my documents", many, locked=set())
    lines = answer.splitlines()
    assert lines[0] == "Your documents (70):"
    assert lines[1] == "- scan_000.pdf - Bank - 1 page - added 2026-01-01"
    assert lines[60] == "- scan_059.pdf - Bank - 1 page - added 2026-01-01"
    assert lines[61] == '...and 10 more. Ask for one category at a time, for example "list Bank documents".'
    assert len(lines) == 62
    assert ask("list bank documents", many, locked=set()).splitlines()[-1] == "...and 10 more."


# --------------------------------------------------------------------------- #
# One named document
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("question", [
    "when was car_insurance.pdf uploaded",
    "When was car_insurance.pdf uploaded?",
    "when was car_insurance uploaded",
    "when was CAR_INSURANCE.PDF uploaded",
    "when was car insurance uploaded",
    "when was car-insurance.pdf uploaded",
    "when was \"car_insurance.pdf\" uploaded",
    "when was 'car_insurance.pdf' uploaded",
    "when was the car insurance document uploaded",
    "when was my car_insurance.pdf added",
    "when did I upload car_insurance.pdf",
    "when did I upload car_insurance",
    "when did I add car_insurance.pdf",
    "what date was car_insurance.pdf uploaded",
    "on what date was car_insurance.pdf uploaded",
    "what is the upload date of car_insurance.pdf",
    "can you tell me when I uploaded car_insurance.pdf",
])
def test_upload_date_of_a_named_document(question):
    assert ask(question) == "car_insurance.pdf was uploaded on 2026-09-30."


@pytest.mark.parametrize("question, expected", [
    ("how many pages does hdfc_statement.pdf have", "hdfc_statement.pdf has 4 pages."),
    ("How many pages does hdfc_statement have?", "hdfc_statement.pdf has 4 pages."),
    ("how many pages does the hdfc statement have", "hdfc_statement.pdf has 4 pages."),
    ("how many pages does hdfc_statement.pdf contain", "hdfc_statement.pdf has 4 pages."),
    ("how many pages are in hdfc_statement.pdf", "hdfc_statement.pdf has 4 pages."),
    ("how many pages in hdfc_statement.pdf", "hdfc_statement.pdf has 4 pages."),
    ("number of pages in hdfc_statement.pdf", "hdfc_statement.pdf has 4 pages."),
    ("what is the number of pages in hdfc_statement.pdf", "hdfc_statement.pdf has 4 pages."),
    ("what is the page count of hdfc_statement.pdf", "hdfc_statement.pdf has 4 pages."),
    ("page count of hdfc_statement.pdf", "hdfc_statement.pdf has 4 pages."),
    ("how many pages does car_insurance.pdf have", "car_insurance.pdf has 1 page."),
    ("how many pages does sale_deed.pdf have", "sale_deed.pdf has 12 pages."),
])
def test_page_count_of_a_named_document(question, expected):
    assert ask(question) == expected


@pytest.mark.parametrize("question, expected", [
    ("what category is prescription.png in", "prescription.png is in the Medical category."),
    ("What category is prescription.png in?", "prescription.png is in the Medical category."),
    ("what category is prescription in", "prescription.png is in the Medical category."),
    ("what category is prescription", "prescription.png is in the Medical category."),
    ("which category is prescription.png", "prescription.png is in the Medical category."),
    ("which category is car insurance", "car_insurance.pdf is in the Insurance category."),
    ("in which category is prescription.png", "prescription.png is in the Medical category."),
    ("what category does prescription.png belong to", "prescription.png is in the Medical category."),
    ("which category does fridge_warranty.jpg fall under", "fridge_warranty.jpg is in the Warranty category."),
    ("what's the category of hdfc_statement.pdf", "hdfc_statement.pdf is in the Bank category."),
    ("what category is gst_return_2025.pdf in", "gst_return_2025.pdf is in the Tax Documents category."),
    ("what category is passport_scan.pdf in", "passport_scan.pdf is in the Identity category."),
])
def test_category_of_a_named_document(question, expected):
    assert ask(question) == expected


@pytest.mark.parametrize("question, expected", [
    ("is passport_scan.pdf private", "Yes, passport_scan.pdf is private and locked."),
    ("is passport_scan.pdf password protected", "Yes, passport_scan.pdf is private and locked."),
    ("is passport_scan.pdf public", "No, passport_scan.pdf is private."),
    ("is passport_scan.pdf locked", "Yes, passport_scan.pdf is locked."),
    ("Is passport_scan.pdf locked?", "Yes, passport_scan.pdf is locked."),
    ("is passport_scan locked right now", "Yes, passport_scan.pdf is locked."),
    ("is gst_return_2025.pdf private", "Yes, gst_return_2025.pdf is private, but it is unlocked right now."),
    ("is gst_return_2025.pdf locked", "No, gst_return_2025.pdf is private but unlocked right now."),
    ("is gst_return_2025.pdf public", "No, gst_return_2025.pdf is private."),
    ("is car_insurance.pdf private", "No, car_insurance.pdf is public."),
    ("is car_insurance.pdf public", "Yes, car_insurance.pdf is public."),
    ("is car_insurance.pdf locked", "No, car_insurance.pdf is public, so it is not locked."),
])
def test_privacy_of_a_named_document(question, expected):
    assert ask(question) == expected


@pytest.mark.parametrize("question, expected", [
    ("what language is car_insurance.pdf in", "car_insurance.pdf is in English."),
    ("what language is car_insurance.pdf", "car_insurance.pdf is in English."),
    ("what languages is car_insurance.pdf in", "car_insurance.pdf is in English."),
    ("which language is aadhaar_hindi.pdf written in", "aadhaar_hindi.pdf is in Hindi/Marathi."),
    ("in what language is aadhaar_hindi.pdf", "aadhaar_hindi.pdf is in Hindi/Marathi."),
    ("what language does aadhaar_hindi.pdf use", "aadhaar_hindi.pdf is in Hindi/Marathi."),
    ("what is the language of aadhaar_hindi.pdf", "aadhaar_hindi.pdf is in Hindi/Marathi."),
])
def test_language_of_a_named_document(question, expected):
    assert ask(question) == expected


def test_a_document_in_several_languages_lists_them_all():
    bilingual = [record("id-form", "gas_form.pdf", "Other", "2026-05-05T00:00:00+00:00",
                        languages=("English", "Hindi/Marathi"))]
    assert ask("what language is gas_form.pdf in", bilingual, locked=set()) == (
        "gas_form.pdf is in English and Hindi/Marathi.")
    assert ask("what languages are my documents in", bilingual, locked=set()) == (
        "Languages in your documents:\n- English - 1 document\n- Hindi/Marathi - 1 document")
    assert ask("which documents are in Hindi", bilingual, locked=set()).startswith("Documents in Hindi (1):")


def test_a_name_matches_the_file_name_with_or_without_its_extension_and_ignores_case_and_punctuation():
    expected = "sale_deed.pdf has 12 pages."
    for name in ("sale_deed.pdf", "sale_deed", "SALE_DEED.PDF", "Sale Deed", "sale-deed", "sale.deed.pdf",
                 "sale  deed", "sale_deed pdf", "the sale deed", "my sale deed file", "the sale deed document"):
        assert ask(f"how many pages does {name} have") == expected, name


def test_a_name_may_be_part_of_one_file_name_when_only_one_document_matches():
    assert ask("when was my passport uploaded") == "passport_scan.pdf was uploaded on 2026-09-28."
    assert ask("what category is aadhaar in") == "aadhaar_hindi.pdf is in the Identity category."
    assert ask("how many pages does the sale deed have") == "sale_deed.pdf has 12 pages."


def test_an_exact_name_beats_a_longer_name_that_merely_contains_it():
    library = [record("id-1", "insurance.pdf", "Insurance", "2026-01-01T00:00:00+00:00", pages=5),
               record("id-2", "car_insurance.pdf", "Insurance", "2026-01-02T00:00:00+00:00", pages=1)]
    assert ask("how many pages does insurance have", library, locked=set()) == "insurance.pdf has 5 pages."
    assert ask("how many pages does car insurance have", library, locked=set()) == "car_insurance.pdf has 1 page."


def test_an_ambiguous_name_lists_the_matches_and_asks_which_one():
    assert ask("when was insurance uploaded") == (
        "More than one of your documents matches that name. Which one do you mean?\n"
        "- car_insurance.pdf - Insurance - added 2026-09-30\n"
        "- health_insurance.pdf - Insurance - added 2026-09-20")
    twins = [record("id-a", "scan.pdf", "Bank", "2026-02-02T00:00:00+00:00"),
             record("id-b", "scan.pdf", "Other", "2026-03-03T00:00:00+00:00")]
    assert ask("what category is scan.pdf in", twins, locked=set()) == (
        "More than one of your documents matches that name. Which one do you mean?\n"
        "- scan.pdf - Bank - added 2026-02-02\n"
        "- scan.pdf - Other - added 2026-03-03")


def test_an_ambiguous_name_lists_at_most_six_matches():
    many = [record(f"id-{n}", f"statement_{n}.pdf", "Bank", "2026-01-01T00:00:00+00:00") for n in range(9)]
    lines = ask("when was statement uploaded", many, locked=set()).splitlines()
    assert len(lines) == 1 + 6 + 1 and lines[-1] == "...and 3 more."


def test_a_missing_file_name_is_reported_but_a_missing_plain_phrase_goes_to_search():
    assert ask("when was nonexistent.pdf uploaded") == "I couldn't find a document called nonexistent.pdf."
    assert ask("how many pages does tax_2019.pdf have") == "I couldn't find a document called tax_2019.pdf."
    assert ask("what category is my_policy in") == "I couldn't find a document called my_policy."
    assert ask("is missing_file.jpg locked") == "I couldn't find a document called missing_file.jpg."
    assert ask("when was nonexistent.pdf uploaded", [], labels=LABELS) == (
        "I couldn't find a document called nonexistent.pdf.")
    # not clearly a file name: this may be a question about a document's CONTENT
    assert ask("when was my visa uploaded") is None
    assert ask("how many pages does the agreement have") is None
    assert ask("what category is my loan in") is None


def test_a_long_missing_name_is_shortened_in_the_reply():
    answer = ask("when was " + "x" * 120 + ".pdf uploaded")
    assert answer.startswith("I couldn't find a document called xxx") and answer.endswith("....")
    assert len(answer) < 100


def test_how_many_pages_are_in_something_only_counts_for_a_real_file_name():
    library = LIBRARY + [record("id-pol", "policy.pdf", "Insurance", "2026-01-01T00:00:00+00:00", pages=7)]
    assert ask("how many pages are in policy.pdf", library) == "policy.pdf has 7 pages."
    # "the policy" is the shape of a content question, never a library one
    assert ask("how many pages are in the policy", library) is None
    assert ask("how many pages are in my policy", library) is None
    assert ask("number of pages in the policy", library) is None
    assert ask("how many pages does the policy have", library) == "policy.pdf has 7 pages."


def test_a_generic_phrase_is_not_a_document_name():
    for question in ("how many pages does it have", "when was it uploaded", "is this locked",
                     "what category is that in", "how many pages does the file have",
                     "what language is the document in", "when was the pdf uploaded"):
        assert ask(question) is None


def test_a_document_really_named_like_a_generic_word_is_found_by_its_file_name():
    library = [record("id-d", "documents.pdf", "Other", "2026-04-04T00:00:00+00:00", pages=2)]
    assert ask("how many pages does documents.pdf have", library, locked=set()) == "documents.pdf has 2 pages."
    assert ask("how many pages does documents have", library, locked=set()) is None


def test_answers_about_a_locked_document_use_only_its_metadata():
    assert ask("when was passport_scan.pdf uploaded") == "passport_scan.pdf was uploaded on 2026-09-28."
    assert ask("how many pages does passport_scan.pdf have") == "passport_scan.pdf has 2 pages."
    assert ask("what category is passport_scan.pdf in") == "passport_scan.pdf is in the Identity category."
    assert ask("what language is passport_scan.pdf in") == "passport_scan.pdf is in English."


def test_a_field_the_record_lacks_is_reported_as_unknown_not_invented():
    bare = [{"document_id": "id-bare", "filename": "bare.pdf"}]
    assert ask("when was bare.pdf uploaded", bare, locked=set()) == "I don't have an upload date for bare.pdf."
    assert ask("how many pages does bare.pdf have", bare, locked=set()) == "I don't have a page count for bare.pdf."
    assert ask("what category is bare.pdf in", bare, locked=set()) == (
        "I don't have a category recorded for bare.pdf.")
    assert ask("what language is bare.pdf in", bare, locked=set()) == (
        "I don't have a language recorded for bare.pdf.")
    assert ask("is bare.pdf private", bare, locked=set()) == "No, bare.pdf is public."
    assert ask("how many documents do I have", bare, locked=set(), labels=[]) == "You have 1 document."
    assert ask("list my documents", bare, locked=set(), labels=[]) == "Your documents (1):\n- bare.pdf"
    assert ask("what languages are my documents in", bare, locked=set()) == (
        "I don't have language information for your documents.")


# --------------------------------------------------------------------------- #
# "This document", "this category", "here" — the only forms that use the scope
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("question, expected", [
    ("how many pages does this document have", "car_insurance.pdf has 1 page."),
    ("how many pages does this file have", "car_insurance.pdf has 1 page."),
    ("how many pages does this pdf have?", "car_insurance.pdf has 1 page."),
    ("how many pages does the document have", "car_insurance.pdf has 1 page."),
    ("how many pages are in this document", "car_insurance.pdf has 1 page."),
    ("number of pages in this document", "car_insurance.pdf has 1 page."),
    ("what category is this document in", "car_insurance.pdf is in the Insurance category."),
    ("which category is this document", "car_insurance.pdf is in the Insurance category."),
    ("what category does this document belong to", "car_insurance.pdf is in the Insurance category."),
    ("when was this document uploaded", "car_insurance.pdf was uploaded on 2026-09-30."),
    ("when did I upload this document", "car_insurance.pdf was uploaded on 2026-09-30."),
    ("is this document private", "No, car_insurance.pdf is public."),
    ("is this document locked", "No, car_insurance.pdf is public, so it is not locked."),
    ("what language is this document in", "car_insurance.pdf is in English."),
    ("what is this document called", "This document is called car_insurance.pdf."),
    ("what is this file called", "This document is called car_insurance.pdf."),
    ("what is the name of this document", "This document is called car_insurance.pdf."),
    ("what is the file name of this file", "This document is called car_insurance.pdf."),
])
def test_this_document_uses_the_scoped_document(question, expected):
    assert ask(question, scope=DOCUMENT_SCOPE) == expected


@pytest.mark.parametrize("question", [
    "how many pages does this document have",
    "what category is this document in",
    "what is this document called",
    "when was this document uploaded",
    "is this document private",
    "what language is this document in",
])
def test_this_document_without_a_document_scope_goes_to_search(question):
    assert ask(question) is None
    assert ask(question, scope={"type": "all"}) is None
    assert ask(question, scope=CATEGORY_SCOPE) is None
    assert ask(question, scope={"type": "document", "document_id": "deleted"}) is None
    assert ask(question, scope="garbage") is None


@pytest.mark.parametrize("question, expected", [
    ("how many documents are in this category", "You have 2 documents in Insurance."),
    ("how many documents are here", "You have 2 documents in Insurance."),
    ("how many documents do I have here", "You have 2 documents in Insurance."),
    ("how many files are in the current category", "You have 2 documents in Insurance."),
    ("how many documents are in this folder", "You have 2 documents in Insurance."),
    ("list the documents in this category", LIST_INSURANCE),
    ("list documents here", LIST_INSURANCE),
    ("show the documents in this folder", LIST_INSURANCE),
    ("what documents are in this category", LIST_INSURANCE),
    ("what is in this category", LIST_INSURANCE),
    ("what's in here", LIST_INSURANCE),
    ("what do I have here", LIST_INSURANCE),
])
def test_this_category_uses_the_scoped_category(question, expected):
    assert ask(question, scope=CATEGORY_SCOPE) == expected


def test_this_category_in_a_document_scope_means_the_documents_category():
    assert ask("how many documents are in this category", scope=DOCUMENT_SCOPE) == "You have 2 documents in Insurance."
    assert ask("list the documents in this category", scope=DOCUMENT_SCOPE) == LIST_INSURANCE
    # "here" in a document chat is about its contents, not its category
    assert ask("what's in here", scope=DOCUMENT_SCOPE) is None
    assert ask("how many documents are here", scope=DOCUMENT_SCOPE) is None


@pytest.mark.parametrize("question", [
    "how many documents are in this category",
    "list the documents in this category",
    "what is in this category",
    "what's in here",
    "how many documents are here",
    "list documents here",
    "what is in this folder",
])
def test_this_category_without_a_category_scope_goes_to_search(question):
    assert ask(question) is None
    assert ask(question, scope={"type": "all"}) is None
    assert ask(question, scope={"type": "category", "label": "Nonexistent"}) is None
    assert ask(question, scope=["category"]) is None


@pytest.mark.parametrize("scope", [None, {"type": "all"}, CATEGORY_SCOPE, DOCUMENT_SCOPE,
                                   {"type": "document", "document_id": "id-passport"}])
def test_a_question_with_no_explicit_target_is_about_the_whole_library_whatever_the_scope(scope):
    assert ask("how many documents do I have", scope=scope) == COUNT_ALL
    assert ask("list my documents", scope=scope) == LIST_ALL
    assert ask("what documents do I have", scope=scope) == LIST_ALL
    assert ask("which documents are locked", scope=scope).startswith("Locked documents (1):")
    assert ask("what categories do I have", scope=scope).startswith("Your categories (9):")
    assert ask("when was car_insurance.pdf uploaded", scope=scope) == "car_insurance.pdf was uploaded on 2026-09-30."


# --------------------------------------------------------------------------- #
# Recent uploads and languages
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("question", [
    "latest document",
    "newest document",
    "most recent upload",
    "last uploaded document",
    "my latest document",
    "the newest file",
    "what is my latest document",
    "what was my last upload",
    "which is the most recent file",
    "show me my latest upload",
    "what did I last upload",
    "what did I upload last",
    "when did I last upload a document",
    "when did I last upload anything",
])
def test_the_most_recent_upload(question):
    assert ask(question) == "Your most recent upload is car_insurance.pdf (Insurance), uploaded 2026-09-30."


@pytest.mark.parametrize("question", [
    "what did I upload recently",
    "what have I uploaded recently",
    "what did I recently upload",
    "what did I upload lately",
    "recent uploads",
    "recent documents",
    "my latest documents",
    "recently added documents",
    "show me my recent uploads",
    "list my newest files",
])
def test_the_most_recent_uploads_are_the_newest_five(question):
    assert ask(question) == (
        "Your most recent uploads:\n"
        "- car_insurance.pdf - Insurance - 1 page - added 2026-09-30\n"
        "- passport_scan.pdf - Identity - 2 pages - added 2026-09-28 - locked\n"
        "- hdfc_statement.pdf - Bank - 4 pages - added 2026-09-25\n"
        "- health_insurance.pdf - Insurance - 3 pages - added 2026-09-20\n"
        "- prescription.png - Medical - 1 page - added 2026-09-10")


def test_the_most_recent_upload_mentions_when_it_is_locked_and_breaks_ties_by_name():
    library = [record("id-1", "b.pdf", "Bank", "2026-05-05T00:00:00+00:00"),
               record("id-2", "a.pdf", "Bank", "2026-05-05T00:00:00+00:00", private=True)]
    assert ask("latest document", library, locked={"id-2"}) == (
        "Your most recent upload is a.pdf (Bank), uploaded 2026-05-05. It is locked.")
    assert ask("latest document", library, locked=set()) == "Your most recent upload is a.pdf (Bank), uploaded 2026-05-05."


def test_recent_uploads_compare_real_times_not_text_and_ignore_a_bad_timestamp():
    library = [record("id-utc", "utc.pdf", "Bank", "2026-05-05T23:00:00+00:00"),
               record("id-ist", "ist.pdf", "Bank", "2026-05-06T03:00:00+05:30"),   # 21:30 UTC: older
               record("id-naive", "naive.pdf", "Bank", "2026-05-05T10:00:00"),
               record("id-bad", "bad.pdf", "Bank", "not a date")]
    lines = ask("recent uploads", library, locked=set()).splitlines()[1:]
    assert [line.split(" - ")[0] for line in lines] == ["- utc.pdf", "- ist.pdf", "- naive.pdf", "- bad.pdf"]
    assert lines[-1] == "- bad.pdf - Bank - 1 page"    # no date shown for it


@pytest.mark.parametrize("question", [
    "what languages are my documents in",
    "which languages are my documents in",
    "what language are my documents in",
    "which languages are my files written in",
    "what languages do my documents use",
    "what languages do I have documents in",
    "what languages do I have",
])
def test_languages_of_the_whole_library(question):
    assert ask(question) == "Languages in your documents:\n- English - 8 documents\n- Hindi/Marathi - 1 document"


def test_languages_note_documents_without_a_recorded_language():
    library = [record("id-1", "a.pdf", "Bank", "2026-01-01T00:00:00+00:00", languages=()),
               record("id-2", "b.pdf", "Bank", "2026-01-02T00:00:00+00:00", languages=("Tamil",)),
               {"document_id": "id-3", "filename": "c.pdf", "category": "Bank"}]
    assert ask("what languages are my documents in", library, locked=set()) == (
        "Languages in your documents:\n- Tamil - 1 document\nNo language is recorded for 2 documents.")


# --------------------------------------------------------------------------- #
# Hindi and Marathi
# --------------------------------------------------------------------------- #

SMALL = [CAR, PASSPORT]

HINDI_COUNT = [
    "मेरे पास कितने दस्तावेज़ हैं",
    "मेरे पास कितने दस्तावेज़ हैं?",
    "कितने दस्तावेज़ हैं",
    "मेरे कितने दस्तावेज़ हैं",
    "कुल कितने दस्तावेज़ हैं",
    "मेरे पास कुल कितने दस्तावेज़ हैं",
    "कितने दस्तावेज़ हैं मेरे पास",
    "दस्तावेज़ कितने हैं",
    "मेरे पास कितनी फ़ाइलें हैं",
    "मैंने कितने दस्तावेज़ अपलोड किए हैं",
    "मेरे दस्तावेज़ों की संख्या",
    "मेरे दस्तावेज़ों की संख्या कितनी है",
    "दस्तावेज़ों की कुल संख्या बताओ",
    "मेरे पास कितने दस्तावेज़ हैं बताओ",
    "कृपया बताइए मेरे पास कितने दस्तावेज़ हैं",
    "मुझे बताओ मेरे पास कितने दस्तावेज़ हैं।",
]
HINDI_LIST = [
    "मेरे दस्तावेज़ दिखाओ",
    "मेरे दस्तावेज़ दिखाइए",
    "मेरे दस्तावेज़ दिखाएं",
    "मेरे दस्तावेज़ दिखाएँ",
    "मेरे सभी दस्तावेज़ दिखाओ",
    "सभी दस्तावेज़ दिखाओ",
    "दस्तावेज़ दिखाओ",
    "दिखाओ मेरे दस्तावेज़",
    "मुझे मेरे दस्तावेज़ दिखाओ",
    "कृपया मेरे दस्तावेज़ दिखाइए",
    "मेरे दस्तावेज़ों की सूची",
    "मेरे दस्तावेज़ों की सूची दिखाओ",
    "दस्तावेज़ों की सूची",
    "मेरे सभी दस्तावेज़ों की सूची",
    "मेरे पास कौन कौन से दस्तावेज़ हैं",
    "मेरे पास कौन-कौन से दस्तावेज़ हैं",
    "मेरे पास कौन से दस्तावेज़ हैं",
    "मेरी फ़ाइलें दिखाओ",
]
MARATHI_COUNT = [
    "माझ्याकडे किती कागदपत्रे आहेत",
    "माझ्याकडे किती कागदपत्रे आहेत?",
    "किती कागदपत्रे आहेत",
    "माझी किती कागदपत्रे आहेत",
    "एकूण किती कागदपत्रे आहेत",
    "माझ्याकडे एकूण किती कागदपत्रे आहेत",
    "कागदपत्रांची संख्या",
    "माझ्या कागदपत्रांची संख्या",
    "माझ्या कागदपत्रांची एकूण संख्या किती आहे",
    "मी किती कागदपत्रे अपलोड केली आहेत",
    "मला सांगा माझ्याकडे किती कागदपत्रे आहेत",
]
MARATHI_LIST = [
    "माझी कागदपत्रे दाखवा",
    "माझी सर्व कागदपत्रे दाखवा",
    "सर्व कागदपत्रे दाखवा",
    "कागदपत्रे दाखवा",
    "मला माझी कागदपत्रे दाखवा",
    "कागदपत्रांची यादी",
    "माझ्या कागदपत्रांची यादी",
    "माझ्या सर्व कागदपत्रांची यादी",
    "कागदपत्रांची यादी दाखवा",
    "माझ्याकडे कोणती कागदपत्रे आहेत",
    "कोणती कागदपत्रे आहेत",
]

HINDI_COUNT_SMALL = "आपके पास कुल 2 दस्तावेज़ हैं: Insurance में 1, Identity में 1 (इनमें से 1 लॉक है)।"
HINDI_LIST_SMALL = """आपके दस्तावेज़ (2):
- car_insurance.pdf - Insurance - 1 पेज - 2026-09-30 को अपलोड
- passport_scan.pdf - Identity - 2 पेज - 2026-09-28 को अपलोड - लॉक"""
MARATHI_COUNT_SMALL = "तुमच्याकडे एकूण 2 कागदपत्रे आहेत: Insurance मध्ये 1, Identity मध्ये 1 (त्यापैकी 1 लॉक आहे)."
MARATHI_LIST_SMALL = """तुमची कागदपत्रे (2):
- car_insurance.pdf - Insurance - 1 पेज - 2026-09-30 रोजी अपलोड
- passport_scan.pdf - Identity - 2 पेज - 2026-09-28 रोजी अपलोड - लॉक"""


def spellings(question):
    """The same question as different keyboards and OCR-free copy-paste produce
    it: as typed, with no nukta, with the precomposed nukta letters, fully
    decomposed, and with stray zero-width characters."""
    return {
        question,
        question.replace("़", ""),
        question.replace("ज़", "ज़").replace("फ़", "फ़"),
        unicodedata.normalize("NFD", question),
        question.replace(" ", "‍ "),
    }


@pytest.mark.parametrize("question", HINDI_COUNT)
def test_hindi_count_is_answered_in_hindi(question):
    for typed in spellings(question):
        assert ask(typed, SMALL) == HINDI_COUNT_SMALL, typed


@pytest.mark.parametrize("question", HINDI_LIST)
def test_hindi_list_is_answered_in_hindi(question):
    for typed in spellings(question):
        assert ask(typed, SMALL) == HINDI_LIST_SMALL, typed


@pytest.mark.parametrize("question", MARATHI_COUNT)
def test_marathi_count_is_answered_in_marathi(question):
    for typed in spellings(question):
        assert ask(typed, SMALL) == MARATHI_COUNT_SMALL, typed


@pytest.mark.parametrize("question", MARATHI_LIST)
def test_marathi_list_is_answered_in_marathi(question):
    for typed in spellings(question):
        assert ask(typed, SMALL) == MARATHI_LIST_SMALL, typed


def test_hindi_and_marathi_answers_cover_every_count_shape():
    hindi, marathi = "मेरे पास कितने दस्तावेज़ हैं", "माझ्याकडे किती कागदपत्रे आहेत"
    assert ask(hindi, []) == "आपने अभी तक कोई दस्तावेज़ अपलोड नहीं किया है।"
    assert ask(marathi, []) == "तुम्ही अजून कोणतेही कागदपत्र अपलोड केलेले नाही."
    assert ask(hindi, [CAR], locked=set()) == "आपके पास 1 दस्तावेज़ है (Insurance)।"
    assert ask(marathi, [CAR], locked=set()) == "तुमच्याकडे 1 कागदपत्र आहे (Insurance)."
    assert ask(hindi, [PASSPORT]) == "आपके पास 1 दस्तावेज़ है (Identity) (यह लॉक है)।"
    assert ask(marathi, [PASSPORT]) == "तुमच्याकडे 1 कागदपत्र आहे (Identity) (ते लॉक आहे)."
    both_locked = [PASSPORT, HDFC]
    locked = {"id-passport", "id-hdfc"}
    assert ask(hindi, both_locked, locked=locked) == (
        "आपके पास कुल 2 दस्तावेज़ हैं: Bank में 1, Identity में 1 (सभी लॉक हैं)।")
    assert ask(marathi, both_locked, locked=locked) == (
        "तुमच्याकडे एकूण 2 कागदपत्रे आहेत: Bank मध्ये 1, Identity मध्ये 1 (सर्व लॉक आहेत).")
    three = [CAR, PASSPORT, HDFC]
    assert ask(hindi, three, locked=locked) == (
        "आपके पास कुल 3 दस्तावेज़ हैं: Insurance में 1, Bank में 1, Identity में 1 (इनमें से 2 लॉक हैं)।")
    assert ask(marathi, three, locked=locked) == (
        "तुमच्याकडे एकूण 3 कागदपत्रे आहेत: Insurance मध्ये 1, Bank मध्ये 1, Identity मध्ये 1 (त्यापैकी 2 लॉक आहेत).")


def test_hindi_and_marathi_lists_of_an_empty_library_and_a_long_one():
    assert ask("मेरे दस्तावेज़ दिखाओ", []) == "आपने अभी तक कोई दस्तावेज़ अपलोड नहीं किया है।"
    assert ask("माझी कागदपत्रे दाखवा", []) == "तुम्ही अजून कोणतेही कागदपत्र अपलोड केलेले नाही."
    many = [record(f"id-{n}", f"scan_{n:03d}.pdf", "Bank", "2026-01-01T00:00:00+00:00") for n in range(65)]
    hindi = ask("मेरे दस्तावेज़ दिखाओ", many, locked=set()).splitlines()
    marathi = ask("माझी कागदपत्रे दाखवा", many, locked=set()).splitlines()
    assert hindi[0] == "आपके दस्तावेज़ (65):" and hindi[-1] == "...और 5 दस्तावेज़।" and len(hindi) == 62
    assert marathi[0] == "तुमची कागदपत्रे (65):" and marathi[-1] == "...आणखी 5 कागदपत्रे." and len(marathi) == 62


def test_hindi_and_marathi_ask_about_the_whole_library_whatever_the_scope():
    assert ask("मेरे पास कितने दस्तावेज़ हैं", SMALL, scope=CATEGORY_SCOPE) == HINDI_COUNT_SMALL
    assert ask("माझी कागदपत्रे दाखवा", SMALL, scope=DOCUMENT_SCOPE) == MARATHI_LIST_SMALL


# --------------------------------------------------------------------------- #
# Empty, all-locked and one-document libraries; ordering, dates, robustness
# --------------------------------------------------------------------------- #

def test_an_empty_library_says_so_for_every_question_about_it():
    assert ask("how many documents do I have", []) == NOTHING_YET
    assert ask("list my documents", []) == NOTHING_YET
    assert ask("what's in my vault", []) == NOTHING_YET
    assert ask("latest document", []) == NOTHING_YET
    assert ask("what did I upload recently", []) == NOTHING_YET
    assert ask("what languages are my documents in", []) == NOTHING_YET
    assert ask("how many documents are in Insurance", []) == "There are no documents in Insurance yet."
    assert ask("list insurance documents", []) == "There are no documents in Insurance yet."
    assert ask("how many private documents do I have", []) == "You have no private documents."
    assert ask("which documents are in Hindi", []) == "You have no documents in Hindi."
    assert ask("what categories do I have", []).startswith("Your categories (9):")
    assert ask("how many categories do I have", []).startswith("You have 9 categories: Insurance")
    assert answer_library_question("how many documents do I have", None) == NOTHING_YET


def test_a_library_of_only_locked_documents_is_described_by_metadata_alone():
    library = [PASSPORT, record("id-pan", "pan_card.jpg", "Identity", "2026-09-29T00:00:00+00:00", private=True)]
    locked = {"id-passport", "id-pan"}
    assert ask("how many documents do I have", library, locked=locked) == (
        "You have 2 documents: 2 in Identity (all are locked).")
    assert ask("list my documents", library, locked=locked) == (
        "Your documents (2):\n"
        "- pan_card.jpg - Identity - 1 page - added 2026-09-29 - locked\n"
        "- passport_scan.pdf - Identity - 2 pages - added 2026-09-28 - locked")
    assert ask("how many locked documents do I have", library, locked=locked) == "You have 2 locked documents."
    assert ask("how many public documents do I have", library, locked=locked) == "You have no public documents."
    assert ask("how many documents are in Identity", library, locked=locked) == (
        "You have 2 documents in Identity (all are locked).")
    assert ask("latest document", library, locked=locked) == (
        "Your most recent upload is pan_card.jpg (Identity), uploaded 2026-09-29. It is locked.")


def test_a_one_document_library_uses_singular_wording_everywhere():
    assert ask("how many documents do I have", [CAR], locked=set()) == "You have 1 document, in Insurance."
    assert ask("how many documents do I have", [PASSPORT]) == "You have 1 document, in Identity (it is locked)."
    assert ask("list my documents", [CAR], locked=set()) == (
        "Your documents (1):\n- car_insurance.pdf - Insurance - 1 page - added 2026-09-30")
    assert ask("how many private documents do I have", [PASSPORT]) == "You have 1 private document (it is locked)."
    assert ask("how many pages does car_insurance.pdf have", [CAR], locked=set()) == "car_insurance.pdf has 1 page."
    assert ask("what languages are my documents in", [CAR], locked=set()) == (
        "Languages in your documents:\n- English - 1 document")


def test_documents_are_ordered_by_category_order_then_file_name_ignoring_case():
    library = [record("id-1", "b_statement.pdf", "Bank", "2026-01-01T00:00:00+00:00"),
               record("id-2", "A_statement.pdf", "Bank", "2026-01-02T00:00:00+00:00"),
               record("id-3", "zebra.pdf", "Insurance", "2026-01-03T00:00:00+00:00"),
               record("id-4", "Apple.pdf", "Insurance", "2026-01-04T00:00:00+00:00"),
               record("id-5", "notes.pdf", "Other", "2026-01-05T00:00:00+00:00")]
    names = [line.split(" - ")[0][2:] for line in ask("list my documents", library, locked=set()).splitlines()[1:]]
    assert names == ["Apple.pdf", "zebra.pdf", "A_statement.pdf", "b_statement.pdf", "notes.pdf"]
    reordered = ["Other", "Bank", "Insurance"]
    names = [line.split(" - ")[0][2:]
             for line in ask("list my documents", library, locked=set(), labels=reordered).splitlines()[1:]]
    assert names == ["notes.pdf", "A_statement.pdf", "b_statement.pdf", "Apple.pdf", "zebra.pdf"]
    assert ask("how many documents do I have", library, locked=set(), labels=reordered) == (
        "You have 5 documents: 1 in Other, 2 in Bank and 2 in Insurance.")


def test_a_document_filed_under_a_category_missing_from_the_labels_still_counts():
    library = [CAR, record("id-x", "stray.pdf", "Old Category", "2026-01-01T00:00:00+00:00")]
    assert ask("how many documents do I have", library, locked=set(), labels=["Insurance"]) == (
        "You have 2 documents: 1 in Insurance and 1 in Old Category.")
    assert ask("list old category documents", library, locked=set(), labels=["Insurance"]) == (
        "Old Category (1 document):\n- stray.pdf - 1 page - added 2026-01-01")
    assert ask("how many documents do I have", library, locked=set(), labels=None) == (
        "You have 2 documents: 1 in Insurance and 1 in Old Category.")


def test_the_answer_does_not_depend_on_the_order_of_the_records():
    shuffled = list(LIBRARY)
    random.Random(7).shuffle(shuffled)
    for question in ("list my documents", "how many documents do I have", "what did I upload recently",
                     "which documents are in English", "what categories do I have", "when was insurance uploaded"):
        assert ask(question, shuffled) == ask(question, LIBRARY), question


def test_the_records_are_never_modified():
    before = copy.deepcopy(LIBRARY)
    for question in ("list my documents", "how many documents do I have", "latest document",
                     "what language is aadhaar_hindi.pdf in", "मेरे दस्तावेज़ दिखाओ"):
        ask(question)
    assert LIBRARY == before


def test_locked_ids_may_be_any_iterable():
    expected = ask("how many locked documents do I have")
    assert expected == "You have 1 locked document."
    for locked in (["id-passport"], ("id-passport",), frozenset({"id-passport"}), iter(["id-passport"])):
        assert ask("how many locked documents do I have", locked=locked) == expected
    assert ask("how many locked documents do I have", locked=None) == "You have no locked documents."
    assert ask("how many locked documents do I have", locked={"not-a-document"}) == "You have no locked documents."


def test_uploaded_at_is_formatted_as_a_plain_date():
    cases = {"2026-09-30T10:11:12.123456+00:00": "2026-09-30", "2026-09-30T23:59:59-08:00": "2026-09-30",
             "2026-09-30": "2026-09-30", "2026-09-30 10:11:12": "2026-09-30", "  2026-09-30T00:00:00Z": "2026-09-30"}
    for stamp, day in cases.items():
        item = [record("id-1", "a.pdf", "Bank", stamp)]
        assert ask("when was a.pdf uploaded", item, locked=set()) == f"a.pdf was uploaded on {day}.", stamp
    for stamp in ("", None, "yesterday", 20260930):
        item = [record("id-1", "a.pdf", "Bank", stamp)]
        assert ask("when was a.pdf uploaded", item, locked=set()) == "I don't have an upload date for a.pdf."


def test_malformed_records_and_arguments_never_raise():
    messy = [None, "a string", {"document_id": "x"}, {"filename": ""}, {"filename": 7},
             {"document_id": ["unhashable"], "filename": "weird.pdf", "category": 5, "page_count": True,
              "languages": "English", "uploaded_at": ["x"], "visibility": None},
             {"document_id": "id-ok", "filename": "ok.pdf", "category": " Bank ", "languages": [None, "", " Tamil ", "Tamil"],
              "page_count": -3}]
    assert ask("how many documents do I have", messy, locked={"x", 1, None}, labels=[None, "", "Bank", "bank", 3]) == (
        "You have 2 documents: 1 in Bank.")
    assert ask("list my documents", messy, locked=set()) == (
        "Your documents (2):\n- ok.pdf - Bank\n- weird.pdf")
    assert ask("what languages are my documents in", messy) == "Languages in your documents:\n- Tamil - 1 document\nNo language is recorded for 1 document."
    assert ask("how many pages does ok.pdf have", messy) == "I don't have a page count for ok.pdf."
    for question in (None, 5, b"bytes", ["how many documents"], "", "   ", "?", "।"):
        assert ask(question) is None
    assert ask("how many documents do I have", "not a list") == NOTHING_YET
    assert ask("how many documents do I have", LIBRARY, scope=12) == COUNT_ALL
    # labels that aren't a list are ignored: the records' own categories are used, by name
    assert ask("how many documents do I have", LIBRARY, labels="Insurance") == (
        "You have 9 documents: 1 in Bank, 2 in Identity, 2 in Insurance, 1 in Medical, 1 in Property, "
        "1 in Tax Documents and 1 in Warranty (1 is locked).")


def test_a_category_label_is_matched_ignoring_case_and_punctuation_and_keeps_its_own_spelling():
    labels = ["Insurance", "Kids' School (2026)", "R&D notes"]
    library = [record("id-1", "fees.pdf", "Kids' School (2026)", "2026-01-01T00:00:00+00:00"),
               record("id-2", "idea.pdf", "R&D notes", "2026-01-02T00:00:00+00:00")]
    for question in ("how many documents are in kids school 2026", "how many documents are in the KIDS' SCHOOL (2026) folder",
                     "how many kids school 2026 documents do I have"):
        assert ask(question, library, labels=labels, locked=set()) == "You have 1 document in Kids' School (2026)."
    assert ask("list r&d notes documents", library, labels=labels, locked=set()) == (
        "R&D notes (1 document):\n- idea.pdf - 1 page - added 2026-01-02")


def test_a_category_named_like_a_document_noun_does_not_hijack_the_whole_library():
    library = [CAR, record("id-x", "a.pdf", "Documents", "2026-01-01T00:00:00+00:00")]
    labels = ["Insurance", "Documents"]
    assert ask("how many documents do I have", library, labels=labels, locked=set()) == (
        "You have 2 documents: 1 in Insurance and 1 in Documents.")
    assert ask("how many documents are in Documents", library, labels=labels, locked=set()) == (
        "You have 1 document in Documents.")


def test_private_beats_a_category_of_the_same_name_in_front_of_a_noun_but_not_after_in():
    library = [CAR, record("id-x", "a.pdf", "Private", "2026-01-01T00:00:00+00:00", private=True)]
    labels = ["Insurance", "Private"]
    assert ask("how many private documents do I have", library, labels=labels, locked={"id-x"}) == (
        "You have 1 private document (it is locked).")
    assert ask("how many documents are in Private", library, labels=labels, locked={"id-x"}) == (
        "You have 1 document in Private (it is locked).")
    assert ask("how many documents are in the private category", library, labels=labels, locked={"id-x"}) == (
        "You have 1 document in Private (it is locked).")


def test_a_question_longer_than_a_library_question_is_never_one():
    assert ask("how many documents do I have " + "really " * 40) is None
    assert ask("list " + "my documents and " * 20 + "my documents") is None


# --------------------------------------------------------------------------- #
# What must NOT be answered here: content and general questions
# --------------------------------------------------------------------------- #

NOT_LIBRARY_QUESTIONS = [
    # the examples the feature was specified with
    "what medicines are in my prescription",
    "list the key points",
    "what documents do I need to renew my passport",
    "list the documents required for a home loan",
    "what is my policy number",
    "summarize my documents",
    "which document has policy number MSI/MOT/2026/220987",
    "how many pages are in the policy",
    "what is my bank balance",
    "tell me about my documents",
    # "for"/"about" ask what is RELEVANT, which only document search can tell
    "what documents do I have for car insurance",
    "what documents do I have for insurance",
    "what documents do I have about insurance",
    "which documents do I have related to my passport",
    "how many documents do I have for my home loan",
    "how many documents do I have about my car",
    # asking what a document CONTAINS is never a library question
    "what is in my insurance documents",
    "what's in my medical documents",
    "what is in my documents",
    "what's in my bank documents",
    "what is in car_insurance.pdf",
    "what's in passport_scan.pdf",
    "what is in this document",
    "what does this document say",
    "what is this document about",
    "what is in my bank",
    "what is in the insurance",
    "what is in my prescription",
    "what is in the policy",
    "what's in my account",
    "what is in my wallet",
    # facts inside documents
    "when does my insurance expire",
    "what is the expiry date of my car insurance",
    "what is the premium amount",
    "who is the nominee",
    "when was the policy issued",
    "when is my next premium due",
    "what is the account number",
    "what is my name",
    "show me my policy number",
    "show the account number",
    "list the medicines",
    "what is the ifsc code",
    "how many private hospitals are in my policy network",
    "how many documents are in the car insurance policy",
    "how many pages are in this policy",
    "how many pages does it have",
    "is it locked",
    "is my passport valid",
    "is the premium public",
    "is this policy active",
    "when was the accident",
    "when was my policy uploaded",
    "how many pages does the agreement have",
    "what category is my loan in",
    "what category of insurance is this",
    "which category does insurance fall under in tax law",
    "what language is spoken in Goa",
    "what languages do you speak",
    # extra words around a library-sounding phrase
    "list my documents and summarize them",
    "list all documents that expire this year",
    "which documents are expiring soon",
    "which documents mention insurance",
    "how many documents mention insurance",
    "what documents do I have that expire this year",
    "show me the car insurance documents",
    "list my documents in car_insurance.pdf",
    "which documents are in my name",
    "which documents are in English and Hindi",
    "how many documents do I have in insurance and bank",
    "how many documents can I upload",
    "how many files can I upload at once",
    "how many documents are required for a passport",
    "how many documents are needed",
    "how many documents does a visa application need",
    "what documents are needed for admission",
    "list of documents for loan",
    "what files do I need to submit",
    "what files are required for a visa",
    "list the files you need to submit",
    "how many files should I attach",
    "give me a summary of my documents",
    "give me the details of my insurance",
    "what did I upload yesterday",
    "what did I upload last month",
    "what did I spend last month",
    "latest news",
    "what is the last date to renew my policy",
    "show me the latest statement balance",
    # nouns without the word "documents": may well ask for contents
    "show my insurance",
    "what insurance do I have",
    "how many receipts do I have",
    "list my bank",
    "how many insurance do I have",
    # a yes/no about existing is not a listing
    "do I have any insurance documents",
    "do I have a passport",
    "is there a document called car_insurance.pdf",
    # general chat and other things
    "hello",
    "thanks",
    "what can you do",
    "how are you",
    "what is the capital of France",
    "explain photosynthesis",
    "what do I have to pay",
    "what do I have to do next",
    "how many days are in a leap year",
    "how many categories of insurance are there",
    "list the planets",
    "show me the money",
    "what is a document",
    "who uploaded this",
    "documents",
    "my documents",
    "how many",
    "list",
    "what",
    "files",
    "categories",
    # Hindi and Marathi content questions
    "मेरे बीमा दस्तावेज़ में पॉलिसी नंबर क्या है",
    "दस्तावेज़ों का सारांश दिखाओ",
    "मेरे दस्तावेज़ों की सूची में क्या है",
    "इस फ़ाइल में कितने दस्तावेज़ हैं",
    "दस्तावेज़ कितने पेज का है",
    "मेरा बैंक बैलेंस कितना है",
    "मेरी पॉलिसी कब खत्म होगी",
    "कितने दस्तावेज़ चाहिए पासपोर्ट के लिए",
    "होम लोन के लिए कौन से दस्तावेज़ चाहिए",
    "पासपोर्ट रिन्यू करने के लिए कितने दस्तावेज़ लगते हैं",
    "मेरे दस्तावेज़ों का सारांश बताओ",
    "माझ्या कागदपत्रांचा सारांश दाखवा",
    "कागदपत्रात काय आहे",
    "माझी पॉलिसी कधी संपते",
    "पासपोर्टसाठी किती कागदपत्रे लागतात",
    "होम लोनसाठी कोणती कागदपत्रे लागतात",
    "माझा बँक बॅलन्स किती आहे",
    "नमस्ते",
    "धन्यवाद",
]


def test_there_are_plenty_of_negative_examples():
    assert len(NOT_LIBRARY_QUESTIONS) >= 100 and len(set(NOT_LIBRARY_QUESTIONS)) == len(NOT_LIBRARY_QUESTIONS)


@pytest.mark.parametrize("question", NOT_LIBRARY_QUESTIONS)
def test_content_and_general_questions_go_to_document_search(question):
    # whatever the library looks like and wherever the chat is scoped
    for records, locked in ((LIBRARY, LOCKED), ([], set()), ([PASSPORT, GST], {"id-passport", "id-gst"})):
        for scope in (None, {"type": "all"}, CATEGORY_SCOPE, DOCUMENT_SCOPE):
            assert ask(question, records, locked=locked, scope=scope) is None, (question, scope)


def test_words_that_merely_look_like_library_words_do_not_hijack_a_question_about_a_named_policy():
    library = LIBRARY + [record("id-pol", "policy.pdf", "Insurance", "2026-01-01T00:00:00+00:00"),
                         record("id-loan", "home_loan.pdf", "Bank", "2026-01-02T00:00:00+00:00")]
    for question in ("list the documents required for a home loan", "what documents do I need for the home loan",
                     "what is my policy number", "how many pages are in the policy",
                     "which document has policy number MSI/MOT/2026/220987", "what is the home loan interest rate"):
        assert ask(question, library) is None, question


# --------------------------------------------------------------------------- #
# Privacy: locked documents by metadata only; nothing but the records' own
# words and fixed templates is ever produced
# --------------------------------------------------------------------------- #

SECRETS = ("SECRET-PASSPORT-Z1234567", "zz_stored_name_secret", "doc-id-secret-1", "SECRET-OCR-TEXT")

LIBRARY_QUESTIONS = [
    "how many documents do I have", "how many documents are in Identity", "how many private documents do I have",
    "how many locked documents do I have", "how many public documents do I have", "how many categories do I have",
    "how many documents are in Hindi", "list my documents", "show me my documents", "what documents do I have",
    "what's in my vault", "list documents in Identity", "what is in the Identity category", "what's in Bank",
    "which documents are private", "which documents are locked", "list my public documents",
    "what categories do I have", "list my categories", "when was passport_scan.pdf uploaded",
    "how many pages does passport_scan.pdf have", "what category is passport_scan.pdf in",
    "is passport_scan.pdf private", "is passport_scan.pdf locked", "is passport_scan.pdf public",
    "what language is passport_scan.pdf in", "what language is aadhaar_hindi.pdf in",
    "what did I upload recently", "latest document", "most recent upload", "what languages are my documents in",
    "which documents are in English", "which documents are in Hindi", "which documents are in Tamil",
    "when was insurance uploaded", "when was nonexistent.pdf uploaded", "how many pages does this document have",
    "what category is this document in", "what is this document called", "how many documents are in this category",
    "list the documents in this category", "what's in here",
    "मेरे पास कितने दस्तावेज़ हैं", "मेरे दस्तावेज़ दिखाओ", "माझ्याकडे किती कागदपत्रे आहेत", "माझी कागदपत्रे दाखवा",
]


def leaky_library():
    """The standard library, but every record carries fields a real answer
    must never print, and the locked passport's "content" is among them."""
    leaky = copy.deepcopy(LIBRARY)
    for item in leaky:
        item["stored_name"] = "zz_stored_name_secret_" + item["document_id"]
        item["text"] = "SECRET-OCR-TEXT " + item["filename"]
        item["pages"] = [{"page_number": 1, "text": "SECRET-PASSPORT-Z1234567"}]
    leaky[7]["document_id"] = "doc-id-secret-1"    # the locked passport
    return leaky


@pytest.mark.parametrize("scope", [None, {"type": "document", "document_id": "doc-id-secret-1"},
                                   {"type": "category", "label": "Identity"}])
def test_no_answer_ever_shows_ids_stored_names_or_document_text(scope):
    library = leaky_library()
    answers = [ask(question, library, locked={"doc-id-secret-1"}, scope=scope) for question in LIBRARY_QUESTIONS]
    assert sum(answer is not None for answer in answers) >= 40    # only the "this ..." forms need a scope
    for question, answer in zip(LIBRARY_QUESTIONS, answers):
        for secret in (*SECRETS, "id-car", "id-hdfc", "id-gst", "stored_"):
            assert answer is None or secret not in answer, (question, secret)


def test_a_locked_document_is_only_ever_described_by_its_listed_metadata():
    library = leaky_library()
    lines = [line for line in ask("list my documents", library, locked={"doc-id-secret-1"}).splitlines()
             if "passport_scan.pdf" in line]
    assert lines == ["- passport_scan.pdf - Identity - 2 pages - added 2026-09-28 - locked"]
    for question in ("what is the number on passport_scan.pdf", "what does passport_scan.pdf say",
                     "what is my passport number", "summarize passport_scan.pdf",
                     "what is in passport_scan.pdf"):
        assert ask(question, library, locked={"doc-id-secret-1"}) is None, question


# Every word the fixed templates use, apart from the records' own words. A new
# template word has to be added here on purpose, which is the point.
ENGLISH_TEMPLATE_WORDS = set("""
a added an and any are ask at but called categories category count date do document documents don't
example for has have haven't i in information is it language languages list locked matches mean more
most name no not now of on one page pages private public recent recorded right so than that the there
this time unlocked upload uploaded uploads was which yes yet you your
""".split())
# "which documents are in Tamil" names the language the user asked about.
KNOWN_LANGUAGE_NAMES = {"english", "hindi", "marathi", "bengali", "assamese", "gujarati", "kannada",
                        "malayalam", "odia", "punjabi", "tamil", "telugu"}
INDIC_TEMPLATE_WORDS = set("""
आपके आपने अभी तक कोई दस्तावेज़ अपलोड नहीं किया है हैं पास कुल में इनमें से लॉक यह सभी पेज को और
तुम्ही अजून कोणतेही कागदपत्र केलेले नाही तुमच्याकडे एकूण कागदपत्रे आहेत आहे मध्ये त्यापैकी ते सर्व तुमची रोजी आणखी
""".split())
_WORD = re.compile(r"[^\s:;,.()/\-।?\"]+")


def words_of(text):
    return {word.casefold() for word in _WORD.findall(text)}


def vocabulary_of(records, labels):
    allowed = set()
    for item in records:
        for field in (item["filename"], item["category"], item["uploaded_at"][:10], str(item["page_count"])):
            allowed |= words_of(field)
        for language in item["languages"]:
            allowed |= words_of(language)
    for label in labels:
        allowed |= words_of(label)
    return allowed | {str(n) for n in range(100)}


def test_every_answer_is_made_only_of_the_records_words_and_fixed_template_words():
    allowed = (ENGLISH_TEMPLATE_WORDS | KNOWN_LANGUAGE_NAMES | INDIC_TEMPLATE_WORDS
               | vocabulary_of(LIBRARY, LABELS))
    for question in LIBRARY_QUESTIONS:
        for scope in (None, DOCUMENT_SCOPE, CATEGORY_SCOPE):
            answer = ask(question, scope=scope)
            if answer is None or answer.startswith("I couldn't find a document called"):
                continue    # the one answer that repeats the user's own words
            unexpected = words_of(answer) - allowed
            assert not unexpected, (question, sorted(unexpected))


def test_the_only_answer_that_repeats_the_question_is_the_missing_file_name_one():
    answer = ask("when was Quarterly_Report_FINAL.pdf uploaded")
    assert answer == "I couldn't find a document called Quarterly_Report_FINAL.pdf."
    for question in ("how many documents do I have please", "can you tell me how many documents I have thanks",
                     "hey could you kindly list my documents now"):
        answer = ask(question)
        assert answer is not None and not words_of(answer) & {"please", "thanks", "hey", "could", "kindly", "tell"}


# --------------------------------------------------------------------------- #
# The function stays pure
# --------------------------------------------------------------------------- #

def test_the_module_imports_only_the_standard_library():
    """No Flask, session, models or files: it may be called before anything
    expensive, and it cannot reach another user's data."""
    tree = ast.parse(inspect.getsource(catalog))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"__future__", "re", "unicodedata", "collections", "dataclasses", "datetime",
                        "functools"}


def test_answering_reads_no_files_and_needs_no_clock(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("catalog must not touch files or the clock")

    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr("time.time", forbidden)
    monkeypatch.setattr("time.localtime", forbidden)
    assert ask("how many documents do I have") == COUNT_ALL
    assert ask("what did I upload recently").startswith("Your most recent uploads:")
    assert ask("when was car_insurance.pdf uploaded") == "car_insurance.pdf was uploaded on 2026-09-30."


def test_the_same_question_always_gets_the_same_answer():
    for question in LIBRARY_QUESTIONS:
        assert ask(question) == ask(question)

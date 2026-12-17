"""
A born-digital PDF already contains its text, so reading that beats rendering
and OCR'ing every page (modules/ocr_pipeline._text_layer_page). It is used only
for pages that are plainly Latin-script text; scans, photos, other scripts and
anything doubtful are still OCR'd exactly as before.

OCR itself is replaced by a recorder here — what is tested is WHICH pages go to
it. (The text layer's output was compared with real OCR of a real PDF by hand:
99-100% of the words, the same layout.)
"""

from __future__ import annotations

import io
from types import SimpleNamespace

import pymupdf
import pytest
from PIL import Image

import config
from modules import ocr_pipeline

FIELDS = [("Insurance Provider", "Metro Shield Insurance Ltd."),
          ("Policy Number", "MSI/MOT/2026/220987"),
          ("Policy Holder", "Om Bhutkar"),
          ("Vehicle", "Maruti Suzuki Baleno Zeta"),
          ("Registration Number", "MH 12 QR 4488"),
          ("Start Date", "10-Feb-2026"),
          ("Expiry Date", "09-Feb-2027"),
          ("Premium", "Rs. 14,780")]


@pytest.fixture()
def ocr_calls(monkeypatch):
    calls = []

    def fake_ocr(image_path, **kwargs):
        calls.append(image_path)
        return {"text": "OCR TEXT", "confidence": 0.5, "line_count": 1}

    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text", fake_ocr)
    return calls


def _text_page(doc, fields=FIELDS):
    page = doc.new_page(width=612, height=792)
    y = 60
    for label, value in fields:
        page.insert_text((50, y), f"{label}:", fontsize=11)
        page.insert_text((260, y), value, fontsize=11)
        y += 22
    return page


def _png_bytes(size=(200, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "grey").save(buf, format="PNG")
    return buf.getvalue()


def _save(doc, tmp_path) -> str:
    path = str(tmp_path / "doc.pdf")
    doc.save(path)
    doc.close()
    return path


def test_a_born_digital_page_is_read_without_ocr(tmp_path, ocr_calls):
    doc = pymupdf.open()
    _text_page(doc)
    pages = ocr_pipeline.process_document(_save(doc, tmp_path), "policy.pdf")

    assert ocr_calls == []
    (page,) = pages
    assert page["source"] == "text_layer" and page["confidence"] == 1.0 and page["page_number"] == 1
    # Label and value stay on ONE line, in the engine's own page layout, so the
    # field parsing downstream sees what it would have seen from OCR.
    line = next(l for l in page["text"].splitlines() if "Policy Number" in l)
    assert "MSI/MOT/2026/220987" in line
    assert page["line_count"] >= len(FIELDS) * 2


def test_a_blank_page_still_goes_to_ocr(tmp_path, ocr_calls):
    doc = pymupdf.open()
    doc.new_page()
    (page,) = ocr_pipeline.process_document(_save(doc, tmp_path), "blank.pdf")
    assert len(ocr_calls) == 1
    assert page["text"] == "OCR TEXT" and "source" not in page


def test_a_page_with_only_a_few_words_goes_to_ocr(tmp_path, ocr_calls):
    doc = pymupdf.open()
    _text_page(doc, FIELDS[:2])          # ~8 words: a caption on a scan, not a text page
    ocr_pipeline.process_document(_save(doc, tmp_path), "few.pdf")
    assert len(ocr_calls) == 1


def test_a_scan_with_a_text_layer_goes_to_ocr(tmp_path, ocr_calls):
    """A full-page image with text on top is a scan: that text came from some
    other OCR engine, so this one reads it."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(page.rect, stream=_png_bytes())
    y = 60
    for label, value in FIELDS:
        page.insert_text((50, y), f"{label}: {value}", fontsize=11)
        y += 22
    ocr_pipeline.process_document(_save(doc, tmp_path), "scan.pdf")
    assert len(ocr_calls) == 1


def test_a_small_logo_does_not_force_ocr(tmp_path, ocr_calls):
    doc = pymupdf.open()
    page = _text_page(doc)
    page.insert_image(pymupdf.Rect(480, 20, 560, 60), stream=_png_bytes((80, 40)))
    (result,) = ocr_pipeline.process_document(_save(doc, tmp_path), "logo.pdf")
    assert ocr_calls == [] and result["source"] == "text_layer"


def test_pages_are_taken_from_the_right_source_and_keep_their_order(tmp_path, ocr_calls):
    doc = pymupdf.open()
    _text_page(doc)
    doc.new_page()                        # nothing to read: OCR
    _text_page(doc)
    pages = ocr_pipeline.process_document(_save(doc, tmp_path), "mixed.pdf")
    assert [p["page_number"] for p in pages] == [1, 2, 3]
    assert [p.get("source") for p in pages] == ["text_layer", None, "text_layer"]
    assert len(ocr_calls) == 1


def test_the_text_layer_can_be_switched_off(tmp_path, ocr_calls, monkeypatch):
    monkeypatch.setattr(config, "PDF_USE_TEXT_LAYER", False)
    doc = pymupdf.open()
    _text_page(doc)
    ocr_pipeline.process_document(_save(doc, tmp_path), "off.pdf")
    assert len(ocr_calls) == 1


# --------------------------------------------------------------------------- #
# Pages whose text layer must not be trusted (a fake page: PyMuPDF can't easily
# write Devanagari with a legacy, broken font — which is the real-world case)
# --------------------------------------------------------------------------- #

def _fake_page(words):
    return SimpleNamespace(
        get_text=lambda kind: [(i * 10.0, 0.0, i * 10.0 + 8, 10.0, w, 0, 0, i) for i, w in enumerate(words)],
        rect=SimpleNamespace(width=612, height=792),
        get_image_info=lambda: [])


def test_a_page_of_marathi_text_is_ocrd_not_read_from_its_layer():
    marathi = ["स्पर्धेत", "एकूण", "किती", "संघ", "सहभागी", "आहेत"] * 5
    assert ocr_pipeline._text_layer_page(_fake_page(marathi), 1) is None


def test_a_page_whose_text_layer_did_not_decode_is_ocrd():
    garbage = ["Policy", "����"] * 15
    assert ocr_pipeline._text_layer_page(_fake_page(garbage), 1) is None


def test_a_page_of_english_words_is_read_from_its_layer():
    page = ocr_pipeline._text_layer_page(_fake_page(["Registration", "Fee"] * 15), 3)
    assert page["page_number"] == 3 and "Registration" in page["text"]

"""
Multilingual OCR: any supported language or script, mixed on one page, with no
language chosen by the user.

Two halves:

  * FAST tests (every `pytest` run): the routing decisions with fake recognisers,
    language identification, Unicode validation, result formatting, and how an
    upload stores and shows what the OCR found. They pin the failure modes found
    on the real samples (a Tamil line read as Latin junk; a short digits-only
    reading beating the full line; Latin look-alikes of Cyrillic; the Kannada
    model reading Telugu; an unsupported script read as plausible Hindi).

  * REAL OCR tests (`pytest -m real_ocr`, or RUN_REAL_OCR=1): the actual PaddleOCR
    models on the 35 images in tests/data/ocr_samples (manifest.json is the ground
    truth), plus rotated, blurred, tabular and multi-page variants. They check the
    text, the SCRIPT of the text (Tamil must come out as Tamil characters), the
    language labels, and that scripts no PaddleOCR model covers are flagged rather
    than passed off as text. Needs `py setup_ocr_models.py` first; takes minutes.
"""

from __future__ import annotations

import difflib
import io
import json
import os
import unicodedata
from functools import lru_cache

import numpy as np
import pytest
from PIL import Image

from modules import ocr_pipeline
from ocr import engine, language_id, languages, processor, result_formatter, settings, validation
from tests import helpers

SAMPLES = os.path.join(os.path.dirname(__file__), "data", "ocr_samples")
MANIFEST = json.load(open(os.path.join(SAMPLES, "manifest.json"), encoding="utf-8"))["samples"]
BY_ID = {s["id"]: s for s in MANIFEST}


def L(code: str) -> languages.Language:
    return languages.get(code)


# --------------------------------------------------------------------------- #
# Scripts and language names
# --------------------------------------------------------------------------- #

def test_every_script_the_app_must_handle_is_known():
    for script, sample in (("tamil", "ள"), ("telugu", "ళ"), ("kannada", "ಳ"), ("bengali", "ব"), ("gujarati", "ગ"),
                           ("gurmukhi", "ਗ"), ("malayalam", "ള"), ("devanagari", "न"), ("arabic", "ع"),
                           ("cyrillic", "д"), ("greek", "α"), ("thai", "ก"), ("hangul", "한"), ("han", "中"),
                           ("kana", "あ"), ("latin", "a")):
        assert languages.char_script(sample) == script, script


def test_scripts_no_ocr_model_covers_are_known_but_not_offered():
    assert {l.code for l in languages.UNSUPPORTED_LANGUAGES} == {"bn", "gu", "pa", "ml"}
    assert not {"bengali", "gujarati", "gurmukhi", "malayalam"} & languages.OCR_SCRIPTS
    for code in ("bn", "gu", "pa", "ml"):
        assert languages.get(code) is None                    # never a candidate model
        assert languages.label_for(code) in ("Bengali", "Gujarati", "Punjabi", "Malayalam")


def test_codes_are_reported_as_iso_and_labelled_in_english():
    assert languages.iso_code("ka") == "kn" and languages.label_for("kn") == "Kannada"
    assert languages.iso_code("japan") == "ja" and languages.label_for("ja") == "Japanese"
    assert languages.iso_code("ta") == "ta" and languages.is_rtl("ur") and not languages.is_rtl("ta")


def test_the_shared_english_model_writes_chinese_and_japanese_too():
    """PP-OCRv6_medium_rec reads Latin, Chinese and Japanese. Declaring it Latin-only
    made a perfect reading of Chinese look like a script mismatch, so Latin junk beat it."""
    assert L("en").match("中华人民共和国政府") == 1.0
    assert L("en").match("日本国政府のお知らせ") == 1.0
    assert L("ta").match("தமிழ்நாடு அரசு") == 1.0
    assert L("ta").match("விலைப்பட்டியல் எண்: INV-2026-0042") > 0.9      # a Tamil form with a Latin code in it
    assert L("ta").match("Policy Number") == pytest.approx(0.5)  # Latin counts for half in a non-Latin model
    assert L("ta").match("विलम्ब") == 0.0                        # Devanagari is no Tamil reading
    assert L("hi").match("12-03-1990") == 1.0                    # digits fit every model


# --------------------------------------------------------------------------- #
# Which language, given the script
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("sample_id", [s["id"] for s in MANIFEST if s["id"] in (
    "hi", "mr", "ne", "sa", "ur", "ar", "fa", "ru", "uk", "fr", "de", "es", "pt", "it", "en")])
def test_the_language_is_named_from_the_text_of_each_sample(sample_id):
    sample = BY_ID[sample_id]
    script = sample["scripts"][0]
    assert language_id.identify(script, "\n".join(sample["lines"])) == sample["languages"][0]


def test_without_evidence_a_shared_script_gets_its_most_common_language():
    assert language_id.identify("devanagari", "12345") == "hi"
    assert language_id.identify("arabic", "") == "ar"
    assert language_id.identify("latin", "Ramesh Kumar") == "en"
    assert language_id.identify("tamil", "அரசு") == "ta"          # one language, one script
    assert language_id.identify(None, "x", "en") == "en"


def test_a_stray_foreign_word_does_not_relabel_an_english_page():
    assert language_id.identify("latin", "Name: de la Cruz, Date: 15-03-1990") == "en"


def test_a_single_line_needs_clear_evidence_to_override_the_page():
    page_language = "hi"
    assert language_id.identify("devanagari", "पता: पुणे", page_language, margin=2) == "hi"          # one marker: not enough
    assert language_id.identify("devanagari", "महाराष्ट्र शासन", page_language, margin=2) == "mr"    # two markers


# --------------------------------------------------------------------------- #
# Unicode validation
# --------------------------------------------------------------------------- #

def test_real_text_in_every_sample_language_passes_the_structure_rules():
    for sample in MANIFEST:
        broken, _ = validation.structure_issues("\n".join(sample["lines"]))
        assert broken == 0, sample["id"]


@pytest.mark.parametrize("text", [
    "రమే్ష్ కుమార్",        # a virama after a vowel sign: a misread Telugu word
    "फ60L C5ी",             # Latin fused into Devanagari, a combining sign with nothing to attach to
    "सरनाभु: यभहावा६",       # a native digit inside a word
])
def test_misreadings_break_the_structure_rules(text):
    broken, examined = validation.structure_issues(text)
    assert broken >= 1 and examined >= 1


def test_devanagari_with_no_recognisable_word_is_junk_but_a_real_page_is_not():
    junk = ["सरनाभु: यभहावा६", "लन् तरीप: 15-03-1990", "नभ: २भेश हुभार", "गु्रात सरहार"]
    assert validation.devanagari_looks_like_junk(junk)
    for sample_id in ("hi", "mr", "ne", "sa", "mixed_hi_mr"):
        assert not validation.devanagari_looks_like_junk(BY_ID[sample_id]["lines"]), sample_id
    assert not validation.devanagari_looks_like_junk(["अ ब"])           # too little to say


def test_the_flags_judge_each_line_and_the_page():
    def line(text, confidence, match=1.0, script=None):
        return {"text": text, "confidence": confidence, "script_match": match,
                "script": script or languages.dominant_script(text)}

    lines = [line("Name: Ramesh", 0.99), line("pokhrel", 0.65), line("xx", 0.4), line("తెలంగాణ", 0.9, match=0.4),
             line("రమే్ష్ కుమార్", 0.95, script="telugu")]
    processor._flag_lines(lines)
    assert [(l["low_confidence"], l["suspicious"]) for l in lines] == [
        (False, False),       # sure
        (True, False),        # 0.65: low confidence, but not suspicious
        (True, True),         # 0.4: both
        (False, True),        # mostly in a script its model cannot write
        (False, True)]        # a broken word
    assert lines[4]["structure_issues"] == 1


def test_devanagari_looking_junk_is_reported_as_unreliable_only_when_it_also_reads_unsure():
    junk = ["सरनाभु: यभहावा६", "लन् तरीप: 15-03-1990", "नभ: २भेश हुभार", "गु्रात सरहार"]
    unsure = [{"text": t, "confidence": 0.8, "script_match": 1.0, "script": "devanagari"} for t in junk]
    assert processor._flag_lines(unsure) is True and all(l["suspicious"] for l in unsure)
    confident = [{"text": t, "confidence": 0.97, "script_match": 1.0, "script": "devanagari"} for t in junk]
    assert processor._flag_lines(confident) is False           # a page of names the model read with confidence


# --------------------------------------------------------------------------- #
# Routing (fake recognisers)
# --------------------------------------------------------------------------- #

@pytest.fixture()
def router(monkeypatch):
    """processor._recognize replaced by a table: router.say("ta", {crop_index: (text, confidence)}).
    A crop is a tiny array whose value is its index, so a subset of crops is still identifiable."""
    monkeypatch.setattr(languages, "recognition_model", lambda code: f"{code}_model")
    table: dict[str, dict[int, tuple[str, float]]] = {}
    calls: list[tuple[str, int]] = []

    def recognize(crops, language):
        calls.append((language.code, len(crops)))
        rows = table.get(language.code, {})
        return [rows.get(int(crop[0, 0, 0]), ("", 0.0)) for crop in crops]

    monkeypatch.setattr(processor, "_recognize", recognize)

    class Router:
        def crops(self, n):
            return [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(n)]

        def say(self, code, rows):
            table.setdefault(code, {}).update(rows)

        calls_made = calls

    return Router()


def test_a_tamil_line_that_tier_one_reads_as_junk_goes_to_the_tamil_model(router):
    router.say("en", {0: ("Name: John", 1.0), 1: ("Q: 6 π", 0.78), 2: ("15-03-1990", 1.0)})
    router.say("hi", {0: ("junk", 0.3), 1: ("जभ", 0.5), 2: ("1", 0.4)})
    router.say("ta", {1: ("பெயர்: ரமேஷ்", 0.97)})
    best = processor._best_readings(router.crops(3), [L("en"), L("hi")], [L("ta"), L("ru")])
    assert best[1]["text"] == "பெயர்: ரமேஷ்" and best[1]["lang"] == "ta" and best[1]["expanded"]
    assert best[0]["lang"] == "en" and "expanded" not in best[0]
    # Only the line tier one could not read was sent on: not the English ones.
    assert ("ta", 1) in router.calls_made and ("ru", 1) in router.calls_made


def test_an_ordinary_page_never_runs_the_tier_two_models(router):
    router.say("en", {0: ("Name: John", 0.99), 1: ("Date: 15-03-1990", 1.0)})
    router.say("hi", {0: ("नाम", 0.4), 1: ("तारीख", 0.4)})
    processor._best_readings(router.crops(2), [L("en"), L("hi")], [L("ta"), L("te")])
    assert {code for code, _ in router.calls_made} == {"en", "hi"}


def test_a_short_certain_reading_does_not_beat_the_whole_line(router):
    """A model that cannot read the Tamil in 'பிறந்த தேதி: 15-03-1990' still reads the
    date at 1.00 — which used to win, silently deleting half the line."""
    router.say("en", {0: ("Lm5 C5: 15-03-1990", 0.81)})
    router.say("hi", {0: ("junk", 0.3)})
    router.say("ru", {0: ("15-03-1990", 1.0)})
    router.say("ta", {0: ("பிறந்த தேதி: 15-03-1990", 0.97)})
    best = processor._best_readings(router.crops(1), [L("en"), L("hi")], [L("ta"), L("ru")])
    assert best[0]["text"] == "பிறந்த தேதி: 15-03-1990"


def test_a_slightly_shorter_correct_reading_still_beats_longer_junk(router):
    router.say("en", {0: ("Q9606ULLLLQUI60 6T600T: INV-2026-0042", 0.86)})
    router.say("hi", {0: ("junk", 0.3)})
    router.say("ta", {0: ("விலைப்பட்டியல் எண்: INV-2026-0042", 0.98)})
    best = processor._best_readings(router.crops(1), [L("en"), L("hi")], [L("ta")])
    assert best[0]["lang"] == "ta"


def test_latin_lookalikes_of_cyrillic_lose_once_the_page_has_proved_to_be_russian(router):
    router.say("en", {0: ("Hpabnteabctbo", 0.5), 1: ("AApec: MockBa", 0.98)})
    router.say("hi", {0: ("x", 0.2), 1: ("x", 0.2)})
    router.say("ru", {0: ("Правительство", 0.99), 1: ("Адрес: Москва", 0.97)})
    crops = router.crops(2)
    best = processor._best_readings(crops, [L("en"), L("hi")], [L("ru")])
    assert best[1]["text"] == "AApec: MockBa"            # confident tier one: not sent on by the first pass
    assert processor._second_look(crops, best, [L("ru")]) == 1
    assert best[1]["text"] == "Адрес: Москва"


def test_the_second_look_does_nothing_on_a_page_that_never_left_tier_one(router):
    router.say("en", {0: ("Name: John", 1.0)})
    router.say("hi", {0: ("x", 0.1)})
    crops = router.crops(1)
    best = processor._best_readings(crops, [L("en"), L("hi")], [L("ta")])
    before = list(router.calls_made)
    assert processor._second_look(crops, best, [L("ta")]) == 0 and router.calls_made == before


def test_telugu_lines_are_not_stolen_by_the_kannada_model_on_a_telugu_page(router):
    for crop in range(4):
        router.say("en", {crop: ("x", 0.2)})
        router.say("hi", {crop: ("x", 0.2)})
    router.say("te", {0: ("తెలంగాణ", 0.95), 1: ("పేరు: రమేష్", 0.95), 2: ("చిరునామా", 0.95), 3: ("తెలంగాణ పరభుత్యం", 0.89)})
    router.say("ka", {0: ("ತಲ", 0.6), 1: ("ಪೇರ", 0.6), 2: ("ಚಿರ", 0.6), 3: ("ತಲಂಗ್ಣ ಏಭುಲ.ಂ", 0.95)})
    crops = router.crops(4)
    best = processor._best_readings(crops, [L("en"), L("hi")], [L("te"), L("ka")])
    assert best[3]["lang"] == "ka"                      # the first pass lets the stray Kannada line through...
    processor._second_look(crops, best, [L("te"), L("ka")])
    assert [b["lang"] for b in best] == ["te"] * 4      # ...the page's Telugu majority takes it back


def test_a_genuinely_kannada_page_stays_kannada(router):
    for crop in range(3):
        router.say("en", {crop: ("x", 0.2)})
        router.say("hi", {crop: ("x", 0.2)})
        router.say("te", {crop: ("తె", 0.7)})
        router.say("ka", {crop: ("ಕರ್ನಾಟಕ", 0.96)})
    crops = router.crops(3)
    best = processor._best_readings(crops, [L("en"), L("hi")], [L("te"), L("ka")])
    processor._second_look(crops, best, [L("te"), L("ka")])
    assert [b["lang"] for b in best] == ["ka"] * 3


# --------------------------------------------------------------------------- #
# Choosing the models: tiers, document hints, forced language
# --------------------------------------------------------------------------- #

def test_auto_mode_has_two_tiers_and_each_model_appears_once(monkeypatch):
    monkeypatch.setattr(languages, "recognition_model",
                        lambda code: {"hi": "dev", "mr": "dev"}.get(code, f"{code}_model"))
    monkeypatch.setattr(processor, "AUTO_LANGS", ["en", "hi"])
    monkeypatch.setattr(processor, "EXPAND_LANGS", ["ta", "mr", "te", "ta"])
    tier1, tier2 = processor.resolve_tiers("auto")
    assert [l.code for l in tier1] == ["en", "hi"]
    assert [l.code for l in tier2] == ["ta", "te"]       # Marathi shares Hindi's model; Tamil listed twice


def test_a_language_the_document_already_uses_moves_to_tier_one(monkeypatch):
    monkeypatch.setattr(languages, "recognition_model", lambda code: f"{code}_model")
    monkeypatch.setattr(processor, "EXPAND_LANGS", ["ta", "te", "ar"])
    tier1, tier2 = processor.resolve_tiers("auto", prefer=["ta", "nonsense", "en"])
    assert [l.code for l in tier1] == ["en", "hi", "ta"] and [l.code for l in tier2] == ["te", "ar"]


def test_a_forced_language_is_one_model_and_has_no_tier_two():
    tier1, tier2 = processor.resolve_tiers("ta")
    assert [l.code for l in tier1] == ["ta"] and tier2 == []
    with pytest.raises(ValueError):
        processor.resolve_tiers("bn")                    # no PaddleOCR model exists for Bengali


def test_the_default_configuration_covers_the_required_scripts():
    needed = {"ta", "te", "ka", "ar", "ru", "el", "th", "korean"}
    assert needed <= set(settings.EXPAND_LANGS) and {"en", "hi"} <= set(settings.AUTO_LANGS)
    assert settings.DEFAULT_LANG == "auto" and settings.PROFILE in ("local_cpu", "local_gpu")
    assert settings.VL_MODE in ("off", "fallback", "always")


# --------------------------------------------------------------------------- #
# Labelling a page's languages
# --------------------------------------------------------------------------- #

def line_dict(text, model_lang):
    return {"text": text, "lang": model_lang, "script": languages.dominant_script(text),
            "confidence": 0.95, "script_match": 1.0}


def test_a_devanagari_page_can_hold_hindi_and_marathi():
    """A line overrides the page's language only with clear evidence of its own (two
    markers); a short line that says little takes the page's language."""
    lines = [line_dict("भारत सरकार", "hi"), line_dict("महाराष्ट्र शासन", "hi"), line_dict("रमेश कुमार", "hi")]
    processor._label_languages(lines)
    assert [l["lang"] for l in lines] == ["hi", "mr", "hi"]
    assert all(l["model_lang"] == "hi" for l in lines)                    # what actually read them is kept


def test_an_arabic_script_page_gets_one_language_not_one_per_line():
    lines = [line_dict("حکومت پاکستان", "ar"), line_dict("نام: رمیش کمار", "ar"),
             line_dict("تاریخ پیدائش: 15-03-1990", "ar"), line_dict("پتہ: لاہور", "ar")]
    processor._label_languages(lines)
    assert {l["lang"] for l in lines} == {"ur"} and all(l["rtl"] for l in lines)


def test_chinese_text_is_japanese_when_kana_appears_anywhere_on_the_page():
    lines = [line_dict("日本国政府", "en"), line_dict("氏名: やまだ たろう", "en")]
    processor._label_languages(lines)
    assert {l["lang"] for l in lines} == {"ja"}
    chinese = [line_dict("中华人民共和国政府", "en"), line_dict("姓名: 王小明", "en")]
    processor._label_languages(chinese)
    assert {l["lang"] for l in chinese} == {"zh"}


def test_digits_only_lines_keep_the_models_language():
    lines = [line_dict("தமிழ்நாடு அரசு", "ta"), line_dict("15-03-1990", "ta")]
    processor._label_languages(lines)
    assert [l["lang"] for l in lines] == ["ta", "ta"]


# --------------------------------------------------------------------------- #
# Result shapes
# --------------------------------------------------------------------------- #

def engine_result(lines, **extra):
    return {"text": "\n".join(l["text"] for l in lines), "confidence": 0.95, "line_count": len(lines),
            "lines": lines, "languages": [{"code": "ta", "label": "Tamil", "lines": len(lines), "share": 1.0}],
            "scripts": [{"script": "tamil", "label": "Tamil", "lines": len(lines)}],
            "models_used": ["ta_PP-OCRv5_mobile_rec"], "low_confidence_lines": 0, "suspicious_lines": 0,
            "unsupported_script_suspected": False, "warnings": [], **extra}


def tamil_line(text="தமிழ்நாடு அரசு", confidence=0.98, **extra):
    return {"text": text, "confidence": confidence, "lang": "ta", "lang_label": "Tamil", "script": "tamil",
            "box": [[10, 20], [200, 20], [200, 60], [10, 60]], "model": "ta_PP-OCRv5_mobile_rec", "model_lang": "ta",
            "low_confidence": False, "suspicious": False, "structure_issues": 0, "script_match": 1.0, **extra}


def test_a_page_keeps_its_regions_with_language_script_and_flags():
    page = result_formatter.page_from_result(engine_result([tamil_line(), tamil_line("பெயர்", 0.5, low_confidence=True)]), 3)
    assert page["page_number"] == 3 and "source" not in page            # no "source" marks a page that was OCR'd
    first, second = page["regions"]
    assert first == {"text": "தமிழ்நாடு அரசு", "confidence": 0.98, "language": "ta", "script": "Tamil",
                     "low_confidence": False, "suspicious": False, "structure_issues": 0,
                     "model": "ta_PP-OCRv5_mobile_rec", "bbox": [10, 20, 200, 60]}
    assert second["low_confidence"] is True
    assert page["languages"] == [{"code": "ta", "label": "Tamil", "lines": 2}] and page["scripts"] == ["Tamil"]
    assert page["model_langs"] == ["ta"] and page["models"] == ["ta_PP-OCRv5_mobile_rec"]


def test_a_minimal_engine_result_still_makes_a_page():
    page = result_formatter.page_from_result({"text": "OCR TEXT", "confidence": 0.5, "line_count": 1}, 1)
    assert page == {"page_number": 1, "text": "OCR TEXT", "confidence": 0.5, "line_count": 1}


def test_the_summary_names_languages_and_says_whether_to_trust_the_text():
    ok = result_formatter.page_from_result(engine_result([tamil_line()]), 1)
    summary = result_formatter.summarize([ok])
    assert summary["status"] == "ok" and summary["language_labels"] == ["Tamil"] and summary["scripts"] == ["Tamil"]
    assert summary["primary_language"] == "ta" and summary["pages"] == 1 and summary["characters"] == len(ok["text"])

    review = result_formatter.page_from_result(engine_result([tamil_line()], low_confidence_lines=2), 2)
    assert result_formatter.summarize([ok, review])["status"] == "review"

    bad = result_formatter.page_from_result(engine_result([tamil_line()], unsupported_script_suspected=True,
                                                          warnings=["Most of this page could not be read"]), 3)
    summary = result_formatter.summarize([ok, review, bad])
    assert summary["status"] == "unreliable" and summary["unreliable_pages"] == [3]
    assert summary["warnings"] == ["Most of this page could not be read"]


def test_a_text_layer_page_is_named_from_its_characters():
    page = {"page_number": 1, "text": "Policy Number: MSI/1\nகாப்பீட்டு எண்: 4455", "source": "text_layer"}
    summary = result_formatter.summarize([page])
    assert {e["code"] for e in summary["languages"]} == {"en", "ta"} and summary["engines"] == ["text_layer"]
    assert set(summary["scripts"]) == {"Latin", "Tamil"}


def test_the_log_is_structured_and_never_prints_the_text(caplog):
    page = result_formatter.page_from_result(engine_result([tamil_line("ரகசிய உரை")]), 1)
    with caplog.at_level("INFO", logger="ocr"):
        result_formatter.log_document("doc.pdf", [page], result_formatter.summarize([page]))
    text = caplog.text
    for expected in ("[OCR] File: doc.pdf", "[OCR] Pages: 1", "[OCR] Detected scripts: Tamil",
                     "[OCR] Model: ta_PP-OCRv5_mobile_rec", "[OCR] Page 1: 1 text regions (Tamil 1)",
                     "[OCR] Average confidence: 0.95", "[OCR] Completed successfully"):
        assert expected in text, expected
    assert "ரகசிய" not in text


# --------------------------------------------------------------------------- #
# Documents: pages, hints between pages, what is stored
# --------------------------------------------------------------------------- #

def png_file(tmp_path, name="scan.png", size=(300, 200)) -> str:
    path = str(tmp_path / name)
    Image.new("RGB", size, "white").save(path)
    return path


def scanned_pdf(tmp_path, pages=3) -> str:
    import pymupdf
    doc = pymupdf.open()
    picture = io.BytesIO()
    Image.new("RGB", (300, 200), "white").save(picture, "PNG")
    for _ in range(pages):
        page = doc.new_page(width=400, height=300)
        page.insert_image(page.rect, stream=picture.getvalue())      # an image-only page: it has to be OCR'd
    path = str(tmp_path / "scan.pdf")
    doc.save(path)
    doc.close()
    return path


def test_a_languages_found_on_one_page_are_read_first_on_the_next(tmp_path, monkeypatch):
    preferred = []

    def fake(path, **kwargs):
        preferred.append(list(kwargs.get("prefer_langs") or []))
        return engine_result([tamil_line()])

    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text", fake)
    pages = ocr_pipeline.process_document(scanned_pdf(tmp_path, 3), "multi.pdf")
    assert [p["page_number"] for p in pages] == [1, 2, 3]
    assert preferred[0] == [] and preferred[1] == ["ta"] and preferred[2] == ["ta"]
    assert all(p["languages"][0]["code"] == "ta" for p in pages)


def test_a_multi_page_tiff_passes_its_languages_along_too(tmp_path, monkeypatch):
    preferred = []
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text",
                        lambda path, **k: preferred.append(list(k.get("prefer_langs") or [])) or engine_result([tamil_line()]))
    frames = [Image.new("RGB", (300, 200), c) for c in ("white", "yellow")]
    path = str(tmp_path / "scan.tif")
    frames[0].save(path, "TIFF", save_all=True, append_images=frames[1:])
    pages = ocr_pipeline.process_document(path, "scan.tif")
    assert len(pages) == 2 and preferred == [[], ["ta"]]


def test_the_engine_facade_returns_pages_summary_and_the_main_language(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text", lambda path, **k: engine_result([tamil_line()]))
    result = engine.extract(png_file(tmp_path), "scan.png")
    assert result["language"] == "ta" and result["script"] == "Tamil"
    assert result["summary"]["status"] == "ok" and result["pages"][0]["text"] == "தமிழ்நாடு அரசு"


def upload(client, tmp_path, name="tamil.png"):
    with open(png_file(tmp_path, name), "rb") as f:
        return client.post("/upload", data={"file": (io.BytesIO(f.read()), name)}, content_type="multipart/form-data")


def test_an_upload_stores_what_the_ocr_found_and_the_pages_show_it(client, tmp_path, monkeypatch):
    helpers.register(client, "tamil_reader")
    lines = [tamil_line("தமிழ்நாடு அரசு"), tamil_line("பெயர்: ரமேஷ் குமார்", 0.62, low_confidence=True)]
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text",
                        lambda path, **k: engine_result(lines, low_confidence_lines=1))
    resp = upload(client, tmp_path)
    document = resp.get_json()["document"]
    assert resp.status_code == 200 and document["ocr_status"] == "success"
    ocr = document["ocr"]
    assert ocr["language_labels"] == ["Tamil"] and ocr["language_codes"] == ["ta"] and ocr["scripts"] == ["Tamil"]
    assert ocr["pages"] == 1 and ocr["characters"] > 10 and ocr["low_confidence_regions"] == 1

    view = client.get(f"/documents/{document['document_id']}").get_data(as_text=True)
    assert "How this was read" in view and "Auto detect" in view and "Tamil" in view
    assert "Raw OCR output" in view and "பெயர்: ரமேஷ் குமார்" in view and "low confidence" in view
    listing = client.get("/documents").get_data(as_text=True)
    assert "Tamil" in listing and "1 low-confidence region" in listing and " characters" in listing


def test_a_page_the_engine_cannot_read_is_shown_flagged_but_kept_out_of_chat_search(client, tmp_path, monkeypatch):
    from modules import vector_store
    user = helpers.register(client, "bengali_reader")
    junk = [dict(tamil_line("पनिग्रवञ मन्कान", 0.64, low_confidence=True, suspicious=True), lang="hi", lang_label="Hindi",
                 script="devanagari", model_lang="hi")]
    warning = "Most of this page could not be read reliably."
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text", lambda path, **k: engine_result(
        junk, unsupported_script_suspected=True, warnings=[warning], suspicious_lines=1, low_confidence_lines=1))
    document = upload(client, tmp_path, "bengali.png").get_json()["document"]
    assert document["ocr_status"] == "needs_review" and document["ocr"]["status"] == "unreliable"
    assert document["ocr"]["unreliable_pages"] == [1]
    assert vector_store.count_document_chunks(user_id := helpers.excel_manager.get_user_by_username("bengali_reader")["user_id"],
                                              document["document_id"]) == 0
    view = client.get(f"/documents/{document['document_id']}").get_data(as_text=True)
    assert warning in view and "Not reliable" in view and "पनिग्रवञ मन्कान" in view           # still inspectable
    assert "needs review" in client.get("/documents").get_data(as_text=True)


def test_indexing_the_unreliable_pages_can_be_switched_on(client, tmp_path, monkeypatch):
    from modules import vector_store
    monkeypatch.setenv("OCR_INDEX_UNRELIABLE", "1")
    helpers.register(client, "index_anyway")
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text", lambda path, **k: engine_result(
        [tamil_line("பெயர்: ரமேஷ் குமார்")], unsupported_script_suspected=True))
    document = upload(client, tmp_path, "x.png").get_json()["document"]
    user_id = helpers.excel_manager.get_user_by_username("index_anyway")["user_id"]
    assert vector_store.count_document_chunks(user_id, document["document_id"]) > 0


def test_the_raw_ocr_result_can_be_inspected_but_not_for_locked_or_foreign_documents(client, tmp_path, monkeypatch):
    helpers.register(client, "inspector")
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text", lambda path, **k: engine_result(
        [tamil_line("தமிழ்நாடு அரசு"), tamil_line("பெயர்", 0.5, low_confidence=True)], low_confidence_lines=1))
    document = upload(client, tmp_path).get_json()["document"]
    raw = client.get("/documents/" + document["document_id"] + "/ocr").get_json()
    assert raw["success"] and raw["filename"] == "tamil.png" and raw["ocr"]["language_labels"] == ["Tamil"]
    (page,) = raw["pages"]
    assert page["regions"][0]["text"] == "தமிழ்நாடு அரசு" and page["regions"][1]["low_confidence"] is True

    user_id = helpers.excel_manager.get_user_by_username("inspector")["user_id"]
    helpers.lock_document(user_id, document["document_id"], "1234")
    locked = client.get("/documents/" + document["document_id"] + "/ocr")
    assert locked.status_code == 403 and locked.get_json()["locked"] is True and "regions" not in locked.get_data(as_text=True)

    client.get("/logout")
    helpers.register(client, "someone_else_2")
    assert client.get("/documents/" + document["document_id"] + "/ocr").status_code == 404
    client.get("/logout")
    assert client.get("/documents/" + document["document_id"] + "/ocr").status_code == 401


def test_the_upload_page_says_the_language_is_automatic(client):
    helpers.register(client, "dash_viewer")
    html = client.get("/dashboard").get_data(as_text=True)
    assert "OCR language:" in html and "Auto detect" in html and "<select" in html
    assert 'name="lang"' not in html and "language" not in html.split('id="categorySelect"')[0].split("<select")[-1].lower()


# --------------------------------------------------------------------------- #
# PaddleOCR-VL behind the same interface (a fake pipeline: the real one is a 2 GB model)
# --------------------------------------------------------------------------- #

from ocr import paddleocr_vl_engine  # noqa: E402


class FakeVLResult:
    def __init__(self, blocks, markdown=""):
        self.json = {"res": {"parsing_res_list": blocks}}
        self.markdown = {"markdown_texts": markdown}


class FakeVL:
    def __init__(self, blocks):
        self.blocks, self.paths = blocks, []

    def predict(self, path):
        self.paths.append(path)
        return [FakeVLResult(self.blocks)]


def bengali_blocks():
    lines = BY_ID["bn"]["lines"]
    return [{"block_label": "doc_title", "block_content": "# " + lines[0], "block_bbox": [10, 10, 400, 60]},
            {"block_label": "image", "block_content": "![logo](logo.png)", "block_bbox": [0, 0, 5, 5]},
            *({"block_label": "text", "block_content": line, "block_bbox": [10, 70 * i, 400, 70 * i + 50]}
              for i, line in enumerate(lines[1:], start=1))]


@pytest.fixture()
def vl(monkeypatch):
    fake = FakeVL(bengali_blocks())
    monkeypatch.setattr(paddleocr_vl_engine, "_pipeline", fake)
    return fake


def test_vl_is_used_only_where_the_mode_asks_for_it(monkeypatch):
    flagged, fine = {"unsupported_script_suspected": True}, {"unsupported_script_suspected": False}
    for mode, expect_flagged, expect_fine, expect_none in (
            ("off", False, False, False), ("fallback", True, False, False), ("always", True, True, True)):
        monkeypatch.setattr(settings, "VL_MODE", mode)
        assert (paddleocr_vl_engine.wanted(flagged), paddleocr_vl_engine.wanted(fine),
                paddleocr_vl_engine.wanted(None)) == (expect_flagged, expect_fine, expect_none), mode


def test_vl_reads_a_page_into_the_same_shape_as_every_other_engine(vl):
    page = paddleocr_vl_engine.read_page("bn.png", 2)
    lines = BY_ID["bn"]["lines"]
    assert page["text"] == "\n".join(lines) and page["page_number"] == 2          # heading mark and image block gone
    assert page["source"] == "vl" and page["confidence"] is None and page["models"] == ["PaddleOCR-VL"]
    assert page["languages"] == [{"code": "bn", "label": "Bengali", "lines": 4}] and page["scripts"] == ["Bengali"]
    first = page["regions"][0]
    assert (first["text"], first["language"], first["script"], first["confidence"], first["bbox"]) == (
        lines[0], "bn", "Bengali", None, [10, 10, 400, 60])
    assert not any(r["suspicious"] for r in page["regions"])               # real Bengali passes the structure rules
    assert page["warnings"] and vl.paths == ["bn.png"]


def test_vl_tables_come_back_as_rows(vl):
    vl.blocks = [{"block_label": "table", "block_content":
                  "<table><tr><td>Item</td><td>Qty</td></tr><tr><td>Pen</td><td>2</td></tr></table>"}]
    assert paddleocr_vl_engine.read_page("t.png")["text"] == "Item    Qty\nPen    2"


def test_vl_without_blocks_falls_back_to_the_pages_markdown(vl):
    vl.predict = lambda path: [FakeVLResult([], markdown="# Title\n\nline two")]
    assert paddleocr_vl_engine.read_page("m.png")["text"] == "Title\nline two"


def test_vl_output_is_checked_against_the_rules_of_its_script(vl):
    vl.blocks = [{"block_label": "text", "block_content": "రమే్ష్ కుమార్"}]
    page = paddleocr_vl_engine.read_page("x.png")
    assert page["regions"][0]["suspicious"] and page["suspicious_regions"] == 1


def test_vl_output_that_is_devanagari_looking_junk_is_flagged_not_trusted(vl):
    """Measured with the real model: it read the Gujarati and Gurmukhi samples as junk in
    Devanagari (copying over one real label), and 'unreliable' must follow it, or chat would
    answer from that junk."""
    gujarati_as_read_by_vl = ["गुणित संरक्षित", "नाम: रमेश कुमार", "शनम तारिज: 15-03-1990", "सरनामुः अभेदावाद"]
    vl.blocks = [{"block_label": "text", "block_content": line} for line in gujarati_as_read_by_vl]
    page = paddleocr_vl_engine.read_page("gu.png")
    assert page["unsupported_script_suspected"] is True and page["suspicious_regions"] == 4
    assert page["warnings"][0].startswith("Even PaddleOCR-VL could not read this page")
    assert result_formatter.summarize([page])["status"] == "unreliable"


def test_the_hit_rate_rule_leaves_real_devanagari_alone():
    for sample_id in ("hi", "mr", "ne", "sa", "mixed_hi_mr", "mixed_en_hi"):
        assert not validation.devanagari_looks_like_junk(BY_ID[sample_id]["lines"]), sample_id
    assert validation.devanagari_looks_like_junk(["गुणित संरक्षित", "नाम: रमेश कुमार", "शनम तारिज: 15-03-1990", "सरनामुः अभेदावाद"])


def test_a_flagged_page_is_read_by_vl_in_fallback_mode_and_a_good_one_is_not(tmp_path, monkeypatch, vl):
    monkeypatch.setattr(settings, "VL_MODE", "fallback")
    flagged = engine_result([tamil_line()], unsupported_script_suspected=True, warnings=["unreliable"])
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text", lambda path, **k: flagged)
    page = ocr_pipeline.process_document(png_file(tmp_path), "bengali.png")[0]
    assert page["source"] == "vl" and page["languages"][0]["code"] == "bn" and len(vl.paths) == 1

    vl.paths.clear()
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text", lambda path, **k: engine_result([tamil_line()]))
    page = ocr_pipeline.process_document(png_file(tmp_path, "ok.png"), "tamil.png")[0]
    assert "source" not in page and vl.paths == []                          # the router's reading, VL never loaded


def test_a_vl_answer_in_a_script_the_router_already_failed_on_is_not_believed(tmp_path, monkeypatch, vl):
    """Real model, real samples: Malayalam came back as Telugu/Tamil, Gujarati and Punjabi as
    Devanagari. The router had already tried those scripts on the page, so that is its failure
    again, fluently — keep the router's honestly flagged page."""
    monkeypatch.setattr(settings, "VL_MODE", "fallback")
    flagged = engine_result([tamil_line()], unsupported_script_suspected=True, warnings=["unreliable"])
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text", lambda path, **k: flagged)
    for believable, blocks in (
            (False, ["ఐఐఐఐ టులూరు", "పేల్: లేదేశ్ కుదల", "విలసం: తెలుగుతెలుగు"]),                       # Malayalam read as Telugu
            (False, ["पिताब मतवाव", "राभ: वभेम बृभाव", "नतभ भिडि: 15-03-1990", "पुछ: सृपिभास्"]),       # Punjabi read as Devanagari
            (True, BY_ID["bn"]["lines"])):                                                              # Bengali read as Bengali
        vl.blocks = [{"block_label": "text", "block_content": line} for line in blocks]
        page = ocr_pipeline.process_document(png_file(tmp_path), "x.png")[0]
        assert (page.get("source") == "vl") is believable, blocks[0]
        if not believable:
            assert page["unsupported_script_suspected"] is True and "could not read it either" in page["warnings"][-1]


def test_always_mode_uses_vl_instead_of_the_line_router(tmp_path, monkeypatch, vl):
    monkeypatch.setattr(settings, "VL_MODE", "always")
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text",
                        lambda path, **k: pytest.fail("the line router must not run in always mode"))
    assert ocr_pipeline.process_document(png_file(tmp_path), "x.png")[0]["source"] == "vl"


def test_a_vl_that_cannot_load_never_fails_the_upload(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(settings, "VL_MODE", "fallback")
    monkeypatch.setattr(paddleocr_vl_engine, "_pipeline", None)
    monkeypatch.setattr(paddleocr_vl_engine, "_failure", "PaddleOCR-VL could not be loaded (extras missing).")
    flagged = engine_result([tamil_line()], unsupported_script_suspected=True, warnings=["unreliable"])
    monkeypatch.setattr(ocr_pipeline, "ocr_extract_text", lambda path, **k: flagged)
    with caplog.at_level("WARNING", logger="ocr"):
        page = ocr_pipeline.process_document(png_file(tmp_path), "bengali.png")[0]
    assert "source" not in page and page["unsupported_script_suspected"] is True       # the router's flagged page
    assert "PaddleOCR-VL did not read the page" in caplog.text
    assert paddleocr_vl_engine.available() is False


def test_a_page_read_by_vl_is_stored_and_summarised_without_a_confidence(client, tmp_path, monkeypatch, vl):
    monkeypatch.setattr(settings, "VL_MODE", "always")
    helpers.register(client, "vl_reader")
    document = upload(client, tmp_path, "bengali.png").get_json()["document"]
    assert document["ocr"]["language_labels"] == ["Bengali"] and document["ocr"]["engines"] == ["vl"]
    assert document["ocr_status"] == "success" and document["confidence"] == 0.0
    view = client.get("/documents/" + document["document_id"]).get_data(as_text=True)
    assert "পশ্চিমবঙ্গ সরকার" in view and "Raw OCR output" in view


# --------------------------------------------------------------------------- #
# REAL OCR: the actual models on the sample images
# --------------------------------------------------------------------------- #

def norm(text: str) -> str:
    return "".join(unicodedata.normalize("NFC", text).split())


def similarity(truth_lines, got: str) -> float:
    return difflib.SequenceMatcher(None, norm("".join(truth_lines)), norm(got)).ratio()


# How much of the ground truth must come back, per sample (default 0.90). Lower where the
# model itself is weaker: Kannada has only the older PP-OCRv3 recogniser.
MINIMUM = {"ka": 0.70, "ur": 0.85, "fa": 0.85, "te": 0.90, "mixed_ta_te": 0.90, "th": 0.90}


@lru_cache(maxsize=None)
def read_sample(sample_id: str) -> dict:
    return processor.extract_text(os.path.join(SAMPLES, sample_id + ".png"), lang="auto", output_dir=os.environ["TEMP"])


def cjk(scripts) -> set[str]:
    """Japanese text has kanji and kana in it; a line is labelled with whichever is
    commoner in it, so for scripts Han and Kana are one family."""
    return {"han" if s == "kana" else s for s in scripts}


def found_scripts(result) -> set[str]:
    return cjk(entry["script"] for entry in result["scripts"])


def found_languages(result) -> list[str]:
    return [entry["code"] for entry in result["languages"]]


# One page of Devanagari can be Hindi, Marathi, Nepali or Sanskrit, and which one is a
# rule-based guess from marker words: on a four-line form it can land on a sibling.
# What must hold is that the TEXT is right and the script is Devanagari.
DEVANAGARI_FAMILY = {"hi", "mr", "ne", "sa"}


@pytest.fixture(scope="module", autouse=False)
def real_models():
    pytest.importorskip("paddleocr")
    from setup_ocr_models import _on_disk
    missing = [m for m in (languages.recognition_model(c) for c in settings.EXPAND_LANGS) if not _on_disk(m)]
    if missing:
        pytest.skip(f"models not downloaded ({', '.join(missing)}): run  py setup_ocr_models.py")


SUPPORTED = [s["id"] for s in MANIFEST if s["engine"] == "paddle"]
UNSUPPORTED = [s["id"] for s in MANIFEST if s["engine"] == "none"]


@pytest.mark.real_ocr
@pytest.mark.parametrize("sample_id", SUPPORTED)
def test_real_ocr_reads_each_supported_language_in_its_own_script(real_models, sample_id):
    sample, result = BY_ID[sample_id], read_sample(sample_id)
    assert similarity(sample["lines"], result["text"]) >= MINIMUM.get(sample_id, 0.90), result["text"]
    # The characters that came out are in the script that was written, not "random Latin/Devanagari".
    assert found_scripts(result) == cjk(sample["scripts"]), (found_scripts(result), result["text"])
    # The language is named, never chosen by the user.
    if set(sample["languages"]) <= DEVANAGARI_FAMILY and sample_id not in ("hi", "mr"):
        assert set(found_languages(result)) <= DEVANAGARI_FAMILY, found_languages(result)
    else:
        assert found_languages(result)[0] in sample["languages"], found_languages(result)
    assert result["unsupported_script_suspected"] is False


@pytest.mark.real_ocr
def test_real_ocr_tamil_before_and_after(real_models, monkeypatch):
    """The reported problem: Tamil came out as Latin/Devanagari junk."""
    path = os.path.join(SAMPLES, "ta.png")
    monkeypatch.setattr(processor, "EXPAND_LANGS", [])             # the old configuration: English + Hindi only
    before = processor.extract_text(path, lang="auto", output_dir=os.environ["TEMP"])
    monkeypatch.undo()
    after = read_sample("ta")

    assert "tamil" not in found_scripts(before)                     # BEFORE: no Tamil character at all
    assert similarity(BY_ID["ta"]["lines"], before["text"]) < 0.5
    assert found_scripts(after) == {"tamil"}                        # AFTER: Tamil Unicode
    assert similarity(BY_ID["ta"]["lines"], after["text"]) >= 0.97
    assert all(languages.script_match(l["text"], ("tamil",)) == 1.0 for l in after["lines"])


@pytest.mark.real_ocr
@pytest.mark.parametrize("sample_id", UNSUPPORTED)
def test_real_ocr_flags_scripts_no_model_covers_instead_of_passing_junk_off_as_text(real_models, sample_id):
    result = read_sample(sample_id)
    assert similarity(BY_ID[sample_id]["lines"], result["text"]) < 0.5       # it cannot read them...
    assert result["unsupported_script_suspected"] is True                    # ...and says so
    assert result["warnings"] and all(l["suspicious"] or l["low_confidence"] for l in result["lines"] if len(l["text"]) > 3)


@pytest.mark.real_ocr
@pytest.mark.parametrize("sample_id", ["mixed_en_ta", "mixed_en_hi", "mixed_ta_te", "mixed_hi_mr", "mixed_en_ar"])
def test_real_ocr_reads_mixed_language_pages_line_by_line(real_models, sample_id):
    sample, result = BY_ID[sample_id], read_sample(sample_id)
    assert similarity(sample["lines"], result["text"]) >= MINIMUM.get(sample_id, 0.90)
    assert found_scripts(result) == cjk(sample["scripts"])
    if sample_id == "mixed_hi_mr":
        assert set(found_languages(result)) <= DEVANAGARI_FAMILY, found_languages(result)
    else:
        assert set(sample["languages"]) <= set(found_languages(result)), found_languages(result)
    # Each line is in ONE script: the page really was split line by line, not read by one model.
    scripts_by_line = {l["script"] for l in result["lines"] if l["script"]}
    assert cjk(scripts_by_line) == cjk(sample["scripts"])


@pytest.mark.real_ocr
def test_real_ocr_keeps_dates_numbers_and_amounts_exactly(real_models):
    text = read_sample("numbers_en")["text"]
    for token in ("INV-2026-0042", "15/03/2026", "14-04-2026", "12,450.75", "98765 43210"):
        assert token in text, token
    tamil = read_sample("numbers_ta")["text"]
    for token in ("INV-2026-0042", "15-03-2026", "14-04-2026", "12,450.75"):
        assert token in tamil, token
    assert found_scripts(read_sample("numbers_ta")) == {"tamil"}


@pytest.mark.real_ocr
def test_real_ocr_keeps_a_table_with_both_languages_in_it(real_models):
    result = read_sample("table_en_ta")
    for token in ("Item", "Qty", "Amount", "Rice", "அரிசி", "சர்க்கரை", "120.50", "45.00"):
        assert token in result["text"], (token, result["text"])
    assert found_scripts(result) == {"latin", "tamil"}


@pytest.mark.real_ocr
@pytest.mark.parametrize("sample_id,angle", [("ta", 90), ("ta", -90), ("ta", 180), ("hi", 90), ("hi", -90),
                                             ("en", 180), ("ta", 7)])
def test_real_ocr_reads_rotated_documents(real_models, tmp_path, sample_id, angle):
    """A page on its side or upside down comes out in READING order, not bottom to top."""
    image = Image.open(os.path.join(SAMPLES, sample_id + ".png")).convert("RGB")
    rotated = image.rotate(angle, expand=True, fillcolor="white")          # PIL turns counter-clockwise
    path = str(tmp_path / "rotated.png")
    rotated.save(path)
    result = processor.extract_text(path, lang="auto", output_dir=str(tmp_path))
    assert similarity(BY_ID[sample_id]["lines"], result["text"]) >= 0.80, (angle, result["text"])
    assert found_scripts(result) == cjk(BY_ID[sample_id]["scripts"])
    first = norm(BY_ID[sample_id]["lines"][0])
    assert norm(result["text"]).find(first[: len(first) // 2]) < len(norm(result["text"])) // 2 or angle == 7


@pytest.mark.real_ocr
@pytest.mark.parametrize("sample_id", ["en", "ta", "hi"])
def test_real_ocr_on_a_low_quality_scan_is_right_or_says_it_is_unsure(real_models, tmp_path, sample_id):
    from PIL import ImageFilter
    image = Image.open(os.path.join(SAMPLES, sample_id + ".png")).convert("RGB")
    degraded = image.resize((image.width * 2 // 3, image.height * 2 // 3)).filter(ImageFilter.GaussianBlur(1.1))
    path = str(tmp_path / "poor.jpg")
    degraded.save(path, quality=30)
    result = processor.extract_text(path, lang="auto", output_dir=str(tmp_path))
    good = similarity(BY_ID[sample_id]["lines"], result["text"])
    flagged = result["low_confidence_lines"] or result["suspicious_lines"] or result["dropped_lines"]
    assert good >= 0.75 or flagged, (good, result["text"])                     # never wrong AND confident
    assert not (found_scripts(result) - set(BY_ID[sample_id]["scripts"]) - {"latin"}) or flagged


@pytest.mark.real_ocr
def test_real_ocr_multi_page_multilingual_pdf(real_models, tmp_path):
    import pymupdf
    pdf = pymupdf.open()
    order = ["en", "ta", "hi", "mixed_en_ta"]
    for sample_id in order:
        image = Image.open(os.path.join(SAMPLES, sample_id + ".png"))
        page = pdf.new_page(width=image.width * 0.75, height=image.height * 0.75)
        page.insert_image(page.rect, filename=os.path.join(SAMPLES, sample_id + ".png"))
    path = str(tmp_path / "multi.pdf")
    pdf.save(path)
    pdf.close()

    result = engine.extract(path, "multi.pdf")
    pages = result["pages"]
    assert [p["page_number"] for p in pages] == [1, 2, 3, 4]
    for sample_id, page in zip(order, pages):
        assert similarity(BY_ID[sample_id]["lines"], page["text"]) >= 0.90, (sample_id, page["text"])
        assert {e["label"] for e in page["languages"]} >= {languages.label_for(c) for c in BY_ID[sample_id]["languages"]}
    summary = result["summary"]
    assert {"Latin", "Tamil", "Devanagari"} <= set(summary["scripts"]) and summary["pages"] == 4
    assert summary["status"] == "ok" and summary["characters"] > 100


@pytest.mark.real_ocr
def test_real_ocr_through_a_real_upload(real_models, client):
    helpers.register(client, "real_tamil")
    with open(os.path.join(SAMPLES, "mixed_en_ta.png"), "rb") as f:
        resp = client.post("/upload", data={"file": (io.BytesIO(f.read()), "tamil_form.png")},
                           content_type="multipart/form-data")
    document = resp.get_json()["document"]
    assert document["ocr"]["language_labels"] == ["English", "Tamil"] or set(document["ocr"]["language_labels"]) == {"English", "Tamil"}
    view = client.get(f"/documents/{document['document_id']}").get_data(as_text=True)
    assert "தமிழ்நாடு அரசு" in view and "Government of Tamil Nadu" in view and "Raw OCR output" in view

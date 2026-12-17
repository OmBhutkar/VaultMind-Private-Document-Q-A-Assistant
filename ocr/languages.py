"""
Language catalogue and script detection.

PaddleOCR ships one recognition model per *script family*, not per language:
Hindi and Marathi share ``devanagari_PP-OCRv5_mobile_rec``, English / French /
Chinese / Japanese all share ``PP-OCRv6_medium_rec``, and so on. Everything in
this module is organised around that fact — the UI offers languages, the engine
caches models, and auto-detection scores a recognised line against the script
the model that produced it is able to write.

That last part is what makes auto-detection reliable. Running the English model
on Devanagari text does not fail loudly; it returns plausible-looking Latin
junk. Comparing raw confidences alone is therefore not enough, so a line's
score is also weighted by how much of its text actually falls in the script the
model covers.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

# --------------------------------------------------------------------------- #
# Scripts
# --------------------------------------------------------------------------- #

# Unicode blocks per script. The first group are scripts PaddleOCR has a
# recognition model for. The second group (Bengali, Gurmukhi, Gujarati,
# Malayalam) have NO PP-OCR model: they are listed so that text in them — from a
# PDF text layer, or from PaddleOCR-VL — can still be recognised, labelled and
# validated, and so a model that writes something else for them can be told off.
SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "latin":      ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F),
                   (0x1E00, 0x1EFF)),
    "devanagari": ((0x0900, 0x097F), (0xA8E0, 0xA8FF)),
    "cyrillic":   ((0x0400, 0x052F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)),
    "arabic":     ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF),
                   (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
    "han":        ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF)),
    "kana":       ((0x3040, 0x309F), (0x30A0, 0x30FF), (0x31F0, 0x31FF)),
    "hangul":     ((0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF)),
    "greek":      ((0x0370, 0x03FF), (0x1F00, 0x1FFF)),
    "thai":       ((0x0E00, 0x0E7F),),
    "tamil":      ((0x0B80, 0x0BFF),),
    "telugu":     ((0x0C00, 0x0C7F),),
    "kannada":    ((0x0C80, 0x0CFF),),
    # --- scripts with no PP-OCR recognition model ---
    "bengali":    ((0x0980, 0x09FF),),
    "gurmukhi":   ((0x0A00, 0x0A7F),),
    "gujarati":   ((0x0A80, 0x0AFF),),
    "malayalam":  ((0x0D00, 0x0D7F),),
}

SCRIPT_LABELS = {
    "latin": "Latin", "devanagari": "Devanagari", "cyrillic": "Cyrillic",
    "arabic": "Arabic", "han": "Han", "kana": "Kana", "hangul": "Hangul",
    "greek": "Greek", "thai": "Thai", "tamil": "Tamil", "telugu": "Telugu",
    "kannada": "Kannada", "bengali": "Bengali", "gurmukhi": "Gurmukhi",
    "gujarati": "Gujarati", "malayalam": "Malayalam",
}

# Scripts a PP-OCR recognition model exists for. Anything else is read by no
# local model, whatever the language.
OCR_SCRIPTS = frozenset(SCRIPT_RANGES) - {"bengali", "gurmukhi", "gujarati", "malayalam"}


# --------------------------------------------------------------------------- #
# Languages
# --------------------------------------------------------------------------- #

class Language(NamedTuple):
    code: str                     # the code PaddleOCR expects
    label: str                    # English name, for the UI
    native: str                   # endonym, so speakers can find it quickly
    scripts: tuple[str, ...]      # scripts this language's model can write
    rtl: bool = False

    def match(self, text: str) -> float:
        """How well `text` fits what this language's model is able to write, in
        [0, 1]. Every PP-OCR model also writes Latin letters and digits (a Tamil
        form has "INV-2026-0042" in it), so for a model whose own script is not
        Latin, Latin counts for half: enough not to condemn a correct mixed
        reading, not enough to let that model's Latin junk compete as a native one."""
        secondary = () if "latin" in self.scripts else ("latin",)
        return script_match(text, self.scripts, secondary)


# Ordered roughly by how often these turn up in scanned documents; the UI keeps
# this order. `scripts` lists every script the underlying model can emit, not
# just the language's own — the CJK models also write Latin, for instance.
LANGUAGES: tuple[Language, ...] = (
    # PP-OCRv6_medium_rec, the model "en" (and fr, de, ..., ch, japan) resolve to, writes
    # Latin AND Chinese AND Japanese. Declaring it Latin-only made a perfect reading of
    # Chinese look like a script mismatch, so Latin junk beat it.
    Language("en", "English", "English", ("latin", "han", "kana")),
    Language("hi", "Hindi", "हिन्दी", ("devanagari",)),
    Language("mr", "Marathi", "मराठी", ("devanagari",)),
    Language("ne", "Nepali", "नेपाली", ("devanagari",)),
    Language("sa", "Sanskrit", "संस्कृतम्", ("devanagari",)),
    Language("fr", "French", "Français", ("latin",)),
    Language("de", "German", "Deutsch", ("latin",)),
    Language("es", "Spanish", "Español", ("latin",)),
    Language("pt", "Portuguese", "Português", ("latin",)),
    Language("it", "Italian", "Italiano", ("latin",)),
    Language("nl", "Dutch", "Nederlands", ("latin",)),
    Language("pl", "Polish", "Polski", ("latin",)),
    Language("tr", "Turkish", "Türkçe", ("latin",)),
    Language("vi", "Vietnamese", "Tiếng Việt", ("latin",)),
    Language("id", "Indonesian", "Bahasa Indonesia", ("latin",)),
    Language("ch", "Chinese (Simplified)", "简体中文", ("han", "latin")),
    Language("chinese_cht", "Chinese (Traditional)", "繁體中文", ("han", "latin")),
    Language("japan", "Japanese", "日本語", ("kana", "han", "latin")),
    Language("korean", "Korean", "한국어", ("hangul", "latin")),
    Language("ru", "Russian", "Русский", ("cyrillic",)),
    Language("uk", "Ukrainian", "Українська", ("cyrillic",)),
    Language("bg", "Bulgarian", "Български", ("cyrillic",)),
    Language("ar", "Arabic", "العربية", ("arabic",), True),
    Language("fa", "Persian", "فارسی", ("arabic",), True),
    Language("ur", "Urdu", "اردو", ("arabic",), True),
    Language("el", "Greek", "Ελληνικά", ("greek",)),
    Language("th", "Thai", "ไทย", ("thai",)),
    Language("ta", "Tamil", "தமிழ்", ("tamil",)),
    Language("te", "Telugu", "తెలుగు", ("telugu",)),
    # PaddleOCR's "ka" is Kannada, not Georgian as the ISO 639-1 code suggests.
    Language("ka", "Kannada", "ಕನ್ನಡ", ("kannada",)),
)

BY_CODE: dict[str, Language] = {lang.code: lang for lang in LANGUAGES}

# Languages whose script PaddleOCR 3.x has no recognition model for. They are not
# in LANGUAGES (so the language menu and the router never offer a model that does
# not exist); they are here so a document in one is named and flagged instead of
# being read as junk in another script.
UNSUPPORTED_LANGUAGES: tuple[Language, ...] = (
    Language("bn", "Bengali", "বাংলা", ("bengali",)),
    Language("gu", "Gujarati", "ગુજરાતી", ("gujarati",)),
    Language("pa", "Punjabi", "ਪੰਜਾਬੀ", ("gurmukhi",)),
    Language("ml", "Malayalam", "മലയാളം", ("malayalam",)),
)

# PaddleOCR's own codes differ from ISO 639-1 for a few languages; results are
# reported with the ISO code.
ISO_CODES = {"ka": "kn", "ch": "zh", "chinese_cht": "zh-Hant", "japan": "ja", "korean": "ko"}
_FROM_ISO = {iso: code for code, iso in ISO_CODES.items()}

_LABELS: dict[str, str] = {lang.code: lang.label for lang in (*LANGUAGES, *UNSUPPORTED_LANGUAGES)}
_LABELS.update({iso: _LABELS[code] for code, iso in ISO_CODES.items() if code in _LABELS})


def iso_code(code: str) -> str:
    """The ISO 639-1 code for a PaddleOCR language code ("ka" -> "kn")."""
    return ISO_CODES.get(code, code)


def label_for(code: str) -> str:
    """English name of a language by PaddleOCR or ISO code ("kn" -> "Kannada")."""
    return _LABELS.get(code) or _LABELS.get(_FROM_ISO.get(code, ""), code)


def is_rtl(code: str) -> bool:
    language = BY_CODE.get(code) or BY_CODE.get(_FROM_ISO.get(code, ""))
    return bool(language and language.rtl)


def get(code: str) -> Language | None:
    return BY_CODE.get((code or "").strip())


def is_supported(code: str) -> bool:
    return (code or "").strip() in BY_CODE


# --------------------------------------------------------------------------- #
# Model resolution
# --------------------------------------------------------------------------- #

# Used only if PaddleOCR's own resolver is unavailable (a release whose
# internals moved). Keyed by the language's primary script.
_FALLBACK_REC_BY_SCRIPT = {
    "latin": "en_PP-OCRv5_mobile_rec",
    "devanagari": "devanagari_PP-OCRv5_mobile_rec",
    "cyrillic": "cyrillic_PP-OCRv5_mobile_rec",
    "arabic": "arabic_PP-OCRv5_mobile_rec",
    "han": "PP-OCRv5_server_rec",
    "kana": "PP-OCRv5_server_rec",
    "hangul": "korean_PP-OCRv5_mobile_rec",
    "greek": "el_PP-OCRv5_mobile_rec",
    "thai": "th_PP-OCRv5_mobile_rec",
    "tamil": "ta_PP-OCRv5_mobile_rec",
    "telugu": "te_PP-OCRv5_mobile_rec",
    "kannada": "ka_PP-OCRv3_mobile_rec",
}

# The East-Slavic model is a better fit than the general Cyrillic one for these.
_ESLAV = {"ru", "uk", "be"}


@lru_cache(maxsize=None)
def recognition_model(code: str) -> str | None:
    """
    Name of the PaddleOCR recognition model covering `code`.

    Asks PaddleOCR itself first so we stay correct as it reshuffles models
    between releases, and only falls back to the table above if that fails.
    """
    try:
        from paddleocr import PaddleOCR
        _, rec = PaddleOCR._get_ocr_model_names(None, code, None)
        if rec:
            return rec
    except Exception:
        pass

    if code in _ESLAV:
        return "eslav_PP-OCRv5_mobile_rec"
    lang = get(code)
    if lang is None:
        return None
    return _FALLBACK_REC_BY_SCRIPT.get(lang.scripts[0])


def catalogue() -> list[dict]:
    """The language list as JSON for the frontend."""
    return [
        {
            "code": lang.code,
            "label": lang.label,
            "native": lang.native,
            "scripts": list(lang.scripts),
            "rtl": lang.rtl,
        }
        for lang in LANGUAGES
    ]


# --------------------------------------------------------------------------- #
# Script detection
# --------------------------------------------------------------------------- #

def char_script(ch: str) -> str | None:
    """The script a character belongs to, or None for digits/punctuation."""
    cp = ord(ch)
    for script, ranges in SCRIPT_RANGES.items():
        for lo, hi in ranges:
            if lo <= cp <= hi:
                return script
    return None


def script_histogram(text: str) -> dict[str, int]:
    """Counts script-bearing characters per script; ignores digits and symbols."""
    counts: dict[str, int] = {}
    for ch in text:
        script = char_script(ch)
        if script:
            counts[script] = counts.get(script, 0) + 1
    return counts


def dominant_script(text: str) -> str | None:
    counts = script_histogram(text)
    return max(counts, key=counts.get) if counts else None


def script_match(text: str, scripts, secondary=()) -> float:
    """
    Share of `text`'s script-bearing characters that `scripts` covers, in [0, 1].

    Returns 1.0 for text with no script-bearing characters at all (a line of
    digits, say) so that purely numeric lines are not penalised — every model
    reads those equally well.
    """
    counts = script_histogram(text)
    total = sum(counts.values())
    if not total:
        return 1.0
    hit = sum(n for script, n in counts.items() if script in scripts)
    hit += 0.5 * sum(n for script, n in counts.items() if script in secondary and script not in scripts)
    return hit / total

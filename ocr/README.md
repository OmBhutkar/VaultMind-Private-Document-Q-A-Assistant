# Multilingual OCR

Upload a document in any supported language — or one that mixes several — and the
text comes out in its original script, with no language menu to touch and nothing
translated. Behind the one call the rest of the app uses (`ocr/engine.py:extract`)
each line is read by whichever local PaddleOCR model fits it, and anything that
cannot be trusted is **flagged, not guessed**.

```
upload → engine.extract → pages {text, regions, languages, flags} → clean → chunk
       → BGE-M3 (ONNX Runtime; e5-small until exported) → ChromaDB → retrieval → LLM
```

## 1. What was wrong (the Tamil failure)

The OCR engine was already the right *kind* of design — one script-agnostic text
detector, then per-line recognition by several models, the best reading winning —
but it was only ever offered **two** recognisers (`OCR_AUTO_LANGS=en,hi`: English and
Devanagari). A Tamil line was therefore read by a model that cannot write Tamil,
which does not fail: it returns confident-looking junk in its own script.

```
BEFORE   ta.png  →  'bH6 ④Hq996'   (English, 0.78)      Tamil characters in the output: 0
AFTER    ta.png  →  'தமிழ்நாடு அரசு'  (Tamil, 0.98)     similarity to the written text: 1.00
```

Fixing the candidate list alone was not enough. Measuring all 35 sample pages found
five more defects, each now fixed and pinned by a test:

| Found on the real samples | Fix |
|---|---|
| The "English" model **does** read Chinese and Japanese, but was declared Latin-only, so a perfect `中华人民共和国政府` counted as a script mismatch and Latin junk beat it | its scripts now include Han + Kana |
| A model that cannot read the Tamil in `பிறந்த தேதி: 15-03-1990` still reads the date at 1.00, and that short certain answer **silently deleted half the line** | readings covering <70% of the best one are penalised (`_choose`) |
| A correct Tamil reading containing `INV-2026-0042` lost to junk because its Latin letters counted as a script mismatch | Latin counts for half in a non-Latin model (`Language.match`) |
| Cyrillic `Адрес: Москва` read by the English model as the Latin look-alikes `AApec: MockBa`, at high confidence | once a page proves to be Russian, doubtful lines get a second look from that model (`_second_look`) |
| The Kannada model (PP-OCRv3) reads Telugu lines with confidence | on a page of Telugu, a stray Kannada line is re-read by the Telugu model |

## 2. How a page is read

```
detect text lines once (PP-OCRv5_server_det, script-agnostic)
  │
  ├─ TIER 1  every line  →  English/Latin/Chinese/Japanese (PP-OCRv6_medium_rec) + Devanagari
  │
  ├─ TIER 2  only lines tier 1 scored < OCR_EXPAND_BELOW (0.90)
  │          →  Tamil, Telugu, Kannada, Arabic-script, Cyrillic, Greek, Thai, Korean
  │
  ├─ SECOND LOOK  a language that won lines on this page is also tried on the doubtful rest
  │
  ├─ pick per line:  confidence × script-fit,  coverage-aware       (processor._choose)
  ├─ name the language from the text (Hindi/Marathi/Nepali/Sanskrit, Arabic/Persian/Urdu, ...)
  └─ flag low-confidence / suspicious regions and unreliable pages   (validation.py)
```

* An ordinary English or Hindi page never touches tier 2, so it costs what it always did.
* The languages a document turns out to use are passed to its later pages, so a
  multi-page Tamil PDF discovers Tamil once.
* **Mixed pages work line by line**: the Tamil lines of an English + Tamil form are
  read by the Tamil model, the English lines by the English one.
* **PDFs**: a page that is plainly Latin-script text uses its own text layer (exact,
  instant); every other page, including every non-Latin one, is rendered and read as
  above. Page numbers are preserved. (Non-Latin text layers are deliberately **not**
  trusted: legacy Indian fonts often have garbage ones — see `tests/test_pdf_text_layer.py`.)
* Orientation: a page on its side is turned a quarter turn; a line that still reads
  badly is retried upside down (PaddleOCR's own line classifier misreads non-Latin scripts).

### Files

| File | Job |
|---|---|
| `engine.py` | the one interface: `extract(path, filename)` → pages + summary + main language/script |
| `processor.py` | the line router (detect → tiers → second look → flags) |
| `settings.py` | every setting, all environment variables (see §5) |
| `languages.py` | the language/script catalogue, PaddleOCR model names, ISO codes |
| `language_id.py` | which language, given the script (rule-based, offline) |
| `validation.py` | Unicode structure rules and the "is this made of words" test |
| `result_formatter.py` | page dicts, document summary, the `[OCR]` log lines |
| `paddleocr_vl_engine.py` | PaddleOCR-VL behind the same interface (optional, §6) |
| `benchmark.py` | `py -m ocr.benchmark`: the table below, on your machine |
| `../modules/ocr_pipeline.py` | PDFs, multi-page images, document-level hints, VL fallback |
| `../setup_ocr_models.py` | download + verify every model |

## 3. Setup

No new Python packages. From the project folder:

```
py -m pip install -r requirements.txt        # as before
py setup_ocr_models.py                       # downloads + verifies the detector and 10 recognisers (the 8 new ones: ~70 MB)
py setup_ocr_models.py --check               # report only
py app.py
```

The models are fetched from Hugging Face on first use anyway; the script just does it
up front so the first Tamil upload is not the one that waits, and so a network or disk
problem shows up there. They are kept in the project's `models/paddlex` folder
(`config.py` points `PADDLE_PDX_CACHE_HOME` there; `MODELS_DIR` in `.env` moves it).

## 4. What you get

After an upload the dashboard says, e.g., `Detected languages: English, Tamil`; the
documents list shows languages, character count and low-confidence regions; the
document page has a **How this was read** card and, per page, a **Raw OCR output**
table (every region with its language, script, confidence and flags). The same data as
JSON: `GET /documents/<id>/ocr`.

```jsonc
{
  "ocr": {"status": "ok", "language_labels": ["English", "Tamil"], "scripts": ["Latin", "Tamil"],
          "pages": 1, "characters": 88, "low_confidence_regions": 0, "suspicious_regions": 0,
          "engines": ["ocr"], "models": ["PP-OCRv6_medium_rec", "ta_PP-OCRv5_mobile_rec"], "warnings": []},
  "pages": [{
    "page_number": 1, "confidence": 0.9752,
    "languages": [{"code": "en", "label": "English", "lines": 3}, {"code": "ta", "label": "Tamil", "lines": 3}],
    "regions": [
      {"text": "Government of Tamil Nadu", "confidence": 1.0,  "language": "en", "script": "Latin", "low_confidence": false, "suspicious": false, "model": "PP-OCRv6_medium_rec", "bbox": [44, 38, 418, 86]},
      {"text": "தமிழ்நாடு அரசு",            "confidence": 0.90, "language": "ta", "script": "Tamil", "low_confidence": false, "suspicious": false, "model": "ta_PP-OCRv5_mobile_rec", "bbox": [44, 100, 330, 150]}
    ]
  }]
}
```

**Flags** (nothing is ever corrected or replaced):

* `low_confidence` — confidence below `OCR_LOW_CONFIDENCE` (0.70).
* `suspicious` — below `OCR_SUSPICIOUS_BELOW` (0.60), or mostly in a script its model
  cannot write, or it breaks the structure rules of its script (a vowel sign with no
  letter to attach to, a digit inside a word — this catches real misreadings such as
  the Telugu `రమే్ష్`).
* Lines below `OCR_MIN_CONFIDENCE` (0.30) are left out of the text and listed under `discarded`.
* **unreliable page**: most lines flagged, or Devanagari-looking text that is not made
  of words. The page is shown with a warning, the document's status is *needs review*,
  and the page is **not indexed for chat** (so the LLM cannot answer from junk);
  `OCR_INDEX_UNRELIABLE=1` indexes it anyway.

Logging (`[OCR]` on the console, never the text itself):

```
[OCR] mixed_en_ta.png: 6 text regions | English 3, Tamil 3 | models: PP-OCRv6_medium_rec, ta_PP-OCRv5_mobile_rec | avg confidence 0.98 | low-confidence 0, suspicious 0
[OCR] File: policy.pdf
[OCR] Pages: 2
[OCR] Detected scripts: Tamil, Latin
[OCR] Languages: Tamil 12, English 8
[OCR] Model: ta_PP-OCRv5_mobile_rec
[OCR] Page 1: 14 text regions (Tamil 8, English 6) | avg confidence 0.97
[OCR] Average confidence: 0.96
[OCR] Completed successfully
```

## 4. Languages: what is measured

`py -m ocr.benchmark` runs the real engine over `tests/data/ocr_samples` (35 pages
rendered with Chrome from `manifest.json`, which is the ground truth) on your machine.
Results from the development machine (CPU, Windows 11):

"Similarity" is how much of the written text came back (1.00 = exact); "seconds" is one
page on CPU, models already loaded. All 35 samples came out as expected (35/35).

| Sample | Similarity | Scripts found | Languages named | Flags |
|---|---|---|---|---|
| English | 1.00 | Latin | en | — |
| Hindi / Marathi / Nepali / Sanskrit | 0.97 / 0.99 / 1.00 / 1.00 | Devanagari | hi / mr / ne (+hi) / sa | — |
| **Tamil** | **1.00** | **Tamil** | **ta** | — |
| Telugu | 0.98 | Telugu | te | 1 suspicious line |
| Kannada | 0.79 | Kannada | kn | 2 suspicious lines (weakest supported script) |
| Urdu / Arabic / Persian | 0.90 / 0.95 / 0.92 | Arabic | ur / ar / fa | — |
| Russian / Ukrainian / Greek | 1.00 / 0.99 / 1.00 | Cyrillic / Cyrillic / Greek | ru / uk / el | — |
| Thai / Korean | 0.99 / 1.00 | Thai / Hangul | th / ko | Thai: 1 low-confidence line |
| Japanese / Chinese | 0.98 / 1.00 | CJK | ja / zh | — |
| French / German / Spanish / Portuguese / Italian | 1.00 each | Latin | fr / de / es / pt / it | — |
| English + Tamil, English + Hindi, English + Arabic | 1.00 / 1.00 / 0.99 | both scripts | both | — |
| Hindi + Marathi, Tamil + Telugu | 0.98 / 0.98 | one page, two languages | both | — |
| Numbers/dates (English, Tamil), table (English + Tamil) | 1.00 / 0.99 / 1.00 | — | — | — |
| **Malayalam, Bengali, Gujarati, Punjabi** | 0.22–0.25 | wrong script | wrong | **page reported unreliable** |

The last row is the honest one: PaddleOCR 3.x has no recognition model for these four
scripts, so no routing can read them. Their output is junk in another script, and the
engine says so (every line suspicious, status `needs_review`, page kept out of the chat
index) instead of passing it off as text. See §6 for the optional PaddleOCR-VL fallback
and what it measured.

Time per page on this CPU: 6-8 s for a Latin or Devanagari page, 10-17 s for most
other scripts, up to 27 s for a page that mixes two Indic scripts (every doubtful line
is re-read by the other language's model).

## 5. Settings

All environment variables (put them in `.env`); defaults in `settings.py`.

| Variable | Default | Meaning |
|---|---|---|
| `OCR_PROFILE` | `local_cpu` | `local_gpu` runs on `gpu:0` and enables the VL fallback (§7) |
| `OCR_AUTO_LANGS` | `en,hi` | tier 1: read every line |
| `OCR_EXPAND_LANGS` | `ta,te,ka,ar,ru,el,th,korean` | tier 2: only doubtful lines. Drop a code to never try a script |
| `OCR_EXPAND_BELOW` | `0.90` | a tier-1 reading scoring below this is not trusted |
| `OCR_SECOND_LOOK_BELOW` | `1.01` | after a language is found on a page, re-check lines below this (1.01 = all) |
| `OCR_LOW_CONFIDENCE` / `OCR_SUSPICIOUS_BELOW` / `OCR_MIN_CONFIDENCE` | `0.70` / `0.60` / `0.30` | flag / flag / drop |
| `OCR_VL_MODE` | `off` (`fallback` on `local_gpu`) | `off`, `fallback`, `always` — see §6 |
| `OCR_INDEX_UNRELIABLE` | `0` | `1`: index pages flagged unreliable too |
| `OCR_DET_MODEL` | `PP-OCRv5_server_det` | the shared detector (`PP-OCRv5_mobile_det` is smaller/faster) |
| `OCR_LOG_LEVEL` | `INFO` | |

## 6. The four scripts no PaddleOCR model covers, and PaddleOCR-VL

PaddleOCR 3.x has **no recognition model for Bengali, Gujarati, Punjabi (Gurmukhi) or
Malayalam**. Handed such a page, the Hindi/English/Tamil/... models answer with
fluent junk (the Hindi model reads Bengali as plausible Devanagari at 0.64–0.96).
That cannot be fixed by tuning, so the engine's job for these pages is to **say so**:

* the page is flagged *unreliable* (low confidence, structure rules, and "this
  Devanagari is not made of words" all feed this) — verified on all four samples;
* it is kept out of chat search; the document shows *needs review* and the reason.

**PaddleOCR-VL** (0.9B vision-language model, ~100 languages) is the in-family option, and
it was evaluated for real (isolated environment, PaddleOCR-VL-1.6, CPU):

| Sample | Result |
|---|---|
| Bengali | **exact** (`পশ্চিমবঙ্গ সরকার / নাম: রমেশ কুমার / …`) |
| Gujarati | junk in Devanagari (similarity 0.20) — even invented a plausible `नाम: रमेश कुमार` |
| Punjabi | junk in Devanagari (0.25) |
| Malayalam | junk in Telugu/Tamil (0.20) |
| Tamil (for comparison) | one wrong vowel (the line router is exact) |
| cost | ~4.5 min to load, 1–3 min **per page** on this CPU, ~2 GB download |

So it is a rescue for scripts nothing else reads, not a better general reader — it
helps for Bengali, not for the other three — and its answers carry no confidence. Therefore:

* it is **off** by default on CPU; `OCR_VL_MODE=fallback` sends only pages the router
  flagged, and **believes the answer only if it is in one of the four uncovered scripts**
  (in any other script it is the router's failure repeated fluently);
* its text is checked against the same structure rules and carries a "check against the
  page" warning;
* installing it into this environment is **not free**: `pip install "paddleocr[doc-parser]"`
  downgrades PyYAML (which ChromaDB wants newer) and adds `openai`, `lxml`, `tiktoken`, ….
  Use a separate virtual environment, or accept that. `py setup_ocr_models.py --vl` loads
  and verifies it once installed; it never installs anything itself.

If you need reliable Gujarati/Punjabi/Malayalam, a different engine is required (e.g. a
Tesseract language pack). This app deliberately keeps OCR local and sends no image
to a hosted service.

## 7. LOCAL_CPU or LOCAL_GPU

| | `local_cpu` (default; what was tested) | `local_gpu` (not tested here: no NVIDIA GPU) |
|---|---|---|
| Needs | nothing special | NVIDIA GPU + a CUDA build of PaddlePaddle (`paddlepaddle-gpu`) |
| Page, English/Hindi | ~7–10 s | far faster |
| Page, a new script | + ~5–20 s the first time (model load), then ~8–20 s | |
| Models | load lazily on first use | same, on `gpu:0` |
| PaddleOCR-VL | off (minutes per page) | `fallback`: seconds per page |

Speed on a CPU is dominated by the detector and the number of lines; to trade accuracy
for speed set `OCR_DET_MODEL=PP-OCRv5_mobile_det`, shorten `OCR_EXPAND_LANGS` to the scripts
you actually use, or keep the default `OCR_SECOND_LOOK_BELOW`.

## 8. Tests

```
pytest tests/test_multilingual_ocr.py                  # ~1 min: routing with fake recognisers, language ID,
                                                       #   validation, storage, UI, the VL adapter
pytest tests/test_multilingual_ocr.py -m real_ocr      # minutes: the real models on the 35 images, plus
                                                       #   rotated, blurred, tabular and multi-page-PDF variants
py -m ocr.benchmark                                    # the accuracy table
```

The real-OCR tests check the **script** of the output (Tamil must be Tamil characters),
the language label, dates/numbers/amounts kept exactly, a table with two languages,
rotation (90°, 180°, 7°), a degraded scan (right, or says it is unsure — never wrong *and*
confident), a 4-page English/Tamil/Hindi/mixed PDF, and the before/after of the Tamil bug.

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| First page in a new script takes ~20–40 s | its model is loading/downloading: run `py setup_ocr_models.py` once |
| `OSError … shm.dll` when importing | on Windows `paddle` must not be imported before `torch`: import `paddleocr` first (the app and the scripts do) |
| A script is never recognised | its code is missing from `OCR_EXPAND_LANGS`, or its model is not downloaded (`setup_ocr_models.py --check`) |
| "needs review" on a page that looks fine | a legitimately Devanagari page of names/numbers with confidence < 0.92 can trip the "no words" test; read the warning, or set `OCR_INDEX_UNRELIABLE=1` |
| Hindi vs Marathi labelled wrongly | the label comes from marker words, so a short page can be ambiguous; the *text* is unaffected |
| `₹` missing from a Tamil line | the Tamil recogniser has no `₹` in its alphabet (the English model does) |
| Kannada accuracy ~0.8 | only an older (PP-OCRv3) Kannada model exists |
| Arabic/Urdu lines in the wrong order | right-to-left rows are ordered right-to-left; check `bbox` in the raw output |

## 10. Known limits (measured, not hoped)

* Bengali, Gujarati, Punjabi, Malayalam: flagged, not read (§6).
* Language labels within a shared script (Hindi/Marathi/Nepali, Arabic/Persian/Urdu,
  Russian/Ukrainian, the Latin languages) are rule-based and can be wrong on very short text.
* The Tamil, Telugu and Kannada recognisers make occasional vowel-sign and conjunct
  errors on stylised fonts (Telugu measured 0.98 similarity, Kannada 0.79); the structure
  check flags some of them.
* The chat layer, not OCR: with several documents holding the same field in different
  languages, an unscoped question in one language can be answered from another
  document (retrieval ranks the right one first; the answer stage translates the
  question and prefers the English label). Scoping the chat to a document avoids it.

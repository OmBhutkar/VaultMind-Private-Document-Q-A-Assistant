# Technical guide — how VaultMind is built

A multi-user document management app built on top of the original PaddleOCR
extractor: users register, upload documents (images, PDFs, Word, Excel,
PowerPoint, web pages, text and more — see "Supported formats") into category
folders, the existing OCR engine or a direct reader extracts their text,
documents are auto-classified, chunked,
embedded and stored in ChromaDB with per-user isolation, and a chat page
answers questions using only that user's own documents, with citations.

For the simple "how do I start this app" instructions, see
[READ_ME_FIRST.txt](../READ_ME_FIRST.txt). This file documents how the vault/RAG
layer is put together.

## Stack

- **Backend**: Flask (session-based auth, no Flask-Login)
- **OCR**: `ocr/processor.py` (PaddleOCR), extended with two-tier per-line
  language routing so one page can mix scripts — see
  [ocr/README.md](../ocr/README.md). PDFs are rendered page-by-page to images with
  PyMuPDF and OCR'd the same way as any uploaded image.
- **Direct readers** (`readers/`): formats that already contain their text
  (Word, Excel, PowerPoint, OpenDocument, RTF, web pages, e-mail, e-books,
  text/CSV/JSON/XML) are read exactly, with no OCR — see below.
- **Classification**: keyword-scored, `modules/document_classifier.py`
- **Chunking**: LangChain's `RecursiveCharacterTextSplitter`
- **Embeddings**: `BAAI/bge-m3` (1024-dim, multilingual) on **ONNX Runtime**, exported
  once by `tools/export_bge_m3.py`; `intfloat/multilingual-e5-small` is the secondary
  model, used only until BGE-M3 is exported — see "Models" below
- **Vector store**: ChromaDB via `langchain-chroma`, persisted to `data/chroma/`
- **LLM (chat)**: configurable — fully local/offline by default (see below)
- **User storage**: `users.xlsx` (openpyxl) — swappable later, see Repositories

## Running it

```
py app.py            # Windows
python3 app.py        # macOS / Linux
```

Then open `http://127.0.0.1:5000` — it redirects to `/login`. Register an
account, upload a document from the dashboard, and use "Chat with My
Documents" once it's indexed. The original standalone OCR tester is still at
`/ocr-tool`, unchanged.

First install: `pip install -r requirements.txt`. `sentence-transformers`
pulls in PyTorch if not already present, so the first install is a sizeable
download. Then download the models once (next section).

## Models

Every model runs on this computer and lives in the project's `models/` folder
(`MODELS_DIR` in `.env` moves it). The Hugging Face and PaddleX caches are
redirected there as well (`config.py`), so nothing is stored in `~/.cache` or
`~/.paddlex`.

| Component | Model | Role | Folder |
|---|---|---|---|
| OCR | PaddleOCR (PP-OCRv5/v6) | Reads scanned PDFs/images, per-script recognition | `models/paddlex/` |
| Embedding model | `BAAI/bge-m3` | 1024-dimension multilingual embeddings: **primary** | `models/bge-m3-onnx/` |
| Embedding runtime | ONNX Runtime (`onnxruntime`) | Runs the exported BGE-M3 graph on CPU; that is why it has to be exported once with `tools/export_bge_m3.py` before the app can load it | — |
| Embeddings, secondary | `intfloat/multilingual-e5-small` | Turns text into vectors until BGE-M3 is exported (fallback) | `models/multilingual-e5-small/` |
| Indic re-ranking, secondary | IndicBERT v2 | Re-ranks results for Indic-script questions only; the hosted API (`indicbert.kuldiary.ai`, `INDICBERT_API_KEY`) is used first, the local model is its fallback | `models/indicbert-v2/` |
| Translation | `NLLB-200-distilled-600M` (ctranslate2 int8) | Translates Indic-language questions | `models/nllb-200-distilled-600m-ct2-int8/` |
| Chat (main) | `Qwen2.5-1.5B-Instruct` (ctranslate2, int8) | Writes the answers | `models/qwen2.5-1.5b-ct2-int8/` |
| Voice | `faster-whisper` (small) | Voice input transcription | `models/faster-whisper-small/` |
| Source checkpoints | — | What the converted folders above were made from, and tokenizers | `models/huggingface/` |

Download everything at once (≈9 GB; the BGE-M3 export needs ~8 GB of free RAM
and the `onnx` package, which is in `requirements.txt`):

```
py tools/download_models.py              # every model above
py tools/download_models.py --check      # what is already there
py tools/download_models.py --only bge-m3,voice
```

or step by step: `py setup_ocr_models.py`, `py tools/export_bge_m3.py`,
`py -m modules.embeddings download-fallback`, `py -m indicbert.download_model`,
`py -m modules.llm download`, `py -m modules.translation download`,
`py -m voice.transcriber download`.

**Embeddings, primary and secondary.** `modules/embeddings.py` decides from the
files on disk: if `models/bge-m3-onnx/` holds the exported graph, BGE-M3 is used;
otherwise e5 is used, so the app works from the first start. A BGE-M3 export that exists
but fails to load is reported with the fix; the app never quietly mixes e5 and BGE-M3
vectors. The startup log says which one is active:

```
[app] Embeddings: BAAI/bge-m3 (primary, ONNX Runtime from ...\models\bge-m3-onnx).
```

**How BGE-M3 runs.** `tools/export_bge_m3.py` exports it to ONNX, fuses each layer's
attention / LayerNorm / GELU with ONNX Runtime's transformer optimizer, and quantizes it
to int8 with per-channel weights (`--fp32` keeps full precision). The result is only kept
if it matches PyTorch: lowest cosine 0.985, and the right passage on top for every test
question. At run time every text is embedded on its own, never padded into a batch with
others. The int8 graph scales each layer's input by the whole input tensor, so in a batch
a chunk's vector would depend on its neighbours. Several texts run at once, one CPU thread
each (`EMBEDDING_THREADS`). The tokenizer is loaded with the `tokenizers` library directly.

Measured on this project's laptop (i5-1145G7, 4 cores), on 58 real chunks:

| | before | now |
|---|---|---|
| model load | 10.8 s | 1.2 s |
| embedding documents | 5.9 chunks/s | 10.6 chunks/s |
| one question | 17 ms | 26 ms |
| same text, alone vs among others | cosine 0.982 | identical |

The int8 model finds the same documents as fp32 within one question either way, on 120
labelled questions (`indicbert/eval_data.py` plus the multi-document test vault). fp32 is
3× slower.

The vector index is stamped with the model *and* its exported variant
(`BAAI/bge-m3#onnx-int8-fused-pc`). Exporting BGE-M3, re-exporting it differently, or
changing the chunking (`INDEX_VERSION`) makes the next start re-embed every stored
document once from its stored OCR text, with no re-OCR.

`py tools/export_bge_m3.py --check` re-tests an export; `py -m modules.embeddings check`
loads whatever is active, embeds one sentence and prints the load time and index tag.

### Questions in Marathi, Hindi and other Indian languages

IndicBERT (`indicbert/`) ranks and matches Indian-language text, but it is an
encoder: it cannot translate or write an answer, and the local chat model
cannot read Marathi. So that a Marathi question works over an *English*
document, the question is translated to English (searched together with the
original, read by the chat model in English) and the answer is translated
back. One-time setup (downloads ~2.5 GB, converts it to ~0.6 GB; fully local
afterwards, nothing is sent anywhere):

```
py -m modules.translation download
```

Without it everything still works — Indian-language questions just only match
documents written in that same language, as before. The model (NLLB-200) is
licensed **CC-BY-NC-4.0 (non-commercial)**; for commercial use clear the
licence or swap in another model (`TRANSLATION_MODEL`, `modules/translation.py`).
A translated answer is only shown if every number and identifier survived the
translation; otherwise you get the English answer. The chat's "How this was
answered" panel shows the English question and the English original.

## Configuration (`.env`)

All settings have defaults in `config.py`; only override what you need to
change. Key ones:

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | *(random per restart if unset)* | Signs the session cookie — set a fixed value so logins survive a restart |
| `LLM_PROVIDER` | `ctranslate2` | The local chat model's backend: `ctranslate2` / `transformers`, or `none` for extractive answers only — see `modules/llm.py` |
| `MODELS_DIR` | `models` | Where every model is downloaded/converted to (see "Models") |
| `EMBEDDING_MODEL` / `EMBEDDING_BACKEND` | `BAAI/bge-m3` / `onnx` | Primary embedding model and its runtime (`onnx` = ONNX Runtime, `torch` = sentence-transformers) |
| `EMBEDDING_FALLBACK_MODEL` | `intfloat/multilingual-e5-small` | Secondary embeddings while BGE-M3 is not exported (empty = none) |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `1000` / `150` | Chunking |
| `RAG_TOP_K` | `5` | Chunks retrieved per question |
| `LLM_CONTEXT_CHARS` | `3000` | How much retrieved text the chat model reads per question. On CPU it reads ~120 prompt tokens/s and writes ~8 tokens/s, so this is the main speed/accuracy dial — see "How long a chat answer takes" below before lowering it |
| `LLM_THREADS` | *(CPU thread count)* | CPU threads for the chat model. Measured here (4 cores / 8 threads): 8 is fastest |
| `RAG_PERF_LOG` | `1` | Log `[PERF]` timings for every chat answer (numbers only, no document text) |
| `TRANSLATION_ENABLED` | `1` | Translate Indian-language questions/answers (needs `py -m modules.translation download`) |
| `MAX_UPLOAD_MB` | `25` | Upload size limit |
| `PDF_RENDER_DPI` | `200` | Resolution PDF pages are rendered at before OCR |
| `TEXT_PAGE_CHARS` | `3000` | Text with no pages of its own (a web page, a `.txt`, an unpaginated Word file) is cut into pages of about this many characters |
| `SPREADSHEET_MAX_ROWS` | `5000` | Rows read from each sheet / CSV |
| `MAX_UNPACKED_MB` | `200` | A zipped format (docx, xlsx, epub...) is refused if it would unpack to more than this |
| `MAX_EXTRACTED_CHARS` | `3000000` | A document's text is cut off here |
| `OCR_FALLBACK_MIN_WORDS` / `MAX_OCR_IMAGES` | `20` / `30` | A Word/PowerPoint/e-book file with fewer words than this has its pictures read with OCR instead (at most that many) |
| `MAX_IMAGE_FRAMES` | `30` | Pages read from a multi-page TIFF or animated GIF |

See `.env.example` for the full list with comments.

## How long a chat answer takes

Every chat answer logs where its time went (`modules/perf.py`; numbers only, never
document text):

```
[PERF] Retrieval time: 0.87s
[PERF] Context preparation time: 0.01s
[PERF] LLM generation time: 19.54s
[PERF] Total answer time: 20.58s
[PERF] Fast path: NOT USED
[PERF] LLM call: YES
[PERF] Context characters: 2632
[PERF] Generated tokens: 54
[PERF] Answer method: llm
```

*Fast path USED* = the answer needed no LLM (a verbatim field such as "policy number",
a library question, small talk) and takes about a second. Otherwise the time is the
LLM's: on a 4-core laptop CPU it reads ~120 prompt tokens/s and writes ~8 tokens/s,
so `prompt tokens / 120 + answer tokens / 8` seconds. Retrieval (~1 s; ~4 s for Hindi/
Marathi/Tamil questions, which are also translated) and context preparation (~10 ms)
are not the bottleneck.

Measured on 5 real questions (Sharma Auto Care bill + cricket-cup plan), this machine:

| `LLM_CONTEXT_CHARS` / `LLM_MAX_NEW_TOKENS` | avg answer time | answers |
|---|---|---|
| 3000 / 160 (default) | ~22 s | all correct |
| 2500 / 110 | ~23 s (most contexts were already under 2500) | a 9-item list was cut after 7 items (the 110-token limit); a typo question came back with an incomplete answer |
| 1800 / 110 | ~14 s | 2 of 8 answerable questions came back "not found" |
| 1400 / 110 | ~11 s | the same failure on the one question tried |

The failures are real, not noise: the retrieved chunk that holds the answer is
sometimes ranked 4th or 5th (page-footer chunks take earlier slots), and a smaller
context cuts it off. So the defaults stay at 3000 / 160. To trade accuracy for speed
anyway, set `LLM_CONTEXT_CHARS` in `.env` and re-check real answers. Shortening the
system prompt saves under a second and, measured, made the 1.5B model invent an answer
for an absent field — so it was left as is (see the comment above `SYSTEM_PROMPT`).

## Multilingual OCR (any language, mixed on one page, no language menu)

The upload page has no language dropdown. Every line of a page is read by the
local PaddleOCR model that fits it — English / French / German / Spanish /
Portuguese / Italian / Chinese / Japanese, Hindi / Marathi / Nepali / Sanskrit,
Tamil, Telugu, Kannada, Arabic / Persian / Urdu, Russian / Ukrainian, Greek, Thai,
Korean — so a document can mix scripts, and the original characters are kept
exactly (nothing is translated before indexing). What was found is shown on the
dashboard after an upload, on the documents list, and, with the raw OCR output
and every region's confidence, on the document page.

```
py setup_ocr_models.py            # once: download every recognition model (and check them)
pytest tests/test_multilingual_ocr.py            # fast: routing, language ID, validation, storage (seconds)
pytest tests/test_multilingual_ocr.py -m real_ocr   # the real models on 35 sample images (minutes)
```

Honest limits, measured: PaddleOCR 3.x has **no model for Bengali, Gujarati, Punjabi
(Gurmukhi) or Malayalam**. Pages in them are flagged "needs review" and kept out of
chat search instead of being passed off as text; PaddleOCR-VL can read some of them
(Bengali exactly in our test; Gujarati and Punjabi not) but is optional and heavy.
Full design, settings, the Tamil before/after, performance and troubleshooting:
**[ocr/README.md](../ocr/README.md)**.

## Supported formats

What can be uploaded is one list, `config.UPLOAD_FORMATS`: the server's check,
the file picker, the error messages and the readers all come from it.

| Group | Extensions | How the text is read |
|---|---|---|
| Images | jpg jpeg png webp bmp tif tiff gif | OCR (PaddleOCR). WebP/BMP/GIF/TIFF are decoded with Pillow first — each frame of a multi-page TIFF is a page, transparency is laid over white, 16-bit scans are scaled |
| PDF | pdf | the page's own text layer when it is plainly Latin-script text, otherwise OCR |
| Word & documents | docx docm odt rtf | read directly: paragraphs, lists, tables (a header row names the columns), text boxes, headers/footers, footnotes; Word's own page breaks become pages |
| Excel & data | xlsx xlsm ods csv tsv | one page per visible sheet; dates as `09-Feb-2027`, percentages with `%`; each table's header row names its columns, and an empty cell never shifts the values after it |
| PowerPoint | pptx pptm odp | one page per slide, in presentation order, with tables and speaker notes (slide numbers and footers left out) |
| Web pages | html htm xhtml mhtml mht | read like a person reads the page: scripts, styles, menus and hidden parts dropped; tables, lists and definition lists kept; a saved page (`.mhtml`) uses its HTML part |
| Text | txt text log md markdown json xml yaml yml | any common encoding (UTF-8/16, Windows-1252, ...); Markdown loses its markup characters, JSON/XML become `Name: value` lines |
| E-books & email | epub eml | an e-book chapter by chapter in reading order; an e-mail's headers, body and attachment names |

Not supported: the old binary Office formats (`.doc`, `.xls`, `.ppt`) — the
upload says to re-save them as `.docx`/`.xlsx`/`.pptx` (or PDF) — and password-
protected files. A Word/PowerPoint/e-book file that is mostly pictures (a scan
pasted into Word) has too little text of its own, so its pictures are read with
OCR instead.

How it fits together: `modules/ocr_pipeline.process_document()` is the one entry
point. Images and PDFs go to OCR as before; every other extension goes to
`readers.read()` (`readers/__init__.py`), which returns pages laid out exactly
as an OCR'd page is — columns separated by runs of spaces, a table as
`Row — Header: value; Header: value` — so cleaning, field extraction, alerts
and chat treat every format alike. To add a format: write a reader in
`readers/`, register it in `readers._READERS`, and add its extension to
`config.UPLOAD_FORMATS`. `tests/test_formats.py` covers every reader.

## Multi-user isolation (read this before changing `modules/vector_store.py`)

Every ChromaDB read/write goes through `modules/vector_store.py`, and every
function there takes `user_id` as a **required** argument that gets baked
into the Chroma `where` filter server-side. `modules/rag.py` and
`modules/document_manager.py` never touch Chroma directly and never build a
`where` clause themselves — there is no code path that can query or delete
another user's chunks.

`user_id` always comes from `modules/security.current_user_id()` (the signed
Flask session), never from a request body, query string, or URL segment.
Document ownership checks return **404** (not 403) for another user's
document ID, so existence is never revealed.

This is exercised end-to-end in `tests/test_isolation.py` — run it with:

```
pytest tests/test_isolation.py -v
```

(It runs the real OCR/embedding pipeline against a temp data directory, no
mocks — expect ~30-60s including the first PaddleOCR model load.)

## Repositories (swap-later points)

- **Users**: `utils/excel_manager.py` (users.xlsx) behind `modules/auth.py`.
  Replace the former to move to SQLite/Postgres without touching auth logic
  or routes.
- **Document metadata**: a per-user JSON index at
  `data/users/<user_id>/documents/index.json`, behind the functions at the
  top of `modules/document_manager.py`.
- **Classifier**: `modules/document_classifier.classify(text)` is a pure
  keyword scorer today; swap its body for an ML/LLM call without changing
  any caller.

## Project layout

```
config.py                    Central settings (env-driven)
modules/
  auth.py, security.py       Registration/login, session gating
  ocr_pipeline.py            Bridges uploads into ocr/ (images, PDFs) and readers/ (everything else)
  document_classifier.py     Category detection
  document_manager.py        Document index + upload/delete/category orchestration
  embeddings.py              Embeddings: BGE-M3 on ONNX Runtime (primary), e5 (secondary)
  vector_store.py            ChromaDB access (user_id always required)
  rag.py                     Chunking, retrieval, answer formatting
  llm.py                     Local LLM backends (ctranslate2/transformers/none)
utils/
  excel_manager.py           users.xlsx access
  file_utils.py              Filesystem/path safety helpers
tools/
  download_models.py         Every model into models/ in one go (--check: what is there)
  export_bge_m3.py           One-time BGE-M3 -> ONNX export for the primary embeddings
models/                      All downloaded/converted models (not in version control)
readers/                     Direct text extraction: Word, Excel, PowerPoint, OpenDocument,
                              RTF, web pages, e-mail, e-books, text/CSV/JSON/XML
templates/, static/          Pages: login, register, dashboard, documents,
                              document view, chat, plus the original /ocr-tool
tests/test_isolation.py      Multi-user privacy tests
```

## Known simplifications

- The "Chat" action on a document row opens the general chat page rather
  than pre-scoping the conversation to that one document (retrieval still
  works across everything relevant, it's just not filtered to it up front).
- `modules/vector_store.query()` supports an optional `category` filter;
  a `document_id` filter isn't wired up to the chat API yet, only used
  internally for delete/category-update.

Both are small additions if you want them — nothing architectural stands in
the way.

# Kuldiary AI Demo — V1 setup

This is a small Flask app that shows Kuldiary's AI pipeline (document -> chunks ->
embeddings -> search -> answer) actually working end to end on your own machine,
using:

- **OCR_Extractor's code, unchanged** — for reading documents (PaddleOCR + all its
  format readers) and for generating answers (Qwen2.5-1.5B via ctranslate2, plus the
  grounding/hallucination check). This app imports those modules directly; it does
  not copy or modify a single line of OCR_Extractor.
- **kuldiary-ai-layer's code, unchanged** — for chunking text into passages and for
  BGE-M3 embeddings. Same thing: imported directly, nothing copied.
- **ChromaDB, new** — a small local vector database standing in for the S3 bucket +
  Postgres/pgvector index that Kuldiary's real deployment uses, since this machine
  has no AWS access. Everything is stored in a `chroma_store/` folder next to this app.

Nothing in OCR_Extractor or kuldiary-ai-layer is changed by any of this — this app
only imports from both. It lives in its own folder (`kuldiary_demo_v1/`, this one)
right inside OCR_Extractor, but is otherwise completely separate: its own Flask app,
its own port (5050), its own `chroma_store/` and `uploads/` folders. Nothing you do
here touches OCR_Extractor's real `app.py`, its `data/` folder, or its users.

**Scope, read this first:** this demo has no per-user login or isolation — every
upload goes into one shared index and any question can retrieve from anything
anyone uploaded here. Its retrieval is plain BGE-M3 cosine top-k, with no keyword
fusion, re-ranking or Indic-language boost. OCR_Extractor's own `app.py` already has
all of that, scoped per logged-in user — this demo is for trying the core
OCR → chunk → embed → search → answer loop quickly, not a replacement for it.

## Step 1 — where this folder is

This folder, `kuldiary_demo_v1/`, already sits inside OCR_Extractor
(`D:\OCR-AI-Part-V2-main\kuldiary_demo_v1\`). You don't need to move it — `app.py`
below finds OCR_Extractor's code from `demo_config.py`'s `OCR_EXTRACTOR_PATH`,
which already points one level up, at `D:\OCR-AI-Part-V2-main`.

## Step 2 — export the BGE-M3 embedding model (one time only)

kuldiary-ai-layer ships the *lock file* for BGE-M3 (`kuldiary_ai/embedding/model.lock.json`)
but not the model itself — the real model files are kept outside git. You export them
once, yourself:

```bash
cd path\to\kuldiary-ai-layer
python -m venv .export-venv
.export-venv\Scripts\activate
pip install torch transformers onnx numpy
python tools/export_bge_m3.py --model embedder --out ../embed-models/bge-m3
deactivate
```

This downloads `BAAI/bge-m3` from Hugging Face (~2.2 GB) and writes the ONNX model to
`..\embed-models\bge-m3` (a folder next to kuldiary-ai-layer, matching its own
convention). It also checks the export matches PyTorch to very high precision before
writing anything, so if it completes, the model is good.

On this machine that export is already done, at `D:\Kuldairy Project\embed-models\bge-m3`
(`model.onnx`, `model.onnx_data`, `tokenizer.json`), which is exactly what
`demo_config.py`'s default `BGE_M3_MODEL_DIR` points at — you can skip this step here.

You only need `torch`/`transformers`/`onnx` for this one-time export — they are NOT
needed to run the app itself afterward, which is why this uses its own throwaway
`.export-venv` rather than installing them into OCR_Extractor's environment.

If `demo_config.py`'s default `BGE_M3_MODEL_DIR` doesn't match where you put the
export, edit that one line.

## Step 3 — install the few extra packages this app needs

Activate **OCR_Extractor's own virtual environment** (not a new one — this app
imports OCR_Extractor's code directly, so it needs the packages already installed
there: ctranslate2, transformers, PaddleOCR, etc.):

```bash
cd D:\OCR-AI-Part-V2-main
.venv\Scripts\activate
cd kuldiary_demo_v1
pip install -r requirements.txt
```

On this machine OCR_Extractor's venv already has flask, chromadb, onnxruntime and
tokenizers (it uses them itself), so this step usually installs nothing new.

## Step 4 — check the two paths in `demo_config.py`

Open `demo_config.py` and confirm `OCR_EXTRACTOR_PATH` and `KULDIARY_AI_PATH` match
where those two folders actually are on your machine. They're pre-filled with the
paths from this conversation — change them if you moved either folder.

## Step 5 — run it

With OCR_Extractor's venv still active, from inside `kuldiary_demo_v1/`:

```bash
cd D:\OCR-AI-Part-V2-main\kuldiary_demo_v1
python app.py
```

Open **http://127.0.0.1:5050** in your browser. Upload a document (same file types
OCR_Extractor already handles — scanned PDFs, images, Word, Excel...), wait for it
to index, then ask a question about it. This runs alongside OCR_Extractor's real app
(if that is also running, e.g. on port 5000) without conflict — different port,
different storage folder.

## What to expect

- The LLM answering your questions is whichever model OCR_Extractor's `.env` has set
  as `LLM_MODEL` / `LLM_CT2_MODEL_DIR` right now (Qwen2.5-1.5B by default) — change it
  there, not here, since this app reads OCR_Extractor's own config directly.
- If an answer looks unsure (orange border in the chat), that's the grounding check
  catching an answer it couldn't fully confirm against your document — same
  protection OCR_Extractor gives you, reused here as-is.
- This is a V1 focused purely on proving the AI loop works end to end. It
  deliberately leaves out everything else OCR_Extractor has (multi-user accounts,
  chat history, PDF export, voice, dual-model verification, the dues/total feature,
  etc.) — those can be added the same way, by importing more of OCR_Extractor's
  modules, once this core loop is confirmed working well.

## If something fails

- `/health` (http://127.0.0.1:5050/health) shows whether the LLM loaded and how many
  chunks are indexed — check this first.
- "Could not import OCR_Extractor's 'ocr' package" — `OCR_EXTRACTOR_PATH` in
  `demo_config.py` is wrong, or you're not running inside OCR_Extractor's venv.
- "BGE-M3 model not found" — step 2 wasn't completed, or `BGE_M3_MODEL_DIR` points
  somewhere else than where you exported it.
- "The local LLM isn't loaded" — check `LLM_PROVIDER` / `LLM_CT2_MODEL_DIR` in
  OCR_Extractor's own `.env`, exactly as you would for OCR_Extractor itself.
- Port 5050 already in use — another copy of this demo is already running; stop it,
  or change `FLASK_PORT` in `demo_config.py`.

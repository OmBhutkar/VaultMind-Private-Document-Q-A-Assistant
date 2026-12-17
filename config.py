"""
Central configuration for the document vault + RAG chatbot layer.

Everything here is read from the environment (populated from .env by
app.py's _load_dotenv) so behaviour can be changed without editing code.
Values already set in the real environment always win over these defaults.
"""

from __future__ import annotations

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------- #
# Model storage — EVERY downloaded or converted model lives under MODELS_DIR
# --------------------------------------------------------------------------- #
#
#   models/
#     bge-m3-onnx/                       primary embeddings (tools/export_bge_m3.py)
#     multilingual-e5-small/             secondary embeddings (fallback)
#     indicbert-v2/                      IndicBERT v2 (py -m indicbert.download_model)
#     qwen2.5-1.5b-ct2-int8/             chat model (py -m modules.llm download)
#     nllb-200-distilled-600m-ct2-int8/  translator (py -m modules.translation download)
#     faster-whisper-small/              voice input (py -m voice.transcriber download)
#     bge-reranker-v2-m3-onnx/           optional cross-encoder (export_reranker_onnx.py)
#     paddlex/                           PaddleOCR PP-OCRv5/v6 models (py setup_ocr_models.py)
#     huggingface/                       Hugging Face cache: source checkpoints the folders
#                                        above were converted from, and tokenizers
#
# The library caches are pointed here instead of ~/.cache/huggingface and ~/.paddlex.
# Those are read when each library is first imported, which is why this sits at the
# very top of config.py — every entry point (app.py, the download commands, the tests)
# imports config before any model library. Move everything at once with MODELS_DIR.
MODELS_DIR = os.path.abspath(os.path.join(BASE_DIR, os.environ.get("MODELS_DIR", "").strip() or "models"))
HF_HOME_DIR = os.path.join(MODELS_DIR, "huggingface")
PADDLEX_HOME_DIR = os.path.join(MODELS_DIR, "paddlex")
os.environ["HF_HOME"] = HF_HOME_DIR
os.environ["HF_HUB_CACHE"] = os.path.join(HF_HOME_DIR, "hub")
os.environ["SENTENCE_TRANSFORMERS_HOME"] = os.path.join(HF_HOME_DIR, "sentence-transformers")
os.environ["PADDLE_PDX_CACHE_HOME"] = PADDLEX_HOME_DIR


def model_dir(name: str) -> str:
    """A folder under MODELS_DIR; a *_DIR variable in .env may point elsewhere,
    and a relative one there is read from the project folder."""
    return os.path.join(MODELS_DIR, name)


def _path(env_name: str, default: str) -> str:
    value = os.environ.get(env_name, "").strip()
    return os.path.join(BASE_DIR, value) if value and not os.path.isabs(value) else (value or default)


# --------------------------------------------------------------------------- #
# Storage locations
# --------------------------------------------------------------------------- #

DATA_DIR = os.path.join(BASE_DIR, "data")
USERS_DIR = os.path.join(DATA_DIR, "users")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma")
USERS_XLSX = os.path.join(BASE_DIR, "users.xlsx")

# document_id -> owning user_id, for cross-user lookups (Shared Documents).
DOCUMENT_OWNERS_PATH = os.path.join(DATA_DIR, "document_owners.json")

# --------------------------------------------------------------------------- #
# Document categories
# --------------------------------------------------------------------------- #

# Display label -> folder name (lowercase, filesystem-safe). Order here is
# the order categories are shown in the dashboard/documents page.
CATEGORIES: dict[str, str] = {
    "Insurance": "insurance",
    "Warranty": "warranty",
    "Medical": "medical",
    "Bank": "bank",
    "Property": "property",
    "Education": "education",
    "Identity": "identity",
    "Other": "other",
}
DEFAULT_CATEGORY = "Other"

# --------------------------------------------------------------------------- #
# Upload handling
# --------------------------------------------------------------------------- #

# What can be uploaded, grouped the way the upload card names it. This is the one
# list: the extensions the server accepts, the browser's file picker, the error
# message and the readers (readers/, modules/ocr_pipeline.py) all come from it.
# Images are read with OCR, a PDF by its text layer or OCR; every other format
# is read directly (readers/), so its text is exact and needs no OCR.
UPLOAD_FORMATS: dict[str, tuple[str, ...]] = {
    "Images": ("jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "gif"),
    "PDF": ("pdf",),
    "Word & documents": ("docx", "docm", "odt", "rtf"),
    "Excel & data": ("xlsx", "xlsm", "ods", "csv", "tsv"),
    "PowerPoint": ("pptx", "pptm", "odp"),
    "Web pages": ("html", "htm", "xhtml", "mhtml", "mht"),
    "Text": ("txt", "text", "log", "md", "markdown", "json", "xml", "yaml", "yml"),
    "E-books & email": ("epub", "eml"),
}
IMAGE_EXTENSIONS = frozenset(UPLOAD_FORMATS["Images"])
ALLOWED_DOCUMENT_EXTENSIONS = {ext for group in UPLOAD_FORMATS.values() for ext in group}

# Old binary Office files can't be read without Office itself; say what to do.
LEGACY_FORMAT_HINTS: dict[str, str] = {
    "doc": "Old Word (.doc) files can't be read. Open it in Word, choose Save As, pick .docx (or PDF), and upload that.",
    "dot": "Old Word (.dot) files can't be read. Open it in Word, choose Save As, pick .docx (or PDF), and upload that.",
    "xls": "Old Excel (.xls) files can't be read. Open it in Excel, choose Save As, pick .xlsx (or .csv), and upload that.",
    "ppt": "Old PowerPoint (.ppt) files can't be read. Open it in PowerPoint, choose Save As, pick .pptx (or PDF), and upload that.",
    "pps": "Old PowerPoint (.pps) files can't be read. Open it in PowerPoint, choose Save As, pick .pptx (or PDF), and upload that.",
}

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "25"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# Reading formats other than images and PDFs (readers/). Text that has no pages
# of its own (a web page, a .txt, a Word file nobody paginated) is cut into
# pages of about this many characters so a long document still has page
# numbers to cite; a spreadsheet sheet stops after this many rows; a zipped
# format (docx, xlsx, ...) is refused if it would unpack to more than this; and
# a document whose text comes to more than MAX_EXTRACTED_CHARS is cut off there.
TEXT_PAGE_CHARS = int(os.environ.get("TEXT_PAGE_CHARS", "3000"))
SPREADSHEET_MAX_ROWS = int(os.environ.get("SPREADSHEET_MAX_ROWS", "5000"))
MAX_UNPACKED_MB = int(os.environ.get("MAX_UNPACKED_MB", "200"))
MAX_EXTRACTED_CHARS = int(os.environ.get("MAX_EXTRACTED_CHARS", "3000000"))
# A Word/PowerPoint/e-book file that is mostly pictures (a scan pasted into
# Word) has too little text of its own: its pictures are read with OCR instead
# when it has fewer words than this.
OCR_FALLBACK_MIN_WORDS = int(os.environ.get("OCR_FALLBACK_MIN_WORDS", "20"))
MAX_OCR_IMAGES = int(os.environ.get("MAX_OCR_IMAGES", "30"))
# Pages read from a multi-page TIFF or an animated GIF/WebP.
MAX_IMAGE_FRAMES = int(os.environ.get("MAX_IMAGE_FRAMES", "30"))

# DPI used when rendering a PDF page to an image for OCR (see modules/ocr_pipeline.py).
PDF_RENDER_DPI = int(os.environ.get("PDF_RENDER_DPI", "200"))

# A born-digital PDF already contains its text: reading that takes milliseconds
# a page and is exact, where rendering + OCR takes seconds a page. Used ONLY for
# pages that are plainly Latin-script text (no large images, enough words) —
# scans, photos and Marathi/Hindi/other-script pages (whose fonts often have a
# broken text layer) are still OCR'd. "0" always OCRs.
PDF_USE_TEXT_LAYER = os.environ.get("PDF_USE_TEXT_LAYER", "1") == "1"
PDF_TEXT_LAYER_MIN_WORDS = int(os.environ.get("PDF_TEXT_LAYER_MIN_WORDS", "20"))

# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #

RAG_CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "1000"))
RAG_CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "150"))

# --------------------------------------------------------------------------- #
# Embeddings (modules/embeddings.py) — ONE model for both indexing and queries
# --------------------------------------------------------------------------- #

# PRIMARY: BAAI/bge-m3 — 1024-dimension multilingual embeddings (100+ languages,
# including every Indian language the OCR reads), the kuldiary-ai-layer model.
# Run by ONNX Runtime ("onnx") from the graph exported ONCE by
#     py tools/export_bge_m3.py
# into EMBEDDING_ONNX_DIR (model_int8.onnx, or model.onnx with --fp32, + tokenizer).
# "torch" runs the same model with sentence-transformers/PyTorch instead (~2.3 GB RAM).
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_BACKEND = os.environ.get("EMBEDDING_BACKEND", "onnx").strip().lower()
EMBEDDING_ONNX_DIR = _path("EMBEDDING_ONNX_DIR", model_dir("bge-m3-onnx"))
# ONNX: each text is embedded on its own (never padded into a batch — that would make a
# chunk's vector depend on its neighbours), this many texts at a time, one CPU thread
# each. 0 = one per logical CPU (measured fastest on a 4-core/8-thread laptop).
EMBEDDING_THREADS = int(os.environ.get("EMBEDDING_THREADS", "0"))
# sentence-transformers only (the secondary e5 model, or EMBEDDING_BACKEND=torch).
EMBEDDING_BATCH_SIZE = int(os.environ.get("EMBEDDING_BATCH_SIZE", "8"))

# SECONDARY: intfloat/multilingual-e5-small (384-dim, small and quick on a CPU).
# Used ONLY while the primary is not set up (BGE-M3 not exported yet), so the app
# works from the first start. Downloaded on first use into EMBEDDING_FALLBACK_DIR.
# "" = no fallback: the app then refuses to embed until BGE-M3 is exported.
# Whichever of the two is in use is stamped on the vector index; switching rebuilds
# every stored vector once, at the next start, from the stored OCR text (no re-OCR).
EMBEDDING_FALLBACK_MODEL = os.environ.get("EMBEDDING_FALLBACK_MODEL", "intfloat/multilingual-e5-small").strip()
EMBEDDING_FALLBACK_DIR = _path("EMBEDDING_FALLBACK_DIR", model_dir("multilingual-e5-small"))

# Role prefixes and pooling come from the model in use (modules/embeddings.py:
# E5 "query: "/"passage: " + mean pooling, BGE-M3 no prefix + [CLS]). Set these in
# .env only to override them for the PRIMARY model.
EMBEDDING_QUERY_PREFIX = os.environ.get("EMBEDDING_QUERY_PREFIX")
EMBEDDING_PASSAGE_PREFIX = os.environ.get("EMBEDDING_PASSAGE_PREFIX")
EMBEDDING_POOLING = os.environ.get("EMBEDDING_POOLING", "").strip().lower()
# Longest text (in tokens) embedded at once; anything longer is cut off. A 1,000-character
# chunk plus its "Document: ..." header is ~250-450 tokens (dense OCR tables the most), so
# nothing real comes near this; BGE-M3 reads up to 8192 and a longer limit costs nothing
# for shorter texts. The secondary e5 model stops at its own 512.
EMBEDDING_MAX_TOKENS = int(os.environ.get("EMBEDDING_MAX_TOKENS", "1024"))

# --------------------------------------------------------------------------- #
# Cross-encoder re-ranking (modules/reranker.py)
# --------------------------------------------------------------------------- #

# BAAI/bge-reranker-v2-m3 reads the question and each top retrieved chunk TOGETHER
# and scores how well the chunk answers it — far more accurate than comparing
# vectors, in any language. When on, it re-ranks the top RERANKER_TOP_N chunks of
# every question; IndicBERT re-ranking is then not needed. When off or unavailable,
# IndicBERT re-ranks Indian-language questions as before. ~2.3 GB of RAM.
RERANKER_ENABLED = os.environ.get("RERANKER_ENABLED", "0") == "1"
RERANKER_MODEL = os.environ.get("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
RERANKER_TOP_N = int(os.environ.get("RERANKER_TOP_N", "10"))
# How much the cross-encoder's score counts against the hybrid (semantic + keyword)
# score when re-ordering: 1 = the cross-encoder alone.
RERANKER_WEIGHT = float(os.environ.get("RERANKER_WEIGHT", "0.7"))
RERANKER_MAX_TOKENS = int(os.environ.get("RERANKER_MAX_TOKENS", "512"))
# The int8 ONNX export of the reranker (543 MB instead of 2.2 GB, ~3x faster on CPU, same
# top passage as PyTorch). Used when this folder has model_int8.onnx; otherwise the
# PyTorch model from the Hugging Face cache. Made once by export_reranker_onnx.py
RERANKER_ONNX_DIR = _path("RERANKER_ONNX_DIR", model_dir("bge-reranker-v2-m3-onnx"))
RERANKER_THREADS = int(os.environ.get("RERANKER_THREADS", "0"))   # 0 = onnxruntime's default

# --------------------------------------------------------------------------- #
# IndicBERT (indicbert/) — local multilingual layer for Indian languages
# --------------------------------------------------------------------------- #

# IndicBERT v2 (AI4Bharat; 23 Indian languages + English; MIT licence),
# downloaded once by:  py -m indicbert.download_model  — no token needed.
# (The older, smaller ai4bharat/indic-bert also works here, but is gated on
# Hugging Face: set INDICBERT_REPO/INDICBERT_MODEL_DIR and HF_TOKEN for it.)
INDICBERT_REPO = os.environ.get("INDICBERT_REPO", "ai4bharat/IndicBERTv2-MLM-only")
INDICBERT_MODEL_DIR = _path("INDICBERT_MODEL_DIR", model_dir("indicbert-v2"))
# "0" turns IndicBERT off even when downloaded. When on but not downloaded,
# everything still works — Indian-language text just gets whole-word keyword
# matching instead of IndicBERT's sub-word matching.
INDICBERT_ENABLED = os.environ.get("INDICBERT_ENABLED", "1") == "1"
# Re-ranking of the top search results for Indian-language questions
# (modules/retrieval.indicbert_rerank): how much IndicBERT's contextual
# word-match score counts against the hybrid score (0 = off), and how many
# top results it re-scores. Chosen with indicbert/evaluate.py.
INDICBERT_RERANK_WEIGHT = float(os.environ.get("INDICBERT_RERANK_WEIGHT", "0.3"))
INDICBERT_RERANK_TOP_N = int(os.environ.get("INDICBERT_RERANK_TOP_N", "8"))

# The re-ranking can be done by the hosted IndicBERT API instead (indicbert/
# api_client.py), with the local model as its automatic fallback whenever the API
# is unhealthy or a call fails (indicbert/service.get_indicbert). "api" sends the
# question and the top INDICBERT_RERANK_TOP_N retrieved chunks of an Indian-language
# question to INDICBERT_API_URL; "local" never calls it. The key lives in .env only.
INDICBERT_PROVIDER = os.environ.get("INDICBERT_PROVIDER", "api").strip().lower()
INDICBERT_API_URL = os.environ.get("INDICBERT_API_URL", "https://indicbert.kuldiary.ai")
INDICBERT_API_KEY = os.environ.get("INDICBERT_API_KEY", "")
INDICBERT_API_TIMEOUT = float(os.environ.get("INDICBERT_API_TIMEOUT", "5"))

# --------------------------------------------------------------------------- #
# Vector store (modules/vector_store.py)
# --------------------------------------------------------------------------- #

CHROMA_COLLECTION = os.environ.get("CHROMA_COLLECTION", "user_documents")

# Bump when chunking/cleaning changes so existing documents are re-chunked
# and re-embedded from their stored OCR text at startup (no re-OCR needed).
# 3: text_processing.py fixes — table headers no longer bleed into an
#    unrelated field right after them, the wrapped-label repair no longer
#    fires on two fields split from the same line, and watermark detection
#    no longer strips a legitimately repeated phrase because of an
#    unrelated word elsewhere on the page.
# 4: BGE-M3 embeds every chunk on its own (no padded batches), chunk overlap can no
#    longer push a chunk past RAG_CHUNK_SIZE, and an intentionally empty cleaned page
#    no longer falls back to its raw text.
INDEX_VERSION = 4

# --------------------------------------------------------------------------- #
# Retrieval (modules/retrieval.py)
# --------------------------------------------------------------------------- #

# Candidates fetched from each retriever before merging.
RAG_TOP_K = int(os.environ.get("RAG_TOP_K", "8"))

# Chunks actually sent to the LLM after merging + re-ranking.
MAX_CONTEXT_CHUNKS = int(os.environ.get("MAX_CONTEXT_CHUNKS", "5"))

# Cosine similarity below which a chunk found ONLY by vector search (no
# keyword evidence) is discarded. 0 disables it. Deliberately permissive:
# similarity scales differ per embedding model, and a strict cut-off is
# exactly what made valid documents disappear before.
SIMILARITY_THRESHOLD = float(os.environ.get("SIMILARITY_THRESHOLD", "0.0"))

# "Summarize this document" needs a broad view of it (all its chunks, in
# page order), not the usual top-K-most-relevant-to-one-fact retrieval —
# capped per document so a huge document still keeps generation fast.
MAX_SUMMARY_CHUNKS_PER_DOCUMENT = int(os.environ.get("MAX_SUMMARY_CHUNKS_PER_DOCUMENT", "8"))

# --------------------------------------------------------------------------- #
# Local LLM (modules/llm.py) — nothing here calls an external API
# --------------------------------------------------------------------------- #

# "ctranslate2" -> in-process, CPU-optimized int8 inference (default —
#                  measured ~6-10x faster than plain PyTorch on this
#                  project's target hardware: a 4-core/8-thread laptop CPU,
#                  no GPU). Needs a one-time conversion, see below.
# "transformers" -> in-process Hugging Face model via plain PyTorch —
#                  simpler setup, much slower on CPU. Kept as a fallback.
# "none"         -> no LLM; the deterministic extractive answerer only
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "ctranslate2").strip().lower() or "ctranslate2"
LLM_MODEL = os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
LLM_MAX_NEW_TOKENS = int(os.environ.get("LLM_MAX_NEW_TOKENS", "160"))
# A question asking for a description, explanation, list or comparison ("Describe the
# proposed actions...", "Explain the four focus areas...") needs a longer answer than
# one fact; at 160 tokens it gets cut off mid-list. The model stops by itself when it
# is done, so this only costs time on answers that really are long (~5-10 tok/s here).
LLM_LONG_MAX_NEW_TOKENS = int(os.environ.get("LLM_LONG_MAX_NEW_TOKENS", "450"))
# A whole-document summary needs more room than a single-fact answer, especially with
# several documents each getting their own bulleted block. Running into this limit is
# what cuts a summary off mid-list; the unfinished last line is then dropped rather
# than shown (modules/rag._trim_incomplete_tail), so a summary that is too long for
# the budget ends cleanly but still INCOMPLETE — raise this to fit the whole thing.
# It is also the slowest dial in the app: a summary's prompt is 8 chunks per document,
# and with that much context the model writes at ~3.5 tokens/s on this CPU, so 500
# tokens is ~145 s and 900 is ~4 minutes. See .env.
LLM_SUMMARY_MAX_NEW_TOKENS = int(os.environ.get("LLM_SUMMARY_MAX_NEW_TOKENS", "500"))
# A plan asked for in chat ("make a date-wise plan", modules/plan.py): a table row is
# ~25-35 tokens, so 600 fits a schedule of ~15-20 items. Like a summary it is slow on
# this CPU (~1.5-2.5 minutes at the full length); a plan that runs into the limit ends
# cleanly and says it was cut short. LLM_PLAN_CONTEXT_CHARS: how much of the
# document(s) the model reads for it (~3.4 characters per token).
LLM_PLAN_MAX_NEW_TOKENS = int(os.environ.get("LLM_PLAN_MAX_NEW_TOKENS", "600"))
LLM_PLAN_CONTEXT_CHARS = int(os.environ.get("LLM_PLAN_CONTEXT_CHARS", "6000"))
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "120"))

# On the target CPU (4-core/8-thread laptop) the local LLM reads its prompt at
# ~120 tokens/s and WRITES at only ~8 tokens/s (measured), so an answer costs
# prompt tokens / 120 + answer tokens / 8 seconds: a 1,000-token prompt and a
# 50-token answer are ~15 s. The LLM is shown retrieved chunks in rank order until
# this many characters of context are reached (the best chunk is always shown,
# whole chunks only). ~3.4 characters per token. The [PERF] log lines show the split.
# Lowering it is faster but cuts off the lower-ranked chunks, and the answer is often
# in one of them: on a 5-question test, 1800 gave ~14 s instead of ~22 s per answer
# but turned 2 of 8 answerable questions into "not found". Check answers before
# lowering it; raise it for more context at the cost of speed.
LLM_CONTEXT_CHARS = int(os.environ.get("LLM_CONTEXT_CHARS", "3000"))

# A "not helpful" regenerate (modules/rag.answer_question regenerate=True): every
# normal answer is generated with sampling_topk=1 ("greedy" — only ever the single
# most likely token), so the SAME question against the SAME context always gives the
# SAME words back. A regenerate switches ONLY that one call to top-k/nucleus
# sampling, the one reliable way to get genuinely different wording even when
# modules/rag._reselect_for_regenerate finds no different evidence to offer (a short,
# single-page document, say). Every grounding check still runs on whatever comes
# back, exactly as strict as for a normal answer — this can only change the
# wording offered, never relax how carefully it's checked.
LLM_REGENERATE_TEMPERATURE = float(os.environ.get("LLM_REGENERATE_TEMPERATURE", "0.8"))
LLM_REGENERATE_TOPK = int(os.environ.get("LLM_REGENERATE_TOPK", "40"))
LLM_REGENERATE_TOPP = float(os.environ.get("LLM_REGENERATE_TOPP", "0.9"))

# Logs "[PERF] ..." timings for every chat answer (modules/perf.py): retrieval,
# context preparation, LLM generation, total, whether the fast path was used.
# Numbers only — no document text. Set to 0 to silence.
RAG_PERF_LOG = os.environ.get("RAG_PERF_LOG", "1") == "1"

# Answer cache (answer_cache/): the same question about the same, unchanged documents
# is answered instantly from data/users/<user_id>/cache/answers.sqlite3 instead of
# running retrieval and the LLM again. Any change to the user's documents (upload,
# delete, rename, move, Private/Public, an unlock) or to the model/prompt settings
# makes the old answer unusable. Unused answers are dropped after the TTL.
ANSWER_CACHE_ENABLED = os.environ.get("ANSWER_CACHE_ENABLED", "1") == "1"
ANSWER_CACHE_TTL_DAYS = float(os.environ.get("ANSWER_CACHE_TTL_DAYS", "30"))

# A question unrelated to the documents ("capital of France") is answered with
# "Information not found in the provided document." (modules/fuzzy_query.NOT_FOUND) —
# never from the LLM's own training, which can't be checked. Set to 1 to let the
# local LLM answer such questions from general knowledge again (main chat only).
ANSWER_GENERAL_QUESTIONS = os.environ.get("ANSWER_GENERAL_QUESTIONS", "0") == "1"

# Recycle bin (recycle_bin/): a deleted document can be restored for this many days,
# then it is erased for good.
RECYCLE_BIN_DAYS = int(os.environ.get("RECYCLE_BIN_DAYS", "30"))

# Voice questions (voice/): the chat's mic button turns speech into text on this PC
# with faster-whisper. The model is loaded only from VOICE_MODEL_DIR (or the Hugging
# Face cache under models/) — never downloaded by the app; get it once with
#     py -m voice.transcriber download
# Audio is decoded in memory, never saved or sent.
VOICE_ENABLED = os.environ.get("VOICE_ENABLED", "1") == "1"
VOICE_MODEL = os.environ.get("VOICE_MODEL", "small")            # Systran/faster-whisper-<size>
VOICE_MODEL_DIR = _path("VOICE_MODEL_DIR", model_dir(f"faster-whisper-{VOICE_MODEL.rsplit('/', 1)[-1]}"))
VOICE_THREADS = int(os.environ.get("VOICE_THREADS", "4"))
VOICE_MAX_SECONDS = int(os.environ.get("VOICE_MAX_SECONDS", "60"))
# Spoken languages it may answer in (Whisper codes). Speech detected as anything else is
# read as the closest of these, e.g. Hindi is never written out in Urdu script.
VOICE_LANGUAGES = [code.strip() for code in os.environ.get(
    "VOICE_LANGUAGES", "en,hi,mr,ta,te,kn,ml,bn,gu,pa").split(",") if code.strip()]
# When the chat is open at an address where the browser won't give it a microphone
# (http://<this PC's IP>:5000) and the request comes from THIS computer, the app records
# from this computer's own microphone instead (voice/local_mic.py). Never for another device.
VOICE_LOCAL_MIC = os.environ.get("VOICE_LOCAL_MIC", "1") == "1"
VOICE_INPUT_DEVICE = os.environ.get("VOICE_INPUT_DEVICE", "")    # empty: the Windows default microphone

# HTTPS for `py app.py`. Browsers give a page the microphone only on http://localhost
# or https://, so the chat's mic works from a phone or another computer only over
# HTTPS. APP_HTTPS=1 serves https:// with a throwaway self-signed certificate (the
# browser warns once: Advanced -> Proceed), or with your own SSL_CERT_FILE/SSL_KEY_FILE.
APP_HTTPS = os.environ.get("APP_HTTPS", "0") == "1"
SSL_CERT_FILE = os.environ.get("SSL_CERT_FILE", "")
SSL_KEY_FILE = os.environ.get("SSL_KEY_FILE", "")

# ctranslate2 only: where the converted model lives, and its quantization.
# Produced once by:  py -m modules.llm download
LLM_CT2_MODEL_DIR = _path("LLM_CT2_MODEL_DIR", model_dir("qwen2.5-1.5b-ct2-int8"))
LLM_CT2_COMPUTE_TYPE = os.environ.get("LLM_CT2_COMPUTE_TYPE", "int8")

# A SECOND local model that checks the main one (modules/dual_llm.py). Optional: the
# main model (LLM_MODEL above) never depends on it, and everything works without it.
# Both models answer the same question from the same retrieved context; each answer
# is checked against the document (modules/grounding), and when two supported
# answers disagree on a date, amount, name or yes/no, neither is shown — the
# document's own words are (the extractive fallback).
#   LLM_DUAL_MODE=1      turn it on (it is off by default: on a CPU it roughly
#                        triples the time of a model-written answer — see .env)
# Produced once by:  py -m modules.llm download-verifier
# (Llama 3.2 is a gated model: accept Meta's license on Hugging Face and log in with
# `huggingface-cli login` first. Nothing is ever downloaded at startup.)
LLM_DUAL_MODE = os.environ.get("LLM_DUAL_MODE", "0") == "1"
LLM_VERIFY_MODEL = os.environ.get("LLM_VERIFY_MODEL", "meta-llama/Llama-3.2-3B-Instruct")
LLM_VERIFY_CT2_MODEL_DIR = _path("LLM_VERIFY_CT2_MODEL_DIR", model_dir("llama-3.2-3b-instruct-int8"))
# Run the two models at the same time ("1"), one after the other ("0"), or decide
# ("auto": at the same time unless less than 1 GB of RAM is free). Measured on a 4-core
# i5-1135G7 (3 questions, 2 rounds, same answers): together 78 s, one after the other
# 107-111 s — each model alone leaves cores idle while it reads and writes.
LLM_DUAL_CONCURRENT = os.environ.get("LLM_DUAL_CONCURRENT", "auto").strip().lower()
# Which questions get the second model: "complex" (default — several facts at once,
# comparisons, any yes/no question ("did it pass?", "am I covered?"), long questions,
# or answers spanning several documents; a plain single fact stays with the main model
# alone, for speed) or "facts" (also every single date / amount / name question).
LLM_DUAL_QUESTIONS = os.environ.get("LLM_DUAL_QUESTIONS", "complex").strip().lower()
# The second model is only loaded when this much RAM would still be free after it.
LLM_VERIFY_MIN_FREE_RAM_GB = float(os.environ.get("LLM_VERIFY_MIN_FREE_RAM_GB", "1.0"))

# --------------------------------------------------------------------------- #
# Translation (modules/translation.py) — lets Indian-language questions work
# over documents in another language (e.g. a Marathi question about an
# English PDF), which IndicBERT cannot do by itself: it is an encoder (it
# ranks and matches text) and can neither translate nor write an answer, and
# the 1.5B chat model cannot translate Marathi (measured: it turned "how many
# teams" into "how many parties ... election").
# --------------------------------------------------------------------------- #

# NLLB-200 distilled 600M, 200 languages incl. every IndicBERT language, run
# by ctranslate2 in int8 on the CPU (~0.5-1 s for a question). Licence:
# CC-BY-NC-4.0 (non-commercial) — for commercial use switch to a model whose
# licence you have cleared (e.g. IndicTrans2, MIT but gated: it needs a
# Hugging Face login) and adapt modules/translation.py. One-time setup:
#     py -m modules.translation download
TRANSLATION_ENABLED = os.environ.get("TRANSLATION_ENABLED", "1") == "1"
TRANSLATION_MODEL = os.environ.get("TRANSLATION_MODEL", "facebook/nllb-200-distilled-600M")
TRANSLATION_CT2_MODEL_DIR = _path("TRANSLATION_CT2_MODEL_DIR", model_dir("nllb-200-distilled-600m-ct2-int8"))
TRANSLATION_COMPUTE_TYPE = os.environ.get("TRANSLATION_COMPUTE_TYPE", "int8")

# --------------------------------------------------------------------------- #
# Debugging
# --------------------------------------------------------------------------- #

# Logs full OCR text, chunk contents and retrieval traces. They contain the
# users' private document text, so keep this off outside local development.
RAG_DEBUG = os.environ.get("RAG_DEBUG", "0") == "1"

# Exposes POST /api/debug/retrieve (still login-protected). Never enable in
# production.
ENABLE_DEBUG_ENDPOINTS = os.environ.get("ENABLE_DEBUG_ENDPOINTS", "0") == "1"

# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #

SECRET_KEY = os.environ.get("SECRET_KEY", "")


def ensure_directories() -> None:
    """Creates the runtime data directories if they don't exist yet."""
    os.makedirs(USERS_DIR, exist_ok=True)
    os.makedirs(CHROMA_DIR, exist_ok=True)

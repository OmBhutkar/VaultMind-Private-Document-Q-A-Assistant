"""
Settings for the Kuldiary AI Demo (V1) — the only file you should need to edit.

This app does not duplicate any AI code. It points at two folders already on this
machine and imports straight from them:

  OCR_EXTRACTOR_PATH  -> gives us  ocr.engine        (PaddleOCR + all readers, unchanged)
                                    modules.llm       (Qwen2.5-1.5B via ctranslate2, unchanged)
                                    modules.grounding (hallucination check, unchanged)
                                    config            (OCR_Extractor's own .env-driven settings —
                                                        LLM_MODEL, LLM_CT2_MODEL_DIR etc. — so the
                                                        model this app answers with is controlled
                                                        from THAT project's .env, not duplicated here)

  KULDIARY_AI_PATH    -> gives us  kuldiary_ai.knowledge.chunker  (passage/chunking logic)
                                    kuldiary_ai.embedding.bge_m3  (BGE-M3 ONNX embeddings)
                                    kuldiary_ai.embedding.lock    (model file verification)

Nothing here replaces those — it only wires them together, with ChromaDB standing in
for the Postgres+pgvector store and S3 bucket that Kuldiary's real deployment uses
(which this machine has no access to).

This whole folder (kuldiary_demo_v1/) is a self-contained ADD-ON next to the real
OCR_Extractor app: it has its own Flask app (own port, own templates, own ChromaDB
folder) and changes nothing in OCR_Extractor itself — see README_SETUP.md.
"""
from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# 1. Point these at the two projects on this machine. Use raw strings (r"...")
#    on Windows so backslashes aren't treated as escape codes.
# ---------------------------------------------------------------------------
OCR_EXTRACTOR_PATH = r"D:\OCR-AI-Part-V2-main"
KULDIARY_AI_PATH = r"D:\Kuldairy Project\kuldiary-ai-layer"

# ---------------------------------------------------------------------------
# 2. Where the exported BGE-M3 ONNX model lives (see README_SETUP.md step 2 —
#    you export this ONCE with kuldiary-ai-layer's own tools/export_bge_m3.py).
#    Kuldiary's own convention is a sibling folder next to the repo, so this
#    default matches that; change it if you put it somewhere else.
# ---------------------------------------------------------------------------
BGE_M3_MODEL_DIR = os.path.join(os.path.dirname(KULDIARY_AI_PATH), "embed-models", "bge-m3")
BGE_M3_VARIANT = "fp32"          # "fp32" (accurate) or "int8" (faster, needs export --int8)
BGE_M3_THREADS = 0               # 0 = onnxruntime default; set to a number to pin it

# ---------------------------------------------------------------------------
# 3. Local storage for this demo (replaces S3 + Postgres from the real deployment)
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(HERE, "chroma_store")
CHROMA_COLLECTION = "kuldiary_demo_v1"
UPLOAD_DIR = os.path.join(HERE, "uploads")

# ---------------------------------------------------------------------------
# 4. Retrieval + answer settings
# ---------------------------------------------------------------------------
TOP_K = 6                        # chunks retrieved per question
FLASK_PORT = 5050
FLASK_DEBUG = True

# The instruction given to the LLM. Reused as-is from OCR_Extractor's
# modules/dual_llm.VERIFY_SYSTEM_PROMPT — already tuned so the answer is
# plain, grounded, and uses the exact "not found" sentence that
# modules.grounding.is_not_found() recognises.
SYSTEM_PROMPT = """You answer questions about the user's own documents using ONLY the DOCUMENT CONTEXT given. The context holds one or more documents; read every one of them before answering.

- Answer briefly and directly from the context. The answer is usually written there, in a field like "Label: value" or in a sentence.
- Copy identifiers, numbers, names, amounts and dates exactly as written. Never reformat a date.
- Only when the question itself asks yes or no (it starts with is, are, was, did, does, do, can or has), start with "Yes" or "No", then the fact from the context that decides it. Otherwise never start with Yes or No.
- Never guess or use outside knowledge.
- Only when no document in the context contains the answer, reply exactly: "I could not find this information in your uploaded documents."
- Plain text only: no markdown. For a list, put each item on its own line starting with "- "."""

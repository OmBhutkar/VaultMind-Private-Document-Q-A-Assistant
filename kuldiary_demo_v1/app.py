"""
Kuldiary AI Demo V1 — a small Flask app that shows the Kuldiary AI pipeline working
end to end, using your own OCR_Extractor models for OCR and answer generation.

Routes:
    GET  /              the upload + chat page
    POST /upload         upload one document -> OCR -> chunk -> embed -> store (ChromaDB)
    GET  /documents       list what's indexed so far
    POST /ask             ask a question -> retrieve -> Qwen2.5 answers -> grounding check
    GET  /health           quick check that both projects imported and models are reachable

Run this with OCR_Extractor's own virtual environment active (it already has
ctranslate2, transformers and PaddleOCR installed) after `pip install chromadb
onnxruntime tokenizers` into that same environment — see README_SETUP.md. This app
lives in its own folder (kuldiary_demo_v1/) and is entirely separate from
OCR_Extractor's real app.py: it only imports from it, on its own port (5050), with
its own ChromaDB store — nothing in OCR_Extractor is read-write affected by this.
"""
from __future__ import annotations

import os
import traceback

from flask import Flask, jsonify, render_template, request

import demo_config as cfg
import rag_pipeline as rag

app = Flask(__name__)
os.makedirs(cfg.UPLOAD_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {
    "pdf", "png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "gif",
    "docx", "xlsx", "pptx", "txt", "html", "eml",
}


def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    try:
        rag.get_collection()
        llm_status = rag.ocr_llm.status()
        return jsonify({"ok": True, "llm": llm_status, "chunks_indexed": rag.get_collection().count()})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/documents")
def documents():
    try:
        return jsonify({"documents": rag.list_documents()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify({"error": "No file was sent."}), 400
    if not _allowed(file.filename):
        return jsonify({"error": f"Unsupported file type: {file.filename}"}), 400

    saved_path = os.path.join(cfg.UPLOAD_DIR, file.filename)
    file.save(saved_path)

    try:
        summary = rag.index_document(saved_path, file.filename)
        return jsonify({"ok": True, "document": summary})
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/ask", methods=["POST"])
def ask():
    body = request.get_json(silent=True) or {}
    question = (body.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Send {\"question\": \"...\"}"}), 400
    try:
        result = rag.answer_question(question)
        return jsonify(result)
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"answer": f"Something went wrong: {exc}", "grounded": False,
                        "sources": [], "chunks_used": 0}), 500


if __name__ == "__main__":
    print(f"[kuldiary-demo] OCR_Extractor: {cfg.OCR_EXTRACTOR_PATH}")
    print(f"[kuldiary-demo] kuldiary-ai-layer: {cfg.KULDIARY_AI_PATH}")
    print(f"[kuldiary-demo] BGE-M3 model dir: {cfg.BGE_M3_MODEL_DIR}")
    print(f"[kuldiary-demo] starting on http://127.0.0.1:{cfg.FLASK_PORT}")
    app.run(host="127.0.0.1", port=cfg.FLASK_PORT, debug=cfg.FLASK_DEBUG, use_reloader=False)

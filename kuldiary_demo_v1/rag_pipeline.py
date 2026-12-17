"""
The AI pipeline for the Kuldiary demo: OCR -> chunk -> embed -> store -> retrieve -> answer.

Every step below is a THIN wrapper around code that already exists in one of the two
real projects — this file does not reimplement OCR, chunking, embedding or answer
generation. It only connects them, and swaps in ChromaDB where the real Kuldiary
deployment would use S3 (for files) and Postgres+pgvector (for the index), since this
machine has no AWS access.

    OCR_Extractor's ocr.engine.extract()           -- reads the uploaded file
    kuldiary_ai's knowledge.chunker.chunk()         -- splits it into passages
    kuldiary_ai's embedding.bge_m3.OnnxBgeM3        -- turns passages into vectors
    ChromaDB (new, local)                           -- stores + searches the vectors
    OCR_Extractor's modules.llm.get_llm()           -- Qwen2.5-1.5B writes the answer
    OCR_Extractor's modules.grounding.check()       -- rejects an answer the documents
                                                        don't actually support

NOTE on scope (read before pointing real users at this): this demo has no per-user
isolation — every uploaded file goes into ONE shared ChromaDB collection and anyone
who asks a question can retrieve from anything anyone has uploaded. It also has no
hybrid keyword+semantic fusion, re-ranking or Indic-language retrieval boost — just
BGE-M3 cosine top-k. OCR_Extractor's own app.py (modules/vector_store.py,
modules/retrieval.py) already has all of that, scoped per logged-in user; this file
intentionally stays simple to show the OCR -> chunk -> embed -> search -> answer loop
end to end, not to replace that.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import uuid
from pathlib import Path

import demo_config as cfg

logger = logging.getLogger("kuldiary_demo")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[kuldiary-demo] %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)


# --------------------------------------------------------------------------- #
# Make the two real projects importable. Must happen before anything below
# imports from `ocr`, `modules`, `config` (OCR_Extractor) or `kuldiary_ai`.
# --------------------------------------------------------------------------- #
for _path in (cfg.OCR_EXTRACTOR_PATH, cfg.KULDIARY_AI_PATH):
    if _path not in sys.path:
        sys.path.insert(0, _path)

try:
    from ocr import engine as ocr_engine                      # OCR_Extractor
except Exception as exc:  # pragma: no cover - setup-time failure, not a code bug
    raise RuntimeError(
        f"Could not import OCR_Extractor's 'ocr' package from {cfg.OCR_EXTRACTOR_PATH!r}. "
        f"Check OCR_EXTRACTOR_PATH in demo_config.py and that you're running with "
        f"OCR_Extractor's own virtual environment active. Original error: {exc}") from exc

try:
    from modules import llm as ocr_llm                        # OCR_Extractor
    from modules import grounding as ocr_grounding             # OCR_Extractor
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        f"Could not import OCR_Extractor's 'modules' package from {cfg.OCR_EXTRACTOR_PATH!r}. "
        f"Original error: {exc}") from exc

try:
    from kuldiary_ai.knowledge.chunker import chunk as kd_chunk, Context as KdContext
    from kuldiary_ai.embedding.bge_m3 import OnnxBgeM3
    from kuldiary_ai.embedding import lock as kd_lock
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        f"Could not import kuldiary_ai from {cfg.KULDIARY_AI_PATH!r}. "
        f"Original error: {exc}") from exc

import chromadb
from chromadb.config import Settings


# --------------------------------------------------------------------------- #
# Singletons — loaded once, the same way OCR_Extractor's own get_llm() does it
# --------------------------------------------------------------------------- #
_embedder = None
_embedder_lock = threading.Lock()
_collection = None
_collection_lock = threading.Lock()


def get_embedder() -> OnnxBgeM3:
    """The BGE-M3 ONNX embedder (kuldiary_ai), loaded once."""
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                if not os.path.isdir(cfg.BGE_M3_MODEL_DIR):
                    raise RuntimeError(
                        f"BGE-M3 model not found at {cfg.BGE_M3_MODEL_DIR!r}. Run the export "
                        f"tool first — see README_SETUP.md step 2 — or fix BGE_M3_MODEL_DIR "
                        f"in demo_config.py.")
                lock = kd_lock.load(variant=cfg.BGE_M3_VARIANT)
                _embedder = OnnxBgeM3(
                    model_dir=Path(cfg.BGE_M3_MODEL_DIR), lock=lock, threads=cfg.BGE_M3_THREADS)
                logger.info("BGE-M3 embedder ready (%s, %d dims)",
                            cfg.BGE_M3_VARIANT, lock.dimensions)
    return _embedder


def get_collection():
    """The local ChromaDB collection standing in for Kuldiary's Postgres+pgvector index."""
    global _collection
    if _collection is None:
        with _collection_lock:
            if _collection is None:
                os.makedirs(cfg.CHROMA_DIR, exist_ok=True)
                # anonymized_telemetry=False: Chroma otherwise sends usage events to an
                # external service — this demo stays as local-only as OCR_Extractor itself.
                client = chromadb.PersistentClient(
                    path=cfg.CHROMA_DIR, settings=Settings(anonymized_telemetry=False))
                _collection = client.get_or_create_collection(
                    cfg.CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"})
                logger.info("ChromaDB ready at %s (%d chunks already indexed)",
                            cfg.CHROMA_DIR, _collection.count())
    return _collection


# --------------------------------------------------------------------------- #
# Indexing: OCR -> chunk -> embed -> store
# --------------------------------------------------------------------------- #

def index_document(path: str, filename: str) -> dict:
    """Reads `path` with OCR_Extractor's full OCR pipeline, chunks it with kuldiary_ai's
    chunker, embeds every chunk with BGE-M3, and stores them in ChromaDB. Returns a short
    summary for the UI."""
    result = ocr_engine.extract(path, filename)
    pages = result["pages"]
    full_text = "\n\n".join(p.get("text", "") for p in pages if p.get("text"))
    if not full_text.strip():
        raise RuntimeError(f"No readable text came out of {filename!r} (OCR found nothing).")

    chunked = kd_chunk(full_text, structure=None, ctx=KdContext(title=filename))
    chunks = chunked.chunks
    if not chunks:
        raise RuntimeError(f"{filename!r} produced text but no chunks — unexpected, check the file.")

    embedder = get_embedder()
    batch = embedder.embed_documents([c.embedding_text for c in chunks])

    doc_id = uuid.uuid4().hex[:12]
    collection = get_collection()
    collection.add(
        ids=[f"{doc_id}-{c.ordinal}" for c in chunks],
        embeddings=batch.vectors,
        documents=[c.source_text for c in chunks],
        metadatas=[{"filename": filename, "doc_id": doc_id, "ordinal": c.ordinal,
                    "category": result.get("script") or ""} for c in chunks],
    )
    logger.info("indexed %s: %d page(s), %d chunk(s), language=%s",
                filename, len(pages), len(chunks), result.get("language"))
    return {"filename": filename, "doc_id": doc_id, "pages": len(pages), "chunks": len(chunks),
            "language": result.get("language"), "script": result.get("script")}


def list_documents() -> list[dict]:
    """Every distinct document currently indexed (filename + how many chunks)."""
    collection = get_collection()
    if collection.count() == 0:
        return []
    got = collection.get(include=["metadatas"])
    by_file: dict[str, int] = {}
    for meta in got["metadatas"]:
        by_file[meta["filename"]] = by_file.get(meta["filename"], 0) + 1
    return [{"filename": name, "chunks": count} for name, count in sorted(by_file.items())]


# --------------------------------------------------------------------------- #
# Answering: embed question -> search ChromaDB -> Qwen2.5 -> grounding check
# --------------------------------------------------------------------------- #

def _clean(answer: str) -> str:
    """Minimal scaffolding strip — OCR_Extractor's full _clean_llm_answer (modules/rag.py)
    does more; this is enough for a V1 demo."""
    text = answer.strip().strip("`").strip()
    for prefix in ("Answer:", "A:", "Based on the document,", "Based on the context,"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text


def answer_question(question: str, top_k: int | None = None) -> dict:
    """The full retrieval-and-answer pipeline for one question. Returns
    {"answer", "grounded", "sources": [...], "chunks_used": n}."""
    question = (question or "").strip()
    if not question:
        return {"answer": "Please type a question.", "grounded": False, "sources": [], "chunks_used": 0}

    collection = get_collection()
    if collection.count() == 0:
        return {"answer": "No documents have been uploaded yet.", "grounded": False,
                "sources": [], "chunks_used": 0}

    embedder = get_embedder()
    q_batch = embedder.embed_query(question)
    k = top_k or cfg.TOP_K
    found = collection.query(query_embeddings=q_batch.vectors, n_results=min(k, collection.count()),
                              include=["documents", "metadatas", "distances"])

    documents = found["documents"][0] if found["documents"] else []
    metadatas = found["metadatas"][0] if found["metadatas"] else []
    if not documents:
        return {"answer": "I could not find this information in your uploaded documents.",
                "grounded": True, "sources": [], "chunks_used": 0}

    # The shape modules.grounding.check() and modules.llm expect: filename/category/text.
    chunks = [{"filename": meta["filename"], "category": meta.get("category", ""), "text": doc}
              for doc, meta in zip(documents, metadatas)]

    context = "\n\n".join(f"[{c['filename']}]\n{c['text']}" for c in chunks)
    user_prompt = f"DOCUMENT CONTEXT:\n{context}\n\nQUESTION: {question}"

    llm = ocr_llm.get_llm()
    if llm is None:
        return {"answer": "The local LLM isn't loaded — check OCR_Extractor's LLM_PROVIDER / "
                          "LLM_CT2_MODEL_DIR settings in its .env.", "grounded": False,
                "sources": [], "chunks_used": len(chunks)}

    try:
        raw = llm.generate(cfg.SYSTEM_PROMPT, user_prompt)
    except ocr_llm.LLMError as exc:
        return {"answer": f"Answer generation failed: {exc}", "grounded": False,
                "sources": [], "chunks_used": len(chunks)}

    answer = _clean(str(raw))

    if ocr_grounding.is_not_found(answer):
        return {"answer": "I could not find this information in your uploaded documents.",
                "grounded": True, "sources": [], "chunks_used": len(chunks)}

    grounded, details = ocr_grounding.check(answer, question, chunks)
    if not grounded:
        logger.warning("Rejected an ungrounded answer (%s): %r", details, answer)
        return {"answer": "I found related text but couldn't confirm a fully supported answer — "
                          "here is the closest matching passage instead:\n\n" + chunks[0]["text"][:600],
                "grounded": False, "sources": [chunks[0]["filename"]], "chunks_used": len(chunks)}

    supporting = ocr_grounding.supporting_chunks(answer, question, chunks)
    sources = sorted({c["filename"] for c in supporting})
    return {"answer": answer, "grounded": True, "sources": sources, "chunks_used": len(chunks)}

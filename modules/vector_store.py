"""
ChromaDB access — the ONLY module that talks to the vector store.

CRITICAL SECURITY INVARIANT: every read/write function here takes user_id as
a required argument and builds the Chroma `where` filter itself, so no
caller can query, list, or delete another user's chunks. user_id must come
from the authenticated session (modules/security.current_user_id()).
Searches and listings can be narrowed further to a set of document ids
(chat scopes); that set is AND-ed onto the user_id filter and never replaces
it, so an id belonging to someone else simply matches nothing.

Embeddings are computed explicitly with modules/embeddings.get_embedding_model()
for both indexing (embed_documents) and search (embed_query) — Chroma never
embeds anything on its own, so the two sides can't use different models.

The collection is persistent (config.CHROMA_DIR), uses cosine distance, and
records the embedding model + index version it was built with. The model is the
ACTIVE one, with its variant (embeddings.index_tag(): "BAAI/bge-m3#onnx-int8-fused-pc"
once BGE-M3 is exported, the secondary e5 model until then). When either changes,
needs_rebuild() says so and document_manager.reindex_all() rebuilds it from each
document's stored OCR text.
"""

from __future__ import annotations

import logging
import os
import threading

import chromadb
from chromadb.config import Settings

import config
from modules.embeddings import get_embedding_model, index_tag

logger = logging.getLogger(__name__)

# Collection name used before INDEX_VERSION 2 (L2 distance, older model).
LEGACY_COLLECTIONS = ("documents",)

_client = None
_collection = None
_lock = threading.Lock()


def _collection_metadata() -> dict:
    return {
        "hnsw:space": "cosine",
        "embedding_model": index_tag(),
        "index_version": config.INDEX_VERSION,
    }


def _get_client():
    global _client
    if _client is None:
        os.makedirs(config.CHROMA_DIR, exist_ok=True)
        # anonymized_telemetry=False: Chroma otherwise sends usage events
        # to an external service, which this local-only app must not do.
        _client = chromadb.PersistentClient(
            path=config.CHROMA_DIR, settings=Settings(anonymized_telemetry=False))
    return _client


def _get_collection():
    global _collection
    if _collection is not None:
        return _collection
    with _lock:
        if _collection is None:
            _collection = _get_client().get_or_create_collection(
                name=config.CHROMA_COLLECTION, metadata=_collection_metadata())
    return _collection


def reset_cache() -> None:
    """Forgets the cached client/collection (tests point CHROMA_DIR elsewhere)."""
    global _client, _collection
    with _lock:
        _client = None
        _collection = None


def _require_user_id(user_id: str) -> str:
    user_id = (user_id or "").strip()
    if not user_id:
        raise ValueError("user_id is required for every vector store operation")
    return user_id


def _where(user_id: str, document_id: str | None = None, category: str | None = None,
           document_ids=None) -> dict:
    """The mandatory user_id filter, AND-ed with any optional narrowing.
    `document_ids` (a list or set of ids) keeps only those documents; callers
    must not pass an empty one — Chroma rejects an empty $in list — see
    _nothing_to_search()."""
    clauses = [{"user_id": user_id}]
    if document_id:
        clauses.append({"document_id": document_id})
    if category:
        clauses.append({"category": category})
    if document_ids is not None:
        clauses.append({"document_id": {"$in": sorted(set(document_ids))}})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _nothing_to_search(document_ids) -> bool:
    """An EMPTY document list means "no document at all" — the answer is
    known without asking Chroma — whereas None means "no narrowing"."""
    return document_ids is not None and not document_ids


# --------------------------------------------------------------------------- #
# Lifecycle / diagnostics
# --------------------------------------------------------------------------- #

def needs_rebuild() -> str | None:
    """Why the stored vectors can't be trusted as-is, or None if they can."""
    client = _get_client()
    names = {c.name for c in client.list_collections()}
    legacy = [n for n in LEGACY_COLLECTIONS if n in names]
    if legacy:
        return f"legacy collection(s) {legacy} built with an older model/distance"
    if config.CHROMA_COLLECTION not in names:
        return None  # nothing stored yet — nothing to rebuild
    meta = client.get_collection(config.CHROMA_COLLECTION).metadata or {}
    model = index_tag()
    if meta.get("embedding_model") != model:
        return f"embedding model changed ({meta.get('embedding_model')!r} -> {model!r})"
    if meta.get("index_version") != config.INDEX_VERSION:
        return f"index version changed ({meta.get('index_version')} -> {config.INDEX_VERSION})"
    return None


_IN_PROGRESS_METADATA = {"hnsw:space": "cosine", "embedding_model": "__reindexing__",
                        "index_version": -1}


def reset_collection(mark_ready: bool = True) -> None:
    """
    Drops the current + legacy collections and creates a fresh one.

    mark_ready=False (used by document_manager.reindex_all()) stamps a
    metadata marker that deliberately does NOT match the current config
    instead of the real one — so if the reindex loop crashes or the process
    is killed partway through, needs_rebuild() still reports "not done" on
    the next startup and the whole reindex is retried, rather than a
    half-populated collection being mistaken for a complete, up-to-date one.
    Call finalize_rebuild() once every document has actually been processed.
    """
    global _collection
    client = _get_client()
    with _lock:
        for name in (config.CHROMA_COLLECTION, *LEGACY_COLLECTIONS):
            try:
                client.delete_collection(name)
            except Exception:
                pass
        metadata = _collection_metadata() if mark_ready else _IN_PROGRESS_METADATA
        _collection = client.get_or_create_collection(
            name=config.CHROMA_COLLECTION, metadata=metadata)


def finalize_rebuild() -> None:
    """
    Marks the collection as fully up to date — call only after every
    document has been (attempted to be) reindexed following
    reset_collection(mark_ready=False).

    Only the two custom bookkeeping keys are modified, deliberately NOT
    "hnsw:space" (the distance function): Chroma raises if a collection's
    distance function is touched via modify() after creation, even when set
    to its own current value. That's fine here — it was already set
    correctly by reset_collection() at creation time and never needs to
    change.
    """
    _get_collection().modify(metadata={
        "embedding_model": index_tag(),
        "index_version": config.INDEX_VERSION,
    })


def get_vector_store_stats() -> dict:
    collection = _get_collection()
    got = collection.get(include=["metadatas"])
    metadatas = got.get("metadatas") or []
    return {
        "collection_name": config.CHROMA_COLLECTION,
        "path": config.CHROMA_DIR,
        "path_exists": os.path.isdir(config.CHROMA_DIR),
        "embedding_model": (collection.metadata or {}).get("embedding_model"),
        "distance": (collection.metadata or {}).get("hnsw:space"),
        "total_documents": len({m.get("document_id") for m in metadatas}),
        "total_chunks": len(metadatas),
        "total_users": len({m.get("user_id") for m in metadatas}),
    }


# --------------------------------------------------------------------------- #
# Writes
# --------------------------------------------------------------------------- #

def add_document_chunks(user_id: str, document_id: str, filename: str,
                        category: str, chunks: list[dict]) -> dict:
    """
    chunks: [{"text", "page_number", "chunk_id", "embed_text"}, ...]

    "text" is what's stored and later shown to the LLM; "embed_text" (text
    plus a short document header) is what's embedded, so a chunk carries its
    document's name/category into the vector space. Every chunk's metadata
    gets user_id here — the only place chunks are written.

    `chunks` is the document's COMPLETE new set: when it is re-embedded (rename,
    category change, reindex) into fewer chunks than before, the old extra ones are
    removed after the new ones are written — never before, so a failed embedding
    leaves the document as it was instead of empty.

    Returns {"inserted": n, "dimension": d}.
    """
    user_id = _require_user_id(user_id)
    if not chunks:
        return {"inserted": 0, "dimension": 0}

    model = get_embedding_model()
    vectors = model.embed_documents([c.get("embed_text") or c["text"] for c in chunks])

    collection = _get_collection()
    existing = collection.get(where=_where(user_id, document_id=document_id), include=[]).get("ids") or []
    collection.upsert(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[{
            "user_id": user_id,
            "document_id": document_id,
            "filename": filename,
            "category": category,
            "page_number": int(c.get("page_number", 1)),
            "chunk_id": c["chunk_id"],
        } for c in chunks],
    )
    stale = set(existing) - {c["chunk_id"] for c in chunks}
    if stale:
        collection.delete(ids=sorted(stale))
    return {"inserted": len({c["chunk_id"] for c in chunks}), "dimension": len(vectors[0]) if vectors else 0}


def delete_document(user_id: str, document_id: str) -> None:
    """Removes every chunk of this document — scoped to user_id AND document_id."""
    user_id = _require_user_id(user_id)
    _get_collection().delete(where=_where(user_id, document_id=document_id))


def update_document_category(user_id: str, document_id: str, new_category: str) -> None:
    """Rewrites the "category" metadata on this document's chunks (no re-embedding)."""
    user_id = _require_user_id(user_id)
    collection = _get_collection()
    existing = collection.get(where=_where(user_id, document_id=document_id),
                              include=["metadatas"])
    ids = existing.get("ids") or []
    if not ids:
        return
    metadatas = existing.get("metadatas") or []
    for metadata in metadatas:
        metadata["category"] = new_category
    collection.update(ids=ids, metadatas=metadatas)


def update_document_filename(user_id: str, document_id: str, new_filename: str) -> None:
    """Rewrites the "filename" metadata on this document's chunks (no re-embedding) —
    modules/rename's fallback when re-embedding under the new name fails."""
    user_id = _require_user_id(user_id)
    collection = _get_collection()
    existing = collection.get(where=_where(user_id, document_id=document_id), include=["metadatas"])
    ids = existing.get("ids") or []
    if not ids:
        return
    metadatas = existing.get("metadatas") or []
    for metadata in metadatas:
        metadata["filename"] = new_filename
    collection.update(ids=ids, metadatas=metadatas)


# --------------------------------------------------------------------------- #
# Reads
# --------------------------------------------------------------------------- #

def _hit(chunk_id: str, text: str, meta: dict, score: float | None = None) -> dict:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "filename": meta.get("filename"),
        "category": meta.get("category"),
        "page_number": meta.get("page_number"),
        "document_id": meta.get("document_id"),
        "score": score,
    }


def count_document_chunks(user_id: str, document_id: str) -> int:
    user_id = _require_user_id(user_id)
    got = _get_collection().get(where=_where(user_id, document_id=document_id), include=[])
    return len(got.get("ids") or [])


def semantic_search(user_id: str, question: str, k: int, document_ids=None) -> list[dict]:
    """
    Nearest chunks to the question, scoped to exactly one user — and, when
    `document_ids` is given, to exactly those of the user's documents: the
    filter runs inside Chroma, so the k nearest chunks are the k nearest
    WITHIN that set rather than a slice of the whole vault's top-k that is
    filtered afterwards (which loses every in-scope chunk that other
    documents crowd out). An empty list searches nothing. "score" is cosine
    similarity (1 = identical). Ordered best first.
    """
    user_id = _require_user_id(user_id)
    if _nothing_to_search(document_ids):
        return []
    collection = _get_collection()
    available = count_user_chunks(user_id, document_ids)
    if available == 0:
        return []

    result = collection.query(
        query_embeddings=[get_embedding_model().embed_query(question)],
        n_results=min(k, available),
        where=_where(user_id, document_ids=document_ids),
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for chunk_id, text, meta, distance in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0]):
        hits.append(_hit(chunk_id, text, meta or {}, score=1.0 - float(distance)))
    return hits


def count_user_chunks(user_id: str, document_ids=None) -> int:
    """How many chunks this user has — within `document_ids` when given."""
    user_id = _require_user_id(user_id)
    if _nothing_to_search(document_ids):
        return 0
    got = _get_collection().get(where=_where(user_id, document_ids=document_ids), include=[])
    return len(got.get("ids") or [])


def get_user_chunks(user_id: str, document_ids=None) -> list[dict]:
    """Every chunk belonging to this user (for keyword search) — only those
    of `document_ids` when given."""
    user_id = _require_user_id(user_id)
    if _nothing_to_search(document_ids):
        return []
    got = _get_collection().get(where=_where(user_id, document_ids=document_ids),
                                include=["documents", "metadatas"])
    return [_hit(cid, text, meta or {})
            for cid, text, meta in zip(got.get("ids") or [], got.get("documents") or [],
                                       got.get("metadatas") or [])]


def get_document_chunks(user_id: str, document_id: str) -> list[dict]:
    """Every chunk of ONE document — for the Shared Documents single-document
    chat (modules/retrieval.hybrid_retrieve_for_document), where `user_id` is
    the document's owner, not necessarily the requesting session's user_id.
    Access control is enforced by the caller (modules/access_control) before
    this is ever called."""
    user_id = _require_user_id(user_id)
    got = _get_collection().get(where=_where(user_id, document_id=document_id),
                                include=["documents", "metadatas"])
    return [_hit(cid, text, meta or {})
            for cid, text, meta in zip(got.get("ids") or [], got.get("documents") or [],
                                       got.get("metadatas") or [])]


def semantic_search_document(user_id: str, document_id: str, question: str, k: int) -> list[dict]:
    """Like semantic_search(), but scoped to one document (owned by
    `user_id`) instead of a user's whole vault — see get_document_chunks()."""
    user_id = _require_user_id(user_id)
    collection = _get_collection()
    where = _where(user_id, document_id=document_id)
    available = len(collection.get(where=where, include=[]).get("ids") or [])
    if available == 0:
        return []

    result = collection.query(
        query_embeddings=[get_embedding_model().embed_query(question)],
        n_results=min(k, available),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for chunk_id, text, meta, distance in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0]):
        hits.append(_hit(chunk_id, text, meta or {}, score=1.0 - float(distance)))
    return hits


def user_categories(user_id: str) -> set[str]:
    return {c["category"] for c in get_user_chunks(user_id) if c.get("category")}

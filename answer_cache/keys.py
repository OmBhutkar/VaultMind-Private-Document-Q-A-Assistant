"""
What makes two questions "the same question about the same documents".

    normalize_question(text)            the question as the cache compares it
    main_fingerprint(user_id)           the state of everything the main chat may read
    document_fingerprint(owner_id, rec) the state of one document (its own chat)
    pipeline_version()                  the state of the answering machinery itself

A cached answer is used only when ALL of these are unchanged — so it is never stale:
upload, delete, rename, move, lock/unlock (Private) or an unlock in this session
changes a fingerprint; a different model, prompt or retrieval setting changes the
pipeline version. Only the document index (JSON) and the session are read here: no
ChromaDB, no embeddings, no LLM, no API.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata

import config
from indicbert.processor import normalize

# Bump when answering logic changes in a way the settings below do not show.
CACHE_VERSION = 6   # 2: answers are laid out by modules/answer_format before they are stored
                    # 3: sources carry their document_id (clickable chat sources)
                    # 4: fuzzy questions (modules/fuzzy_query), one exact not-found sentence
                    # 5: no answer ends on an empty heading or half a sentence (rag._drop_empty_tail)
                    # 6: an LLM answer's amounts must be whole values the document writes (grounding)

# The fields of a document record that can change an answer.
_DOCUMENT_FIELDS = ("document_id", "filename", "category", "uploaded_at", "file_hash", "page_count",
                    "chunk_count", "indexed", "ocr_status", "visibility", "auth_enabled")


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def _strip_punctuation(token: str) -> str:
    """Punctuation off both ends of a word ("number?" -> "number"), never inside it
    ("SAC/2026-27/0742" stays whole), and never a combining mark: Indian scripts
    write vowels with them."""
    start, end = 0, len(token)
    while start < end and unicodedata.category(token[start]).startswith("P"):
        start += 1
    while end > start and unicodedata.category(token[end - 1]).startswith("P"):
        end -= 1
    return token[start:end]


def normalize_question(text: str) -> str:
    """One Unicode form (as the rest of the app uses), case folded, punctuation off the
    ends of words, whitespace collapsed: "What is my Policy No.?" and "what is my
    policy no" are the same question; Tamil, Marathi, Hindi stay exactly as written."""
    words = (_strip_punctuation(word) for word in normalize(text).casefold().split())
    return " ".join(word for word in words if word)


def _document_state(record: dict) -> dict:
    return {field: record.get(field) for field in _DOCUMENT_FIELDS}


def main_fingerprint(user_id: str) -> str:
    """The state of everything "Chat with My Documents" may read for
    this user right now: every document's state, and whether each is unlocked in this
    session (a locked document is not searched, so unlocking one changes answers)."""
    from modules import access_control, document_manager

    records = sorted(document_manager.list_documents(user_id), key=lambda r: r["document_id"])
    state = [{**_document_state(r), "unlocked": access_control.is_unlocked(user_id, r["document_id"])}
             for r in records]
    return _digest(state)


def document_fingerprint(owner_id: str, record: dict) -> str:
    return _digest({"owner": owner_id, **_document_state(record)})


def pipeline_version() -> str:
    """Everything outside the documents that shapes an answer. Includes whether the
    chat model is usable: an answer made while it was down (the plain extractive
    fallback) is never served once it is back."""
    from modules import calculate, dual_llm, embeddings, llm, plan, rag, table_query

    return _digest({
        "cache": CACHE_VERSION, "index": config.INDEX_VERSION, "tables": table_query.VERSION,
        "calculate": calculate.VERSION,
        "llm": [config.LLM_PROVIDER, config.LLM_MODEL, llm.status()["error"] is None,
                config.LLM_CONTEXT_CHARS, config.LLM_MAX_NEW_TOKENS, config.LLM_LONG_MAX_NEW_TOKENS, config.LLM_SUMMARY_MAX_NEW_TOKENS,
                config.LLM_PLAN_MAX_NEW_TOKENS, config.LLM_PLAN_CONTEXT_CHARS,
                # dual mode, and whether the second model is really there to check with
                config.LLM_DUAL_MODE, config.LLM_DUAL_QUESTIONS, config.LLM_VERIFY_MODEL, llm.verifier_status()["loaded"]],
        "prompts": [rag.SYSTEM_PROMPT, rag.GENERAL_SYSTEM_PROMPT, rag.SUMMARY_SYSTEM_PROMPT,
                    plan.PLAN_SYSTEM_PROMPT, dual_llm.VERIFY_SYSTEM_PROMPT, *(k.format for k in plan.KINDS.values())],
        # the ACTIVE embedding model and its variant: an answer found with the secondary
        # e5 model (or another BGE-M3 export) is not served once that changes
        "retrieval": [embeddings.index_tag(), config.RAG_TOP_K, config.MAX_CONTEXT_CHUNKS,
                      config.SIMILARITY_THRESHOLD, config.MAX_SUMMARY_CHUNKS_PER_DOCUMENT,
                      config.INDICBERT_ENABLED, config.INDICBERT_PROVIDER, config.INDICBERT_RERANK_WEIGHT,
                      config.INDICBERT_RERANK_TOP_N, config.TRANSLATION_ENABLED,
                      config.EMBEDDING_POOLING, config.RERANKER_ENABLED, config.RERANKER_MODEL,
                      config.RERANKER_TOP_N, config.RERANKER_WEIGHT],
    })


def slot(*parts: str) -> str:
    """Which question in which chat: one cache row each (a newer answer replaces it)."""
    return _digest(list(parts))

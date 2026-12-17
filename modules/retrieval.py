"""
Hybrid retrieval over ONE user's chunks.

    question ─┬─ semantic search (embeddings, Chroma, user_id filter)
              └─ keyword search  (BM25 + exact phrase matches, same user's chunks)
                        │
                 merge, de-duplicate, re-rank (+ category signal)
                        │
                 top MAX_CONTEXT_CHUNKS chunks -> LLM context

Vector search alone is unreliable for exact-field questions over table-like
OCR text ("registration number" ranked a page-2 "Vehicle inspection report"
chunk above the chunk that actually contains "Registration Number: MH 12 QR
4488"); keyword evidence fixes that, while semantic search still handles
paraphrases with no word overlap.

Every function takes user_id and only ever sees that user's chunks — both
retrievers go through modules/vector_store, which enforces the filter.

get_accessible_chunks() additionally excludes any of the user's OWN
documents that are locked (Private + the document password requirement on)
and not unlocked this session — modules/access_control.can_view() enforces
the exact same rule for directly viewing a document, so "Chat with My
Documents" can't be used to read a locked document's content around that.

Both functions can be narrowed to a set of document ids (a chat scope, or
the documents a question names). The ids are INTERSECTED with the documents
that aren't locked right now — a locked document is never searched, even
when the caller passes its id — and that final set is also what semantic
search is filtered to inside the vector store. Filtering only afterwards
would let locked or out-of-scope chunks take the semantic top-k and leave
the searchable ones without a semantic score.
"""

from __future__ import annotations

import logging
import math
import time
from collections import Counter

import config
from indicbert import get_indicbert, has_indic_script
from indicbert.service import APIFirst
from modules import access_control, document_manager, perf
from modules import query_processing as qp
from modules import vector_store

logger = logging.getLogger(__name__)

SEMANTIC_WEIGHT = 0.4
KEYWORD_WEIGHT = 0.6
CATEGORY_BOOST = 1.15
PHRASE_BONUS = 1.5  # per matched adjacent-term phrase, in BM25 units
_BM25_K1, _BM25_B = 1.5, 0.75


def _chunk_terms(text: str) -> list[str]:
    tokens = qp.tokenize(text)
    return ([qp.stem(t) for t in tokens] + [p for p in qp.subtokens(tokens) if p not in tokens]
            + qp.indic_subword_terms(text))


def _fuzzy_term_frequency(term: str, counts: "Counter[str]") -> int:
    """Exact count if the term is there verbatim; otherwise credits any
    chunk term that's a plausible one-typo match (query_processing.
    fuzzy_stem_match) — the same tolerance modules/extractive.py applies,
    so a misspelled question ("registartion") counts as real lexical
    evidence here too, not just via semantic similarity."""
    tf = counts.get(term, 0)
    if tf:
        return tf
    return sum(count for chunk_term, count in counts.items()
              if qp.fuzzy_stem_match(term, chunk_term))


def keyword_search(user_id: str, question: str, chunks: list[dict] | None = None) -> list[dict]:
    """BM25 over the user's chunks (typo-tolerant term matching), plus a
    bonus for question phrases that appear verbatim-adjacent ("registration
    number"). Only chunks with at least one matching term are returned,
    best first, with "score"."""
    chunks = vector_store.get_user_chunks(user_id) if chunks is None else chunks
    terms = qp.query_terms(question)
    if not chunks or not terms:
        return []

    tokenized = [_chunk_terms(c["text"]) for c in chunks]
    counters = [Counter(toks) for toks in tokenized]
    avg_len = sum(len(t) for t in tokenized) / len(tokenized) or 1.0
    n = len(chunks)
    phrases = qp.query_phrases(question)

    # Document frequency must use the SAME fuzzy-match definition of
    # "present" as scoring below — otherwise a typo'd term looks
    # artificially rare (every chunk seems to lack it exactly), its idf
    # blows up, and one fuzzy hit would improperly dominate the score.
    doc_freq = {term: sum(1 for counts in counters if _fuzzy_term_frequency(term, counts))
               for term in terms}

    results = []
    for chunk, toks, counts in zip(chunks, tokenized, counters):
        score = 0.0
        matched = []
        for term, weight in terms.items():
            tf = _fuzzy_term_frequency(term, counts)
            if not tf:
                continue
            df = doc_freq[term]
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            norm = tf * (_BM25_K1 + 1) / (tf + _BM25_K1 * (1 - _BM25_B + _BM25_B * len(toks) / avg_len))
            score += weight * idf * norm
            matched.append(term)
        if not matched:
            continue
        stems_seq = [qp.stem(t) for t in qp.tokenize(chunk["text"])]
        adjacent = set(zip(stems_seq, stems_seq[1:]))
        phrase_hits = [f"{a} {b}" for a, b in phrases if (a, b) in adjacent]
        score += PHRASE_BONUS * len(phrase_hits)
        results.append({**chunk, "score": score, "matched_terms": matched,
                        "matched_phrases": phrase_hits})

    results.sort(key=lambda r: r["score"], reverse=True)
    return results


def _merge(chunks: list[dict], semantic: list[dict], keyword: list[dict],
          category: str | None) -> list[dict]:
    """Fuses semantic + keyword hits over one candidate chunk set into a
    single re-ranked list, best first. Shared by hybrid_retrieve() (a user's
    whole vault) and hybrid_retrieve_for_document() (one document) — the
    fusion math doesn't care which pool the chunks came from."""
    sem_by_id = {h["chunk_id"]: h["score"] for h in semantic}
    kw_by_id = {h["chunk_id"]: h for h in keyword}
    max_kw = max((h["score"] for h in keyword), default=0.0)
    sem_values = list(sem_by_id.values())
    sem_lo, sem_hi = (min(sem_values), max(sem_values)) if sem_values else (0.0, 0.0)

    chunks_by_id = {c["chunk_id"]: c for c in chunks}
    candidate_ids = [h["chunk_id"] for h in semantic[:config.RAG_TOP_K]] + list(kw_by_id)
    ranked, seen = [], set()
    for chunk_id in candidate_ids:
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        chunk = chunks_by_id.get(chunk_id)
        if chunk is None:
            # Uploaded/embedded after the `chunks` snapshot above (e.g. a
            # second browser tab finished an upload mid-request) — just
            # skip it this turn rather than crash the whole chat request;
            # the next question will see it.
            continue
        sem = sem_by_id.get(chunk_id, 0.0)
        kw_hit = kw_by_id.get(chunk_id)

        # Chunks with keyword evidence are never dropped by the similarity
        # threshold — only purely semantic matches have to clear it.
        if kw_hit is None and sem < config.SIMILARITY_THRESHOLD:
            continue

        sem_norm = (sem - sem_lo) / (sem_hi - sem_lo) if sem_hi > sem_lo else 1.0
        kw_norm = (kw_hit["score"] / max_kw) if (kw_hit and max_kw) else 0.0
        final = SEMANTIC_WEIGHT * sem_norm + KEYWORD_WEIGHT * kw_norm
        if category and chunk.get("category") == category:
            final *= CATEGORY_BOOST
        ranked.append({**chunk, "semantic_score": round(sem, 4),
                       "keyword_score": round(kw_hit["score"], 4) if kw_hit else 0.0,
                       "matched_terms": kw_hit["matched_terms"] if kw_hit else [],
                       "matched_phrases": kw_hit["matched_phrases"] if kw_hit else [],
                       "score": round(final, 4)})

    ranked.sort(key=lambda r: r["score"], reverse=True)
    return ranked


def indicbert_rerank(question: str, ranked: list[dict],
                     weight: float | None = None, top_n: int | None = None,
                     layer: int | None = None) -> list[dict]:
    """
    Re-orders the top `top_n` hybrid results for a question written in an
    Indian language, blending each one's hybrid score with IndicBERT's
    contextual word-match score (indicbert/service.IndicBERT.match_scores):
    how well that chunk covers the question's words *in context*, so
    different forms of a word ("पॉलिसियों"/"पॉलिसी") and paraphrases still
    count, where exact-keyword matching sees nothing in common.

    Only the head of the list is re-scored (IndicBERT is too slow on CPU to
    run over a whole vault); everything below it keeps its order. A no-op
    for questions with no Indian-script text, or when IndicBERT isn't
    installed.
    """
    weight = config.INDICBERT_RERANK_WEIGHT if weight is None else weight
    top_n = config.INDICBERT_RERANK_TOP_N if top_n is None else top_n
    # what happened is noted on the question's perf trace (modules/perf; never printed)
    if not has_indic_script(question):
        perf.note_indicbert("not used — English question")
        return ranked
    if weight <= 0:
        perf.note_indicbert("off (INDICBERT_RERANK_WEIGHT=0)")
        return ranked
    if len(ranked) < 2:
        perf.note_indicbert("not needed — fewer than 2 chunks found")
        return ranked
    # Matching a Marathi question's words against English passages measures
    # nothing useful (and costs ~3.5 s): only rerank when a candidate actually
    # contains Indian-script text to match.
    if not any(has_indic_script(c["text"]) for c in ranked[:top_n]):
        perf.note_indicbert("skipped — the matching documents are not in an Indian language")
        return ranked
    model = get_indicbert()
    if model is None:
        perf.note_indicbert("not available — no hosted API and no local model")
        return ranked

    head, tail = ranked[:top_n], ranked[top_n:]
    kwargs = {} if layer is None else {"layer": layer}
    started = time.perf_counter()
    match = model.match_scores(question, [c["text"] for c in head], ignore=qp.STOPWORDS, **kwargs)
    if not isinstance(model, APIFirst):      # the hosted-API path notes itself (indicbert/service)
        perf.note_indicbert(f"re-ranked {len(head)} chunks with the local model in "
                            f"{time.perf_counter() - started:.2f}s")

    def minmax(values):
        lo, hi = min(values), max(values)
        return [(v - lo) / (hi - lo) if hi > lo else 1.0 for v in values]

    hybrid_norm = minmax([c["score"] for c in head])
    match_norm = minmax(match)
    rescored = [{**c, "hybrid_score": c["score"], "indicbert_score": round(m, 4),
                 "score": round((1 - weight) * h + weight * mn, 4)}
                for c, h, m, mn in zip(head, hybrid_norm, match, match_norm)]
    rescored.sort(key=lambda c: c["score"], reverse=True)
    return rescored + tail


def rerank(question: str, ranked: list[dict]) -> list[dict]:
    """
    The top config.RERANKER_TOP_N results re-ordered by the cross-encoder
    (modules/reranker: bge-reranker-v2-m3 reads the question and each chunk together),
    blending its score with the hybrid score like indicbert_rerank does; everything
    below keeps its order. Without the cross-encoder (off, not downloaded, or it
    failed), IndicBERT re-ranks Indian-language questions exactly as before.
    """
    from modules import reranker

    model = reranker.get_reranker()
    top_n, weight = config.RERANKER_TOP_N, config.RERANKER_WEIGHT
    if model is None or len(ranked) < 2 or weight <= 0:
        if model is not None:
            perf.note_reranker("not needed — fewer than 2 chunks found")
        return indicbert_rerank(question, ranked)
    head, tail = ranked[:top_n], ranked[top_n:]
    started = time.perf_counter()
    try:
        scores = model.scores(question, [c["text"] for c in head])
    except Exception:
        logger.exception("Cross-encoder re-ranking failed; the hybrid order is used instead")
        perf.note_reranker("failed — kept the hybrid order")
        return indicbert_rerank(question, ranked)

    def minmax(values):
        lo, hi = min(values), max(values)
        return [(v - lo) / (hi - lo) if hi > lo else 1.0 for v in values]

    hybrid_norm = minmax([c["score"] for c in head])
    rescored = [{**c, "hybrid_score": c["score"], "rerank_score": round(s, 4),
                 "score": round((1 - weight) * h + weight * s, 4)}
                for c, h, s in zip(head, hybrid_norm, scores)]
    rescored.sort(key=lambda c: c["score"], reverse=True)
    backend = getattr(model, "backend", "")
    perf.note_reranker(f"{model.name.rsplit('/', 1)[-1]}{f' ({backend})' if backend else ''} "
                       f"re-ranked {len(head)} chunks in "
                       f"{time.perf_counter() - started:.2f}s")
    perf.note_indicbert(f"not used — {model.name.rsplit('/', 1)[-1]} re-ranked instead")
    return rescored + tail


def _signals_used(question: str, ranked: list[dict], translated: str | None = None) -> list[str]:
    """Which retrieval signals took part in answering this question, for
    display ("bge-m3 semantic search", "keyword search", IndicBERT's two)."""
    from modules.embeddings import active_model_name

    signals = [f"{active_model_name().rsplit('/', 1)[-1]} semantic search", "keyword search"]
    if translated:
        signals.append("English translation of the question")
    if qp.indic_subword_terms(question):
        signals.append("IndicBERT sub-words")
    if any("indicbert_score" in c for c in ranked):
        signals.append("IndicBERT re-ranking")
    if any("rerank_score" in c for c in ranked):
        signals.append(f"{config.RERANKER_MODEL.rsplit('/', 1)[-1]} re-ranking")
    return signals


def _query(question: str, translated: str | None) -> str:
    """What both retrievers search with. An Indian-language question is
    searched together with its English translation: each word finds the
    chunks written in its own language (a Marathi term never matches English
    text, and an English term never matches Marathi text), so documents in
    either language — or both — are found by the one query."""
    return f"{question} {translated}" if translated else question


def locked_document_ids(user_id: str) -> set[str]:
    """This user's own documents that are currently locked for them too
    (Private + the password requirement on, not unlocked this session) —
    see modules/access_control.can_view, which enforces the identical rule
    for directly viewing one of these documents."""
    return {
        record["document_id"] for record in document_manager.list_documents(user_id)
        if record.get("visibility") == "private" and record.get("auth_enabled")
        and not access_control.is_unlocked(user_id, record["document_id"])
    }


def _search_set(user_id: str, document_ids) -> tuple[list[dict], list[str] | None]:
    """
    (chunks, ids): the chunks a question may read, and the document ids
    semantic search must be filtered to so that it ranks exactly those chunks
    (None when no filter is needed: the whole vault, nothing locked).
    `document_ids` None means the whole vault; a list/set narrows it. A
    document locked right now is removed either way.
    """
    locked = locked_document_ids(user_id)
    if document_ids is None:
        chunks = vector_store.get_user_chunks(user_id)
        if not locked:
            return chunks, None
        chunks = [c for c in chunks if c["document_id"] not in locked]
        return chunks, sorted({c["document_id"] for c in chunks})
    ids = sorted(set(document_ids) - locked)
    return vector_store.get_user_chunks(user_id, ids), ids


def get_accessible_chunks(user_id: str, document_ids=None) -> list[dict]:
    """Every chunk of this user's vault — or of `document_ids` only — EXCEPT
    chunks belonging to a document they've currently locked themselves out
    of: the chunk source "Chat with My Documents" must use instead of
    vector_store.get_user_chunks() directly, so a locked document can't be
    read via chat either."""
    return _search_set(user_id, document_ids)[0]


def hybrid_retrieve(user_id: str, question: str, document_ids=None, translated: str | None = None) -> dict:
    """
    Runs both retrievers and merges them. Returns a trace dict:
        {"question", "category", "terms", "semantic", "keyword",
         "ranked", "context_chunks"}
    "context_chunks" is what should be sent to the LLM. `document_ids`
    narrows the search to those documents (see get_accessible_chunks).
    `translated`: the English translation of an Indian-language question,
    searched together with it (see _query).
    """
    chunks, searchable = _search_set(user_id, document_ids)
    query = _query(question, translated)
    trace = {"question": question, "category": None, "terms": qp.query_terms(query),
             "semantic": [], "keyword": [], "ranked": [], "context_chunks": [], "signals": []}
    if not chunks:
        return trace

    # Score every chunk semantically when the corpus is small enough (a
    # personal document vault usually is) so fusion has both signals for
    # each candidate, not just for whichever happened to make each top-k.
    semantic = vector_store.semantic_search(
        user_id, query, k=max(config.RAG_TOP_K, min(len(chunks), 200)), document_ids=searchable)
    keyword = keyword_search(user_id, query, chunks)
    trace["semantic"] = semantic[:config.RAG_TOP_K]
    trace["keyword"] = keyword[:config.RAG_TOP_K]

    category = qp.detect_category(query)
    if category not in {c.get("category") for c in chunks}:
        category = None  # only a signal when the user actually has such documents
    trace["category"] = category

    ranked = rerank(question, _merge(chunks, semantic, keyword, category))
    trace["signals"] = _signals_used(question, ranked, translated)
    trace["ranked"] = ranked
    trace["context_chunks"] = ranked[:config.MAX_CONTEXT_CHUNKS]
    return trace


def hybrid_retrieve_for_document(owner_id: str, document_id: str, question: str,
                                 translated: str | None = None) -> dict:
    """
    Same shape/logic as hybrid_retrieve(), scoped to ONE document (owned by
    owner_id) instead of a user's whole vault — for the Shared Documents
    single-document chat. Category boosting is skipped: a single document
    has one category, so it can't discriminate between its own chunks.
    """
    chunks = vector_store.get_document_chunks(owner_id, document_id)
    query = _query(question, translated)
    trace = {"question": question, "category": None, "terms": qp.query_terms(query),
             "semantic": [], "keyword": [], "ranked": [], "context_chunks": [], "signals": []}
    if not chunks:
        return trace

    semantic = vector_store.semantic_search_document(
        owner_id, document_id, query, k=max(config.RAG_TOP_K, min(len(chunks), 200)))
    keyword = keyword_search(owner_id, query, chunks)
    trace["semantic"] = semantic[:config.RAG_TOP_K]
    trace["keyword"] = keyword[:config.RAG_TOP_K]

    ranked = rerank(question, _merge(chunks, semantic, keyword, category=None))
    trace["signals"] = _signals_used(question, ranked, translated)
    trace["ranked"] = ranked
    trace["context_chunks"] = ranked[:config.MAX_CONTEXT_CHUNKS]
    return trace


def has_keyword_evidence(trace: dict) -> bool:
    """
    Whether ANY retrieved chunk has REAL lexical evidence — a matched term
    that's a word (English, or any Indian script) of at least 3 characters,
    or a matched phrase. A bare digit ("2" in "what is 2 plus 2") matches
    almost any document (dates, amounts, table rows all contain small
    numbers) and must not count on its own — used by modules/rag.py to
    decide whether a question looks document-related at all before deciding
    whether to enforce grounding. IndicBERT sub-word matches count too:
    they're how a differently-inflected Hindi or Tamil word still matches.
    """
    for chunk in trace["context_chunks"]:
        if chunk["matched_phrases"]:
            return True
        for term in chunk["matched_terms"]:
            word = term.removeprefix(qp.SUBWORD_PREFIX)
            if qp.is_word_term(word) and len(word) >= 3:
                return True
    return False


def build_context(chunks: list[dict]) -> str:
    """The context block handed to the LLM — only retrieved chunks, never
    user/document/vector IDs."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(f"DOCUMENT {i}\n"
                      f"Filename: {chunk['filename']}\n"
                      f"Category: {chunk['category']}\n"
                      f"Page: {chunk['page_number']}\n\n"
                      f"{chunk['text'].strip()}")
    return "\n\n".join(blocks)


def _preview(text: str, limit: int = 240) -> str:
    flat = " / ".join(line.strip() for line in text.splitlines() if line.strip())
    return flat if len(flat) <= limit else flat[:limit] + "…"


def debug_retrieval(question: str, user_id: str, document_ids=None, translated: str | None = None) -> dict:
    """Runs retrieval and logs the full trace — which stage (semantic,
    keyword, merge) found or lost the relevant chunk, and the exact context
    the LLM would receive. Returns the trace plus that context."""
    trace = hybrid_retrieve(user_id, question, document_ids, translated)
    context = build_context(trace["context_chunks"])

    lines = ["", "=" * 70, "RETRIEVAL DEBUG", "=" * 70,
             f"QUESTION: {question}", f"USER: {user_id}",
             f"TERMS: {trace['terms']}", f"CATEGORY SIGNAL: {trace['category']}",
             "", "SEMANTIC RESULTS:"]
    for i, h in enumerate(trace["semantic"], 1):
        lines.append(f"  {i}. {h['filename']} p{h['page_number']} score={h['score']:.3f} | {_preview(h['text'], 120)}")
    lines += ["", "KEYWORD RESULTS:"]
    for i, h in enumerate(trace["keyword"], 1):
        lines.append(f"  {i}. {h['filename']} p{h['page_number']} score={h['score']:.3f} "
                     f"terms={h['matched_terms']} phrases={h['matched_phrases']} | {_preview(h['text'], 120)}")
    lines += ["", "MERGED + RE-RANKED:"]
    for i, h in enumerate(trace["ranked"], 1):
        marker = "*" if i <= config.MAX_CONTEXT_CHUNKS else " "
        lines.append(f" {marker}{i}. {h['filename']} p{h['page_number']} final={h['score']:.3f} "
                     f"(sem={h['semantic_score']:.3f}, kw={h['keyword_score']:.3f})")
    lines += ["", "FINAL CONTEXT:", context or "(empty)", "=" * 70]
    logger.info("\n".join(lines))

    trace["context"] = context
    return trace

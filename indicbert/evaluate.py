"""
Measures what each retrieval signal contributes, on the multilingual
benchmark in indicbert/eval_data.py:

    e5 only            the embedding model's semantic search alone
    keywords only      exact-word BM25 alone
    hybrid             e5 + keywords — the app's search before IndicBERT
    + sub-words        hybrid, plus IndicBERT sub-word keyword terms
    + re-rank          hybrid, then IndicBERT contextual re-ranking of the
                       top results for Indian-language questions

It runs the app's real retrieval code (modules/retrieval: keyword_search,
the same score fusion as hybrid_retrieve, indicbert_rerank) with the real
embedding model — only the vector database is replaced by an in-memory
cosine search over the same e5 vectors, so no documents or users are needed.

    py -m indicbert.evaluate          (Windows)
    python3 -m indicbert.evaluate     (macOS / Linux)
"""

from __future__ import annotations

import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import numpy as np  # noqa: E402

import config  # noqa: E402
from indicbert import eval_data  # noqa: E402
from indicbert.scripts import has_indic_script  # noqa: E402
from modules import query_processing as qp  # noqa: E402
from modules import retrieval  # noqa: E402

_real_subword_pieces = qp.subword_pieces


def ocr_noise(text: str, rate: float, seed: int = 7) -> str:
    """Simulates the errors OCR typically makes on Indian scripts: a vowel
    sign (matra) or virama dropped, or a letter misread as the next one in
    its Unicode block. English letters and digits are left alone, so field
    values like IDs stay intact — only the words around them degrade."""
    import random
    import unicodedata
    rng = random.Random(seed)
    out = []
    for ch in text:
        if 0x0900 <= ord(ch) <= 0x0DFF and rng.random() < rate:
            if unicodedata.category(ch) in ("Mn", "Mc"):
                continue                                   # dropped matra / virama
            if unicodedata.category(ch) == "Lo":
                out.append(chr(ord(ch) + 1))               # misread letter
                continue
        out.append(ch)
    return "".join(out)


class Benchmark:
    def __init__(self, noise: float = 0.0):
        from modules.embeddings import get_embedding_model
        self.chunks = eval_data.chunks()
        if noise:
            for chunk in self.chunks:
                chunk["text"] = ocr_noise(chunk["text"], noise)
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.categories = {c["category"] for c in self.chunks}
        self.e5 = get_embedding_model()
        vectors = np.array(self.e5.embed_documents([
            f"Document: {c['filename']} | Category: {c['category']} | Page 1\n{c['text']}"
            for c in self.chunks]))
        self.doc_vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def semantic(self, question: str) -> list[dict]:
        q = np.array(self.e5.embed_query(question))
        sims = self.doc_vectors @ (q / np.linalg.norm(q))
        hits = [{"chunk_id": c["chunk_id"], "score": float(s)} for c, s in zip(self.chunks, sims)]
        return sorted(hits, key=lambda h: h["score"], reverse=True)

    def keywords(self, question: str, subwords: bool) -> list[dict]:
        qp.subword_pieces = _real_subword_pieces if subwords else (lambda word: ())
        try:
            return retrieval.keyword_search("eval", question, self.chunks)
        finally:
            qp.subword_pieces = _real_subword_pieces

    def hybrid(self, question: str, subwords: bool) -> list[dict]:
        """Exactly hybrid_retrieve()'s fusion, over the in-memory chunks."""
        category = qp.detect_category(question)
        category = category if category in self.categories else None
        return retrieval._merge(self.chunks, self.semantic(question),
                                self.keywords(question, subwords), category)

    def ranking(self, question: str, setup: dict) -> list[str]:
        kind, subwords = setup["kind"], setup.get("subwords", False)
        if kind == "e5":
            ranked = [{**self.by_id[h["chunk_id"]], "score": h["score"]}
                      for h in self.semantic(question)]
        elif kind == "keywords":
            ranked = self.keywords(question, subwords)
        else:
            ranked = self.hybrid(question, subwords)
        if setup.get("rerank"):
            ranked = retrieval.indicbert_rerank(question, ranked, weight=setup.get("weight"),
                                                layer=setup.get("layer"))
        return [c["chunk_id"] for c in ranked]


def score(benchmark: Benchmark, setup: dict) -> dict:
    """hit@1, hit@3 and MRR over all questions, plus per-question ranks."""
    ranks, seconds = [], 0.0
    for question, expected, _kind in eval_data.QUESTIONS:
        started = time.time()
        order = benchmark.ranking(question, setup)
        seconds += time.time() - started
        ranks.append(order.index(expected) + 1 if expected in order else None)

    def summary(selected):
        rs = [ranks[i] for i in selected]
        return {"hit@1": sum(r == 1 for r in rs) / len(rs),
                "hit@3": sum(r is not None and r <= 3 for r in rs) / len(rs),
                "MRR": sum(1 / r for r in rs if r) / len(rs)}

    indian = [i for i, (q, _, _) in enumerate(eval_data.QUESTIONS) if has_indic_script(q)]
    return {"all": summary(range(len(ranks))), "indian": summary(indian),
            "ranks": ranks, "seconds_per_question": seconds / len(ranks)}


SETUPS = [
    {"name": "e5 only", "kind": "e5"},
    {"name": "e5 + IndicBERT re-rank", "kind": "e5", "rerank": True},
    {"name": "keywords only", "kind": "keywords"},
    {"name": "keywords + IndicBERT sub-words", "kind": "keywords", "subwords": True},
    {"name": "keywords + sub-words + re-rank", "kind": "keywords", "subwords": True, "rerank": True},
    {"name": "hybrid (before IndicBERT)", "kind": "hybrid"},
    {"name": "hybrid + sub-words", "kind": "hybrid", "subwords": True},
    {"name": "hybrid + sub-words + re-rank", "kind": "hybrid", "subwords": True, "rerank": True},
]


def report(benchmark: Benchmark, setups: list[dict] = SETUPS) -> list[dict]:
    rows = []
    for setup in setups:
        result = score(benchmark, setup)
        rows.append({"setup": setup["name"], **{f"{k}": v for k, v in result["all"].items()},
                     "Indian hit@1": result["indian"]["hit@1"], "Indian MRR": result["indian"]["MRR"],
                     "sec/question": result["seconds_per_question"]})
    return rows


def _print(rows: list[dict]) -> None:
    print(f"{'setup':34s} {'hit@1':>6s} {'hit@3':>6s} {'MRR':>6s} | {'Indian hit@1':>12s} {'MRR':>6s} | sec/q")
    for r in rows:
        print(f"{r['setup']:34s} {r['hit@1']:6.0%} {r['hit@3']:6.0%} {r['MRR']:6.3f} | "
              f"{r['Indian hit@1']:12.0%} {r['Indian MRR']:6.3f} | {r['sec/question']:.2f}")


def main() -> int:
    from indicbert import is_downloaded
    if not is_downloaded():
        print("IndicBERT isn't downloaded — run: py -m indicbert.download_model")
        return 1
    n_all = len(eval_data.QUESTIONS)
    n_indian = sum(has_indic_script(q) for q, _, _ in eval_data.QUESTIONS)
    print(f"{n_all} questions ({n_indian} in Indian languages), {len(eval_data.DOCUMENTS)} documents")
    for noise in (0.0, 0.15):
        label = "clean text" if not noise else f"with OCR errors ({noise:.0%} of Indian-script characters)"
        print(f"\n--- {label} ---")
        _print(report(Benchmark(noise=noise)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

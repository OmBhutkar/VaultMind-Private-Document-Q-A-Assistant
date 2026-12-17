"""
Local IndicBERT — AI4Bharat's language model for Indian languages.

Default: IndicBERT v2 (ai4bharat/IndicBERTv2-MLM-only, BERT-base, 23 Indian
languages + English, MIT licence). The older, smaller v1
(ai4bharat/indic-bert, ALBERT, 12 languages) also works — see config.py.

Loaded lazily from config.INDICBERT_MODEL_DIR. Nothing is downloaded at
runtime — the one-time download is indicbert/download_model.py.

With INDICBERT_PROVIDER=api and a key, re-ranking (match_scores) goes to the hosted
IndicBERT API instead (indicbert/api_client.py), and this local model is its automatic
fallback whenever the API is unhealthy or a call fails — see get_indicbert(). When
neither is available (or INDICBERT_ENABLED=0), get_indicbert() returns None and every
caller falls back to its non-IndicBERT behaviour, so the app never depends on it.

What the app uses it for (indicbert/README.md has the full picture):
  match_scores()    re-ranks the best search results for an Indian-language
                    question by how well the question's words match each
                    document's words IN CONTEXT (modules/retrieval) — so
                    "पॉलिसियों" still matches "पॉलिसी"
  subword_pieces()  IndicBERT's sub-words of a word, extra keyword-search
                    terms (modules/query_processing.indic_subword_terms)
  fill_mask()       the most likely words for a gap in a sentence — e.g. a
                    word the OCR engine misread (demo)
  embed()           whole-sentence vectors (demo / comparison)
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections import Counter
from functools import lru_cache

import config

_REQUIRED_FILES = ("config.json", "pytorch_model.bin")
_TOKENIZER_FILES = ("tokenizer.json", "spiece.model")  # v2 ships the first, v1 the second

SUBWORD_MARKER = "▁"      # SentencePiece's start-of-word marker (v1)
CONTINUATION_MARKER = "##"     # WordPiece's "continues the previous piece" marker (v2)
_UNKNOWN = {"[UNK]", "<unk>"}

# Which hidden layer's token vectors to compare in match_scores(). The
# middle layers of a BERT-base model carry the most "what does this word
# mean here" information; the last layer is specialised for predicting
# masked words. Layer 6 of 12 scored best on indicbert/evaluate.py's
# benchmark, ahead of 9 and 12, on both clean and OCR-noisy text.
MATCH_LAYER = 6


def is_downloaded(model_dir: str | None = None) -> bool:
    model_dir = model_dir or config.INDICBERT_MODEL_DIR
    has = lambda name: os.path.exists(os.path.join(model_dir, name))  # noqa: E731
    return all(has(n) for n in _REQUIRED_FILES) and any(has(n) for n in _TOKENIZER_FILES)


def clean_piece(piece: str) -> str:
    return piece.removeprefix(CONTINUATION_MARKER).lstrip(SUBWORD_MARKER)


class IndicBERT:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._tokenizer = None
        self._encoder = None
        self._mlm = None
        self._lock = threading.Lock()
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            self.model_type = json.load(f).get("model_type")
        # Loading the encoder without the pretraining head makes transformers
        # print a long "UNEXPECTED keys" table on every start; that's expected
        # here, not an error.
        self._quiet_transformers()

    # -- loading --------------------------------------------------------- #

    @staticmethod
    def _quiet_transformers() -> None:
        """Errors-only transformers logging, set again right before every load:
        modules/translation raises and then restores the verbosity on another
        thread, which could bring the "UNEXPECTED keys" table back for this load."""
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            with self._lock:
                if self._tokenizer is None:
                    from transformers import AutoTokenizer
                    # v1 (ALBERT) only: its tokenizer otherwise strips
                    # "accents" — which, for Indian scripts, deletes the
                    # virama and nukta marks and silently changes the word
                    # (Tamil "தமிழ்" -> "தமிழ"). v2's tokenizer never does.
                    kwargs = {"keep_accents": True} if self.model_type == "albert" else {}
                    self._quiet_transformers()
                    self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir, **kwargs)
        return self._tokenizer

    @property
    def encoder(self):
        if self._encoder is None:
            with self._lock:
                if self._encoder is None:
                    from transformers import AutoModel
                    self._quiet_transformers()
                    self._encoder = AutoModel.from_pretrained(self.model_dir).eval()
        return self._encoder

    @property
    def mlm(self):
        if self._mlm is None:
            with self._lock:
                if self._mlm is None:
                    from transformers import AutoModelForMaskedLM
                    self._quiet_transformers()
                    self._mlm = AutoModelForMaskedLM.from_pretrained(self.model_dir).eval()
        return self._mlm

    # -- capabilities ---------------------------------------------------- #

    def tokenize(self, text: str) -> list[str]:
        return self.tokenizer.tokenize(text or "")

    def embed(self, texts: list[str]):
        """L2-normalised sentence vectors (mean of the last layer over real
        tokens), shape (len(texts), hidden_size)."""
        import torch

        batch = self.tokenizer(list(texts), padding=True, truncation=True, max_length=256,
                               return_tensors="pt")
        with torch.inference_mode():
            hidden = self.encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(pooled, dim=-1).numpy()

    def similarity(self, a: str, b: str) -> float:
        """Cosine similarity of two sentences' embed() vectors."""
        vectors = self.embed([a, b])
        return float(vectors[0] @ vectors[1])

    def token_vectors(self, texts: list[str], layer: int = MATCH_LAYER) -> list[tuple[list[str], "object"]]:
        """For each text: (its tokens, their L2-normalised contextual vectors
        from `layer`), special tokens ([CLS], [SEP], padding) excluded."""
        import torch

        batch = self.tokenizer(list(texts), padding=True, truncation=True, max_length=256,
                               return_tensors="pt", return_special_tokens_mask=True)
        special = batch.pop("special_tokens_mask").bool()
        with torch.inference_mode():
            hidden = self.encoder(**batch, output_hidden_states=True).hidden_states[layer]
        hidden = torch.nn.functional.normalize(hidden, dim=-1)
        results = []
        for i in range(len(texts)):
            keep = batch["attention_mask"][i].bool() & ~special[i]
            ids = batch["input_ids"][i][keep].tolist()
            results.append((self.tokenizer.convert_ids_to_tokens(ids), hidden[i][keep].numpy()))
        return results

    def match_scores(self, question: str, passages: list[str], ignore: set[str] = frozenset(),
                     layer: int = MATCH_LAYER) -> list[float]:
        """
        How well each passage covers the question's words, in [0, 1] — the
        "recall" half of BERTScore (Zhang et al., 2020). Every question
        token is paired with its most similar token in the passage, in
        context, and those similarities are averaged, weighted by how rare
        each token is across the passages (idf) so distinctive words count
        more than common ones. Works with the pretrained model as-is: no
        fine-tuning needed. Tokens whose word is in `ignore` (question
        words like "what"/"क्या") and punctuation don't count.
        """
        encoded = self.token_vectors([question] + list(passages), layer=layer)
        (q_tokens, q_vecs), passage_encodings = encoded[0], encoded[1:]

        keep = [i for i, token in enumerate(q_tokens)
                if clean_piece(token) and clean_piece(token).lower() not in ignore
                and any(ch.isalnum() for ch in token)]
        if not keep:
            return [0.0] * len(passages)

        doc_freq = Counter(t for tokens, _ in passage_encodings for t in set(tokens))
        n = len(passage_encodings)
        idf = [math.log((n + 1) / (doc_freq.get(q_tokens[i], 0) + 1)) + 1.0 for i in keep]
        total = sum(idf)

        scores = []
        for _, p_vecs in passage_encodings:
            if len(p_vecs) == 0:
                scores.append(0.0)
                continue
            best = (q_vecs[keep] @ p_vecs.T).max(axis=1)
            scores.append(float(sum(w * s for w, s in zip(idf, best)) / total))
        return scores

    def fill_mask(self, text: str, top_k: int = 5) -> list[dict]:
        """Most likely replacements for "[MASK]" in `text`, best first:
        [{"token", "score"}]. Exactly one [MASK] expected."""
        import torch

        tokenizer = self.tokenizer
        batch = tokenizer(text.replace("[MASK]", tokenizer.mask_token), return_tensors="pt")
        positions = (batch["input_ids"][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
        if len(positions) != 1:
            raise ValueError("fill_mask() expects exactly one [MASK] in the text")
        with torch.inference_mode():
            logits = self.mlm(**batch).logits[0, positions[0]]
        probs = torch.softmax(logits, dim=-1)
        scores, ids = probs.topk(top_k)
        return [{"token": clean_piece(tokenizer.convert_ids_to_tokens(int(i))),
                 "score": round(float(s), 4)} for s, i in zip(scores, ids)]


_instance: IndicBERT | None = None
_instance_lock = threading.Lock()

# IndicBERT never writes to the terminal (the user asked for that): its messages are
# DEBUG records, which this logger's WARNING level drops before any handler sees them —
# even when a server later sets up root logging. The NullHandler keeps Python's
# last-resort stderr handler from printing anything either; propagate stays on so
# pytest's caplog (at DEBUG) still sees the records.
log = logging.getLogger("indicbert")
if not log.handlers:
    log.addHandler(logging.NullHandler())
    log.setLevel(logging.WARNING)


def _local_model() -> IndicBERT | None:
    """The shared local IndicBERT, or None when it isn't downloaded."""
    global _instance
    if not is_downloaded():
        return None
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                _instance = IndicBERT(config.INDICBERT_MODEL_DIR)
    return _instance


class APIFirst:
    """
    IndicBERT whose re-ranking (match_scores) is done by the hosted API
    (indicbert/api_client) with the local model as its safety net for that very call;
    everything else — sub-word splitting, demos — is the local model, since the API has
    no such endpoints. A failed call is logged at DEBUG (silent in the terminal), skips
    the API until its next health check, and never reaches the chat.
    """

    def __init__(self, api, local: IndicBERT | None):
        self.api, self.local = api, local

    def match_scores(self, question: str, passages: list[str], ignore: set[str] = frozenset(),
                     layer: int = MATCH_LAYER) -> list[float]:
        from indicbert.api_client import IndicBERTAPIError

        from modules import perf   # here: modules imports this package

        started = time.perf_counter()
        try:
            scores = self.api.match_scores(question, passages, ignore=ignore)
        except IndicBERTAPIError as exc:
            self.api.mark_unhealthy()
            if self.local is None:
                log.debug("[IndicBERT] API failed (%s) and there is no local model: not re-ranking", exc)
                perf.note_indicbert("hosted API failed, no local model — order unchanged")
                return [0.0] * len(passages)  # all equal: the ranking stays as it was
            log.debug("[IndicBERT] API failed (%s): falling back to the local model for this question", exc)
            scores = self.local.match_scores(question, passages, ignore=ignore, layer=layer)
            perf.note_indicbert(f"hosted API failed → local model re-ranked {len(passages)} chunks in "
                                f"{time.perf_counter() - started:.2f}s")
            return scores
        # kept on the question's [PERF] trace, never printed
        perf.note_indicbert(f"re-ranked {len(passages)} chunks via the hosted API in "
                            f"{time.perf_counter() - started:.2f}s")
        return scores

    def tokenize(self, text: str) -> list[str]:
        return self.local.tokenize(text) if self.local else []

    def __getattr__(self, name):
        if self.local is None:
            raise AttributeError(name)
        return getattr(self.local, name)


_api_was_healthy: bool | None = None


def get_indicbert() -> IndicBERT | APIFirst | None:
    """
    What the app uses for IndicBERT, or None when there is none (callers then skip
    re-ranking and sub-words; the chat never breaks):

      INDICBERT_PROVIDER=api, a key, and /healthz ok   -> APIFirst: the API re-ranks,
                                                          the local model backs it up
      the API unhealthy, or provider "local"           -> the local model, if downloaded
      neither                                          -> None
    """
    global _api_was_healthy
    if not config.INDICBERT_ENABLED:
        return None
    from indicbert import api_client

    local = _local_model()
    api = api_client.get_client()
    if api is not None:
        healthy = api.healthy()
        if healthy != _api_was_healthy:  # log the change, not every call
            _api_was_healthy = healthy
            if healthy:
                log.debug("[IndicBERT] using the hosted API at %s for re-ranking", config.INDICBERT_API_URL)
            else:
                log.debug("[IndicBERT] API at %s is not healthy: falling back to %s", config.INDICBERT_API_URL,
                          "the local model" if local else "no re-ranking")
        if healthy:
            return APIFirst(api, local)
    return local


@lru_cache(maxsize=16384)
def subword_pieces(word: str) -> tuple[str, ...]:
    """
    IndicBERT's sub-words for one word, without the tokenizer's markers and
    ignoring 1-character pieces (a lone vowel sign or consonant matches far
    too much to be useful evidence). () when IndicBERT isn't available.

    Tokenized a word at a time, not a sentence, so the same word always
    yields the same pieces wherever it appears — which is what lets keyword
    search match it — and so the result can be cached per word.
    """
    model = get_indicbert()
    if model is None:
        return ()
    pieces = (clean_piece(p) for p in model.tokenize(word) if p not in _UNKNOWN)
    return tuple(p for p in pieces if len(p) >= 2)

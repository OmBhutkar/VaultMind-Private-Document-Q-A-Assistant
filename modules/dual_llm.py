"""
Two local models on one document question — the main model (Qwen2.5-1.5B) and an
optional verifier (Llama-3.2-3B, modules/llm.get_verifier_llm) — used only where a
second opinion helps. The rules:

    answer(llm, system_prompt, user_prompt, question, chunks, clean) -> Verdict

1. Only the main model runs when dual mode is off, the verifier isn't available, or
   the question isn't eligible (needs_verification: by default only COMPLEX questions —
   several facts, a comparison, a yes/no conclusion, a long question, or a context
   from several documents; config.LLM_DUAL_QUESTIONS=facts adds every single-fact
   question). That path does exactly what modules/rag.py always did.
2. Otherwise both get the SAME question and retrieved context (each its own
   instruction, see VERIFY_SYSTEM_PROMPT) — at the same time when there is RAM to
   spare (measured ~28% faster than one after the other even on a 4-core CPU; see
   config.LLM_DUAL_CONCURRENT).
3. Each answer is checked on its own by modules/grounding, exactly as a single answer
   always was: "not found", supported, or unsupported (a number, date or most of its
   words not in the context -> rejected). A model's agreement never excuses a claim
   the document doesn't support.
4. Then, by what survived:
     both supported, and they agree       -> the main model's answer ("checked by two models")
     both supported, and they CONFLICT    -> neither: the document's own words (extractive
                                             fallback). Conflict = different dates, amounts,
                                             numbers or names where both give some, or
                                             opposite yes/no.
     one supported, the other unsupported -> the supported one (the other is rejected)
     one supported, the other "not found" -> the supported one (it passed the same check
                                             a single model's answer always had to)
     both "not found"                     -> "Information not found in the provided document."
     neither supported                    -> the extractive fallback
   so the result is never weaker than the main model alone, and two models never
   combine into a claim neither of them was checked on.

Calculations, plans, summaries and spreadsheet questions don't come here: they are
worked out in code (modules/calculate, table_query) or checked line by line already.
"""

from __future__ import annotations

import contextvars
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import config
from alerts import date_parser
from modules import grounding, perf
from modules import llm as llm_module
from modules import query_processing as qp
from modules.llm import LLMError

logger = logging.getLogger("dual_llm")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


# The second model's own instruction. Both models get the same question and the same
# retrieved context; only the instruction differs, because the main model's prompt
# (rag.SYSTEM_PROMPT, tuned for Qwen) made Llama-3.2-3B answer "not found" to questions
# whose answer was in the context: measured on 7 saved real prompts, 2/7 right with
# the shared prompt, 6/7 with this one, no invented values with either. Its "not found"
# sentence is the same one, so grounding.is_not_found recognises it.
VERIFY_SYSTEM_PROMPT = """You answer questions about the user's own documents using ONLY the DOCUMENT CONTEXT given. The context holds one or more documents; read every one of them before answering.

- Answer briefly and directly from the context. The answer is usually written there, in a field like "Label: value" or in a sentence.
- Copy identifiers, numbers, names, amounts and dates exactly as written. Never reformat a date.
- Only when the question itself asks yes or no (it starts with is, are, was, did, does, do, can or has), start with "Yes" or "No", then the fact from the context that decides it. Otherwise never start with Yes or No.
- Never guess or use outside knowledge.
- Only when no document in the context contains the answer, reply exactly: "I could not find this information in your uploaded documents."
- Structure the answer so it's easy to scan, never one long paragraph: "- " bullet points for a list or explanation, numbered points ("1. ", "2. ", ...) for steps or a sequence, a table ("|" between columns) for a comparison. One short sentence alone needs no bullet. Wrap only key values, numbers, dates and names worth highlighting in **bold**. No "#" headings, no "*" or "•" bullets."""


@dataclass
class Candidate:
    model: str
    answer: str = ""
    state: str = "failed"           # "supported" | "unsupported" | "not_found" | "empty" | "failed"
    details: dict = field(default_factory=dict)
    seconds: float = 0.0


@dataclass
class Verdict:
    kind: str                       # "answer" | "not_found" | "fallback"
    answer: str = ""
    method: str = "llm"             # "llm" | "llm_verified" | "llm_verifier"
    note: str = ""                  # for "How this was answered"
    candidates: list[Candidate] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# which questions get a second opinion
# --------------------------------------------------------------------------- #

_FACT_QUESTION = re.compile(
    r"\b(?:when|date|dated|due|expir\w*|valid|renew\w*|until|till|deadline|how\s+much|how\s+many|amount|price|"
    r"cost|fee|premium|total|balance|paid|pay|number|no\.?|id|who|whom|whose|name|which|where|address|phone|"
    r"contact|is\s+(?:it|my|the|there)|are\s+(?:there|my|the)|does|do\s+i|did|can\s+i|was|were|has|have)\b",
    re.I)


# What makes a question COMPLEX: it asks for several facts at once, compares, or wants a
# yes/no conclusion (am I covered? is it valid?) — the answers a small model most often
# gets subtly wrong. One plain fact ("when is my policy due?") is not.
_COMPLEX = re.compile(
    r"\b(?:compare|comparison|difference|differ|versus|vs\.?|both|all\s+(?:the|my)|each|every|between|"
    r"list|which\s+of|why|explain|and\s+(?:when|what|how|who|where|which)|"
    r"(?:am|is|are|was|were)\s+(?:i|it|my|the|this|they|we)\s+(?:\w+\s+){0,2}"
    r"(?:covered|eligible|valid|allowed|included|entitled|expired|insured|liable|required))\b", re.I)


_YES_NO_QUESTION = re.compile(r"^\s*(?:is|are|was|were|did|does|do|can|has|have|had|will|should)\b", re.I)


def needs_verification(question: str, chunks: list[dict]) -> bool:
    """Whether a second model should check this answer (config.LLM_DUAL_QUESTIONS):
    "complex" (default) — a complex question (_COMPLEX), a long one, or one whose context
    spans several documents; "facts" — also every single-fact question (a date, an
    amount, a number, a name, a yes/no)."""
    question = question or ""
    documents = len({c.get("document_id") or c.get("filename") for c in chunks})
    if documents > 1 or _COMPLEX.search(question) or len(question.split()) >= 16:
        return True
    # A yes/no answer is where the document check is weakest: "No, the car did not pass
    # the brake test" uses only the document's own words, so grounding passes it even when
    # the document says it passed (seen in testing) — a second model can catch that.
    if _YES_NO_QUESTION.match(question):
        return True
    return config.LLM_DUAL_QUESTIONS == "facts" and bool(_FACT_QUESTION.search(question))


def _short_name(model) -> str:
    return str(getattr(model, "name", "main model")).rsplit("/", 1)[-1]


def _concurrent() -> bool:
    setting = config.LLM_DUAL_CONCURRENT
    if setting in ("1", "true", "yes", "on"):
        return True
    if setting in ("0", "false", "no", "off"):
        return False
    machine = llm_module.hardware()   # both models are loaded already; generating at once needs little more
    return machine["gpu"] or machine["ram_free_gb"] < 0 or machine["ram_free_gb"] >= 1.0


# --------------------------------------------------------------------------- #
# checking one answer, and comparing two
# --------------------------------------------------------------------------- #

def _check(candidate: Candidate, question: str, chunks: list[dict], clean) -> Candidate:
    candidate.answer = clean(candidate.answer) if candidate.answer else ""
    if candidate.state == "failed":
        return candidate
    if not candidate.answer:
        candidate.state = "empty"
    elif grounding.is_not_found(candidate.answer):
        candidate.state = "not_found"
    else:
        grounded, details = grounding.check(candidate.answer, question, chunks)
        candidate.state = "supported" if grounded else "unsupported"
        candidate.details = details
    return candidate


_YES = re.compile(r"^\s*(?:yes|yeah|yep|correct|indeed)\b", re.I)
_NO = re.compile(r"^\s*(?:no|nope|not)\b", re.I)
_CAPITALISED = re.compile(r"\b[A-Z][a-z]{2,}\b")
_LABEL = re.compile(r"^\s*(?:[-*•]\s*)?([A-Za-z][A-Za-z .&/()'-]{0,40}?)\s*:", re.M)


def _label_words(text: str) -> set[str]:
    """Words of the document's field labels ("Annual Premium:", "Nominee:"): an answer
    that repeats a label is not naming anyone."""
    words = set()
    for match in _LABEL.finditer(text):
        words.update(w.lower() for w in re.findall(r"[A-Za-z]+", match.group(1)))
    for chunk_line in text.splitlines():           # a table row "Electricity — Amount: ..."
        for part in re.findall(r"(?:—|;)\s*([A-Za-z][A-Za-z ]{0,30}):", chunk_line):
            words.update(w.lower() for w in part.split())
    return words


def _facts(answer: str, question: str, chunks: list[dict]) -> dict:
    """The claims an answer makes that can be compared: its dates (as real dates), its
    other numbers, the names from the document it uses, and a leading yes/no — all
    leaving out what the question itself already said."""
    asked = question.casefold()
    claim = grounding.layout_free(answer)       # a list's "1." / "2." are layout, not numbers
    for chunk in chunks:
        claim = claim.replace(chunk["filename"], " ")
    claim = re.sub(r"\bpage\s*\d+\b", " ", claim, flags=re.I)
    dates = {m.date for m in date_parser.find_dates(claim)}
    without_dates = claim
    for match in date_parser.find_dates(claim):
        without_dates = without_dates.replace(match.text, " ")
    numbers = {n for n in re.findall(r"\d[\d,]*(?:\.\d+)?", without_dates)
               if n.replace(",", "") and n.casefold() not in asked}
    numbers = {n.replace(",", "") for n in numbers}
    context = "\n".join(c["text"] for c in chunks)
    from modules import fuzzy_query   # here: it loads the embedding tokenizer's word list
    common = fuzzy_query._common()
    labels = _label_words(context)
    # whole NAMES from the document ("Sunita Kulkarni"): runs of capitalised words on one
    # line, broken by anything that is no name — an ordinary word ("The"), a field label
    # ("Annual Premium", "Nominee") or a word of the question
    def is_name_word(word: str) -> bool:
        return (re.search(rf"\b{re.escape(word)}\b", context) is not None and word.lower() not in common
                and word.lower() not in labels and word.lower() not in asked)
    names = set()
    for line in claim.splitlines():
        run = []
        for token in re.findall(r"[A-Za-z]+|[^A-Za-z\s]+", line):
            if _CAPITALISED.fullmatch(token) and is_name_word(token):
                run.append(token)
                continue
            if run and token not in (".",):     # "Mr." / "Dr." keep a name together
                names.add(" ".join(run))
                run = []
        if run:
            names.add(" ".join(run))
    polarity = "yes" if _YES.match(answer) else "no" if _NO.match(answer) else None
    return {"dates": dates, "numbers": numbers, "names": names, "polarity": polarity}


def conflicts(a: str, b: str, question: str, chunks: list[dict]) -> list[str]:
    """How two supported answers contradict each other ([] when they don't). Saying
    MORE is not a conflict ("09-Feb-2027" vs "renew by 09-Feb-2027, premium Rs. 18,450");
    saying something DIFFERENT where both say something is."""
    fa, fb = _facts(a, question, chunks), _facts(b, question, chunks)
    found = []
    for key, label in (("dates", "dates"), ("numbers", "amounts/numbers"), ("names", "names")):
        if fa[key] and fb[key] and not (fa[key] & fb[key]):
            found.append(label)
    if fa["polarity"] and fb["polarity"] and fa["polarity"] != fb["polarity"]:
        found.append("yes/no")
    return found


# --------------------------------------------------------------------------- #
# the two models
# --------------------------------------------------------------------------- #

def _generate(model, name: str, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> Candidate:
    started = time.perf_counter()
    candidate = Candidate(name)
    # temperature is only passed on when it's actually non-zero (a regenerate) — the
    # call shape for every normal, deterministic answer is exactly what it always was,
    # so nothing that implements the plain (system_prompt, user_prompt) contract (a
    # test double, say) needs to know about it unless it is actually exercised.
    kwargs = {"temperature": temperature} if temperature else {}
    try:
        candidate.answer = model.generate(system_prompt, user_prompt, **kwargs)
        candidate.state = "generated"
    except LLMError as exc:
        logger.warning("[DUAL] %s failed: %s", name, exc)
    except Exception:
        logger.exception("[DUAL] %s failed", name)
    candidate.seconds = time.perf_counter() - started
    return candidate


def _run_both(main, verifier, system_prompt: str, user_prompt: str, temperature: float = 0.0
             ) -> tuple[Candidate, Candidate]:
    # temperature (a "not helpful" regenerate): the MAIN model only — the verifier
    # keeps its own deterministic, unbiased check (VERIFY_SYSTEM_PROMPT, temperature 0).
    main_name, verifier_name = getattr(main, "name", "main"), getattr(verifier, "name", "verifier")
    if _concurrent():
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="dual-llm") as pool:
            # each thread carries this request's [PERF] trace
            first = pool.submit(contextvars.copy_context().run, _generate, main, main_name, system_prompt,
                                user_prompt, temperature)
            second = pool.submit(contextvars.copy_context().run, _generate, verifier, verifier_name,
                                 VERIFY_SYSTEM_PROMPT, user_prompt)
            return first.result(), second.result()
    return (_generate(main, main_name, system_prompt, user_prompt, temperature),
            _generate(verifier, verifier_name, VERIFY_SYSTEM_PROMPT, user_prompt))


def _single(llm, system_prompt: str, user_prompt: str, question: str, chunks: list[dict], clean,
            note: str = "", temperature: float = 0.0) -> Verdict:
    """The main model alone — what modules/rag.py always did."""
    candidate = _generate(llm, getattr(llm, "name", "main"), system_prompt, user_prompt, temperature)
    if candidate.state == "failed":
        candidate.answer = ""
    candidate = _check(candidate, question, chunks, clean)
    if candidate.state == "not_found":
        return Verdict("not_found", candidate.answer, "llm_not_found", note, [candidate])
    if candidate.state == "supported":
        return Verdict("answer", candidate.answer, "llm", note, [candidate])
    if candidate.state == "unsupported":
        logger.warning("Discarded an LLM answer not supported by the retrieved context (%s): %r",
                       candidate.details, candidate.answer)
    return Verdict("fallback", "", "llm", note, [candidate])


def answer(llm, system_prompt: str, user_prompt: str, question: str, chunks: list[dict], clean,
          temperature: float = 0.0) -> Verdict:
    """The model-written answer to a document question (see the module docstring).
    temperature: 0 for every normal answer (deterministic); > 0 only on a "not
    helpful" regenerate (modules/rag.py), and then only for the main model — see
    _run_both."""
    if not config.LLM_DUAL_MODE:
        return _single(llm, system_prompt, user_prompt, question, chunks, clean, temperature=temperature)
    if not needs_verification(question, chunks):
        logger.info("[DUAL] %s alone — a simple question", _short_name(llm))
        return _single(llm, system_prompt, user_prompt, question, chunks, clean, temperature=temperature)
    verifier = perf.timed(llm_module.get_verifier_llm())
    if verifier is None:
        logger.info("[DUAL] %s alone — second model not loaded (see [llm] at startup)", _short_name(llm))
        return _single(llm, system_prompt, user_prompt, question, chunks, clean, temperature=temperature)

    mode = "concurrently" if _concurrent() else "one after the other"
    main, second = _run_both(llm, verifier, system_prompt, user_prompt, temperature)
    main, second = _check(main, question, chunks, clean), _check(second, question, chunks, clean)
    candidates = [main, second]
    logger.info("[DUAL] models run %s | %s: %s in %.1fs | %s: %s in %.1fs", mode,
                main.model, main.state, main.seconds, second.model, second.state, second.seconds)
    for candidate in candidates:
        if candidate.state == "unsupported":
            logger.warning("[DUAL] rejected %s's answer — not supported by the document (%s): %r",
                           candidate.model, candidate.details, candidate.answer)

    if main.state == "supported" and second.state == "supported":
        clash = conflicts(main.answer, second.answer, question, chunks)
        if clash:
            logger.warning("[DUAL] CONFLICT on %s: %r vs %r — using the document's own words",
                           ", ".join(clash), main.answer, second.answer)
            return Verdict("fallback", "", "llm", f"two models disagreed on {', '.join(clash)} — "
                           "showing the document's own words instead", candidates)
        logger.info("[DUAL] both answers supported and consistent")
        return Verdict("answer", main.answer, "llm_verified", "", candidates)
    if main.state == "supported":
        return Verdict("answer", main.answer, "llm", f"second model: {second.state}", candidates)
    if second.state == "supported":
        logger.info("[DUAL] using %s's answer — %s's was %s", second.model, main.model, main.state)
        return Verdict("answer", second.answer, "llm_verifier", f"main model: {main.state}", candidates)
    if main.state == "not_found":       # the second model had nothing supported to add
        return Verdict("not_found", main.answer, "llm_not_found", f"second model: {second.state}", candidates)
    if second.state == "not_found" and main.state in ("failed", "empty"):
        return Verdict("not_found", second.answer, "llm_not_found", "", candidates)
    return Verdict("fallback", "", "llm", "neither model's answer was supported by the document", candidates)

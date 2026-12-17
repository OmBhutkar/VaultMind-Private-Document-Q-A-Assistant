"""
[PERF] timing for one chat answer — numbers only, never document text.

    perf.begin()                         start timing this question (answer_question)
    with perf.stage("retrieval"): ...    add the block's time to a stage
    perf.timed(llm)                      the LLM, with every generate() timed
    perf.finish(method)                  log the summary

    One short block per question:

        [PERF] ── 10.10s ── answered by: llm ── model: Qwen2.5-1.5B-Instruct
        [PERF]    retrieval 1.20s · prep 0.01s · generation 8.70s
        [PERF]    Qwen2.5-1.5B-Instruct 8.70s, 87 tokens (10.0 tok/s) · context 1743 chars
        [PERF]    RAM 9.8 / 15.7 GB (this app 4.1 GB)

    A second model line in dual mode (modules/dual_llm); an answer without any model
    is two lines ("no LLM (fast path)"). What IndicBERT did is recorded on the trace
    (note_indicbert) but never printed: the user asked for no IndicBERT output in the
    terminal.

"Context preparation" is everything between the end of retrieval and the start of
the LLM call: the field-lookup attempt, picking the chunks that fit
config.LLM_CONTEXT_CHARS and building the prompt. Without an LLM call it is the whole
answer step (what a fast-path answer cost).

"no LLM (fast path)" means the answer was produced without calling the LLM (a verbatim
field, a library question, small talk...). The state lives in a ContextVar, so
concurrent requests do not mix; without begin() every function here does nothing,
and RAG_PERF_LOG=0 turns the whole thing off. Nothing here changes an answer.
"""

from __future__ import annotations

import contextvars
import logging
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import config

log = logging.getLogger("perf")
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)

_CONTEXT_MARKERS = ("DOCUMENT CONTEXT:\n", "\n\nANSWER:")


@dataclass
class _Trace:
    started: float = field(default_factory=time.perf_counter)
    stages: dict[str, float] = field(default_factory=dict)
    answer_started: float | None = None
    first_llm_call: float | None = None
    llm_calls: int = 0
    llm_seconds: float = 0.0
    context_chars: int = 0
    generated_tokens: int = 0
    tokens_exact: bool = True
    models: dict[str, list] = field(default_factory=dict)      # name -> [seconds, tokens, exact]
    indicbert: str = ""                                           # what IndicBERT re-ranking did
    reranker: str = ""                                            # what the cross-encoder did
    lock: threading.Lock = field(default_factory=threading.Lock)   # two models may run at once


_current: contextvars.ContextVar[_Trace | None] = contextvars.ContextVar("perf_trace", default=None)


def begin() -> None:
    _current.set(_Trace() if config.RAG_PERF_LOG else None)


@contextmanager
def stage(name: str):
    """Adds the time spent in the block to the stage `name` (a stage can be entered
    more than once). "answer" also marks where context preparation starts."""
    trace = _current.get()
    if trace is None:
        yield
        return
    started = time.perf_counter()
    if name == "answer":
        trace.answer_started = started
    try:
        yield
    finally:
        trace.stages[name] = trace.stages.get(name, 0.0) + time.perf_counter() - started


def _context_chars(user_prompt: str) -> int:
    """Size of the DOCUMENT CONTEXT block of a rag.USER_PROMPT (0 for any other prompt)."""
    start, end = _CONTEXT_MARKERS
    head, found, rest = user_prompt.partition(start)
    return len(rest.rpartition(end)[0] or rest) if found else 0


def _count_tokens(llm, text: str) -> tuple[int, bool]:
    """(tokens, exact?) — the model's own tokenizer when the backend has one."""
    tokenizer = getattr(llm, "_tokenizer", None)
    if tokenizer is not None and text:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False)), True
        except Exception:  # a log line must never break an answer
            pass
    return round(len(text) / 3.4), False


class _TimedLLM:
    """The LLM, unchanged, with each generate() timed and counted."""

    def __init__(self, llm):
        self._llm = llm

    def __getattr__(self, name):
        return getattr(self._llm, name)

    def generate(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
        trace = _current.get()
        started = time.perf_counter()
        name = getattr(self._llm, "name", "LLM")
        try:
            text = self._llm.generate(system_prompt, user_prompt, **kwargs)
        finally:
            if trace is not None:
                spent = time.perf_counter() - started
                with trace.lock:
                    trace.llm_calls += 1
                    trace.llm_seconds += spent
                    if trace.first_llm_call is None:
                        trace.first_llm_call = started
                    trace.context_chars = max(trace.context_chars, _context_chars(user_prompt))
                    trace.models.setdefault(name, [0.0, 0, True])[0] += spent
        if trace is not None:
            tokens, exact = _count_tokens(self._llm, text)
            with trace.lock:
                trace.generated_tokens += tokens
                trace.tokens_exact = trace.tokens_exact and exact
                entry = trace.models[name]
                entry[1] += tokens
                entry[2] = entry[2] and exact
        return text


def note_indicbert(text: str) -> None:
    """What IndicBERT re-ranking did for this question (modules/retrieval): "re-ranked
    5 chunks via hosted API in 0.42s", "not used — English question"... The last word
    wins (a fallback overwrites the attempt). Kept on the trace for tests and debugging
    only — finish() never prints it, so IndicBERT stays silent in the terminal."""
    trace = _current.get()
    if trace is not None:
        trace.indicbert = text


def note_reranker(text: str) -> None:
    """What the cross-encoder re-ranking did for this question (modules/retrieval.rerank)."""
    trace = _current.get()
    if trace is not None:
        trace.reranker = text


def timed(llm):
    """`llm` wrapped to be timed — or as it is (None, or timing is off)."""
    return llm if llm is None or not config.RAG_PERF_LOG else _TimedLLM(llm)


def _short(name: str) -> str:
    return name.rsplit("/", 1)[-1]


def finish(method: str | None = None) -> None:
    trace = _current.get()
    if trace is None:
        return
    _current.set(None)
    total = time.perf_counter() - trace.started
    answer = trace.stages.get("answer", 0.0)
    if trace.first_llm_call is not None and trace.answer_started is not None:
        prepared = max(0.0, trace.first_llm_call - trace.answer_started)
    else:
        prepared = answer
    models = " + ".join(_short(name) for name in trace.models)
    if not trace.models:
        who = "no LLM (fast path)"
    elif len(trace.models) > 1:
        who = f"models: {models} (cross-checked)"
    else:
        who = f"model: {models}"
    head = f"── {total:.2f}s ──" + (f" answered by: {method} ──" if method else "") + f" {who}"
    stages = [f"retrieval {trace.stages.get('retrieval', 0.0):.2f}s"]
    if trace.stages.get("translation", 0.0) >= 0.005:      # only when a question was translated
        stages.append(f"translation {trace.stages['translation']:.2f}s")
    stages.append(f"prep {prepared:.2f}s")
    if trace.models:
        stages.append(f"generation {trace.llm_seconds:.2f}s")
    lines = [head, "   " + " · ".join(stages)]
    if trace.reranker:
        lines.append(f"   Re-ranking: {trace.reranker}")
    # trace.indicbert is deliberately not printed (see note_indicbert).
    for name, (seconds, tokens, exact) in trace.models.items():
        rate = f" ({tokens / seconds:.1f} tok/s)" if seconds > 0 else ""
        lines.append(f"   {_short(name)} {seconds:.2f}s, {'' if exact else '~'}{tokens} tokens{rate}"
                     f" · context {trace.context_chars} chars")
    if trace.models:
        lines.append("   " + _memory())
    log.info("\n".join(f"[PERF] {line}" for line in lines))


def _memory() -> str:
    """RAM in use (and VRAM, with a GPU): numbers only."""
    try:
        import psutil
        memory = psutil.virtual_memory()
        mine = psutil.Process(os.getpid()).memory_info().rss
        text = (f"RAM {(memory.total - memory.available) / 2**30:.1f} / {memory.total / 2**30:.1f} GB "
                f"(this app {mine / 2**30:.1f} GB)")
    except Exception:
        return "RAM unknown"
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            text += f" · VRAM {(total - free) / 2**30:.1f} / {total / 2**30:.1f} GB"
    except Exception:
        pass
    return text

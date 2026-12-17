"""
Local LLM layer — nothing here calls an external API.

get_llm() returns the configured backend (config.LLM_PROVIDER), or None when
LLM_PROVIDER=none or the model can't be loaded (modules/rag.py then uses its
deterministic extractive answerer):

    ctranslate2   in-process, CPU-optimized int8 inference (default).
                  Measured ~6-10x faster than the "transformers" backend on
                  this project's target hardware (a 4-core/8-thread laptop
                  CPU, no GPU) — a real-context RAG prompt (~600 tokens)
                  that took 50-130+ seconds on "transformers" completes in
                  ~8 seconds here. Needs a one-time conversion (downloads
                  the model AND converts it — nothing is fetched or built
                  mid-request):
                      py -m modules.llm download
    transformers  in-process Hugging Face model via plain PyTorch — simpler
                  setup (just a download), much slower on CPU. Same
                  download command works for this provider too.

Every backend implements generate(system_prompt, user_prompt) -> Generated, a str
that also says whether the model was still writing when it hit the token limit.

get_verifier_llm() returns the optional SECOND model (config.LLM_VERIFY_MODEL, e.g.
Llama-3.2-3B-Instruct) that modules/dual_llm.py uses to check the main one, or None
(dual mode off, not converted yet, too little free RAM, or it failed to load). It is
loaded separately, once, and the main model never depends on it:
    py -m modules.llm download-verifier
"""

from __future__ import annotations

import logging
import os
import threading
import time

import config

logger = logging.getLogger(__name__)
# Which model loaded, and how, shown in the terminal like the app's other "[...]" lines.
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[llm] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


class LLMError(RuntimeError):
    """Any failure to produce an answer; callers fall back gracefully."""


class Generated(str):
    """
    The generated text, plus `truncated`: True when the model stopped because it
    reached the token limit rather than because it had finished writing.

    It IS a str — every caller, test and log line that treats it as one keeps
    working — so the flag only has to be read where it matters: the last line of a
    truncated answer is a fragment, and modules/rag.py drops it
    (_trim_incomplete_tail). Note that str methods return plain str, so read
    `.truncated` off the object generate() returned, not off a processed copy.
    """

    truncated: bool

    def __new__(cls, text: str, truncated: bool = False):
        generated = super().__new__(cls, text)
        generated.truncated = truncated
        return generated


def _chat_prompt_tokens(tokenizer, system_prompt: str, user_prompt: str) -> list[str]:
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}]
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    # The chat template already wrote any start token (Llama: <|begin_of_text|>); encoding
    # must not add it a second time. Qwen adds none either way (identical tokens).
    return tokenizer.convert_ids_to_tokens(tokenizer.encode(text, add_special_tokens=False))


def _split_system_turn(tokenizer, system_prompt: str, tokens: list[str]) -> tuple[list[str], list[str]] | None:
    """
    (the system turn's tokens, the rest) of a whole chat prompt — or None when the
    prompt does not start with exactly those tokens. The system turn is the same on
    every question, so ctranslate2 can keep the model's state after it
    (static_prompt) instead of reading it again: measured ~1.6-1.8 s saved per answer
    on this CPU (223 of a ~390-token prompt), with word-for-word identical answers.
    """
    system_text = tokenizer.apply_chat_template([{"role": "system", "content": system_prompt}], tokenize=False)
    static = tokenizer.convert_ids_to_tokens(tokenizer.encode(system_text, add_special_tokens=False))
    if len(static) >= len(tokens) or tokens[:len(static)] != static:
        return None
    return static, tokens[len(static):]


def _end_tokens(tokenizer, folder: str | None) -> list[str] | None:
    """The tokens a model stops on. The main model: its tokenizer's eos token, as
    always. A model kept in its own folder (the verifier): also every eos id its
    generation_config.json lists — Llama 3.2 ends a turn with <|eot_id|> but may also
    stop on <|end_of_text|> or <|eom_id|>."""
    tokens = [tokenizer.eos_token] if tokenizer.eos_token else []
    path = os.path.join(folder, "generation_config.json") if folder else ""
    if path and os.path.isfile(path):
        import json
        try:
            with open(path, encoding="utf-8") as f:
                ids = json.load(f).get("eos_token_id") or []
            for token in tokenizer.convert_ids_to_tokens(ids if isinstance(ids, list) else [ids]):
                if token and token not in tokens:
                    tokens.append(token)
        except (OSError, ValueError):
            pass
    return tokens or None


def tokenizer_source() -> str:
    """Where the main model's tokenizer is loaded from: the copy kept beside the
    converted weights in models/ (`download` puts it there), or — for a model converted
    before that — the Hugging Face cache, by name."""
    if config.LLM_PROVIDER == "ctranslate2" and os.path.isfile(
            os.path.join(config.LLM_CT2_MODEL_DIR, "tokenizer_config.json")):
        return config.LLM_CT2_MODEL_DIR
    return config.LLM_MODEL


class Ctranslate2LLM:
    """CPU-optimized inference via ctranslate2 (int8 by default). The
    tokenizer/chat template still come from the original Hugging Face model
    (needed for correct prompting) — only the weights used for generation
    are the converted, quantized ones in config.LLM_CT2_MODEL_DIR."""

    def __init__(self, model_name: str, model_dir: str, compute_type: str, tokenizer_path: str | None = None,
                 device: str = "cpu"):
        import ctranslate2
        from transformers import AutoTokenizer

        if not os.path.isdir(model_dir):
            raise LLMError(
                f"No converted model at {model_dir!r}. Run: py -m modules.llm download")
        self.name = model_name
        # tokenizer_path: a folder holding the tokenizer (the verifier keeps its own
        # next to its weights); the main model's comes from the Hugging Face cache.
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_name, local_files_only=True)
        self._end_tokens = _end_tokens(self._tokenizer, tokenizer_path)
        self._generator = ctranslate2.Generator(
            model_dir, device=device, compute_type=compute_type,
            inter_threads=1, intra_threads=int(os.environ.get("LLM_THREADS", os.cpu_count() or 1)))
        self._lock = threading.Lock()  # one generation at a time

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int | None = None,
                temperature: float = 0.0) -> str:
        # The whole method is guarded, not just generate_batch() — a chat-
        # template error or tokenizer failure must also come back as
        # LLMError, since that's the only exception type rag.py's callers
        # catch to fall back to the extractive answerer; anything else
        # would propagate as a raw 500 instead of degrading gracefully.
        try:
            limit = max_new_tokens or config.LLM_MAX_NEW_TOKENS
            tokens = _chat_prompt_tokens(self._tokenizer, system_prompt, user_prompt)
            split = _split_system_turn(self._tokenizer, system_prompt, tokens)
            prompt, cached = (split[1], {"static_prompt": split[0]}) if split else (tokens, {})
            # temperature 0 (every normal answer): sampling_topk=1 — ONLY the single
            # most likely token at every step ("greedy"), so the same question and
            # context always give the same words back. ctranslate2's sampling_topk
            # defaults to 1 regardless of sampling_temperature, so temperature alone
            # (without raising topk) would do nothing — a "not helpful" regenerate
            # (modules/rag.py) passes temperature>0 specifically to turn this off and
            # actually sample, the one reliable way to get different wording back for
            # the exact same context. Every grounding check still runs on whatever
            # comes back either way, so this can only change the WORDING, never relax
            # how carefully it's checked.
            sampling = ({"sampling_topk": 1, "sampling_temperature": 0.0} if temperature <= 0 else
                       {"sampling_topk": config.LLM_REGENERATE_TOPK, "sampling_topp": config.LLM_REGENERATE_TOPP,
                        "sampling_temperature": temperature})
            with self._lock:
                results = self._generator.generate_batch(
                    [prompt], max_length=limit,
                    include_prompt_in_result=False,
                    end_token=self._end_tokens,
                    **sampling, **cached)
            output_ids = results[0].sequences_ids[0]
            # Stopping ON the limit means the model had more to write (see Generated).
            return Generated(self._tokenizer.decode(output_ids, skip_special_tokens=True).strip(),
                             truncated=len(output_ids) >= limit)
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(f"Local model generation failed: {exc}") from exc


class TransformersLLM:
    """Plain PyTorch inference — simpler to set up than ctranslate2, but
    considerably slower on CPU (see this module's docstring). Kept as a
    fallback provider."""

    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Measured on a 4-core/8-thread laptop CPU: all logical threads ran
        # ~20% faster than physical cores only. Override with LLM_THREADS.
        torch.set_num_threads(int(os.environ.get("LLM_THREADS", os.cpu_count() or 1)))
        self.name = model_name
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, local_files_only=True)
        if torch.cuda.is_available():
            self._model.to("cuda")
        self._model.eval()
        self._lock = threading.Lock()  # one generation at a time

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int | None = None,
                temperature: float = 0.0) -> str:
        # See Ctranslate2LLM.generate()'s comment: the whole method is
        # guarded, not just model.generate(), so a chat-template or
        # device-transfer failure also comes back as LLMError.
        try:
            limit = max_new_tokens or config.LLM_MAX_NEW_TOKENS
            messages = [{"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}]
            inputs = self._tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
            sample = temperature > 0
            with self._lock, self._torch.inference_mode():
                output = self._model.generate(
                    **inputs, max_new_tokens=limit,
                    do_sample=sample, temperature=temperature if sample else None,
                    top_p=config.LLM_REGENERATE_TOPP if sample else None,
                    top_k=config.LLM_REGENERATE_TOPK if sample else None,
                    pad_token_id=self._tokenizer.eos_token_id)
            new_tokens = output[0][inputs["input_ids"].shape[1]:]
            return Generated(self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
                             truncated=len(new_tokens) >= limit)
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(f"Local model generation failed: {exc}") from exc


_llm = None
_load_error: str | None = None
_load_lock = threading.Lock()


def get_llm():
    """The shared local LLM, or None if disabled/unavailable (see status())."""
    global _llm, _load_error
    if config.LLM_PROVIDER == "none":
        return None
    if _llm is not None or _load_error is not None:
        return _llm
    with _load_lock:
        if _llm is None and _load_error is None:
            try:
                if config.LLM_PROVIDER == "ctranslate2":
                    source = tokenizer_source()
                    _llm = Ctranslate2LLM(config.LLM_MODEL, config.LLM_CT2_MODEL_DIR, config.LLM_CT2_COMPUTE_TYPE,
                                          tokenizer_path=None if source == config.LLM_MODEL else source)
                elif config.LLM_PROVIDER == "transformers":
                    _llm = TransformersLLM(config.LLM_MODEL)
                else:
                    raise LLMError(f"Unknown LLM_PROVIDER {config.LLM_PROVIDER!r}")
                logger.info("Main model ready: %s (%s, %s)", config.LLM_MODEL, config.LLM_PROVIDER,
                            config.LLM_CT2_COMPUTE_TYPE if config.LLM_PROVIDER == "ctranslate2" else "")
            except Exception as exc:
                _load_error = str(exc)
                logger.error("Local LLM unavailable, using extractive answers only: %s "
                             "(set it up with: py -m modules.llm download)", exc)
    return _llm


def status() -> dict:
    return {"provider": config.LLM_PROVIDER, "model": config.LLM_MODEL,
            "loaded": _llm is not None, "error": _load_error}


# --------------------------------------------------------------------------- #
# The optional second model (modules/dual_llm.py)
# --------------------------------------------------------------------------- #

_verifier = None
_verifier_error: str | None = None
_verifier_retry_at = 0.0          # too little RAM is tried again later; a missing model is not
_VERIFIER_RETRY_SECONDS = 300
_verifier_lock = threading.Lock()


def _folder_bytes(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def hardware() -> dict:
    """What this machine has for running models (numbers only; -1 when unknown)."""
    info = {"gpu": False, "ram_total_gb": -1.0, "ram_free_gb": -1.0,
            "cpu_threads": os.cpu_count() or 1, "cpu_cores": -1, "vram_free_gb": -1.0}
    try:
        import psutil
        memory = psutil.virtual_memory()
        info.update(ram_total_gb=round(memory.total / 2**30, 1), ram_free_gb=round(memory.available / 2**30, 1),
                    cpu_cores=psutil.cpu_count(logical=False) or -1)
    except Exception:
        pass
    try:
        import ctranslate2
        info["gpu"] = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        pass
    if info["gpu"]:
        try:
            import torch
            free, _total = torch.cuda.mem_get_info()
            info["vram_free_gb"] = round(free / 2**30, 1)
        except Exception:
            pass
    return info


def get_verifier_llm():
    """The second model, or None. Loaded once; a failure is remembered (see
    verifier_status) and never raised: the main model carries on alone. Too little free
    RAM is tried again every few minutes (memory frees up when other programs close)."""
    global _verifier, _verifier_error, _verifier_retry_at
    if not config.LLM_DUAL_MODE or config.LLM_PROVIDER != "ctranslate2":
        return None
    if _verifier is not None:
        return _verifier
    if _verifier_error is not None and not (_verifier_retry_at and time.monotonic() >= _verifier_retry_at):
        return None
    with _verifier_lock:
        if _verifier is None and (_verifier_error is None or (_verifier_retry_at and time.monotonic() >= _verifier_retry_at)):
            _verifier_error, _verifier_retry_at = None, 0.0
            model_dir = config.LLM_VERIFY_CT2_MODEL_DIR
            try:
                if not os.path.isfile(os.path.join(model_dir, "model.bin")):
                    raise LLMError(f"Not converted yet ({model_dir}). Run: py -m modules.llm download-verifier")
                machine = hardware()
                needed = _folder_bytes(model_dir) / 2**30 + config.LLM_VERIFY_MIN_FREE_RAM_GB
                if not machine["gpu"] and 0 <= machine["ram_free_gb"] < needed:
                    _verifier_retry_at = time.monotonic() + _VERIFIER_RETRY_SECONDS
                    raise LLMError(f"Not enough free RAM: {machine['ram_free_gb']} GB free, "
                                   f"{needed:.1f} GB needed — will try again in "
                                   f"{_VERIFIER_RETRY_SECONDS // 60} minutes (close other programs to free memory)")
                device = "cuda" if machine["gpu"] else "cpu"
                _verifier = Ctranslate2LLM(config.LLM_VERIFY_MODEL, model_dir,
                                           "int8_float16" if device == "cuda" else config.LLM_CT2_COMPUTE_TYPE,
                                           tokenizer_path=model_dir, device=device)
                logger.info("Second model ready: %s (%s, int8, %.1f GB RAM still free) — dual mode on",
                            config.LLM_VERIFY_MODEL, device, hardware()["ram_free_gb"])
            except Exception as exc:
                _verifier_error = str(exc)
                logger.warning("Second model (%s) not loaded, %s answers alone: %s",
                               config.LLM_VERIFY_MODEL, config.LLM_MODEL, exc)
    return _verifier


def verifier_status() -> dict:
    return {"enabled": config.LLM_DUAL_MODE, "model": config.LLM_VERIFY_MODEL,
            "loaded": _verifier is not None, "error": _verifier_error}


def warmup() -> None:
    """Loads the model(s) in the background so the first chat isn't slow."""
    def load():
        get_llm()
        get_verifier_llm()   # after the main model, so it sees the RAM that one took
    threading.Thread(target=load, name="llm-warmup", daemon=True).start()


_TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"]


def download_verifier() -> None:
    """Downloads the second model once and converts it to int8 for ctranslate2, with
    its tokenizer kept beside it (so it loads without the network afterwards)."""
    from ctranslate2.converters import TransformersConverter
    from huggingface_hub import snapshot_download

    path = snapshot_download(config.LLM_VERIFY_MODEL,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    print(f"Downloaded {config.LLM_VERIFY_MODEL} -> {path}")
    copy = [f for f in _TOKENIZER_FILES if os.path.exists(os.path.join(path, f))]
    print(f"Converting to ctranslate2 (int8) -> {config.LLM_VERIFY_CT2_MODEL_DIR} ...")
    TransformersConverter(path, copy_files=copy, low_cpu_mem_usage=True).convert(
        config.LLM_VERIFY_CT2_MODEL_DIR, quantization="int8", force=True)
    print("Done.")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["download-verifier"]:
        download_verifier()
    elif sys.argv[1:] == ["download"]:
        from huggingface_hub import snapshot_download

        path = snapshot_download(config.LLM_MODEL,
                                 allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
        print(f"Downloaded {config.LLM_MODEL} -> {path}")

        if config.LLM_PROVIDER == "ctranslate2":
            from ctranslate2.converters import TransformersConverter

            print(f"Converting to ctranslate2 ({config.LLM_CT2_COMPUTE_TYPE}) -> "
                 f"{config.LLM_CT2_MODEL_DIR} ...")
            copy = [f for f in _TOKENIZER_FILES if os.path.exists(os.path.join(path, f))]
            TransformersConverter(path, copy_files=copy, low_cpu_mem_usage=True).convert(
                config.LLM_CT2_MODEL_DIR, quantization=config.LLM_CT2_COMPUTE_TYPE, force=True)
            print("Done.")
    else:
        print("usage: py -m modules.llm download | download-verifier")

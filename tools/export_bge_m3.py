"""
One-time: BAAI/bge-m3 -> ONNX for modules/embeddings.py, the app's PRIMARY embedding
model (1024-dimension, multilingual), run by ONNX Runtime on the CPU.

The graph returns what the app stores: one L2-normalised [CLS] vector per text
("sentence_embedding", BGE-M3's dense embedding) — pooling and normalising happen
inside it, so the app only tokenizes and runs it. Steps:

  1. export the PyTorch model to ONNX (fp32)
  2. fuse it with ONNX Runtime's transformer optimizer: each layer's attention becomes
     one Attention op, LayerNorm + residual SkipLayerNormalization, GELU BiasGelu
     (measured ~13% faster on a 4-core laptop CPU, identical output)
  3. by default quantize to int8 — weights per output channel, which keeps more
     accuracy than one scale per matrix (~545 MB instead of ~2.2 GB, ~3x faster than
     fp32 on a CPU); --fp32 keeps full precision instead
  4. check it against PyTorch, one text at a time exactly as the app runs it: every
     vector within MIN_COSINE of the PyTorch one, and the right passage on top for
     every test question. Nothing is kept otherwise.

Measured on 120 labelled questions (indicbert/eval_data + the multi-document test
vault): int8 finds the same documents as fp32 within one question either way.

Run from the project folder (needs torch + transformers + onnx + onnxruntime; ~8 GB of
free RAM while it runs; downloads ~2.3 GB the first time):

    py -m pip install onnx                 (the only package the app itself does not need)
    py tools/export_bge_m3.py              int8   -> models/bge-m3-onnx/model_int8.onnx
    py tools/export_bge_m3.py --fp32       fp32   -> models/bge-m3-onnx/model.onnx (+ .data)
    py tools/export_bge_m3.py --check      test the exported model already there

If the export fails inside torch/transformers in the app's environment, do it from a
throwaway venv instead (a short path: pip fails on Windows' 260-character limit):

    py -3.11 -m venv C:\\bgx
    C:\\bgx\\Scripts\\python -m pip install "torch==2.9.1" --index-url https://download.pytorch.org/whl/cpu
    C:\\bgx\\Scripts\\python -m pip install "transformers>=4.57,<5" onnx onnxruntime "numpy<2.4" sentencepiece protobuf huggingface_hub sympy
    C:\\bgx\\Scripts\\python -I tools\\export_bge_m3.py
    rmdir /s /q C:\\bgx

Writes models/bge-m3-onnx/ (the graph + tokenizer files + export_info.json). The
source checkpoint stays in the Hugging Face cache under models/huggingface/. Restart
the app afterwards: it re-embeds every stored document once with the new graph, from
its stored OCR text (no re-OCR).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

MIN_COSINE = {"int8": 0.97, "fp32": 0.999}
OPSET = 17
NUM_HEADS, HIDDEN_SIZE = 16, 1024             # XLM-RoBERTa-large, which BGE-M3 is built on
INT8_FILE, FP32_FILE = "model_int8.onnx", "model.onnx"
TOKENIZER_FILES = ("config.json", "sentencepiece.bpe.model", "special_tokens_map.json",
                   "tokenizer.json", "tokenizer_config.json")
# question -> passages, the one that answers it FIRST (parity() checks it comes out on top)
CASES = {
    "what is the due date of the electricity bill?":
        ["Due Date: 15-08-2026. Amount payable Rs 1,240.", "Customer address: Pune, Maharashtra.",
         "Policy holder name: Ramesh Patil", "Units consumed 212, fixed charge Rs 120."],
    "who is the policy holder":
        ["Policy holder name: Ramesh Patil", "Due Date: 15-08-2026. Amount payable Rs 1,240.",
         "Premium Rs 12,500 paid yearly.", "Nominee: Sunita Patil"],
    "how many units were consumed":
        ["Units consumed 212, fixed charge Rs 120.", "Due Date: 15-08-2026.", "Meter number 0045321",
         "Customer address: Pune, Maharashtra."],
    "बिल भरण्याची शेवटची तारीख कोणती?":
        ["बिल भरण्याची शेवटची तारीख 15-08-2026 आहे.", "ग्राहकाचा पत्ता: पुणे", "Units consumed 212",
         "Policy holder name: Ramesh Patil"],
    "परीक्षा शुल्क कितना है?":
        ["परीक्षा शुल्क ₹ 5,000 है।", "छात्र का नाम: राहुल", "Exam centre: Nashik", "Due Date: 15-08-2026"],
}


def _load_dotenv(path: str) -> None:
    """Same minimal KEY=VALUE loader as app.py (real env vars win) — MODELS_DIR etc."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(os.path.join(BASE_DIR, ".env"))
import config  # noqa: E402  — points the Hugging Face cache at models/ before it is imported


def source_dir(repo: str) -> str:
    """The checkpoint in the Hugging Face cache (models/huggingface), downloaded once:
    weights (safetensors when the repo has them, else pytorch_model.bin) + tokenizer."""
    from huggingface_hub import HfApi, snapshot_download

    try:
        return snapshot_download(repo, local_files_only=True, allow_patterns=[*TOKENIZER_FILES, "model.safetensors",
                                                                             "pytorch_model.bin"])
    except Exception:
        pass
    files = set(HfApi().list_repo_files(repo))
    weights = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
    print(f"Downloading {repo} ({weights}, ~2.3 GB for BGE-M3) -> {config.HF_HOME_DIR} ...")
    return snapshot_download(repo, allow_patterns=[*TOKENIZER_FILES, weights])


def _wrapper(src: str):
    import torch
    from transformers import AutoModel

    # eager attention: traces into plain ONNX ops on every transformers version
    encoder = AutoModel.from_pretrained(src, attn_implementation="eager").eval()

    class DenseEmbedding(torch.nn.Module):
        """BGE-M3's dense embedding: the normalised [CLS] vector of the last layer."""

        def __init__(self):
            super().__init__()
            self.encoder = encoder

        def forward(self, input_ids, attention_mask):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            return torch.nn.functional.normalize(hidden[:, 0], p=2, dim=-1)

    return DenseEmbedding().eval()


def export_fp32(src: str, path: str) -> None:
    import onnx
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(src)
    model = _wrapper(src)
    sample = tokenizer(["what is the due date", "Due Date: 15-08-2026"], padding=True, return_tensors="pt")
    raw_dir = os.path.join(os.path.dirname(path), "_raw")
    os.makedirs(raw_dir, exist_ok=True)
    raw = os.path.join(raw_dir, "raw.onnx")
    with torch.no_grad():
        torch.onnx.export(model, (sample["input_ids"], sample["attention_mask"]), raw,
                          input_names=["input_ids", "attention_mask"], output_names=["sentence_embedding"],
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                                        "attention_mask": {0: "batch", 1: "seq"},
                                        "sentence_embedding": {0: "batch"}},
                          opset_version=OPSET, dynamo=False)
    del model
    gc.collect()
    # weights > 2 GB: one external data file instead of one file per tensor
    onnx.save_model(onnx.load(raw), path, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=os.path.basename(path) + ".data")
    shutil.rmtree(raw_dir, ignore_errors=True)


def fuse(fp32: str, fused: str) -> dict:
    """ONNX Runtime's transformer optimizer: per layer one Attention, two
    SkipLayerNormalization and one BiasGelu. Returns the fused-op counts — a graph it
    cannot fuse (another transformers version tracing the mask differently) is still
    correct, only slower, so that is reported, not fatal."""
    from onnxruntime.transformers.optimizer import FusionOptions, optimize_model

    options = FusionOptions("bert")
    options.enable_embed_layer_norm = False        # XLM-R's position ids never match it anyway
    options.enable_gelu_approximation = False      # keep the exact erf GELU
    options.use_multi_head_attention = False       # packed QKV: what int8 quantization turns into QAttention
    options.use_raw_attention_mask(False)
    options.enable_shape_inference = False         # saves several GB of RAM; not needed by these fusions
    previous = tempfile.tempdir
    tempfile.tempdir = os.path.dirname(fused)      # its 2 GB scratch copy next to the output, not on C:
    try:
        model = optimize_model(fp32, model_type="bert", num_heads=NUM_HEADS, hidden_size=HIDDEN_SIZE,
                               optimization_options=options, opt_level=None, use_gpu=False, only_onnxruntime=False)
    finally:
        tempfile.tempdir = previous
    stats = {k: v for k, v in model.get_fused_operator_statistics().items() if v}
    model.save_model_to_file(fused, use_external_data_format=True, all_tensors_to_one_file=True)
    del model
    gc.collect()
    return stats


def quantize(fp32: str, int8: str) -> None:
    import onnx
    import onnxruntime.quantization.quantize as ort_quantize
    from onnxruntime.quantization import QuantType, quantize_dynamic

    # ORT's shape-inference pass re-reads > 2 GB in one call, which fails on Windows;
    # dynamic quantization does not need it (DefaultTensorType covers the fused ops'
    # outputs, and the parity check guards the result).
    ort_quantize.load_model_with_shape_infer = lambda p: onnx.load(str(p))
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, per_channel=True, reduce_range=False,
                     extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT, "MatMulConstBOnly": True})


def _onnx_vector(session, tokenizer, text: str):
    """One text, no padding — exactly how modules/embeddings.py runs the graph."""
    import numpy as np

    ids = np.asarray([tokenizer.encode(text).ids], dtype=np.int64)
    feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
    names = {i.name for i in session.get_inputs()}
    out = session.run(None, {k: v for k, v in feed.items() if k in names})[0][0]
    return out / np.linalg.norm(out)


def parity(src: str | None, onnx_path: str, min_cosine: float) -> bool:
    """Every ONNX vector against PyTorch's (when src is given), and retrieval: the right
    passage must come out on top for every test question."""
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.path.join(os.path.dirname(onnx_path) if src is None else src, "tokenizer.json"))
    tokenizer.enable_truncation(max_length=config.EMBEDDING_MAX_TOKENS)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])
    model = _wrapper(src) if src else None
    worst, right_best = 1.0, True
    dimension = 0
    for question, passages in CASES.items():
        got = np.array([_onnx_vector(session, tokenizer, t) for t in [question, *passages]])
        dimension = got.shape[1]
        if model is not None:
            import torch
            expected = []
            for text in [question, *passages]:
                ids = torch.tensor([tokenizer.encode(text).ids])
                with torch.no_grad():
                    expected.append(model(ids, torch.ones_like(ids)).numpy()[0])
            worst = min(worst, float((np.array(expected) * got).sum(axis=1).min()))
        scores = got[1:] @ got[0]
        right_best &= int(scores.argmax()) == 0          # the first passage answers each question
        print(f"  {question[:40]:<42} scores {np.round(scores, 3)}")
    print(f"dimension {dimension}, lowest cosine to PyTorch "
          f"{'n/a' if model is None else f'{worst:.4f}'}, right passage on top every time: {right_best}")
    return right_best and worst >= min_cosine


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fp32", action="store_true", help="keep full precision (~2.2 GB) instead of int8")
    parser.add_argument("--check", action="store_true", help="only test the model already exported")
    parser.add_argument("--repo", default=config.EMBEDDING_MODEL, help="Hugging Face repo (default %(default)s)")
    parser.add_argument("--out", default=config.EMBEDDING_ONNX_DIR, help="output folder (default %(default)s)")
    args = parser.parse_args()

    if args.check:
        from modules.embeddings import onnx_file, onnx_variant
        path = onnx_file(args.out)
        if not path:
            print(f"No exported model in {args.out}. Run: py tools/export_bge_m3.py")
            return 1
        print(f"{path} ({onnx_variant(args.out)})")
        return 0 if parity(None, path, 0.0) else 1

    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        print(f"MISSING: {exc.name}. Install it with:  py -m pip install {exc.name}")
        return 1

    started = time.time()
    src = source_dir(args.repo)
    os.makedirs(args.out, exist_ok=True)
    precision = "fp32" if args.fp32 else "int8"
    work = os.path.join(args.out, "_work")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.join(work, "fused"))
    fp32, fused = os.path.join(work, FP32_FILE), os.path.join(work, "fused", FP32_FILE)
    final = os.path.join(args.out, FP32_FILE if args.fp32 else INT8_FILE)
    try:
        print(f"Exporting {args.repo} to ONNX (opset {OPSET}) ...")
        export_fp32(src, fp32)
        gc.collect()
        print("Fusing attention / LayerNorm / GELU ...")
        stats = fuse(fp32, fused)
        print(f"  fused ops: {stats}")
        with open(os.path.join(src, "config.json"), encoding="utf-8") as f:
            layers = json.load(f).get("num_hidden_layers", 0)
        if stats.get("Attention", 0) < layers:
            print(f"  (attention fused in {stats.get('Attention', 0)} of {layers} layers — the graph stays "
                  f"correct, only a little slower)")
        os.remove(fp32)
        os.remove(fp32 + ".data")
        if args.fp32:
            candidate = fused
        else:
            print("Quantizing to int8 (per-channel weights) ...")
            candidate = os.path.join(work, INT8_FILE)
            quantize(fused, candidate)
        print("Checking it against PyTorch, one text at a time ...")
        if not parity(src, candidate, MIN_COSINE[precision]):
            print("PARITY FAILED — nothing was kept; the app keeps using what it had.")
            return 1
        # replace whatever was exported before (the app prefers int8 when both exist)
        for name in (INT8_FILE, FP32_FILE, FP32_FILE + ".data"):
            if os.path.exists(os.path.join(args.out, name)):
                os.remove(os.path.join(args.out, name))
        shutil.move(candidate, final)
        if args.fp32:
            shutil.move(fused + ".data", final + ".data")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for name in TOKENIZER_FILES:
        if os.path.exists(os.path.join(src, name)):
            shutil.copy(os.path.join(src, name), args.out)
    with open(os.path.join(args.out, "export_info.json"), "w", encoding="utf-8") as f:
        json.dump({"model": args.repo, "precision": precision, "fused": stats.get("Attention", 0) > 0,
                   "per_channel": not args.fp32, "fused_ops": stats, "opset": OPSET,
                   "output": "sentence_embedding", "pooling": "cls", "normalized": True,
                   "exported": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    size = sum(os.path.getsize(os.path.join(args.out, n)) for n in os.listdir(args.out)
               if os.path.isfile(os.path.join(args.out, n))) / 2**20
    print(f"OK -> {args.out}  ({precision}, {size:.0f} MB, {time.time() - started:.0f}s)")
    print("Restart the app: it re-embeds stored documents once with the new graph.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

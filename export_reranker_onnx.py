"""
(Optional cross-encoder — the app's embeddings are BGE-M3 on ONNX Runtime, exported by
tools/export_bge_m3.py.)

One-time: bge-reranker-v2-m3 -> int8 ONNX for modules/reranker.py (543 MB instead of
2.2 GB in RAM, ~3x faster on CPU). Checked against PyTorch before anything is kept:
every score within MAX_DIFF and the same best passage for every test question.

Needs onnx + torch + transformers<5, which the app itself does NOT need — so run it from
its own throwaway venv (a short path: pip fails on Windows' 260-character limit), then
delete that venv:

    py -m modules.reranker download                       (if not downloaded yet)
    py -3.11 -m venv C:\\rrx
    C:\\rrx\\Scripts\\python -m pip install "torch==2.9.1" --index-url https://download.pytorch.org/whl/cpu
    C:\\rrx\\Scripts\\python -m pip install "transformers>=4.57,<5" onnx "onnxruntime==1.30.0" "numpy<2.4" sentencepiece protobuf
    C:\\rrx\\Scripts\\python -I export_reranker_onnx.py
    rmdir /s /q C:\\rrx

Writes models/bge-reranker-v2-m3-onnx/ (model_int8.onnx + tokenizer files).
"""

import gc
import glob
import os
import shutil
import sys

import numpy as np
import onnx
import onnxruntime as ort
import onnxruntime.quantization.quantize as _ort_quantize
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("MODELS_DIR") or "models"))
OUT = os.path.join(MODELS, "bge-reranker-v2-m3-onnx")
MAX_DIFF = 0.05
TOKENIZER_FILES = ("config.json", "sentencepiece.bpe.model", "special_tokens_map.json",
                   "tokenizer.json", "tokenizer_config.json")
CASES = {
    "what is the due date of the electricity bill?":
        ["Due Date: 15-08-2026. Amount payable Rs 1,240.", "Customer address: Pune, Maharashtra.",
         "Policy holder name: Ramesh Patil", "Units consumed 212, fixed charge Rs 120."],
    "who is the policy holder":
        ["Due Date: 15-08-2026. Amount payable Rs 1,240.", "Policy holder name: Ramesh Patil",
         "Premium Rs 12,500 paid yearly.", "Nominee: Sunita Patil"],
    "how many units were consumed":
        ["Due Date: 15-08-2026.", "Units consumed 212, fixed charge Rs 120.", "Meter number 0045321",
         "Previous reading 4410, current reading 4622"],
    "बिल भरण्याची शेवटची तारीख कोणती?":
        ["बिल भरण्याची शेवटची तारीख 15-08-2026 आहे.", "ग्राहकाचा पत्ता: पुणे", "Units consumed 212",
         "Policy holder name: Ramesh Patil"],
    "परीक्षा शुल्क कितना है?":
        ["परीक्षा शुल्क ₹ 5,000 है।", "छात्र का नाम: राहुल", "Exam centre: Nashik", "Due Date: 15-08-2026"],
}


def source_dir() -> str:
    # `py -m modules.reranker download` puts it in the project's models/huggingface; an
    # older download may still be in the user-wide cache
    found = (glob.glob(os.path.join(MODELS, "huggingface", "hub", "models--BAAI--bge-reranker-v2-m3", "snapshots", "*"))
             or glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--BAAI--bge-reranker-v2-m3/snapshots/*")))
    if not found:
        sys.exit("bge-reranker-v2-m3 is not downloaded — run: py -m modules.reranker download")
    return found[0]


def export_fp32(src: str, path: str) -> None:
    tokenizer = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src).eval()
    sample = tokenizer([("what is the due date", "Due Date: 15-08-2026")], padding=True, return_tensors="pt")
    raw = path + ".raw.onnx"
    with torch.no_grad():
        torch.onnx.export(model, (sample["input_ids"], sample["attention_mask"]), raw,
                          input_names=["input_ids", "attention_mask"], output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                                        "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
                          opset_version=17, dynamo=False)
    # weights > 2 GB: one external data file instead of one file per tensor
    onnx.save_model(onnx.load(raw), path, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=os.path.basename(path) + ".data")


def quantize(fp32: str, int8: str) -> None:
    # ORT's shape-inference pass re-reads > 2 GB in one call, which fails on Windows;
    # dynamic MatMul quantization does not need it (the parity check guards the result).
    _ort_quantize.load_model_with_shape_infer = lambda path: onnx.load(str(path))
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)


def parity(src: str, int8: str) -> bool:
    tokenizer = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src).eval()
    session = ort.InferenceSession(int8, providers=["CPUExecutionProvider"])
    worst, same_best = 0.0, True
    for question, passages in CASES.items():
        batch = tokenizer([(question, p) for p in passages], padding=True, truncation=True,
                          max_length=512, return_tensors="pt")
        with torch.no_grad():
            expected = torch.sigmoid(model(**batch).logits.view(-1)).numpy()
        logits = session.run(["logits"], {"input_ids": batch["input_ids"].numpy(),
                                          "attention_mask": batch["attention_mask"].numpy()})[0]
        got = 1 / (1 + np.exp(-logits.reshape(-1)))
        worst = max(worst, float(np.abs(expected - got).max()))
        same_best &= int(expected.argmax()) == int(got.argmax())
        print(f"  PyTorch {np.round(expected, 3)}  int8 {np.round(got, 3)}")
    print(f"max score difference {worst:.4f}, same best passage every time: {same_best}")
    return worst <= MAX_DIFF and same_best


def main() -> None:
    src = source_dir()
    work = os.path.join(OUT, "_fp32")
    os.makedirs(work, exist_ok=True)
    fp32, int8 = os.path.join(work, "model_fp32.onnx"), os.path.join(OUT, "model_int8.onnx")
    try:
        export_fp32(src, fp32)
        gc.collect()                                    # the PyTorch copy out of RAM before quantizing
        quantize(fp32, int8)
        print(f"int8 model: {os.path.getsize(int8) / 2**20:.0f} MB")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if not parity(src, int8):
        os.remove(int8)
        sys.exit("PARITY FAILED — the int8 model was not kept; the app keeps using PyTorch.")
    for name in TOKENIZER_FILES:
        shutil.copy(os.path.join(src, name), OUT)
    print(f"OK -> {OUT}")


if __name__ == "__main__":
    main()

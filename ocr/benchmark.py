"""
Runs the real OCR engine over the multilingual sample images and prints a table.

    py -m ocr.benchmark                  # all 35 samples
    py -m ocr.benchmark ta te mixed_en_ta
    py -m ocr.benchmark --json report.json

For each sample (tests/data/ocr_samples/manifest.json is the ground truth):
  similarity   how much of the written text came back (1.00 = exact)
  scripts      the scripts found must equal the scripts written: Tamil must come out as
               Tamil characters, not "Latin/Devanagari junk"
  languages    the languages named (never chosen by a user)
  flags        low-confidence / suspicious regions, and whether the page was reported as
               unreliable — which is the RIGHT answer for the four scripts no PaddleOCR
               model covers (Bengali, Gujarati, Punjabi, Malayalam)
The exit code is 0 only if every sample came out right (or, for the uncovered scripts,
was flagged instead of passed off as text).
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import tempfile
import time
import unicodedata

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(BASE, "tests", "data", "ocr_samples")

# Where the engine itself is weaker, a lower bar (see ocr/README.md).
MINIMUM = {"ka": 0.70, "ur": 0.85, "fa": 0.85}


def _norm(text: str) -> str:
    return "".join(unicodedata.normalize("NFC", text).split())


def main() -> int:
    sys.path.insert(0, BASE)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ids", nargs="*", help="sample ids (default: all)")
    parser.add_argument("--json", help="also write the full results to this file")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from ocr import processor

    manifest = json.load(open(os.path.join(SAMPLES, "manifest.json"), encoding="utf-8"))["samples"]
    chosen = [s for s in manifest if not args.ids or s["id"] in args.ids]
    work = tempfile.mkdtemp(prefix="ocr_benchmark_")
    print(f"{'sample':<13}{'similarity':>10}  {'scripts found':<24}{'languages':<14}{'conf':>5}  flags / verdict")
    report, failures = [], 0
    for sample in chosen:
        started = time.time()
        result = processor.extract_text(os.path.join(SAMPLES, sample["id"] + ".png"), lang="auto", output_dir=work)
        seconds = time.time() - started
        similarity = difflib.SequenceMatcher(None, _norm("".join(sample["lines"])), _norm(result["text"])).ratio()
        scripts = sorted({e["script"] for e in result["scripts"]})
        codes = [e["code"] for e in result["languages"]]
        covered = sample["engine"] == "paddle"
        if covered:
            # (Japanese kana are reported as part of the CJK script the page is written in)
            written = {"han" if s == "kana" else s for s in sample["scripts"]}
            good = (similarity >= MINIMUM.get(sample["id"], 0.90) and {"han" if s == "kana" else s for s in scripts} == written
                    and bool(codes) and codes[0] in sample["languages"] and not result["unsupported_script_suspected"])
            verdict = "ok" if good else "WRONG"
        else:
            good = result["unsupported_script_suspected"] and similarity < 0.5
            verdict = "flagged as unreliable (correct: no local model)" if good else "NOT FLAGGED"
        failures += not good
        flags = f"low {result['low_confidence_lines']}, suspicious {result['suspicious_lines']}"
        print(f"{sample['id']:<13}{similarity:>10.2f}  {','.join(scripts):<24}{','.join(codes):<14}"
              f"{result['confidence']:>5.2f}  {flags}; {verdict} ({seconds:.0f}s)")
        report.append({"id": sample["id"], "similarity": round(similarity, 3), "scripts": scripts, "languages": codes,
                       "confidence": result["confidence"], "low_confidence": result["low_confidence_lines"],
                       "suspicious": result["suspicious_lines"], "unreliable": result["unsupported_script_suspected"],
                       "verdict": verdict, "seconds": round(seconds, 1), "text": result["text"]})
    print(f"\n{len(chosen) - failures}/{len(chosen)} as expected.")
    if args.json:
        json.dump(report, open(args.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("report written to", args.json)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

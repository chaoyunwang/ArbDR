"""
Unified benchmark evaluation CLI for ArbDR.

Supports DocUNet, UDIR, WarpDoc, WarpDoc-Crop, DIR300, and DocReal:
- `--metrics ocr`:          CER, ED, ACER, AED (mean & std via RAFT + Tesseract)
- `--metrics visual`:       Official MS-SSIM, LD, AD, AAD (or masked variants on UDIR) via MATLAB R2024b + SIFTflow
- `--metrics python_visual`: MATLAB-free MS-SSIM (exact 5-scale pyramid) + RAFT flow diagnostic
- `--metrics all`:          Both MATLAB visual and OCR metrics
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.ocr_eval import evaluate_ocr_benchmark
from eval.python_metrics import evaluate_python_visual

WARPDOC_CATEGORIES = ["curved", "fold", "incomplete", "perspective", "random", "rotate"]


def run_matlab_visual(benchmark: str, gt_dir: str, pred_dir: str, verbose: bool = True) -> Dict[str, float]:
    import matlab.engine

    matlab_dir = str(Path(__file__).resolve().parent / "matlab")
    eng = matlab.engine.start_matlab()
    try:
        eng.cd(matlab_dir, nargout=0)
        b = benchmark.lower()
        pred_slash = pred_dir if pred_dir.endswith(("/", "\\")) else pred_dir + os.sep
        if b == "docunet":
            ms, ld, ad, aad = eng.evalScriptDocUNet(gt_dir, pred_slash, verbose, nargout=4)
        elif b == "udir":
            ms, ld, ad, aad = eng.evalScriptUDIR(gt_dir, pred_slash, verbose, nargout=4)
        elif b in {"warpdoc", "warpdoc_crop"}:
            ms, ld, ad, aad = eng.evalScriptWarpdoc(gt_dir, pred_slash, verbose, nargout=4)
        elif b == "dir300":
            ms, ld, ad, aad = eng.evalScriptDIR300(gt_dir, pred_slash, verbose, nargout=4)
        elif b == "docreal":
            ms, ld, ad, aad = eng.evalScriptDocReal(gt_dir, pred_slash, verbose, nargout=4)
        else:
            raise ValueError(f"Unsupported benchmark '{benchmark}'")
    finally:
        eng.quit()

    return {"ms_ssim": float(ms), "ld": float(ld), "ad": float(ad), "aad": float(aad)}


def _aggregate_warpdoc(cat_results: List[Dict[str, float]], per_image_ocr: List[Dict]) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    keys = [k for k in cat_results[0].keys() if k not in {"count", "cer_std", "ed_std", "acer_std", "aed_std"}]
    for k in keys:
        summary[k] = float(np.mean([c[k] for c in cat_results]))
    if per_image_ocr:
        for m in ("CER", "ED", "ACER", "AED"):
            vals = [x[m] for x in per_image_ocr]
            summary[m.lower()] = float(np.mean(vals))
            summary[f"{m.lower()}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="ArbDR Unified Benchmark Evaluator")
    parser.add_argument(
        "--benchmark",
        type=str,
        required=True,
        choices=["docunet", "udir", "warpdoc", "warpdoc_crop", "dir300", "docreal"],
    )
    parser.add_argument("--gt_dir", type=str, required=True, help="Ground-truth scan directory (or digital_margin root for WarpDoc).")
    parser.add_argument("--pred_dir", type=str, required=True, help="Rectified prediction directory.")
    parser.add_argument("--input_dir", type=str, default=None, help="Distorted input directory (optional).")
    parser.add_argument(
        "--metrics",
        type=str,
        default="ocr",
        choices=["ocr", "visual", "python_visual", "all"],
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional sample limit for quick tests.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    b = args.benchmark.lower()
    if b in {"warpdoc", "warpdoc_crop"}:
        cat_summaries = []
        all_ocr_entries = []
        for cat in WARPDOC_CATEGORIES:
            gt_cat = os.path.join(args.gt_dir, cat)
            pred_cat = os.path.join(args.pred_dir, cat)
            inp_cat = os.path.join(args.input_dir, cat) if args.input_dir else None
            res_cat: Dict[str, float] = {}

            if args.metrics in {"visual", "all"}:
                res_cat.update(run_matlab_visual(b, gt_cat, pred_cat, verbose=args.verbose))
            elif args.metrics == "python_visual":
                res_cat.update(evaluate_python_visual(b, gt_cat, pred_cat, limit=args.limit))

            if args.metrics in {"ocr", "all"}:
                ocr_sum, ocr_dict = evaluate_ocr_benchmark(
                    b, gt_cat, pred_cat, input_dir=inp_cat, category=cat, limit=args.limit
                )
                res_cat.update(ocr_sum)
                all_ocr_entries.extend(ocr_dict.values())
                with open(os.path.join(pred_cat, "ocr_res.json"), "w", encoding="utf-8") as f:
                    json.dump(ocr_dict, f, indent=2)

            cat_summaries.append(res_cat)
            print(f"[{cat}] {res_cat}")

        final_summary = _aggregate_warpdoc(cat_summaries, all_ocr_entries)
    else:
        final_summary = {}
        if args.metrics in {"visual", "all"}:
            final_summary.update(run_matlab_visual(b, args.gt_dir, args.pred_dir, verbose=args.verbose))
        elif args.metrics == "python_visual":
            final_summary.update(evaluate_python_visual(b, args.gt_dir, args.pred_dir, limit=args.limit))

        if args.metrics in {"ocr", "all"}:
            ocr_sum, ocr_dict = evaluate_ocr_benchmark(
                b, args.gt_dir, args.pred_dir, input_dir=args.input_dir, limit=args.limit
            )
            final_summary.update(ocr_sum)
            with open(os.path.join(args.pred_dir, "ocr_res.json"), "w", encoding="utf-8") as f:
                json.dump(ocr_dict, f, indent=2)

    print("\n=== Final Evaluation Summary ===")
    for k, v in final_summary.items():
        print(f"  {k:14s}: {v:.6f}" if isinstance(v, float) else f"  {k:14s}: {v}")

    summary_path = os.path.join(args.pred_dir, "eval_summary.json")
    if os.path.isfile(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, dict):
                existing.update(final_summary)
                final_summary = existing
        except Exception:
            pass
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2)
    print(f"Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()

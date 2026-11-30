"""
Quick demo script for ArbDR with optional multi-stage visualization (O_0, O_1, O_final).
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from arbdr.model import load_arbdr_model
from infer import clean_output_stem, collect_images, rectify_image_array


def _make_comparison(images, labels, target_h: int = 640) -> np.ndarray:
    panels = []
    for img, label in zip(images, labels):
        if img is None:
            continue
        h, w = img.shape[:2]
        new_w = max(1, int(round(w * target_h / float(h))))
        resized = cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(resized, (0, 0), (new_w, 34), (20, 20, 20), -1)
        cv2.putText(resized, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        panels.append(resized)
    return np.hstack(panels)


def main() -> None:
    root_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="ArbDR Quick Demo")
    parser.add_argument("--input", type=str, default=str(root_dir / "assets" / "samples"))
    parser.add_argument("--output", type=str, default=str(root_dir / "outputs" / "demo"))
    parser.add_argument("--ckpt", type=str, default=str(root_dir / "checkpoints" / "arbdr.pkl"))
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_stages", action="store_true", help="Save intermediate O_0, O_1, and comparison strip.")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt_path}'. "
            "Run `python scripts/download_weights.py` or download `arbdr.pkl` from GitHub Releases."
        )
    device = torch.device(args.device)
    model = load_arbdr_model(str(ckpt_path), device=device, strict=True)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = collect_images(Path(args.input), recursive=False)
    if not items:
        raise FileNotFoundError(f"No images found at '{args.input}'")

    for img_path, _ in items:
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        res = rectify_image_array(
            model=model,
            img_bgr=img_bgr,
            device=device,
            return_intermediates=args.save_stages,
        )
        stem = clean_output_stem(img_path.name)
        cv2.imwrite(str(out_dir / f"{stem}_rectified.png"), res["rectified_bgr"])
        print(f"[{img_path.name}] -> {stem}_rectified.png (F-Net iterations: {res['iters_used']})")

        if args.save_stages:
            if res["stage1_bgr"] is not None:
                cv2.imwrite(str(out_dir / f"{stem}_stage1_affine.png"), res["stage1_bgr"])
            if res["stage2_bgr"] is not None:
                cv2.imwrite(str(out_dir / f"{stem}_stage2_coarse.png"), res["stage2_bgr"])
            comp = _make_comparison(
                [img_bgr, res["stage1_bgr"], res["stage2_bgr"], res["rectified_bgr"]],
                ["Input", "Stage1: L-Net (O_0)", "Stage2: C-Net (O_1)", f"Final: F-Net ({res['iters_used']} iters)"],
            )
            cv2.imwrite(str(out_dir / f"{stem}_comparison.png"), comp)


if __name__ == "__main__":
    main()

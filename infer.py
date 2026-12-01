"""
Inference script for ArbDR: Cascaded Robust Rectification for Arbitrary Document Images.

Supports:
- Single image, flat folder, or recursive multi-category folder (e.g., WarpDoc).
- Full 3-stage cascaded pipeline (L-Net -> C-Net -> Adaptive F-Net) and all paper ablations:
  - `--ablation full|lnet_only|cnet_only|no_lnet|no_cnet|no_fnet`
  - `--transform affine|similarity|perspective|grid`
  - `--iter_mode adaptive|fixed`
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from arbdr.geometry import (
    apply_perspective_grid_sample,
    bilinear_unwarping,
    compose_grids,
    convert_grid_to_original_affine,
    convert_grid_to_original_perspective,
    interpolate_sparse_points,
    make_base_grid,
    rec_affine_from_grid,
    rec_perspective_from_grid,
    rec_similarity_from_grid,
)
from arbdr.model import GRID_SIZE, IMG_SIZE, ArbDRNet, load_arbdr_model
from arbdr.stopping import compute_line_entropy, extract_reference_lines

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def clean_output_stem(filename: str) -> str:
    """Normalize DocUNet filenames like `10_1 copy.png` -> `10_1`."""
    stem = Path(filename).stem
    if stem.endswith(" copy"):
        stem = stem[: -len(" copy")]
    return stem


def _imread_bgr(path: Path) -> Optional[np.ndarray]:
    """Read image with fallback for non-ASCII paths on Windows."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None and path.is_file():
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return img


def _imwrite_image(path: Path, img_bgr: np.ndarray) -> None:
    """Write image with fallback for non-ASCII paths on Windows."""
    if not cv2.imwrite(str(path), img_bgr):
        ok, buf = cv2.imencode(path.suffix or ".png", img_bgr)
        if not ok:
            raise RuntimeError(f"Failed to encode output image '{path}'")
        buf.tofile(str(path))


def _safe_unwarp_highres(
    warped_tensor: torch.Tensor,
    point_positions: torch.Tensor,
    img_size: Tuple[int, int],
    padding_mode: str = "zeros",
) -> torch.Tensor:
    """Run final high-resolution unwarping on GPU, falling back to CPU on CUDA OOM."""
    try:
        return bilinear_unwarping(
            warped_img=warped_tensor,
            point_positions=point_positions,
            img_size=img_size,
            padding_mode=padding_mode,
        )
    except torch.OutOfMemoryError:
        if warped_tensor.is_cuda:
            torch.cuda.empty_cache()
        return bilinear_unwarping(
            warped_img=warped_tensor.cpu(),
            point_positions=point_positions.cpu(),
            img_size=img_size,
            padding_mode=padding_mode,
        )


def _safe_affine_sample(
    warped_tensor: torch.Tensor,
    H_inv: torch.Tensor,
    size_hw: Tuple[int, int],
    transform: str,
    padding_mode: str = "zeros",
) -> torch.Tensor:
    h_o, w_o = size_hw
    try:
        grid = (
            F.affine_grid(H_inv, size=[1, 3, h_o, w_o], align_corners=True)
            if transform != "perspective"
            else apply_perspective_grid_sample((1, 3, h_o, w_o), H_inv, device=warped_tensor.device)
        )
        return F.grid_sample(
            warped_tensor, grid, mode="bilinear", padding_mode=padding_mode, align_corners=True
        )
    except torch.OutOfMemoryError:
        if warped_tensor.is_cuda:
            torch.cuda.empty_cache()
        H_cpu = H_inv.cpu()
        w_cpu = warped_tensor.cpu()
        grid = (
            F.affine_grid(H_cpu, size=[1, 3, h_o, w_o], align_corners=True)
            if transform != "perspective"
            else apply_perspective_grid_sample((1, 3, h_o, w_o), H_cpu, device=torch.device("cpu"))
        )
        return F.grid_sample(w_cpu, grid, mode="bilinear", padding_mode=padding_mode, align_corners=True)


@torch.inference_mode()
def rectify_image_array(
    model: ArbDRNet,
    img_bgr: np.ndarray,
    device: torch.device,
    margin: float = 0.03,
    max_iter: int = 5,
    theta_thresh: float = 5.0,
    tau: float = 0.99,
    ablation: str = "full",
    transform: str = "affine",
    iter_mode: str = "adaptive",
    return_intermediates: bool = False,
) -> Dict[str, object]:
    """
    Run cascaded ArbDR rectification on a single BGR numpy image.
    """
    model.eval()
    h_orig, w_orig = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    warped_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    warped_resize = (
        torch.from_numpy(cv2.resize(img_rgb, IMG_SIZE)).permute(2, 0, 1).unsqueeze(0).to(device)
    )
    padding_mode = "zeros"
    base_grid = make_base_grid(1, GRID_SIZE, device=device, dtype=warped_tensor.dtype)

    stage1_tensor = None
    stage2_tensor = None
    iters_used = 0

    # --- Stages 1 & 2: Localization + Coarse Rectification ---
    if ablation in {"no_lnet", "cnet_only"}:
        current_points = model.forward_cnet(warped_resize)
    else:
        pts_lnet = model.forward_lnet(warped_resize)
        if ablation in {"no_cnet", "lnet_only"}:
            current_points = pts_lnet
        elif transform == "grid":
            # Direct grid composition (LNet_ablation/grid) without parametric affine/similarity/perspective projection
            o0_tensor = _safe_unwarp_highres(warped_tensor, pts_lnet, IMG_SIZE, padding_mode=padding_mode).to(device)
            if return_intermediates:
                stage1_tensor = _safe_unwarp_highres(
                    warped_tensor, pts_lnet, (w_orig, h_orig), padding_mode=padding_mode
                )
            g1 = model.forward_cnet(o0_tensor)
            current_points = compose_grids(pts_lnet, g1, padding_mode="reflection")
        else:
            if transform == "affine":
                H_inv = rec_affine_from_grid(pts_lnet, margin=margin)
                grid_sampled = F.affine_grid(H_inv, size=[1, 3, IMG_SIZE[1], IMG_SIZE[0]], align_corners=True)
            elif transform == "similarity":
                H_inv = rec_similarity_from_grid(pts_lnet, margin=margin)
                grid_sampled = F.affine_grid(H_inv, size=[1, 3, IMG_SIZE[1], IMG_SIZE[0]], align_corners=True)
            elif transform == "perspective":
                H_inv = rec_perspective_from_grid(pts_lnet, margin=margin)
                grid_sampled = apply_perspective_grid_sample(
                    (1, 3, IMG_SIZE[1], IMG_SIZE[0]), H_inv, device=device
                )
            else:
                raise ValueError(f"Unknown transform '{transform}'")

            try:
                o0_tensor = F.grid_sample(
                    warped_tensor,
                    grid_sampled,
                    mode="bilinear",
                    padding_mode=padding_mode,
                    align_corners=True,
                )
            except torch.OutOfMemoryError:
                if warped_tensor.is_cuda:
                    torch.cuda.empty_cache()
                o0_tensor = F.grid_sample(
                    warped_tensor.cpu(),
                    grid_sampled.cpu(),
                    mode="bilinear",
                    padding_mode=padding_mode,
                    align_corners=True,
                ).to(device)

            if return_intermediates:
                stage1_tensor = _safe_affine_sample(
                    warped_tensor, H_inv, (h_orig, w_orig), transform=transform, padding_mode=padding_mode
                )

            g1 = model.forward_cnet(o0_tensor)
            if transform == "perspective":
                current_points = convert_grid_to_original_perspective(g1, H_inv)
            else:
                current_points = convert_grid_to_original_affine(g1, H_inv)

    if return_intermediates:
        stage2_tensor = _safe_unwarp_highres(
            warped_tensor, current_points, (w_orig, h_orig), padding_mode=padding_mode
        )

    # --- Stage 3: Adaptive Content-Aware Iterative Refinement (F-Net) ---
    if ablation not in {"no_fnet", "lnet_only", "cnet_only"} and max_iter > 0:
        if iter_mode == "adaptive":
            line_tensor, current_best = extract_reference_lines(
                warped_tensor=warped_tensor,
                current_points=current_points,
                img_hw=(h_orig, w_orig),
                padding_mode=padding_mode,
                target_pixels=1e6,
                scale=0.3,
                angle_tol_deg=theta_thresh,
            )
            if line_tensor.shape[1] > 0:
                query_points = torch.cat((line_tensor[0], line_tensor[1]), dim=0)
                for _ in range(max_iter):
                    unwarped_712 = _safe_unwarp_highres(
                        warped_tensor, current_points, IMG_SIZE, padding_mode=padding_mode
                    ).to(device)
                    local_bm = model.forward_fnet(unwarped_712)
                    query_points = interpolate_sparse_points(local_bm, base_grid, query_points)
                    query_pair = query_points.view(2, -1, 2)
                    updated_entropy = compute_line_entropy(query_pair[0], query_pair[1])
                    if updated_entropy < tau * current_best:
                        current_points = compose_grids(current_points, local_bm, padding_mode="reflection")
                        current_best = updated_entropy
                        iters_used += 1
                    else:
                        break
        elif iter_mode == "fixed":
            for _ in range(max_iter):
                unwarped_712 = _safe_unwarp_highres(
                    warped_tensor, current_points, IMG_SIZE, padding_mode=padding_mode
                ).to(device)
                local_bm = model.forward_fnet(unwarped_712)
                current_points = compose_grids(current_points, local_bm, padding_mode="reflection")
                iters_used += 1
        else:
            raise ValueError(f"Unknown iter_mode '{iter_mode}'")

    # --- Final Single-Step High-Resolution Unwarping ---
    unwarped = _safe_unwarp_highres(
        warped_tensor, current_points, (w_orig, h_orig), padding_mode=padding_mode
    )

    def _to_bgr(t: torch.Tensor) -> np.ndarray:
        rgb = t[0].clamp(0.0, 1.0).mul(255).byte().permute(1, 2, 0).cpu().numpy()
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    result = {
        "rectified_bgr": _to_bgr(unwarped),
        "grid_2d": current_points[0].permute(1, 2, 0).detach().cpu().numpy(),
        "iters_used": iters_used,
    }
    if return_intermediates:
        result["stage1_bgr"] = _to_bgr(stage1_tensor) if stage1_tensor is not None else None
        result["stage2_bgr"] = _to_bgr(stage2_tensor) if stage2_tensor is not None else None
    return result


def collect_images(input_path: Path, recursive: bool = False) -> List[Tuple[Path, Path]]:
    """Return list of `(abs_image_path, relative_parent_dir)` pairs."""
    if input_path.is_file():
        return [(input_path, Path("."))]

    items: List[Tuple[Path, Path]] = []
    if recursive:
        for root, _, files in os.walk(input_path):
            root_p = Path(root)
            rel_dir = root_p.relative_to(input_path)
            for fn in sorted(files):
                if Path(fn).suffix.lower() in IMAGE_EXTS:
                    items.append((root_p / fn, rel_dir))
    else:
        for entry in sorted(input_path.iterdir()):
            if entry.is_file() and entry.suffix.lower() in IMAGE_EXTS:
                items.append((entry, Path(".")))
    return items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ArbDR Document Image Rectification Inference")
    parser.add_argument("--input", type=str, required=True, help="Input image path or directory.")
    parser.add_argument("--output", type=str, required=True, help="Output directory.")
    parser.add_argument(
        "--ckpt",
        type=str,
        default=str(Path(__file__).resolve().parent / "checkpoints" / "arbdr.pkl"),
        help="Path to pretrained checkpoint (.pkl).",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--recursive", action="store_true", help="Recursively preserve subdirectory layout (e.g. WarpDoc).")
    parser.add_argument("--save_grid", action="store_true", help="Also save final 45x31 backward grid as .npy.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of images (0 = all).")
    parser.add_argument("--margin", type=float, default=0.03, help="Canonical affine normalization margin m.")
    parser.add_argument("--max_iter", type=int, default=5, help="Maximum F-Net iterations M.")
    parser.add_argument("--theta_thresh", type=float, default=5.0, help="Axis-alignment angle threshold (deg).")
    parser.add_argument("--tau", type=float, default=0.99, help="Entropy improvement factor tau.")
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=["full", "lnet_only", "cnet_only", "no_lnet", "no_cnet", "no_fnet"],
        help="Pipeline configuration.",
    )
    parser.add_argument(
        "--transform",
        type=str,
        default="affine",
        choices=["affine", "similarity", "perspective", "grid"],
        help="Stage 1 geometric transform type.",
    )
    parser.add_argument(
        "--iter_mode",
        type=str,
        default="adaptive",
        choices=["adaptive", "fixed"],
        help="Stage 3 stopping mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt_path}'. "
            "Run `python scripts/download_weights.py` or download `arbdr.pkl` from GitHub Releases."
        )
    device = torch.device(args.device)
    model = load_arbdr_model(str(ckpt_path), device=device, strict=True)

    in_path = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = collect_images(in_path, recursive=args.recursive)
    if args.limit > 0:
        items = items[: args.limit]
    if not items:
        raise FileNotFoundError(f"No images found under '{in_path}'")

    total_iters = 0
    for img_path, rel_dir in tqdm(items, desc="ArbDR Inference"):
        img_bgr = _imread_bgr(img_path)
        if img_bgr is None:
            print(f"[WARN] Failed to read {img_path}, skipping.")
            continue

        res = rectify_image_array(
            model=model,
            img_bgr=img_bgr,
            device=device,
            margin=args.margin,
            max_iter=args.max_iter,
            theta_thresh=args.theta_thresh,
            tau=args.tau,
            ablation=args.ablation,
            transform=args.transform,
            iter_mode=args.iter_mode,
        )
        total_iters += int(res["iters_used"])

        target_dir = out_dir / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        out_stem = clean_output_stem(img_path.name)
        out_png = target_dir / f"{out_stem}.png"
        _imwrite_image(out_png, res["rectified_bgr"])
        if args.save_grid:
            np.save(str(target_dir / f"{out_stem}.npy"), res["grid_2d"])

    avg_iters = total_iters / max(1, len(items))
    print(f"Done: rectified {len(items)} image(s) -> {out_dir} (avg F-Net iters: {avg_iters:.2f})")


if __name__ == "__main__":
    main()

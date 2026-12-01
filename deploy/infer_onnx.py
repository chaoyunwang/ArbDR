"""
Standalone CPU-Optimized ONNX Runtime Inference Engine & CLI for ArbDR.

Zero PyTorch dependency: runs strictly on ONNX Runtime + OpenCV + NumPy.

Usage:
    python deploy/infer_onnx.py --input assets/samples --output outputs/onnx_demo --threads 8
    python deploy/infer_onnx.py --input assets/samples --output outputs/onnx_fast --fast_mode --benchmark
"""

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from tqdm import tqdm

DEPLOY_DIR = Path(__file__).resolve().parent
ROOT_DIR = DEPLOY_DIR.parent
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from geometry_np import (
    GRID_SIZE,
    IMG_SIZE,
    affine_warp_cv2,
    bilinear_unwarping_cv2,
    compose_grids_np,
    compute_line_entropy_np,
    convert_grid_to_original_affine_np,
    extract_reference_lines_cv2,
    interpolate_sparse_points_np,
    make_base_grid_np,
    rec_affine_from_grid_np,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _build_session(onnx_path: Path, num_threads: int = 0) -> ort.InferenceSession:
    if not onnx_path.is_file():
        raise FileNotFoundError(
            f"ONNX model not found at '{onnx_path}'. "
            "Download via `python scripts/download_weights.py --onnx` or export via `python deploy/export_onnx.py`."
        )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True
    threads = num_threads if num_threads > 0 else max(1, (os.cpu_count() or 4) // 2)
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(onnx_path.read_bytes(), sess_options=opts, providers=["CPUExecutionProvider"])


def _rgb_f32_to_nchw(img_rgb_f32: np.ndarray, size_wh: Tuple[int, int] = IMG_SIZE) -> np.ndarray:
    if img_rgb_f32.shape[1] != size_wh[0] or img_rgb_f32.shape[0] != size_wh[1]:
        img_rgb_f32 = cv2.resize(img_rgb_f32, size_wh, interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(img_rgb_f32.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def _grid_nchw_to_hw2(grid_nchw: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(grid_nchw[0].transpose(1, 2, 0), dtype=np.float32)


def _rgb_f32_to_bgr_u8(img_rgb_f32: np.ndarray) -> np.ndarray:
    u8 = np.clip(img_rgb_f32, 0.0, 1.0).__mul__(255.0).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)


class ArbDROnnxEngine:
    """Zero-PyTorch CPU inference engine for ArbDR."""

    def __init__(self, model_dir: Optional[str] = None, num_threads: int = 0) -> None:
        mdir = Path(model_dir) if model_dir else (DEPLOY_DIR / "models")
        self.sess_lnet = _build_session(mdir / "arbdr_lnet.onnx", num_threads=num_threads)
        self.sess_cnet = _build_session(mdir / "arbdr_cnet.onnx", num_threads=num_threads)
        self.sess_fnet = _build_session(mdir / "arbdr_fnet.onnx", num_threads=num_threads)
        self.base_grid = make_base_grid_np(GRID_SIZE)

    def rectify(
        self,
        img_bgr: np.ndarray,
        margin: float = 0.03,
        max_iter: int = 5,
        iter_mode: str = "adaptive",
        theta_thresh: float = 5.0,
        tau: float = 0.99,
        fast_mode: bool = False,
        return_intermediates: bool = False,
        return_iter_trace: bool = False,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        h_orig, w_orig = img_bgr.shape[:2]
        # Convert once to float32 [0, 1] RGB so OpenCV remap uses full FP32 precision (high PSNR parity)
        img_rgb_f32 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) * np.float32(1.0 / 255.0)

        # Stage 1: L-Net + affine canonical normalization
        t_s = time.perf_counter()
        inp_l = _rgb_f32_to_nchw(img_rgb_f32, IMG_SIZE)
        pts_lnet = _grid_nchw_to_hw2(self.sess_lnet.run(["grid2d"], {"image": inp_l})[0])
        H_inv = rec_affine_from_grid_np(pts_lnet, margin=margin)
        o0_rgb = affine_warp_cv2(img_rgb_f32, H_inv, IMG_SIZE)
        lnet_ms = (time.perf_counter() - t_s) * 1000.0

        # Stage 2: C-Net coarse rectification
        t_s = time.perf_counter()
        inp_c = _rgb_f32_to_nchw(o0_rgb, IMG_SIZE)
        g1 = _grid_nchw_to_hw2(self.sess_cnet.run(["grid2d"], {"image": inp_c})[0])
        current_points = convert_grid_to_original_affine_np(g1, H_inv)
        cnet_ms = (time.perf_counter() - t_s) * 1000.0

        stage1_bgr = (
            _rgb_f32_to_bgr_u8(affine_warp_cv2(img_rgb_f32, H_inv, (w_orig, h_orig)))
            if return_intermediates
            else None
        )
        stage2_bgr = (
            _rgb_f32_to_bgr_u8(bilinear_unwarping_cv2(img_rgb_f32, current_points, (w_orig, h_orig)))
            if return_intermediates
            else None
        )

        # Stage 3: F-Net refinement
        t_s = time.perf_counter()
        iters_used = 0
        entropy_trace: List[Dict[str, object]] = []
        num_lines = 0
        stop_reason = "fixed"
        iter_images_bgr: List[np.ndarray] = []

        if fast_mode:
            iter_mode = "fixed"
            max_iter = 1

        if max_iter > 0:
            if iter_mode == "adaptive":
                line_pts, current_best = extract_reference_lines_cv2(
                    img_rgb_f32,
                    current_points,
                    target_pixels=1e6,
                    scale=0.3,
                    angle_tol_deg=theta_thresh,
                    is_rgb=True,
                )
                num_lines = int(line_pts.shape[1])
                if num_lines > 0:
                    entropy_trace.append({"iter": 0, "entropy": round(float(current_best), 4), "accepted": True})
                    if return_iter_trace:
                        iter_images_bgr.append(
                            _rgb_f32_to_bgr_u8(bilinear_unwarping_cv2(img_rgb_f32, current_points, (w_orig, h_orig)))
                        )
                    query_pts = np.concatenate([line_pts[0], line_pts[1]], axis=0)
                    stopped_early = False
                    for step in range(1, max_iter + 1):
                        unwarped_712 = bilinear_unwarping_cv2(img_rgb_f32, current_points, IMG_SIZE)
                        inp_f = _rgb_f32_to_nchw(unwarped_712, IMG_SIZE)
                        local_bm = _grid_nchw_to_hw2(self.sess_fnet.run(["grid2d"], {"image": inp_f})[0])
                        query_pts = interpolate_sparse_points_np(local_bm, self.base_grid, query_pts, eps=1e-5)
                        mid = query_pts.shape[0] // 2
                        updated_entropy = compute_line_entropy_np(query_pts[:mid], query_pts[mid:])
                        if updated_entropy < tau * current_best:
                            current_points = compose_grids_np(current_points, local_bm)
                            current_best = updated_entropy
                            iters_used += 1
                            entropy_trace.append(
                                {"iter": step, "entropy": round(float(updated_entropy), 4), "accepted": True}
                            )
                            if return_iter_trace:
                                iter_images_bgr.append(
                                    _rgb_f32_to_bgr_u8(
                                        bilinear_unwarping_cv2(img_rgb_f32, current_points, (w_orig, h_orig))
                                    )
                                )
                        else:
                            entropy_trace.append(
                                {"iter": step, "entropy": round(float(updated_entropy), 4), "accepted": False}
                            )
                            stop_reason = "converged"
                            stopped_early = True
                            break
                    if not stopped_early:
                        stop_reason = "max_iter"
                else:
                    stop_reason = "no_lines"
            elif iter_mode == "fixed":
                stop_reason = "fast_1iter" if fast_mode else "fixed"
                for _ in range(max_iter):
                    unwarped_712 = bilinear_unwarping_cv2(img_rgb_f32, current_points, IMG_SIZE)
                    inp_f = _rgb_f32_to_nchw(unwarped_712, IMG_SIZE)
                    local_bm = _grid_nchw_to_hw2(self.sess_fnet.run(["grid2d"], {"image": inp_f})[0])
                    current_points = compose_grids_np(current_points, local_bm)
                    iters_used += 1
            else:
                raise ValueError(f"Unknown iter_mode '{iter_mode}'")
        else:
            stop_reason = "zero_iter"
        fnet_ms = (time.perf_counter() - t_s) * 1000.0

        # Final single-step high-resolution remap
        t_s = time.perf_counter()
        rectified_rgb_f32 = bilinear_unwarping_cv2(img_rgb_f32, current_points, (w_orig, h_orig))
        rectified_bgr = _rgb_f32_to_bgr_u8(rectified_rgb_f32)
        remap_ms = (time.perf_counter() - t_s) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        out: Dict[str, object] = {
            "rectified_bgr": rectified_bgr,
            "grid_2d": current_points,
            "iters_used": iters_used,
            "entropy_trace": entropy_trace,
            "num_lines": num_lines,
            "stop_reason": stop_reason,
            "timing_ms": {
                "lnet_ms": lnet_ms,
                "cnet_ms": cnet_ms,
                "fnet_ms": fnet_ms,
                "remap_ms": remap_ms,
                "total_ms": total_ms,
            },
        }
        if return_intermediates:
            out["stage1_bgr"] = stage1_bgr
            out["stage2_bgr"] = stage2_bgr
        if return_iter_trace:
            out["iter_images_bgr"] = iter_images_bgr
        return out


def _collect_images(input_path: Path, recursive: bool = False) -> List[Tuple[Path, Path]]:
    if input_path.is_file():
        return [(input_path, Path("."))]
    items: List[Tuple[Path, Path]] = []
    if recursive:
        for root, _, files in os.walk(input_path):
            rp = Path(root)
            rel = rp.relative_to(input_path)
            for fn in sorted(files):
                if Path(fn).suffix.lower() in IMAGE_EXTS:
                    items.append((rp / fn, rel))
    else:
        for entry in sorted(input_path.iterdir()):
            if entry.is_file() and entry.suffix.lower() in IMAGE_EXTS:
                items.append((entry, Path(".")))
    return items


def _clean_stem(filename: str) -> str:
    stem = Path(filename).stem
    return stem[: -len(" copy")] if stem.endswith(" copy") else stem


def main() -> None:
    parser = argparse.ArgumentParser(description="ArbDR CPU-Optimized ONNX Runtime Inference")
    parser.add_argument("--input", type=str, required=True, help="Input image or folder.")
    parser.add_argument("--output", type=str, required=True, help="Output folder.")
    parser.add_argument("--model_dir", type=str, default=str(DEPLOY_DIR / "models"))
    parser.add_argument("--threads", type=int, default=0, help="ONNX intra-op CPU threads (0 = half physical/logical cores).")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--margin", type=float, default=0.03)
    parser.add_argument("--max_iter", type=int, default=5)
    parser.add_argument("--iter_mode", type=str, default="adaptive", choices=["adaptive", "fixed"])
    parser.add_argument("--fast_mode", action="store_true", help="Preset: 1 fixed F-Net step, skipping LSD/RBF overhead.")
    parser.add_argument("--benchmark", action="store_true", help="Print detailed stage timing summary.")
    args = parser.parse_args()

    engine = ArbDROnnxEngine(model_dir=args.model_dir, num_threads=args.threads)
    items = _collect_images(Path(args.input), recursive=args.recursive)
    if not items:
        raise FileNotFoundError(f"No images found at '{args.input}'")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings = []
    iters_all = []

    for img_path, rel_dir in tqdm(items, desc="ArbDR ONNX CPU"):
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None and img_path.is_file():
            img_bgr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        res = engine.rectify(
            img_bgr,
            margin=args.margin,
            max_iter=args.max_iter,
            iter_mode=args.iter_mode,
            fast_mode=args.fast_mode,
        )
        dst_dir = out_dir / rel_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        out_png = dst_dir / f"{_clean_stem(img_path.name)}.png"
        if not cv2.imwrite(str(out_png), res["rectified_bgr"]):
            ok, buf = cv2.imencode(".png", res["rectified_bgr"])
            if ok:
                buf.tofile(str(out_png))
        timings.append(res["timing_ms"])
        iters_all.append(res["iters_used"])

    avg_total = float(np.mean([t["total_ms"] for t in timings])) if timings else 0.0
    print(f"Done: {len(timings)} image(s) -> {out_dir} | avg_iters={np.mean(iters_all):.2f} | avg_time={avg_total:.1f} ms")
    if args.benchmark and timings:
        for k in ("lnet_ms", "cnet_ms", "fnet_ms", "remap_ms", "total_ms"):
            print(f"  {k:10s}: {np.mean([t[k] for t in timings]):7.2f} ms")


if __name__ == "__main__":
    main()

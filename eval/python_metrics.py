"""
Pure-Python diagnostic visual metrics (MS-SSIM, MSSIM-M, and RAFT-approximated AD/AAD/AD-M/AAD-M).

Note: Official Paper Table I geometric metrics (MS-SSIM, LD, AD, AAD) are computed in MATLAB R2024b
using SIFTflow (`eval/matlab/evalScript*.m`). This module provides a MATLAB-free MS-SSIM exact
5-level pyramid implementation plus RAFT-based alignment diagnostics on Linux servers without MATLAB.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from eval.ocr_eval import resolve_image_path
from eval.raft.raft_utils import calculate_flow, initialize_raft_model

MS_SSIM_WEIGHTS = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333], dtype=np.float64)


def _ssim_map(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute mean SSIM matching MATLAB's `ssim()` default Gaussian window (sigma=1.5, 11x11)."""
    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2
    x = img1.astype(np.float64)
    y = img2.astype(np.float64)
    mu1 = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu1_mu2
    num = (2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    return float(np.mean(num / den))


def compute_msssim_matlab_equiv(pred_gray: np.ndarray, gt_gray: np.ndarray) -> float:
    """5-level pyramid MS-SSIM matching `eval/matlab/evalUnwarp.m`."""
    x = pred_gray.copy()
    y = gt_gray.copy()
    scores = []
    for _ in range(5):
        scores.append(_ssim_map(x, y))
        x = cv2.pyrDown(x)
        y = cv2.pyrDown(y)
    return float(np.dot(MS_SSIM_WEIGHTS, np.array(scores, dtype=np.float64)))


def _imread_color(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None and os.path.isfile(path):
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image '{path}'")
    return img


def _eval_pair_python(pred_path: str, gt_path: str, masked: bool, raft_model) -> Dict[str, float]:
    rimg_bgr = _imread_color(gt_path)
    ximg_bgr = _imread_color(pred_path)
    rimg = cv2.cvtColor(rimg_bgr, cv2.COLOR_BGR2GRAY)
    ximg = cv2.cvtColor(ximg_bgr, cv2.COLOR_BGR2GRAY)

    rh, rw = rimg.shape[:2]
    scale = np.sqrt(598400.0 / float(rh * rw))
    new_h, new_w = max(16, int(round(rh * scale))), max(16, int(round(rw * scale)))
    rimg = cv2.resize(rimg, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    ximg = cv2.resize(ximg, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    ref_eval = rimg.copy()
    if masked:
        ref_eval[ximg == 0] = 0
    ms = compute_msssim_matlab_equiv(ximg, ref_eval)

    r_small = cv2.resize(cv2.cvtColor(rimg, cv2.COLOR_GRAY2BGR), (new_w // 2, new_h // 2))
    x_small = cv2.resize(cv2.cvtColor(ximg, cv2.COLOR_GRAY2BGR), (new_w // 2, new_h // 2))
    flow = calculate_flow(raft_model, r_small, x_small)
    vx, vy = flow[..., 0], flow[..., 1]

    if masked:
        val_mask = cv2.resize(ref_eval, (vx.shape[1], vx.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    else:
        val_mask = np.ones_like(vx, dtype=bool)

    d = np.sqrt(vx * vx + vy * vy)
    ld = float(np.mean(d[val_mask])) if np.any(val_mask) else 0.0

    # AAD / AAD-M (gradient-weighted row/col std)
    gx = cv2.Sobel(rimg, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(rimg, cv2.CV_64F, 0, 1, ksize=3)
    gx = np.abs(cv2.resize(gx, (vx.shape[1], vx.shape[0])))
    gy = np.abs(cv2.resize(gy, (vx.shape[1], vx.shape[0])))
    gx = gx / (np.max(gx) + 1e-8)
    gy = gy / (np.max(gy) + 1e-8)
    if masked:
        gx[~val_mask] = 0.0
        gy[~val_mask] = 0.0

    eps = 1e-8
    row_mean = np.sum(vy * gy, axis=1, keepdims=True) / (np.sum(gy, axis=1, keepdims=True) + eps)
    col_mean = np.sum(vx * gx, axis=0, keepdims=True) / (np.sum(gx, axis=0, keepdims=True) + eps)
    row_std = gy * np.abs(vy - row_mean)
    col_std = gx * np.abs(vx - col_mean)
    sd_map = np.sqrt(row_std**2 + col_std**2)
    aad = float(np.mean(sd_map[val_mask])) if np.any(val_mask) else 0.0

    return {"ms_ssim": ms, "ld_raft": ld, "aad_raft": aad}


def evaluate_python_visual(
    benchmark: str,
    gt_dir: str,
    pred_dir: str,
    limit: int = 0,
) -> Dict[str, float]:
    b = benchmark.lower()
    masked = b == "udir"
    pairs: List[Tuple[str, str]] = []

    if b == "docunet":
        for k in range(1, 66):
            gt_p = resolve_image_path(gt_dir, str(k))
            for m in (1, 2):
                try:
                    pred_p = resolve_image_path(pred_dir, f"{k}_{m}")
                except FileNotFoundError:
                    pred_p = resolve_image_path(pred_dir, f"{k}_{m} copy")
                pairs.append((pred_p, gt_p))
    elif b == "udir":
        for k in range(1, 196):
            pairs.append((resolve_image_path(pred_dir, str(k)), resolve_image_path(gt_dir, str(k))))
    elif b == "dir300":
        for k in range(1, 301):
            pairs.append((resolve_image_path(pred_dir, str(k)), resolve_image_path(gt_dir, str(k))))
    elif b == "docreal":
        for k in range(1, 51):
            gt_p = resolve_image_path(gt_dir, str(k))
            for m in (1, 2, 3, 4):
                pairs.append((resolve_image_path(pred_dir, f"{k}_{m}"), gt_p))
    elif b in {"warpdoc", "warpdoc_crop"}:
        for k in range(170):
            s = f"{k:04d}"
            pairs.append((resolve_image_path(pred_dir, s), resolve_image_path(gt_dir, s)))
    else:
        raise ValueError(f"Unsupported benchmark '{benchmark}'")

    if limit > 0:
        pairs = pairs[:limit]

    raft_model = initialize_raft_model()
    results = [_eval_pair_python(p, g, masked=masked, raft_model=raft_model) for p, g in tqdm(pairs, desc="Python visual eval")]
    return {
        "ms_ssim": float(np.mean([r["ms_ssim"] for r in results])),
        "ld_raft": float(np.mean([r["ld_raft"] for r in results])),
        "aad_raft": float(np.mean([r["aad_raft"] for r in results])),
        "count": len(results),
    }

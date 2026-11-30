"""
Adaptive iterative stopping criterion based on Axis-Aligned Line Entropy (Paper Sec. III-B, Alg. 1).
"""

from typing import Tuple

import cv2
import numpy as np
import torch

from arbdr.geometry import bilinear_unwarping


def detect_axis_aligned_lines(
    gray_img: np.ndarray,
    scale: float = 0.3,
    angle_tol_deg: float = 5.0,
) -> np.ndarray:
    """
    Detect near-horizontal or near-vertical line segments using LSD,
    normalize endpoints to [-1, 1], and return array of shape (2, N, 2).
    """
    raw = cv2.createLineSegmentDetector(scale=scale).detect(gray_img)[0]
    if raw is None or len(raw) == 0:
        return np.zeros((2, 0, 2), dtype=np.float32)

    pts = np.asarray(raw, dtype=np.float32).reshape(-1, 4)  # (N, 4): x1, y1, x2, y2
    dx = pts[:, 2] - pts[:, 0]
    dy = pts[:, 3] - pts[:, 1]
    angles = np.abs(np.degrees(np.arctan2(dy, dx)))

    mask = (
        (angles <= angle_tol_deg)
        | (np.abs(angles - 90.0) <= angle_tol_deg)
        | (angles >= 180.0 - angle_tol_deg)
    )
    pts = pts[mask]
    if pts.size == 0:
        return np.zeros((2, 0, 2), dtype=np.float32)

    h, w = gray_img.shape[:2]
    pts[:, [0, 2]] = (pts[:, [0, 2]] / float(w)) * 2.0 - 1.0
    pts[:, [1, 3]] = (pts[:, [1, 3]] / float(h)) * 2.0 - 1.0

    segs = pts.reshape(-1, 2, 2)
    return np.stack([segs[:, 0], segs[:, 1]], axis=0).astype(np.float32)


def filter_lines_by_mask(
    lines_normalized: np.ndarray,
    gray_image: np.ndarray,
    border_pixels: int = 5,
    mask_thresh: int = 5,
    erosion_kernel_size: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Filter out line segments whose endpoints fall outside the valid eroded document mask.
    """
    h, w = gray_image.shape[:2]
    if lines_normalized.shape[1] == 0:
        return lines_normalized, np.zeros((h, w), dtype=np.uint8)

    initial_mask = np.zeros_like(gray_image)
    p = border_pixels
    if h > 2 * p and w > 2 * p:
        initial_mask[p : h - p, p : w - p] = 255
    else:
        initial_mask[:, :] = 255

    _, content_mask = cv2.threshold(gray_image, mask_thresh, 255, cv2.THRESH_BINARY)
    initial_mask = cv2.bitwise_and(content_mask, initial_mask)

    contours, _ = cv2.findContours(initial_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_mask = np.zeros_like(gray_image)
    if contours:
        cv2.drawContours(filled_mask, contours, -1, 255, -1)

    if erosion_kernel_size > 0 and contours:
        kernel = np.ones((erosion_kernel_size, erosion_kernel_size), np.uint8)
        final_mask = cv2.erode(filled_mask, kernel, iterations=1)
    else:
        final_mask = filled_mask

    scale = np.array([w, h], dtype=np.float32) / 2.0
    pixel_coords = ((lines_normalized + 1.0) * scale).astype(np.int32)
    starts = np.clip(pixel_coords[0], 0, [w - 1, h - 1])
    ends = np.clip(pixel_coords[1], 0, [w - 1, h - 1])

    keep_indices = (final_mask[starts[:, 1], starts[:, 0]] != 0) & (
        final_mask[ends[:, 1], ends[:, 0]] != 0
    )
    return lines_normalized[:, keep_indices, :], final_mask


def compute_line_entropy(p0: torch.Tensor, p1: torch.Tensor) -> float:
    """
    Axis-Aligned Line Entropy H_align (Paper Eq. 6):
    length-weighted average acute angular deviation (in degrees) from the nearest cardinal axis.
    """
    if p0.shape[0] == 0:
        return 0.0
    if p0.device != p1.device:
        p1 = p1.to(p0.device)

    d = p1 - p0
    lengths = torch.linalg.norm(d, dim=1)
    total_length = torch.sum(lengths)
    if total_length.item() == 0.0:
        return 0.0

    angles = torch.rad2deg(torch.arctan2(d[:, 1], d[:, 0])) % 180.0
    dev = torch.minimum(angles % 90.0, 90.0 - (angles % 90.0))
    return float((torch.sum(dev * lengths) / total_length).item())


def extract_reference_lines(
    warped_tensor: torch.Tensor,
    current_points: torch.Tensor,
    img_hw: Tuple[int, int],
    padding_mode: str = "zeros",
    target_pixels: float = 1e6,
    scale: float = 0.3,
    angle_tol_deg: float = 5.0,
) -> Tuple[torch.Tensor, float]:
    """
    Render coarse-rectified image O_1 at `target_pixels` resolution, detect nearly axis-aligned
    reference lines, filter by eroded document mask, and compute initial line entropy.
    """
    h, w = img_hw
    aspect_ratio = float(w) / float(max(h, 1))
    new_h = max(32, int(np.sqrt(target_pixels / max(aspect_ratio, 1e-6))))
    new_w = max(32, int(new_h * aspect_ratio))

    detect_img = bilinear_unwarping(
        warped_img=warped_tensor,
        point_positions=current_points,
        img_size=(new_w, new_h),
        padding_mode=padding_mode,
    )
    detect_rgb = detect_img[0].mul(255).byte().permute(1, 2, 0).cpu().numpy()
    detect_gray = cv2.cvtColor(detect_rgb, cv2.COLOR_RGB2GRAY)

    line_points = detect_axis_aligned_lines(detect_gray, scale=scale, angle_tol_deg=angle_tol_deg)
    line_points, _ = filter_lines_by_mask(
        line_points,
        detect_gray,
        border_pixels=5,
        mask_thresh=5,
        erosion_kernel_size=15,
    )
    line_tensor = torch.from_numpy(line_points).to(current_points.device)
    init_entropy = compute_line_entropy(line_tensor[0], line_tensor[1]) if line_tensor.shape[1] > 0 else 0.0
    return line_tensor, init_entropy

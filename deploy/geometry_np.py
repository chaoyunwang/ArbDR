"""
Pure NumPy + OpenCV (+ optional SciPy) geometric and stopping-criterion primitives
for zero-PyTorch CPU deployment of ArbDR.

Matches `arbdr/geometry.py` and `arbdr/stopping.py` numerically (`align_corners=True`).
"""

from typing import Tuple

import cv2
import numpy as np

try:
    from scipy.linalg import solve as _scipy_solve
    from scipy.spatial.distance import cdist as _scipy_cdist
except ImportError:
    _scipy_solve = None
    _scipy_cdist = None

IMG_SIZE: Tuple[int, int] = (488, 712)  # (width, height)
GRID_SIZE: Tuple[int, int] = (45, 31)   # (grid_h, grid_w)


def _pairwise_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Euclidean pairwise distance matrix (M, N) in float64."""
    if _scipy_cdist is not None:
        return _scipy_cdist(a, b, metric="euclidean")
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def make_base_grid_np(grid_size: Tuple[int, int] = GRID_SIZE) -> np.ndarray:
    """
    Canonical [-1, 1]^2 control grid of shape (gh, gw, 2) float32.
    Channel 0 stores x in [-1, 1], channel 1 stores y in [-1, 1].
    """
    gh, gw = grid_size
    xs = np.linspace(-1.0, 1.0, gw, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, gh, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
    return np.stack([grid_x, grid_y], axis=-1).astype(np.float32)


def upsample_grid_align_corners(grid_hw2: np.ndarray, out_wh: Tuple[int, int]) -> np.ndarray:
    """
    Exact float32 separable bilinear upsampling of `(gh, gw, 2)` -> `(out_h, out_w, 2)`,
    matching PyTorch `F.interpolate(..., mode='bilinear', align_corners=True)` without
    OpenCV `cv2.remap` 5-bit fixed-point quantization.
    """
    gh, gw = grid_hw2.shape[:2]
    out_w, out_h = out_wh
    src = np.ascontiguousarray(grid_hw2, dtype=np.float32)

    xs = np.linspace(0.0, float(gw - 1), out_w, dtype=np.float32)
    x0 = np.floor(xs).astype(np.int32)
    x1 = np.minimum(x0 + 1, gw - 1)
    wx = (xs - x0)[None, :, None]
    h_interp = src[:, x0, :] * (1.0 - wx) + src[:, x1, :] * wx

    ys = np.linspace(0.0, float(gh - 1), out_h, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    y1 = np.minimum(y0 + 1, gh - 1)
    wy = (ys - y0)[:, None, None]
    return np.ascontiguousarray(h_interp[y0, :, :] * (1.0 - wy) + h_interp[y1, :, :] * wy, dtype=np.float32)


def _remap_norm_grid(
    src: np.ndarray,
    norm_grid_hw2: np.ndarray,
    border_mode: int = cv2.BORDER_CONSTANT,
) -> np.ndarray:
    """Sample `src` at normalized [-1, 1] coordinates (align_corners=True) via cv2.remap."""
    in_h, in_w = src.shape[:2]
    scale_x = np.float32(0.5 * max(in_w - 1, 1))
    scale_y = np.float32(0.5 * max(in_h - 1, 1))
    map_x = np.ascontiguousarray((norm_grid_hw2[..., 0] + 1.0) * scale_x, dtype=np.float32)
    map_y = np.ascontiguousarray((norm_grid_hw2[..., 1] + 1.0) * scale_y, dtype=np.float32)
    return cv2.remap(
        src,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=border_mode,
        borderValue=0,
    )


def bilinear_unwarping_cv2(
    img: np.ndarray,
    grid_hw2: np.ndarray,
    out_wh: Tuple[int, int],
    border_mode: int = cv2.BORDER_CONSTANT,
) -> np.ndarray:
    """
    Fast OpenCV equivalent of `bilinear_unwarping(img, grid, out_wh)` on `(H, W, C)` uint8/float32.
    """
    dense_grid = upsample_grid_align_corners(grid_hw2, out_wh)
    return _remap_norm_grid(img, dense_grid, border_mode=border_mode)


def _build_canonical_src_dst_np(grid_hw2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    H, W = grid_hw2.shape[:2]
    src = grid_hw2.reshape(-1, 2).astype(np.float64)
    xs = np.linspace(-1.0, 1.0, W, dtype=np.float64)
    ys = np.linspace(-1.0, 1.0, H, dtype=np.float64)
    dst_y, dst_x = np.meshgrid(ys, xs, indexing="ij")
    dst = np.stack([dst_x, dst_y], axis=-1).reshape(-1, 2)
    return src, dst


def rec_affine_from_grid_np(
    grid_hw2: np.ndarray,
    margin: float = 0.03,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Exact NumPy port of `rec_affine_from_grid`: returns inverse affine matrix `(2, 3)` float32.
    """
    src, dst = _build_canonical_src_dst_np(grid_hw2)
    mask = ((src >= -1.0) & (src <= 1.0)).all(axis=1).astype(np.float64)
    if mask.sum() < 3.0:
        mask = np.ones_like(mask)

    N = src.shape[0]
    X = np.concatenate([src, np.ones((N, 1), dtype=np.float64)], axis=1)  # (N, 3)
    Xw = X * mask[:, None]
    XtWX = Xw.T @ X
    XtWY = Xw.T @ dst
    A = np.linalg.solve(XtWX + eps * np.eye(3, dtype=np.float64), XtWY).T  # (2, 3)

    A3 = np.vstack([A, [0.0, 0.0, 1.0]])
    src_h = X.T  # (3, N)
    proj = (A3 @ src_h).T
    normed = proj[:, :2] / (proj[:, 2:3] + eps)

    min_xy = normed.min(axis=0)
    max_xy = normed.max(axis=0)
    scale = 2.0 / (max_xy - min_xy + eps)
    trans = -scale * min_xy - 1.0

    S = np.array(
        [
            [scale[0] * (1.0 - 2.0 * margin), 0.0, trans[0]],
            [0.0, scale[1] * (1.0 - 2.0 * margin), trans[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    A_final = S @ A3
    return np.linalg.inv(A_final)[:2, :].astype(np.float32)


def affine_warp_cv2(
    img: np.ndarray,
    H_inv: np.ndarray,
    out_wh: Tuple[int, int],
    border_mode: int = cv2.BORDER_CONSTANT,
) -> np.ndarray:
    """Exact OpenCV equivalent of `F.affine_grid(H_inv)` + `F.grid_sample(..., align_corners=True)`."""
    out_w, out_h = out_wh
    xs = np.linspace(-1.0, 1.0, out_w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, out_h, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    H = H_inv.astype(np.float32)
    sx = H[0, 0] * gx + H[0, 1] * gy + H[0, 2]
    sy = H[1, 0] * gx + H[1, 1] * gy + H[1, 2]
    norm_grid = np.stack([sx, sy], axis=-1)
    return _remap_norm_grid(img, norm_grid, border_mode=border_mode)


def convert_grid_to_original_affine_np(grid_hw2: np.ndarray, H_inv: np.ndarray) -> np.ndarray:
    """Exact NumPy port of `convert_grid_to_original_affine`: `D_1 = G_1 * H_inv`."""
    gh, gw = grid_hw2.shape[:2]
    flat = grid_hw2.reshape(-1, 2).astype(np.float32)
    ones = np.ones((flat.shape[0], 1), dtype=np.float32)
    pts = np.concatenate([flat, ones], axis=1)  # (N, 3)
    out = pts @ H_inv.astype(np.float32).T      # (N, 2)
    return out.reshape(gh, gw, 2)


def _reflect101_index(idx: np.ndarray, size: int) -> np.ndarray:
    """Reflect coordinates into `[0, size - 1]` matching `padding_mode='reflection'` (`align_corners=True`)."""
    if size <= 1:
        return np.zeros_like(idx, dtype=np.int32)
    period = 2 * (size - 1)
    mod = np.mod(idx, period)
    return np.where(mod >= size, period - mod, mod).astype(np.int32)


def compose_grids_np(cumulative_hw2: np.ndarray, local_hw2: np.ndarray) -> np.ndarray:
    """
    Exact float32 NumPy equivalent of `compose_grids(cumulative, local, padding_mode='reflection')`
    without OpenCV `cv2.remap` fixed-point quantization.
    """
    gh, gw = cumulative_hw2.shape[:2]
    src = np.ascontiguousarray(cumulative_hw2, dtype=np.float32)
    px = (local_hw2[..., 0] + 1.0) * np.float32(0.5 * max(gw - 1, 1))
    py = (local_hw2[..., 1] + 1.0) * np.float32(0.5 * max(gh - 1, 1))

    x0_raw = np.floor(px).astype(np.int32)
    y0_raw = np.floor(py).astype(np.int32)
    wx = (px - x0_raw)[..., None]
    wy = (py - y0_raw)[..., None]

    x0 = _reflect101_index(x0_raw, gw)
    x1 = _reflect101_index(x0_raw + 1, gw)
    y0 = _reflect101_index(y0_raw, gh)
    y1 = _reflect101_index(y0_raw + 1, gh)

    out = (
        src[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + src[y0, x1] * wx * (1.0 - wy)
        + src[y1, x0] * (1.0 - wx) * wy
        + src[y1, x1] * wx * wy
    )
    return np.ascontiguousarray(out, dtype=np.float32)


def interpolate_sparse_points_np(
    sparse_coords_hw2: np.ndarray,
    sparse_values_hw2: np.ndarray,
    query_pts_m2: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Linear-kernel RBF interpolation `(N, 2) -> (N, 2)` evaluated at `(M, 2)`."""
    coords = sparse_coords_hw2.reshape(-1, 2).astype(np.float64)
    values = sparse_values_hw2.reshape(-1, 2).astype(np.float64)
    query = query_pts_m2.reshape(-1, 2).astype(np.float64)

    N = coords.shape[0]
    K = _pairwise_dist(coords, coords)
    if eps > 0.0:
        K.flat[:: N + 1] += eps
    if _scipy_solve is not None:
        try:
            weights = _scipy_solve(K, values, assume_a="sym", overwrite_a=True, check_finite=False)
        except Exception:
            K = _pairwise_dist(coords, coords)
            K.flat[:: N + 1] += max(eps, 1e-5)
            weights = np.linalg.solve(K, values)
    else:
        try:
            weights = np.linalg.solve(K, values)
        except np.linalg.LinAlgError:
            K.flat[:: N + 1] += max(eps, 1e-5)
            weights = np.linalg.solve(K, values)

    K_q = _pairwise_dist(query, coords)
    return (K_q @ weights).astype(np.float32)


def detect_axis_aligned_lines_np(
    gray_img: np.ndarray,
    scale: float = 0.3,
    angle_tol_deg: float = 5.0,
) -> np.ndarray:
    """Detect nearly horizontal/vertical LSD segments normalized to [-1, 1], shape `(2, N, 2)`."""
    raw = cv2.createLineSegmentDetector(scale=scale).detect(gray_img)[0]
    if raw is None or len(raw) == 0:
        return np.zeros((2, 0, 2), dtype=np.float32)

    pts = np.asarray(raw, dtype=np.float32).reshape(-1, 4)
    angles = np.abs(np.degrees(np.arctan2(pts[:, 3] - pts[:, 1], pts[:, 2] - pts[:, 0])))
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


def filter_lines_by_mask_np(
    lines_norm: np.ndarray,
    gray_img: np.ndarray,
    border_pixels: int = 5,
    mask_thresh: int = 5,
    erosion_kernel_size: int = 15,
) -> np.ndarray:
    h, w = gray_img.shape[:2]
    if lines_norm.shape[1] == 0:
        return lines_norm

    initial_mask = np.zeros_like(gray_img)
    p = border_pixels
    if h > 2 * p and w > 2 * p:
        initial_mask[p : h - p, p : w - p] = 255
    else:
        initial_mask[:, :] = 255

    _, content_mask = cv2.threshold(gray_img, mask_thresh, 255, cv2.THRESH_BINARY)
    initial_mask = cv2.bitwise_and(content_mask, initial_mask)

    contours, _ = cv2.findContours(initial_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_mask = np.zeros_like(gray_img)
    if contours:
        cv2.drawContours(filled_mask, contours, -1, 255, -1)

    if erosion_kernel_size > 0 and contours:
        kernel = np.ones((erosion_kernel_size, erosion_kernel_size), np.uint8)
        final_mask = cv2.erode(filled_mask, kernel, iterations=1)
    else:
        final_mask = filled_mask

    scale = np.array([w, h], dtype=np.float32) / 2.0
    px = ((lines_norm + 1.0) * scale).astype(np.int32)
    starts = np.clip(px[0], 0, [w - 1, h - 1])
    ends = np.clip(px[1], 0, [w - 1, h - 1])
    keep = (final_mask[starts[:, 1], starts[:, 0]] != 0) & (final_mask[ends[:, 1], ends[:, 0]] != 0)
    return lines_norm[:, keep, :]


def compute_line_entropy_np(p0: np.ndarray, p1: np.ndarray) -> float:
    """Axis-Aligned Line Entropy H_align (Paper Eq. 6)."""
    if p0.shape[0] == 0:
        return 0.0
    d = p1.astype(np.float64) - p0.astype(np.float64)
    lengths = np.linalg.norm(d, axis=1)
    total_len = float(np.sum(lengths))
    if total_len == 0.0:
        return 0.0
    angles = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180.0
    dev = np.minimum(angles % 90.0, 90.0 - (angles % 90.0))
    return float(np.sum(dev * lengths) / total_len)


def extract_reference_lines_cv2(
    img_rgb_or_bgr_f32: np.ndarray,
    grid_hw2: np.ndarray,
    target_pixels: float = 1e6,
    scale: float = 0.3,
    angle_tol_deg: float = 5.0,
    is_rgb: bool = True,
) -> Tuple[np.ndarray, float]:
    h, w = img_rgb_or_bgr_f32.shape[:2]
    aspect = float(w) / float(max(h, 1))
    new_h = max(32, int(np.sqrt(target_pixels / max(aspect, 1e-6))))
    new_w = max(32, int(new_h * aspect))

    detect_img = bilinear_unwarping_cv2(img_rgb_or_bgr_f32, grid_hw2, (new_w, new_h))
    if detect_img.dtype != np.uint8:
        detect_u8 = np.clip(detect_img, 0.0, 1.0).__mul__(255.0).astype(np.uint8)
    else:
        detect_u8 = detect_img
    detect_gray = cv2.cvtColor(detect_u8, cv2.COLOR_RGB2GRAY if is_rgb else cv2.COLOR_BGR2GRAY)
    lines = detect_axis_aligned_lines_np(detect_gray, scale=scale, angle_tol_deg=angle_tol_deg)
    lines = filter_lines_by_mask_np(lines, detect_gray)
    init_entropy = compute_line_entropy_np(lines[0], lines[1]) if lines.shape[1] > 0 else 0.0
    return lines, init_entropy

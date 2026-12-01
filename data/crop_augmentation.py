"""
Incomplete-boundary sample generation and background composition (Supplementary Material Sec. I).

Implements the 4-step pipeline:
1. Dense backward map generation from sparse control grid.
2. Backward map inversion to forward UV map via bilinear scatter.
3. Random cropping & UV normalization over valid foreground region.
4. Forward UV map inversion back to sparse backward control grid G_2.
Also provides random affine/shear warping, polygon masking, and indoor background compositing.
"""

import os
import random
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.path import Path
from scipy.interpolate import NearestNDInterpolator
from shapely.errors import GEOSException
from shapely.geometry import Polygon, box

from arbdr.model import GRID_SIZE, IMG_SIZE


def imread_unicode(path: str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """Read an image safely even when the file path contains non-ASCII/Unicode characters."""
    img = cv2.imread(path, flags)
    if img is not None:
        return img
    if not os.path.isfile(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def random_rotation_matrix(max_angle_deg: float = 20.0) -> np.ndarray:
    theta = np.deg2rad(np.random.uniform(-max_angle_deg, max_angle_deg))
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0]], dtype=np.float32)


def crop_image_with_affine_and_margin(
    img: np.ndarray,
    grid2D: np.ndarray,
    target_h: int = IMG_SIZE[1],
    target_w: int = IMG_SIZE[0],
    margin_up: float = 0.06,
    padding_model: str = "replicate",
    max_angle_deg: float = 10.0,
    max_shear_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply random rotation + shear + margin scaling to an image and its 2D control grid.
    Input `grid2D` has shape (2, Gh, Gw) in pixel coordinates of `img`.
    Returns `(warped_img, grid2d_norm_hw2, final_affine_3x3)`.
    """
    h_orig, w_orig = img.shape[:2]
    grid2D_hw2 = grid2D.transpose(1, 2, 0)
    grid2D_norm = (grid2D_hw2.astype(np.float32) / np.array([w_orig - 1, h_orig - 1])) * 2.0 - 1.0
    grid2D_flat = grid2D_norm.reshape(-1, 2)

    affine_matrix = random_rotation_matrix(max_angle_deg=max_angle_deg)
    shear_x = np.tan(np.random.uniform(-max_shear_deg, max_shear_deg) * np.pi / 180.0)
    shear_y = np.tan(np.random.uniform(-max_shear_deg, max_shear_deg) * np.pi / 180.0)
    M_shear = np.array([[1.0, shear_x, 0.0], [shear_y, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    affine_matrix = affine_matrix @ M_shear

    rotated = cv2.transform(grid2D_flat[None, :, :], affine_matrix)
    dst_boundary = rotated[0].reshape(grid2D_norm.shape)

    min_xy = np.min(dst_boundary, axis=(0, 1))
    max_xy = np.max(dst_boundary, axis=(0, 1))
    scale = 2.0 / (max_xy - min_xy + 1e-10)

    margin1 = np.random.uniform(0.0, margin_up)
    ratio = np.random.uniform(0.5, 1.5)
    margin2 = float(np.clip(margin1 * ratio, 0.0, margin_up))
    trans = -scale * min_xy - 1.0

    scale_mat = np.array(
        [
            [scale[0] * (1.0 - 2.0 * margin1), 0.0, trans[0]],
            [0.0, scale[1] * (1.0 - 2.0 * margin2), trans[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    final_affine_matrix = scale_mat @ np.vstack([affine_matrix, [0.0, 0.0, 1.0]])

    T = np.array([[2.0 / (w_orig - 1), 0.0, -1.0], [0.0, 2.0 / (h_orig - 1), -1.0], [0.0, 0.0, 1.0]])
    T_inv = np.array(
        [[(target_w - 1) / 2.0, 0.0, (target_w - 1) / 2.0], [0.0, (target_h - 1) / 2.0, (target_h - 1) / 2.0], [0.0, 0.0, 1.0]]
    )
    H_pixel = T_inv @ final_affine_matrix @ T

    if padding_model == "zeros":
        warped_img = cv2.warpAffine(
            img, H_pixel[:2], (target_w, target_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
        )
    else:
        warped_img = cv2.warpAffine(
            img, H_pixel[:2], (target_w, target_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    p_proj_final = np.dot(np.hstack([grid2D_flat, np.ones((grid2D_flat.shape[0], 1))]), final_affine_matrix.T)
    p_proj_norm_final = p_proj_final[:, :2].reshape(grid2D_hw2.shape).astype(np.float32)
    return warped_img, p_proj_norm_final, final_affine_matrix


def crop_image_with_affine_and_margin_mask(
    img: np.ndarray,
    grid2D_norm: np.ndarray,
    target_h: int = IMG_SIZE[1],
    target_w: int = IMG_SIZE[0],
    margin_up: float = 0.06,
    max_angle_deg: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Canonical affine alignment + small random perturbation (used for C-Net/F-Net training).
    `grid2D_norm` has shape (Gh, Gw, 2) in normalized [-1, 1] coordinates.
    """
    h_orig, w_orig = img.shape[:2]
    corners_grid2d = np.vstack(
        [grid2D_norm[0, 0], grid2D_norm[-1, 0], grid2D_norm[-1, -1], grid2D_norm[0, -1]]
    ).astype(np.float32)
    dst_points_uniform = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]], dtype=np.float32)

    affine_mat, _ = cv2.estimateAffine2D(
        corners_grid2d, dst_points_uniform, method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    if affine_mat is None:
        affine_mat = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    rot_mat = random_rotation_matrix(max_angle_deg=max_angle_deg)
    affine_matrix = (np.vstack([rot_mat, [0.0, 0.0, 1.0]]) @ np.vstack([affine_mat, [0.0, 0.0, 1.0]]))[:2, :]

    grid2D_flat = grid2D_norm.reshape(-1, 2)
    rotated = cv2.transform(grid2D_flat[None, :, :], affine_matrix)
    dst_boundary = rotated[0].reshape(grid2D_norm.shape)

    min_xy = np.min(dst_boundary, axis=(0, 1))
    max_xy = np.max(dst_boundary, axis=(0, 1))
    scale = 2.0 / (max_xy - min_xy + 1e-10)

    margin1 = np.random.uniform(0.0, margin_up)
    margin2 = float(np.clip(margin1 * np.random.uniform(0.5, 1.5), 0.0, margin_up))
    trans = -scale * min_xy - 1.0

    scale_mat = np.array(
        [
            [scale[0] * (1.0 - 2.0 * margin1), 0.0, trans[0]],
            [0.0, scale[1] * (1.0 - 2.0 * margin2), trans[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    final_affine_matrix = scale_mat @ np.vstack([affine_matrix, [0.0, 0.0, 1.0]])

    T = np.array([[2.0 / (w_orig - 1), 0.0, -1.0], [0.0, 2.0 / (h_orig - 1), -1.0], [0.0, 0.0, 1.0]])
    T_inv = np.array(
        [[(target_w - 1) / 2.0, 0.0, (target_w - 1) / 2.0], [0.0, (target_h - 1) / 2.0, (target_h - 1) / 2.0], [0.0, 0.0, 1.0]]
    )
    H_pixel = T_inv @ final_affine_matrix @ T

    warped_img = cv2.warpAffine(
        img, H_pixel[:2], (target_w, target_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )
    p_proj_final = np.dot(np.hstack([grid2D_flat, np.ones((grid2D_flat.shape[0], 1))]), final_affine_matrix.T)
    p_proj_norm_final = p_proj_final[:, :2].reshape(grid2D_norm.shape).astype(np.float32)
    return warped_img, p_proj_norm_final, final_affine_matrix


def backward_map_to_forward_map(bm: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Invert dense backward map `bm` (1, 2, H, W) into forward UV map `fm` (H, W, 2) and invalid mask."""
    _, _, H, W = bm.shape
    grid = bm[0].permute(1, 2, 0)
    x_src = ((grid[..., 0] + 1.0) * (W - 1) / 2.0).flatten()
    y_src = ((grid[..., 1] + 1.0) * (H - 1) / 2.0).flatten()

    v_grid, u_grid = torch.meshgrid(
        torch.linspace(0.0, 1.0, H),
        torch.linspace(0.0, 1.0, W),
        indexing="ij",
    )
    uv_flat = torch.stack((u_grid, v_grid), dim=-1).view(-1, 2)

    x0 = x_src.floor().clamp(0, W - 2).long()
    y0 = y_src.floor().clamp(0, H - 2).long()
    x1, y1 = x0 + 1, y0 + 1
    dx = x_src - x0.float()
    dy = y_src - y0.float()

    w00 = (1.0 - dx) * (1.0 - dy)
    w10 = dx * (1.0 - dy)
    w01 = (1.0 - dx) * dy
    w11 = dx * dy

    idx = torch.stack([y0 * W + x0, y0 * W + x1, y1 * W + x0, y1 * W + x1], dim=0).reshape(-1)
    w_all = torch.cat([w00, w10, w01, w11], dim=0)
    uv_all = uv_flat.repeat(4, 1)

    uv_accum = torch.zeros((H * W, 2))
    weight = torch.zeros(H * W)
    uv_accum.scatter_add_(0, idx.unsqueeze(1).expand(-1, 2), uv_all * w_all.unsqueeze(1))
    weight.scatter_add_(0, idx, w_all)

    mask = weight < 1e-6
    weight.masked_fill_(mask, 1.0)
    fm = (uv_accum / weight.unsqueeze(1)).view(H, W, 2).cpu().numpy()
    return fm, mask.view(H, W).cpu().numpy()


def normalize_fm(fm: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    masked = np.where(mask[..., None], np.nan, fm)
    mins = np.nanmin(masked, axis=(0, 1))
    maxs = np.nanmax(masked, axis=(0, 1))
    ranges = np.where((maxs - mins) != 0, maxs - mins, 1.0)
    return (fm - mins) / ranges, mins, ranges


def uv_to_backward_map(
    fm: np.ndarray,
    mask: Optional[np.ndarray],
    height: int,
    width: int,
    min_x: int,
    min_y: int,
    grid_size: Tuple[int, int] = GRID_SIZE,
) -> np.ndarray:
    H, W, _ = fm.shape
    vals_xy = np.indices((H, W))[::-1].transpose(1, 2, 0).reshape(-1, 2)
    pts_uv = (fm[..., :2] * [width - 1, height - 1]).reshape(-1, 2)

    if mask is not None:
        valid = ~mask.ravel()
        if np.any(valid):
            pts_uv = pts_uv[valid]
            vals_xy = vals_xy[valid]

    gh, gw = grid_size
    nn = NearestNDInterpolator(pts_uv, vals_xy)
    grid_v, grid_u = np.mgrid[1 : height - 1 : gh * 1j, 1 : width - 1 : gw * 1j]
    inv = nn(grid_u, grid_v).reshape(gh, gw, 2)
    bm = (inv[..., :2] - np.array([min_x, min_y])) / np.array([width - 1, height - 1]) * 2.0 - 1.0
    return bm.astype(np.float32)


def find_crop_by_iou(
    image_size: Tuple[int, int],
    poly_pts: np.ndarray,
    iou_thresh: float = 0.1,
    max_trials: int = 100,
) -> Tuple[Tuple[int, int, int, int], float]:
    H, W = image_size
    default_bbox = (0, 0, W, H)
    default_iou = 1.0
    if H <= 200 or W <= 200:
        return default_bbox, default_iou

    try:
        poly = Polygon(poly_pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_valid or poly.is_empty:
            return default_bbox, default_iou

        for _ in range(max_trials):
            w = random.randint(200, W)
            h = random.randint(200, H)
            x1 = random.randint(0, W - w)
            y1 = random.randint(0, H - h)
            x2, y2 = x1 + w, y1 + h

            rect = box(x1, y1, x2, y2)
            try:
                inter = rect.intersection(poly).area
                union = rect.union(poly).area
            except GEOSException:
                return default_bbox, default_iou

            iou = inter / union if union > 0 else 0.0
            if iou >= iou_thresh:
                return (x1, y1, x2, y2), iou
    except Exception:
        return default_bbox, default_iou
    return default_bbox, default_iou


def pipeline_crop_flow(
    img_rgb: np.ndarray,
    grid2d_norm: np.ndarray,
    w: int = IMG_SIZE[0],
    h: int = IMG_SIZE[1],
    iou: float = 0.1,
    grid_size: Tuple[int, int] = GRID_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate an incomplete-boundary training sample and its recomputed sparse control grid.
    """
    pts = (grid2d_norm + 1.0) * 0.5 * np.array([w, h])
    top = pts[0, :, :]
    right = pts[1:-1, -1, :]
    bottom = pts[-1, ::-1, :]
    left = pts[-2:0:-1, 0, :]
    ring = np.concatenate([top, right, bottom, left], axis=0)
    (x1, y1, x2, y2), _ = find_crop_by_iou(image_size=(h, w), poly_pts=ring, iou_thresh=iou, max_trials=100)

    grid2d_t = torch.from_numpy(grid2d_norm).float().unsqueeze(0).permute(0, 3, 1, 2)
    bm_all_img = F.interpolate(grid2d_t, size=(h, w), mode="bilinear", align_corners=True)
    fm, mask = backward_map_to_forward_map(bm_all_img)

    fm_region = fm[y1:y2, x1:x2, :]
    mask_region = mask[y1:y2, x1:x2]
    if np.all(mask_region):
        # Fallback to uncropped if region contains no valid UV points
        cropped_img = cv2.resize(img_rgb, (w, h))
        bm_resized = F.interpolate(grid2d_t, size=grid_size, mode="bilinear", align_corners=True)[0]
        return cropped_img, bm_resized.permute(1, 2, 0).numpy()

    _, mins, ranges = normalize_fm(fm_region, mask_region)
    new_fm = (fm - mins) / ranges
    bm_crop_sparse = uv_to_backward_map(new_fm, mask, y2 - y1, x2 - x1, x1, y1, grid_size=grid_size)

    cropped_img = cv2.resize(img_rgb[y1:y2, x1:x2], (w, h))
    return cropped_img, bm_crop_sparse


def generate_quad_bbox(width: int, height: int, internal_poly: np.ndarray):
    xs = internal_poly[:, :, 0]
    ys = internal_poly[:, :, 1]
    xmin = float((xs.min() + 1.0) * 0.5 * width)
    xmax = float((xs.max() + 1.0) * 0.5 * width)
    ymin = float((ys.min() + 1.0) * 0.5 * height)
    ymax = float((ys.max() + 1.0) * 0.5 * height)
    xmin, xmax = max(0.0, min(xmin, width)), max(0.0, min(xmax, width))
    ymin, ymax = max(0.0, min(ymin, height)), max(0.0, min(ymax, height))

    ranges = [
        ((0.0, xmin), (0.0, ymin)),
        ((xmax, float(width)), (0.0, ymin)),
        ((xmax, float(width)), (ymax, float(height))),
        ((0.0, xmin), (ymax, float(height))),
    ]
    return [(random.uniform(*xr), random.uniform(*yr)) for xr, yr in ranges]


def pipeline_with_mask_polygon(img: np.ndarray, internal_poly: np.ndarray) -> np.ndarray:
    width, height = img.shape[1], img.shape[0]
    quad_bbox = generate_quad_bbox(width, height, internal_poly)
    x = np.linspace(0, width, width)
    y = np.linspace(0, height, height)
    X, Y = np.meshgrid(x, y)
    points = np.vstack((X.ravel(), Y.ravel())).T
    inside = Path(quad_bbox).contains_points(points).reshape((height, width))
    return inside


class RegionExtractor:
    """Composite foreground document polygon onto a random indoor background image."""

    def __init__(self, grid2d_rel: np.ndarray, bg_rgb: np.ndarray, step: int = 1) -> None:
        self.grid_rel = grid2d_rel[::step, ::step, :].astype(np.float32)
        self.bg = bg_rgb
        self.grid_abs = None

    def normalize(self, img_shape: Tuple[int, int]) -> None:
        h, w = img_shape
        ga = np.empty_like(self.grid_rel)
        ga[..., 0] = (self.grid_rel[..., 0] + 1.0) * 0.5 * (w - 1)
        ga[..., 1] = (self.grid_rel[..., 1] + 1.0) * 0.5 * (h - 1)
        self.grid_abs = ga

    @staticmethod
    def get_outer_polygon(grid_abs: np.ndarray) -> np.ndarray:
        top = grid_abs[0, :, :]
        right = grid_abs[:, -1, :]
        bottom = grid_abs[-1, ::-1, :]
        left = grid_abs[::-1, 0, :]
        return np.vstack([top, right[1:], bottom[1:], left[1:]]).astype(np.float32)

    @staticmethod
    def extract_region(img: np.ndarray, polygon: np.ndarray):
        h, w = img.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        pts = polygon.reshape(-1, 1, 2).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
        xs, ys = polygon[:, 0], polygon[:, 1]
        x0 = max(0, int(xs.min()))
        x1 = min(w - 1, int(xs.max()))
        y0 = max(0, int(ys.min()))
        y1 = min(h - 1, int(ys.max()))
        return img[y0 : y1 + 1, x0 : x1 + 1], mask[y0 : y1 + 1, x0 : x1 + 1], (x0, y0)

    @staticmethod
    def composite(bg: np.ndarray, region: np.ndarray, mask: np.ndarray, top_left: Tuple[int, int]) -> np.ndarray:
        x0, y0 = top_left
        out = bg.copy()
        h, w = region.shape[:2]
        h_bg, w_bg = bg.shape[:2]
        x1, y1 = min(x0 + w, w_bg), min(y0 + h, h_bg)
        if x1 <= x0 or y1 <= y0:
            return out
        region_crop = region[: y1 - y0, : x1 - x0]
        mask_crop = mask[: y1 - y0, : x1 - x0].astype(bool)
        roi = out[y0:y1, x0:x1]
        roi[mask_crop] = region_crop[mask_crop]
        out[y0:y1, x0:x1] = roi
        return out

    def process(self, img_rgb: np.ndarray) -> np.ndarray:
        self.normalize(img_rgb.shape[:2])
        poly = self.get_outer_polygon(self.grid_abs)
        region, mask, top_left = self.extract_region(img_rgb, poly)
        bg_resized = cv2.resize(self.bg, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_AREA)
        return self.composite(bg_resized, region, mask, top_left)


class ImageList:
    """Background image sampler supporting either `image_list.txt` or recursive directory discovery."""

    def __init__(self, bg_dir: Optional[str] = None, txt_path: Optional[str] = None) -> None:
        self.samples: List[str] = []
        if txt_path and os.path.isfile(txt_path) and bg_dir:
            with open(txt_path, "r", encoding="utf-8") as f:
                self.samples = [os.path.join(bg_dir, line.strip()) for line in f if line.strip()]
        elif bg_dir and os.path.isdir(bg_dir):
            exts = (".jpg", ".jpeg", ".png", ".bmp")
            for root, _, files in os.walk(bg_dir):
                for fn in files:
                    if fn.lower().endswith(exts):
                        self.samples.append(os.path.join(root, fn))

    def __len__(self) -> int:
        return len(self.samples)

    def random_image(self) -> Optional[np.ndarray]:
        if not self.samples:
            return None
        path = self.samples[random.randrange(len(self.samples))]
        img = imread_unicode(path, cv2.IMREAD_COLOR)
        if img is None:
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

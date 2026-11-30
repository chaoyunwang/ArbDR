"""
Geometric transformation, grid composition, and RBF interpolation primitives for ArbDR.
"""

from typing import Tuple, Union

import torch
import torch.nn.functional as F

from arbdr.model import GRID_SIZE


def make_base_grid(
    batch_size: int = 1,
    grid_size: Tuple[int, int] = GRID_SIZE,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Create canonical [-1, 1]^2 control grid of shape (B, 2, grid_h, grid_w).
    Channel 0 stores normalized x in [-1, 1], channel 1 stores normalized y in [-1, 1].
    """
    gh, gw = grid_size
    xs = torch.linspace(-1.0, 1.0, gw, device=device, dtype=dtype)
    ys = torch.linspace(-1.0, 1.0, gh, device=device, dtype=dtype)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="xy")
    base = torch.stack([grid_x, grid_y], dim=-1)  # (gh, gw, 2)
    return base.unsqueeze(0).expand(batch_size, -1, -1, -1).permute(0, 3, 1, 2).contiguous()


def bilinear_unwarping(
    warped_img: torch.Tensor,
    point_positions: torch.Tensor,
    img_size: Tuple[int, int],
    mode: str = "bilinear",
    padding_mode: str = "zeros",
) -> torch.Tensor:
    """
    Warp `warped_img` using sparse 2D control grid `point_positions` (B, 2, Gh, Gw)
    to target size `img_size = (width, height)`.
    """
    upsampled_grid = F.interpolate(
        point_positions,
        size=(img_size[1], img_size[0]),
        mode="bilinear",
        align_corners=True,
    )
    return F.grid_sample(
        warped_img,
        upsampled_grid.permute(0, 2, 3, 1),
        mode=mode,
        padding_mode=padding_mode,
        align_corners=True,
    )


def bilinear_unwarping_with_mask(
    warped_img: torch.Tensor,
    point_positions: torch.Tensor,
    img_size: Tuple[int, int],
    mode: str = "bilinear",
    padding_mode: str = "zeros",
):
    """
    Same as `bilinear_unwarping`, additionally returning a boolean valid-pixel mask (H, W)
    indicating pixels sampled inside [-1, 1]^2 of the source image.
    """
    upsampled_grid = F.interpolate(
        point_positions,
        size=(img_size[1], img_size[0]),
        mode="bilinear",
        align_corners=True,
    )
    unwarped = F.grid_sample(
        warped_img,
        upsampled_grid.permute(0, 2, 3, 1),
        mode=mode,
        padding_mode=padding_mode,
        align_corners=True,
    )
    white = torch.ones_like(warped_img[:, :1, :, :])
    mask = F.grid_sample(
        white,
        upsampled_grid.permute(0, 2, 3, 1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    valid = (mask >= 0.999)[0, 0].cpu().numpy()
    return unwarped, valid


def _build_canonical_src_dst(grid_2d: torch.Tensor):
    B, C, H, W = grid_2d.shape
    assert C == 2, f"Expected (B, 2, H, W) grid, got shape {tuple(grid_2d.shape)}"
    device, dtype = grid_2d.device, grid_2d.dtype
    N = H * W
    src = grid_2d.permute(0, 2, 3, 1).reshape(B, N, 2)
    xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
    ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
    dst_y, dst_x = torch.meshgrid(ys, xs, indexing="ij")
    dst = torch.stack([dst_x, dst_y], dim=-1).reshape(1, N, 2).expand(B, -1, -1)
    return src, dst, B, N, device, dtype


def _normalize_homogeneous_transform(
    A3: torch.Tensor,
    src: torch.Tensor,
    margin: float,
    eps: float,
) -> torch.Tensor:
    B, N, _ = src.shape
    device, dtype = src.device, src.dtype
    ones = torch.ones(B, N, 1, device=device, dtype=dtype)
    src_h = torch.cat([src, ones], dim=2)
    proj = (A3 @ src_h.transpose(1, 2)).transpose(1, 2)
    normed = proj[..., :2] / (proj[..., 2:3] + eps)

    min_xy = normed.amin(dim=1)
    max_xy = normed.amax(dim=1)
    scale = 2.0 / (max_xy - min_xy + eps)
    trans = -scale * min_xy - 1.0

    S = torch.zeros(B, 3, 3, device=device, dtype=dtype)
    S[:, 0, 0] = scale[:, 0] * (1.0 - 2.0 * margin)
    S[:, 1, 1] = scale[:, 1] * (1.0 - 2.0 * margin)
    S[:, 0, 2] = trans[:, 0]
    S[:, 1, 2] = trans[:, 1]
    S[:, 2, 2] = 1.0
    return S @ A3


def rec_affine_from_grid(
    grid_2d: torch.Tensor,
    margin: float = 0.03,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute inverse affine matrices (B, 2, 3) from predicted grids (B, 2, H, W)
    using points inside [-1, 1]^2 and applying canonical normalization (Paper Eqs. 1-3).
    """
    src, dst, B, N, device, dtype = _build_canonical_src_dst(grid_2d)

    mask = ((src >= -1.0) & (src <= 1.0)).all(dim=2).to(dtype)
    # Fallback to all points if fewer than 3 valid points fall inside [-1, 1]^2
    valid_counts = mask.sum(dim=1, keepdim=True)
    mask = torch.where(valid_counts >= 3.0, mask, torch.ones_like(mask))

    ones = torch.ones(B, N, 1, device=device, dtype=dtype)
    X = torch.cat([src, ones], dim=2)
    W_mask = mask.unsqueeze(2)
    X_t = X.transpose(1, 2)
    X_t_W = X_t * W_mask.transpose(1, 2)
    XtWX = X_t_W @ X
    XtWY = X_t_W @ dst

    eye3 = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)
    XtWX_inv = torch.linalg.inv(XtWX + eps * eye3)
    A = (XtWX_inv @ XtWY).transpose(1, 2)  # (B, 2, 3)

    last_row = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 1, 3).expand(B, -1, -1)
    A3 = torch.cat([A, last_row], dim=1)
    A_final = _normalize_homogeneous_transform(A3, src, margin=margin, eps=eps)
    return torch.linalg.inv(A_final)[:, :2, :]


def rec_affine_from_grid_no_mask(
    grid_2d: torch.Tensor,
    margin: float = 0.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute inverse affine matrices (B, 2, 3) using all grid points without boundary masking.
    Used in training for the differentiable affine transformation loss (Eq. 7).
    """
    src, dst, B, N, device, dtype = _build_canonical_src_dst(grid_2d)

    ones = torch.ones(B, N, 1, device=device, dtype=dtype)
    X = torch.cat([src, ones], dim=2)
    X_t = X.transpose(1, 2)
    XtX = X_t @ X
    XtY = X_t @ dst

    eye3 = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)
    A = torch.linalg.solve(XtX + eps * eye3, XtY).transpose(1, 2)

    last_row = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 1, 3).expand(B, -1, -1)
    A3 = torch.cat([A, last_row], dim=1)
    A_final = _normalize_homogeneous_transform(A3, src, margin=margin, eps=eps)
    return torch.linalg.inv(A_final)[:, :2, :]


def rec_similarity_from_grid(
    grid_2d: torch.Tensor,
    margin: float = 0.03,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute inverse similarity matrices (B, 2, 3) (4 DoF: rotation, uniform scale, translation)
    for Table II(a) GT:S ablation.
    """
    src, dst, B, N, device, dtype = _build_canonical_src_dst(grid_2d)
    mask = ((src >= -1.0) & (src <= 1.0)).all(dim=2).to(dtype)
    valid_counts = mask.sum(dim=1, keepdim=True)
    mask = torch.where(valid_counts >= 2.0, mask, torch.ones_like(mask))

    src_x, src_y = src[..., 0], src[..., 1]
    dst_x, dst_y = dst[..., 0], dst[..., 1]

    M = torch.zeros(B, 2 * N, 4, device=device, dtype=dtype)
    M[:, 0::2, 0] = src_x
    M[:, 0::2, 1] = -src_y
    M[:, 0::2, 2] = 1.0
    M[:, 1::2, 0] = src_y
    M[:, 1::2, 1] = src_x
    M[:, 1::2, 3] = 1.0

    Q = torch.stack([dst_x, dst_y], dim=2).reshape(B, 2 * N, 1)
    W_mask = mask.unsqueeze(2).repeat(1, 1, 2).reshape(B, 2 * N, 1)

    M_t = M.transpose(1, 2)
    M_t_W = M_t * W_mask.transpose(1, 2)
    MtWM = M_t_W @ M
    MtWQ = M_t_W @ Q

    eye4 = torch.eye(4, device=device, dtype=dtype).unsqueeze(0)
    params = (torch.linalg.inv(MtWM + eps * eye4) @ MtWQ).squeeze(-1)

    a, b, tx, ty = params[:, 0], params[:, 1], params[:, 2], params[:, 3]
    A = torch.zeros(B, 2, 3, device=device, dtype=dtype)
    A[:, 0, 0] = a
    A[:, 0, 1] = -b
    A[:, 0, 2] = tx
    A[:, 1, 0] = b
    A[:, 1, 1] = a
    A[:, 1, 2] = ty

    last_row = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 1, 3).expand(B, -1, -1)
    A3 = torch.cat([A, last_row], dim=1)
    A_final = _normalize_homogeneous_transform(A3, src, margin=margin, eps=eps)
    return torch.linalg.inv(A_final)[:, :2, :]


def rec_perspective_from_grid(
    grid_2d: torch.Tensor,
    margin: float = 0.03,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute inverse homography matrices (B, 3, 3) (8 DoF perspective transform)
    for Table II(a) GT:P ablation.
    """
    src, dst, B, N, device, dtype = _build_canonical_src_dst(grid_2d)
    mask = ((src >= -1.0) & (src <= 1.0)).all(dim=2).to(dtype)
    valid_counts = mask.sum(dim=1, keepdim=True)
    mask = torch.where(valid_counts >= 4.0, mask, torch.ones_like(mask))

    x, y = src[..., 0], src[..., 1]
    xp, yp = dst[..., 0], dst[..., 1]

    X = torch.zeros(B, 2 * N, 8, device=device, dtype=dtype)
    X[:, 0::2, 0] = x
    X[:, 0::2, 1] = y
    X[:, 0::2, 2] = 1.0
    X[:, 0::2, 6] = -x * xp
    X[:, 0::2, 7] = -y * xp
    X[:, 1::2, 3] = x
    X[:, 1::2, 4] = y
    X[:, 1::2, 5] = 1.0
    X[:, 1::2, 6] = -x * yp
    X[:, 1::2, 7] = -y * yp

    Y = torch.stack([xp, yp], dim=2).reshape(B, 2 * N, 1)
    W_mask = mask.unsqueeze(2).repeat(1, 1, 2).reshape(B, 2 * N, 1)

    X_t = X.transpose(1, 2)
    X_t_W = X_t * W_mask.transpose(1, 2)
    XtWX = X_t_W @ X
    XtWY = X_t_W @ Y

    eye8 = torch.eye(8, device=device, dtype=dtype).unsqueeze(0)
    P = torch.linalg.inv(XtWX + eps * eye8) @ XtWY

    A3 = torch.ones(B, 3, 3, device=device, dtype=dtype)
    A3[:, :2, :] = P[:, :6, 0].reshape(B, 2, 3)
    A3[:, 2, :2] = P[:, 6:, 0].reshape(B, 2)

    A_final = _normalize_homogeneous_transform(A3, src, margin=margin, eps=eps)
    return torch.linalg.inv(A_final)


def apply_perspective_grid_sample(
    shape: Tuple[int, int, int, int],
    H_inv: torch.Tensor,
    device: Union[str, torch.device],
) -> torch.Tensor:
    """
    Generate dense sampling coordinates (1, H, W, 2) from a 3x3 inverse homography matrix.
    """
    _, _, H, W = shape
    xs = torch.linspace(-1.0, 1.0, W, device=device)
    ys = torch.linspace(-1.0, 1.0, H, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(grid_x)
    coords_flat = torch.stack([grid_x, grid_y, ones], dim=-1).view(-1, 3).T.unsqueeze(0)
    proj = H_inv @ coords_flat
    proj = proj / (proj[:, 2:3, :] + 1e-8)
    return proj[:, :2, :].transpose(1, 2).view(1, H, W, 2)


def convert_grid_to_original_affine(grid_2d: torch.Tensor, H_inv: torch.Tensor) -> torch.Tensor:
    """
    Compose C-Net control grid `G_1` with inverse affine matrix `A_inv` (Paper Eq. 4):
    D_1 = G_1 · A_inv.
    """
    B, _, H, W = grid_2d.shape
    flat = grid_2d.view(B, 2, -1)
    ones = torch.ones(B, 1, H * W, device=grid_2d.device, dtype=grid_2d.dtype)
    pts = torch.cat((flat, ones), dim=1)
    out = torch.bmm(H_inv, pts)
    return out.view(B, 2, H, W)


def convert_grid_to_original_perspective(grid_2d: torch.Tensor, H_inv: torch.Tensor) -> torch.Tensor:
    """Compose C-Net control grid with a 3x3 inverse homography matrix."""
    B, _, H, W = grid_2d.shape
    flat = grid_2d.view(B, 2, -1)
    ones = torch.ones(B, 1, H * W, device=grid_2d.device, dtype=grid_2d.dtype)
    pts = torch.cat((flat, ones), dim=1)
    out = torch.bmm(H_inv, pts)
    xy = out[:, :2, :] / (out[:, 2:3, :] + 1e-8)
    return xy.view(B, 2, H, W)


def compose_grids(
    cumulative_grid: torch.Tensor,
    local_grid: torch.Tensor,
    padding_mode: str = "reflection",
) -> torch.Tensor:
    """
    Resample-based grid composition D_{m+1} = D_m ◁ G_{m+1} (Paper Eq. 5).
    """
    return F.grid_sample(
        cumulative_grid,
        local_grid.permute(0, 2, 3, 1),
        align_corners=True,
        mode="bilinear",
        padding_mode=padding_mode,
    )


def interpolate_sparse_points(
    sparse_coords: torch.Tensor,
    sparse_values: torch.Tensor,
    query_coords: torch.Tensor,
    eps: float = 0.0,
) -> torch.Tensor:
    """
    Linear-kernel RBF interpolation from `(sparse_coords -> sparse_values)` evaluated at `query_coords`.

    Supports:
    - `query_coords` of shape `(M, 2)` or `(B, M, 2)` -> returns `(M, 2)` if unbatched else `(B, M, 2)`
    - `query_coords` of shape `(B, 2, H, W)` -> returns `(B, 2, H, W)`
    """
    device = sparse_coords.device
    dtype = sparse_coords.dtype
    B, _, H, W = sparse_coords.shape
    N = H * W

    coords_flat = sparse_coords.permute(0, 2, 3, 1).reshape(B, N, 2)
    values_flat = sparse_values.permute(0, 2, 3, 1).reshape(B, N, 2).to(device=device, dtype=dtype)

    is_grid_query = query_coords.ndim == 4 and query_coords.shape[1] == 2
    is_unbatched_pts = query_coords.ndim == 2

    if is_grid_query:
        _, _, qH, qW = query_coords.shape
        query_flat = query_coords.permute(0, 2, 3, 1).reshape(B, qH * qW, 2).to(device=device, dtype=dtype)
    elif is_unbatched_pts:
        query_flat = query_coords.unsqueeze(0).expand(B, -1, -1).to(device=device, dtype=dtype)
    else:
        query_flat = query_coords.to(device=device, dtype=dtype)

    K = torch.cdist(coords_flat, coords_flat, p=2)
    if eps > 0.0:
        K = K + eps * torch.eye(N, device=device, dtype=dtype).unsqueeze(0)

    try:
        weights = torch.linalg.solve(K, values_flat)
    except RuntimeError:
        reg = max(eps, 1e-5)
        K_reg = K + reg * torch.eye(N, device=device, dtype=dtype).unsqueeze(0)
        weights = torch.linalg.solve(K_reg, values_flat)

    K_q = torch.cdist(query_flat, coords_flat, p=2)
    interp = torch.bmm(K_q, weights)

    if is_grid_query:
        return interp.view(B, qH, qW, 2).permute(0, 3, 1, 2)
    if is_unbatched_pts:
        return interp[0]
    return interp

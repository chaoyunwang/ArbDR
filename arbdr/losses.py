"""
Training loss functions for ArbDR (Paper Sec. III-C, Eqs. 7-9):
- L_2D:     L1 distance between predicted and ground-truth 2D control grids.
- L_SSIM:   1 - SSIM between unwarped prediction and ground-truth flat image.
- L_AL:     Axis-alignment regularization (HV variance + UV position L1 after RBF mapping).
- L_Affine: L1 distance between 2x3 inverse affine matrices (used for L-Net & C-Net).
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import SSIM

from arbdr.geometry import (
    bilinear_unwarping,
    interpolate_sparse_points,
    make_base_grid,
    rec_affine_from_grid_no_mask,
)
from arbdr.model import GRID_SIZE, IMG_SIZE


def grid_l1_loss(pred_grid: torch.Tensor, gt_grid: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(pred_grid, gt_grid)


def compute_hv_variance_loss(query_values: torch.Tensor) -> torch.Tensor:
    """
    Axis-alignment variance penalty across horizontal rows and vertical columns.
    """
    B = query_values.shape[0]
    x_coords = query_values[:, 0, :, :]
    y_coords = query_values[:, 1, :, :]
    row_var = torch.sum(torch.std(y_coords, dim=2)) / float(B)
    col_var = torch.sum(torch.std(x_coords, dim=1)) / float(B)
    return row_var + col_var


def axis_alignment_loss(
    pred_grid: torch.Tensor,
    gt_grid: torch.Tensor,
    base_grid: torch.Tensor,
) -> torch.Tensor:
    """
    Map predicted grid points onto canonical UV space using ground-truth correspondence,
    then penalize deviations from axis-aligned rows/columns and canonical positions.
    """
    query_values = interpolate_sparse_points(gt_grid, base_grid, pred_grid, eps=1e-5)
    loss_pos = F.l1_loss(query_values, base_grid)
    loss_hv = compute_hv_variance_loss(query_values)
    return loss_pos + 0.1 * loss_hv


def affine_matrix_loss(pred_grid: torch.Tensor, gt_grid: torch.Tensor) -> torch.Tensor:
    """L_Affine = ||A_pred - A_gt||_1 (Paper Eq. 7)."""
    A_pred = rec_affine_from_grid_no_mask(pred_grid, margin=0.0)
    A_gt = rec_affine_from_grid_no_mask(gt_grid, margin=0.0)
    return F.l1_loss(A_pred, A_gt)


class ArbDRLoss(nn.Module):
    """
    Composite training objective for L-Net, C-Net, and F-Net (Paper Eqs. 8-9).
    Default weights: alpha=1.0, beta=0.05, gamma=0.2, lam=5.0.
    """

    def __init__(
        self,
        stage: str = "lnet",
        alpha: float = 1.0,
        beta: float = 0.05,
        gamma: float = 0.2,
        lam: float = 5.0,
        img_size: Tuple[int, int] = IMG_SIZE,
        grid_size: Tuple[int, int] = GRID_SIZE,
    ) -> None:
        super().__init__()
        self.stage = stage.lower()
        if self.stage not in {"lnet", "cnet", "fnet"}:
            raise ValueError(f"stage must be lnet, cnet, or fnet; got {stage}")
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.lam = lam
        self.img_size = img_size
        self.grid_size = grid_size
        self.ssim_module = SSIM(win_size=11, win_sigma=1.5, data_range=1.0, size_average=True, channel=3)

    def forward(
        self,
        pred_grid: torch.Tensor,
        gt_grid: torch.Tensor,
        warped_img: torch.Tensor,
        gt_unwarped_img: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B = pred_grid.shape[0]
        base_grid = make_base_grid(
            batch_size=B,
            grid_size=self.grid_size,
            device=pred_grid.device,
            dtype=pred_grid.dtype,
        )

        l_2d = grid_l1_loss(pred_grid, gt_grid)
        unwarped_pred = bilinear_unwarping(warped_img, pred_grid, self.img_size)
        l_ssim = 1.0 - self.ssim_module(unwarped_pred, gt_unwarped_img)
        l_al = axis_alignment_loss(pred_grid, gt_grid, base_grid)

        total = self.alpha * l_2d + self.beta * l_ssim + self.gamma * l_al
        metrics = {
            "l_2d": float(l_2d.detach().item()),
            "l_ssim": float(l_ssim.detach().item()),
            "l_al": float(l_al.detach().item()),
        }

        if self.stage in {"lnet", "cnet"} and self.lam > 0.0:
            l_affine = affine_matrix_loss(pred_grid, gt_grid)
            total = total + self.lam * l_affine
            metrics["l_affine"] = float(l_affine.detach().item())

        metrics["total"] = float(total.detach().item())
        return total, metrics

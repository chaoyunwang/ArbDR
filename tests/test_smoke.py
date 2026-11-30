"""
Fast CPU self-test suite for ArbDR.

Covers:
1. Model instantiation & parameter counts (`total` vs `2D pipeline`) and stage forwards.
2. Inference across ALL paper ablations (`full`, `lnet_only`, `cnet_only`, `no_lnet`, `no_cnet`, `no_fnet`),
   ALL Stage-1 transforms (`affine`, `similarity`, `perspective`, `grid`), and `fixed`/`adaptive` iterations.
3. Training losses (`lnet`, `cnet` with/without L_Affine, `fnet`) backward pass.
4. Incomplete-boundary 4-step crop synthesis & Albumentations 2.x appearance augmentations.

Usage:
    python tests/test_smoke.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from arbdr.geometry import (
    bilinear_unwarping,
    compose_grids,
    convert_grid_to_original_affine,
    make_base_grid,
    rec_affine_from_grid,
)
from arbdr.losses import ArbDRLoss
from arbdr.model import GRID_SIZE, IMG_SIZE, ArbDRNet, count_parameters
from arbdr.stopping import compute_line_entropy
from data.augmentations import BaseDataset
from data.crop_augmentation import pipeline_crop_flow
from deploy.geometry_np import (
    bilinear_unwarping_cv2,
    compose_grids_np,
    compute_line_entropy_np,
    convert_grid_to_original_affine_np,
    rec_affine_from_grid_np,
)
from infer import rectify_image_array


def _make_synthetic_doc_bgr(h: int = 240, w: int = 180) -> np.ndarray:
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    for y in range(30, h - 30, 22):
        img[y : y + 3, 25 : w - 25] = 40
    for x in range(25, w - 25, 45):
        img[25 : h - 25, x : x + 2] = 70
    return img


def test_model_and_params() -> None:
    model = ArbDRNet(num_filter=32, kernel_size=5)
    counts = count_parameters(model)
    assert counts["total_params"] == 23_905_521, f"Unexpected total params: {counts}"
    assert counts["pipeline_2d_params"] == 23_695_785, f"Unexpected 2d params: {counts}"

    x = torch.rand(1, 3, IMG_SIZE[1], IMG_SIZE[0])
    for fn in (model.forward_lnet, model.forward_cnet, model.forward_fnet):
        g = fn(x)
        assert g.shape == (1, 2, GRID_SIZE[0], GRID_SIZE[1]), f"Bad grid shape: {g.shape}"
    print("[PASS] test_model_and_params")


def test_all_inference_modes() -> None:
    model = ArbDRNet(num_filter=32, kernel_size=5).eval()
    img = _make_synthetic_doc_bgr()
    device = torch.device("cpu")

    for ablation in ("full", "lnet_only", "cnet_only", "no_lnet", "no_cnet", "no_fnet"):
        res = rectify_image_array(
            model, img, device=device, ablation=ablation, max_iter=1, return_intermediates=True
        )
        assert res["rectified_bgr"].shape == img.shape
        assert res["grid_2d"].shape == (GRID_SIZE[0], GRID_SIZE[1], 2)

    for transform in ("affine", "similarity", "perspective", "grid"):
        res = rectify_image_array(
            model, img, device=device, transform=transform, max_iter=1, iter_mode="fixed"
        )
        assert res["rectified_bgr"].shape == img.shape

    for mode, mi in (("fixed", 0), ("fixed", 2), ("adaptive", 2)):
        res = rectify_image_array(model, img, device=device, iter_mode=mode, max_iter=mi)
        assert res["rectified_bgr"].shape == img.shape

    print("[PASS] test_all_inference_modes (6 ablations x 4 transforms x stopping modes)")


def test_losses_and_augmentations() -> None:
    B = 2
    warped = torch.rand(B, 3, IMG_SIZE[1], IMG_SIZE[0])
    gt_unwarped = torch.rand(B, 3, IMG_SIZE[1], IMG_SIZE[0])
    gt_grid = make_base_grid(B, GRID_SIZE)
    pred_grid = (gt_grid + 0.02 * torch.randn_like(gt_grid)).detach().requires_grad_(True)

    for stage, lam in (("lnet", 5.0), ("cnet", 5.0), ("cnet", 0.0), ("fnet", 0.0)):
        if pred_grid.grad is not None:
            pred_grid.grad.zero_()
        crit = ArbDRLoss(stage=stage, lam=lam)
        loss, metrics = crit(pred_grid, gt_grid, warped, gt_unwarped)
        loss.backward()
        assert torch.isfinite(loss)
        if stage in {"lnet", "cnet"} and lam > 0:
            assert "l_affine" in metrics
        else:
            assert "l_affine" not in metrics

    ds = BaseDataset(".", appearance_augmentation=("visual", "color", "shadow", "blur", "noise"))
    sample_img = _make_synthetic_doc_bgr(IMG_SIZE[1], IMG_SIZE[0])
    aug = ds.appearance_transform(image=sample_img)["image"]
    assert aug.shape == sample_img.shape

    ys, xs = np.meshgrid(
        np.linspace(20, IMG_SIZE[1] - 20, GRID_SIZE[0]),
        np.linspace(20, IMG_SIZE[0] - 20, GRID_SIZE[1]),
        indexing="ij",
    )
    grid2d = np.stack([xs, ys], axis=-1).astype(np.float32)
    cropped_img, cropped_grid = pipeline_crop_flow(sample_img, grid2d, IMG_SIZE[0], IMG_SIZE[1], iou=0.1, grid_size=GRID_SIZE)
    assert cropped_img.shape == sample_img.shape
    assert cropped_grid.shape == (GRID_SIZE[0], GRID_SIZE[1], 2)

    print("[PASS] test_losses_and_augmentations")


def test_numpy_geometry_parity() -> None:
    torch.manual_seed(0)
    base_pt = make_base_grid(1, GRID_SIZE)
    pred_pt = base_pt + 0.03 * torch.randn_like(base_pt)
    local_pt = base_pt + 0.01 * torch.randn_like(base_pt)
    pred_np = pred_pt[0].permute(1, 2, 0).numpy()
    local_np = local_pt[0].permute(1, 2, 0).numpy()

    H_pt = rec_affine_from_grid(pred_pt, margin=0.03)
    H_np = rec_affine_from_grid_np(pred_np, margin=0.03)
    assert float(np.max(np.abs(H_pt[0].numpy() - H_np))) < 1e-5

    orig_pt = convert_grid_to_original_affine(pred_pt, H_pt)[0].permute(1, 2, 0).numpy()
    orig_np = convert_grid_to_original_affine_np(pred_np, H_np)
    assert float(np.max(np.abs(orig_pt - orig_np))) < 1e-5

    comp_pt = compose_grids(pred_pt, local_pt, padding_mode="reflection")[0].permute(1, 2, 0).numpy()
    comp_np = compose_grids_np(pred_np, local_np)
    assert float(np.max(np.abs(comp_pt - comp_np))) < 1e-5

    img_bgr = _make_synthetic_doc_bgr(240, 180)
    img_rgb_f = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    t_img = torch.from_numpy(img_rgb_f).permute(2, 0, 1).unsqueeze(0)
    out_pt = bilinear_unwarping(t_img, pred_pt, (180, 240))[0].permute(1, 2, 0).numpy()
    out_np = bilinear_unwarping_cv2(img_rgb_f, pred_np, (180, 240))
    mae_255 = float(np.mean(np.abs(out_pt - out_np))) * 255.0
    assert mae_255 < 1.0, f"Unexpected bilinear_unwarping parity MAE: {mae_255}"

    p0 = torch.tensor([[-0.5, -0.5], [0.0, 0.2]])
    p1 = torch.tensor([[0.5, -0.45], [0.02, 0.8]])
    assert abs(compute_line_entropy(p0, p1) - compute_line_entropy_np(p0.numpy(), p1.numpy())) < 1e-5
    print("[PASS] test_numpy_geometry_parity")


def main() -> None:
    test_model_and_params()
    test_all_inference_modes()
    test_losses_and_augmentations()
    test_numpy_geometry_parity()
    print("ALL_SMOKE_TESTS_PASSED")


if __name__ == "__main__":
    main()

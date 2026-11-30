"""
Efficiency benchmark for ArbDR (Paper Sec. IV-B Efficiency Comparison):
Measures both Model FPS (pure GPU forward passes across L-Net, C-Net, and F-Net)
and Total FPS (end-to-end including 4K image I/O, grid interpolation, and PNG saving).
"""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from arbdr.geometry import (
    bilinear_unwarping,
    compose_grids,
    convert_grid_to_original_affine,
    rec_affine_from_grid,
)
from arbdr.model import IMG_SIZE, count_parameters, load_arbdr_model
from infer import IMAGE_EXTS


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def main() -> None:
    root_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="ArbDR 4K Efficiency & FPS Benchmark")
    parser.add_argument("--ckpt", type=str, default=str(root_dir / "checkpoints" / "arbdr.pkl"))
    parser.add_argument("--input", type=str, default="", help="Optional folder of test images; if empty, uses synthetic 4K inputs.")
    parser.add_argument("--output", type=str, default=str(root_dir / "outputs" / "fps_tmp"))
    parser.add_argument("--num_images", type=int, default=50)
    parser.add_argument("--resolution", type=int, nargs=2, default=[4096, 3072], metavar=("W", "H"))
    parser.add_argument("--fnet_iters", type=int, default=1, help="Number of F-Net passes timed per image.")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model = load_arbdr_model(args.ckpt, device=device, strict=True)
    model.eval()
    params = count_parameters(model)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    w_res, h_res = args.resolution

    # Prepare image paths (either real directory or temporary 4K images so disk I/O is honestly timed)
    if args.input:
        img_paths = [p for p in sorted(Path(args.input).iterdir()) if p.suffix.lower() in IMAGE_EXTS][: args.num_images]
    else:
        synth_dir = out_dir / "_synth_inputs"
        synth_dir.mkdir(parents=True, exist_ok=True)
        img_paths = []
        base_img = np.random.randint(0, 255, (h_res, w_res, 3), dtype=np.uint8)
        for i in range(args.num_images):
            p = synth_dir / f"synth_{i:04d}.png"
            if not p.exists():
                cv2.imwrite(str(p), base_img)
            img_paths.append(p)

    # Warmup GPU
    dummy = torch.randn(1, 3, IMG_SIZE[1], IMG_SIZE[0], device=device)
    for _ in range(args.warmup):
        _ = model.forward_lnet(dummy)
        _ = model.forward_cnet(dummy)
        _ = model.forward_fnet(dummy)
    _sync(device)

    model_times = []
    total_times = []

    for idx, p in enumerate(img_paths):
        t_total_0 = time.perf_counter()

        img_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        h_o, w_o = img_rgb.shape[:2]
        warped_low = torch.from_numpy(cv2.resize(img_rgb, IMG_SIZE)).permute(2, 0, 1).unsqueeze(0).to(device, non_blocking=True)
        _sync(device)

        t_m0 = time.perf_counter()
        pts = model.forward_lnet(warped_low)
        H_inv = rec_affine_from_grid(pts, margin=0.03)
        grid_sampled = F.affine_grid(H_inv, size=[1, 3, IMG_SIZE[1], IMG_SIZE[0]], align_corners=True)
        o0 = F.grid_sample(warped_low, grid_sampled, mode="bilinear", padding_mode="zeros", align_corners=True)
        g1 = model.forward_cnet(o0)
        current_points = convert_grid_to_original_affine(g1, H_inv)

        for _ in range(args.fnet_iters):
            unw_low = bilinear_unwarping(warped_low, current_points, IMG_SIZE, padding_mode="zeros")
            local_bm = model.forward_fnet(unw_low)
            current_points = compose_grids(current_points, local_bm, padding_mode="reflection")
        _sync(device)
        t_m1 = time.perf_counter()

        warped_hr = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)
        try:
            unwarped = bilinear_unwarping(warped_hr.to(device, non_blocking=True), current_points, (w_o, h_o), padding_mode="zeros")
        except torch.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            unwarped = bilinear_unwarping(warped_hr, current_points.cpu(), (w_o, h_o), padding_mode="zeros")
        out_rgb = unwarped[0].clamp(0.0, 1.0).mul(255).byte().permute(1, 2, 0).cpu().numpy()
        cv2.imwrite(str(out_dir / f"out_{idx:04d}.png"), cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR))
        t_total_1 = time.perf_counter()

        model_times.append(t_m1 - t_m0)
        total_times.append(t_total_1 - t_total_0)

    avg_model = float(np.mean(model_times))
    avg_total = float(np.mean(total_times))
    print(f"Device              : {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    print(f"Parameters          : {params['total_params'] / 1e6:.2f}M total / {params['pipeline_2d_params'] / 1e6:.2f}M 2D-pipeline")
    print(f"Images benchmarked  : {len(img_paths)} ({w_res}x{h_res})")
    print(f"Avg Model Time      : {avg_model * 1000:.2f} ms -> Model FPS: {1.0 / avg_model:.2f}")
    print(f"Avg End-to-End Time : {avg_total * 1000:.2f} ms -> Total FPS: {1.0 / avg_total:.2f}")


if __name__ == "__main__":
    main()

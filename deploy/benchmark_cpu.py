"""
Side-by-side CPU deployment benchmark comparing:
1. PyTorch CPU (`infer.py`)
2. ONNX Runtime CPU (`deploy/infer_onnx.py`, Adaptive stopping)
3. ONNX Runtime CPU Fast Mode (`deploy/infer_onnx.py --fast_mode`)

Reports average latency (ms), FPS, speedup, and pixel-level parity (MAE / PSNR).
"""

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

DEPLOY_DIR = Path(__file__).resolve().parent
ROOT_DIR = DEPLOY_DIR.parent
for p in (str(ROOT_DIR), str(DEPLOY_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from arbdr.model import load_arbdr_model
from deploy.infer_onnx import ArbDROnnxEngine, _collect_images
from infer import rectify_image_array


def _mae_psnr(a: np.ndarray, b: np.ndarray):
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    mae = float(diff.mean())
    mse = float(np.mean(diff ** 2))
    psnr = 99.0 if mse < 1e-10 else 20.0 * np.log10(255.0 / np.sqrt(mse))
    return mae, float(psnr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch CPU vs. ONNX Runtime CPU.")
    parser.add_argument("--input", type=str, default=str(ROOT_DIR / "assets" / "samples"))
    parser.add_argument("--ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "arbdr.pkl"))
    parser.add_argument("--model_dir", type=str, default=str(DEPLOY_DIR / "models"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=2, help="Timed repeats after 1 warmup pass.")
    args = parser.parse_args()

    items = _collect_images(Path(args.input), recursive=False)
    imgs = [(p.name, cv2.imread(str(p), cv2.IMREAD_COLOR)) for p, _ in items]
    imgs = [(n, im) for n, im in imgs if im is not None]
    if not imgs:
        raise FileNotFoundError(f"No readable images under '{args.input}'")

    torch.set_num_threads(args.threads)
    torch_model = load_arbdr_model(args.ckpt, device="cpu", strict=True).eval()
    onnx_engine = ArbDROnnxEngine(model_dir=args.model_dir, num_threads=args.threads)

    # Warmup
    _ = rectify_image_array(torch_model, imgs[0][1], device=torch.device("cpu"))
    _ = onnx_engine.rectify(imgs[0][1])

    pt_times, ort_times, fast_times = [], [], []
    maes_adapt, psnrs_adapt = [], []
    maes_fast, psnrs_fast = [], []

    for r in range(args.repeats):
        for name, img in imgs:
            t0 = time.perf_counter()
            pt_res = rectify_image_array(torch_model, img, device=torch.device("cpu"))
            pt_ms = (time.perf_counter() - t0) * 1000.0
            pt_times.append(pt_ms)

            t0 = time.perf_counter()
            ort_res = onnx_engine.rectify(img, fast_mode=False)
            ort_ms = (time.perf_counter() - t0) * 1000.0
            ort_times.append(ort_ms)

            t0 = time.perf_counter()
            fast_res = onnx_engine.rectify(img, fast_mode=True)
            fast_ms = (time.perf_counter() - t0) * 1000.0
            fast_times.append(fast_ms)

            if r == 0:
                m_a, p_a = _mae_psnr(pt_res["rectified_bgr"], ort_res["rectified_bgr"])
                m_f, p_f = _mae_psnr(pt_res["rectified_bgr"], fast_res["rectified_bgr"])
                maes_adapt.append(m_a)
                psnrs_adapt.append(p_a)
                maes_fast.append(m_f)
                psnrs_fast.append(p_f)
                print(
                    f"[{name}] {img.shape[1]}x{img.shape[0]} | "
                    f"PyTorch={pt_ms:.1f}ms | ORT-Adapt={ort_ms:.1f}ms (PSNR={p_a:.2f}dB, MAE={m_a:.3f}) | "
                    f"ORT-Fast={fast_ms:.1f}ms (PSNR={p_f:.2f}dB, MAE={m_f:.3f})"
                )

    pt_avg = float(np.mean(pt_times))
    ort_avg = float(np.mean(ort_times))
    fast_avg = float(np.mean(fast_times))
    print("\n=== CPU Benchmark Summary (threads={}) ===".format(args.threads))
    print(f"  PyTorch CPU (FP32)      : {pt_avg:7.1f} ms  ({1000.0/pt_avg:5.2f} img/s)  [1.00x]")
    print(f"  ONNX Runtime (Adaptive) : {ort_avg:7.1f} ms  ({1000.0/ort_avg:5.2f} img/s)  [{pt_avg/ort_avg:.2f}x speedup] | AVG PSNR={np.mean(psnrs_adapt):.2f} dB, AVG MAE={np.mean(maes_adapt):.3f}/255")
    print(f"  ONNX Runtime (Fast 1-it): {fast_avg:7.1f} ms  ({1000.0/fast_avg:5.2f} img/s)  [{pt_avg/fast_avg:.2f}x speedup] | AVG PSNR={np.mean(psnrs_fast):.2f} dB, AVG MAE={np.mean(maes_fast):.3f}/255")


if __name__ == "__main__":
    main()

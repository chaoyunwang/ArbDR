# ArbDR CPU-Optimized ONNX Deployment

Standalone, **zero-PyTorch** CPU deployment engine powered by **ONNX Runtime + OpenCV + NumPy**, plus a **pure in-browser WebAssembly (`onnxruntime-web`)** engine powering the live Hugging Face Static Space demo.

---

## 1. Lightweight CPU Installation

```bash
pip install -r deploy/requirements_cpu_onnx.txt
```

Download the pre-exported FP32 ONNX models (`arbdr_lnet.onnx`, `arbdr_cnet.onnx`, `arbdr_fnet.onnx`, `30.14 MB` each) from **Hugging Face Hub (`Chao-Yun/ArbDR`)** or **GitHub Releases (`v1.0.0`)**:

```bash
python scripts/download_weights.py --onnx --source hf
# Or from GitHub Releases:
python scripts/download_weights.py --onnx
```

*(Or export directly from `checkpoints/arbdr.pkl` via `python deploy/export_onnx.py --ckpt checkpoints/arbdr.pkl`.)*

---

## 2. Inference Usage

### CLI

```bash
# Standard adaptive-stopping mode (exact numerical parity with PyTorch)
python deploy/infer_onnx.py --input assets/samples --output outputs/onnx_demo --threads 8 --benchmark

# Low-latency preset (1 fixed F-Net step, skipping LSD/RBF overhead)
python deploy/infer_onnx.py --input assets/samples --output outputs/onnx_fast --threads 8 --fast_mode --benchmark
```

### Python API

```python
import cv2
from deploy.infer_onnx import ArbDROnnxEngine

engine = ArbDROnnxEngine(model_dir="deploy/models", num_threads=8)
img_bgr = cv2.imread("assets/samples/warpdoc_bg_lotto.jpg")
res = engine.rectify(img_bgr, fast_mode=False)
cv2.imwrite("rectified.png", res["rectified_bgr"])
```

*Cross-platform notes (`deploy/geometry_np.py`): `detect_axis_aligned_lines_np` normalizes OpenCV 4.x `(N, 1, 4)` and 5.x `(N, 4)` LSD outputs uniformly, and `interpolate_sparse_points_np` uses symmetric `scipy.linalg.solve(..., assume_a="sym")` for ~10× faster CPU adaptive stopping.*

---

## 3. Online Demo: Local Server & Free Hugging Face Static Space

- **Live Hosted Demo (Zero Install)**: **[https://chao-yun-arbdr.static.hf.space/](https://chao-yun-arbdr.static.hf.space/)** ([Space `Chao-Yun/ArbDR`](https://huggingface.co/spaces/Chao-Yun/ArbDR)) runs all 3 ONNX stages locally in the visitor's browser via `docs/static/browser_onnx.js` fetching weights from `https://huggingface.co/Chao-Yun/ArbDR/resolve/main/onnx/`.
- **Local Web Studio (Native Python CPU Backend)**:
  ```bash
  python deploy/web_server.py --host 127.0.0.1 --port 7860 --threads 8
  ```
  Open `http://127.0.0.1:7860/` — the page automatically detects `/api/health` and routes uploads to the 8-thread Python engine while falling back to browser WASM on static hosts (`GitHub Pages` / `HF Static Spaces`).
- **Self-Hosted Docker Option**: See [`huggingface_space/Dockerfile`](./huggingface_space/Dockerfile) and [`huggingface_space/prepare_space.py`](./huggingface_space/prepare_space.py).

---

## 4. Verified Numerical Parity & CPU Benchmark (`assets/samples`, `threads=8`)

Each ONNX stage (`arbdr_lnet.onnx`, `arbdr_cnet.onnx`, `arbdr_fnet.onnx`) matches PyTorch FP32 to **`max_abs_diff <= 7.75e-07`**:

| Mode | Avg Latency (ms) | Throughput (img/s) | Pixel Parity vs. PyTorch Adaptive (`MAE / 255` \| `PSNR`) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **PyTorch CPU (FP32, Adaptive)** | `995.0 ms` | `1.01` | Reference | Requires full PyTorch runtime |
| **ONNX Runtime CPU (Adaptive)** | `1342.4 ms` | `0.74` | **`0.295` \| `50.33 dB`** | **Zero-PyTorch**, exact adaptive stopping parity |
| **ONNX Runtime CPU (Fast 1-iter)** | **`691.6 ms`** (`1.44x`) | **`1.45`** | `6.865` \| `30.59 dB` (`51.52 dB` on 1-iter WarpDoc sample) | **Zero-PyTorch**, fixed 1-iteration low-latency mode |

Run `python deploy/benchmark_cpu.py --threads 8` to reproduce this comparison on your own CPU hardware.

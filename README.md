<div align="center">

<h1>ArbDR: Cascaded Robust Rectification for Arbitrary Document Images</h1>

**Accepted by IEEE Transactions on Multimedia (TMM), 2026**

[Chaoyun Wang](https://chaoyunwang.github.io/)<sup>1</sup>,
[Quanxin Huang](https://caiguijiang.github.io/authors/quanxinhuang/)<sup>1</sup>,
[I-Chao Shen](https://jdily.github.io/)<sup>2</sup>,
[Takeo Igarashi](https://www-ui.is.s.u-tokyo.ac.jp/~takeo/)<sup>2</sup>,
[Nanning Zheng](https://gr.xjtu.edu.cn/nnzheng/en/index.htm)<sup>1</sup>, and
[Caigui Jiang](https://caiguijiang.github.io/)<sup>1*</sup>

<sup>1</sup>Institute of Artificial Intelligence and Robotics, Xi'an Jiaotong University
&nbsp;&nbsp;·&nbsp;&nbsp;
<sup>2</sup>The University of Tokyo
&nbsp;&nbsp;·&nbsp;&nbsp;
<sup>*</sup>Corresponding Author

[![Project Page](https://img.shields.io/badge/Project%20Page-Live%20CPU%20Demo-b93822?style=for-the-badge)](https://chao-yun-arbdr.static.hf.space/)
[![Hugging Face Space](https://img.shields.io/badge/HF%20Space-Chao--Yun%2FArbDR-ffcc4d?style=for-the-badge&logo=huggingface&logoColor=14171a)](https://huggingface.co/spaces/Chao-Yun/ArbDR)
[![HF Weights](https://img.shields.io/badge/Weights-HF%20Model%20Hub-0d6e6e?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/Chao-Yun/ArbDR)
[![IEEE TMM](https://img.shields.io/badge/IEEE%20TMM-2026-00629B?style=for-the-badge&logo=ieee&logoColor=white)](https://doi.org/10.1109/TMM.2026.3689432)
[![arXiv](https://img.shields.io/badge/arXiv-2511.23150-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2511.23150)
[![License](https://img.shields.io/badge/License-Apache%202.0-4f5863?style=for-the-badge)](./LICENSE)

</div>

> [!TIP]
> **Try ArbDR live in your browser with zero setup:** Visit **[chao-yun-arbdr.static.hf.space](https://chao-yun-arbdr.static.hf.space/)** — powered by ONNX Runtime WebAssembly (`onnxruntime-web`), your photos run locally on CPU without leaving your device.

<div align="center">
<table>
  <tr>
    <th width="33.3%">Large Cluttered Background (WarpDoc · 57% BG)</th>
    <th width="33.3%">Incomplete Boundary (UDIR)</th>
    <th width="33.3%">Complete Boundary (DocUNet)</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/static/demos/bg_ufo_input.jpg" width="47%" alt="WarpDoc perspective handheld TIME page input"/>
      <img src="docs/static/demos/bg_ufo_final.jpg" width="47%" alt="ArbDR rectified TIME page output"/>
    </td>
    <td align="center">
      <img src="docs/static/demos/inc_reboot_input.jpg" width="47%" alt="UDIR incomplete boundary input"/>
      <img src="docs/static/demos/inc_reboot_final.jpg" width="47%" alt="ArbDR rectified UDIR output"/>
    </td>
    <td align="center">
      <img src="docs/static/demos/comp_game_input.jpg" width="47%" alt="DocUNet crumpled magazine input"/>
      <img src="docs/static/demos/comp_game_final.jpg" width="47%" alt="ArbDR rectified DocUNet output"/>
    </td>
  </tr>
  <tr>
    <td align="center"><sub>Input &nbsp;&rarr;&nbsp; <strong>ArbDR (1 Iter · AAD 0.062)</strong></sub></td>
    <td align="center"><sub>Input &nbsp;&rarr;&nbsp; <strong>ArbDR (2 Iters · AAD-M 0.126)</strong></sub></td>
    <td align="center"><sub>Input &nbsp;&rarr;&nbsp; <strong>ArbDR (2 Iters · AAD 0.085)</strong></sub></td>
  </tr>
</table>
<sub>Explore <strong>9 multi-regime cases</strong> &amp; the <strong>Adaptive H<sub>align</sub> Convergence Visualizer</strong> on the <a href="https://chao-yun-arbdr.static.hf.space/">Project Page</a>.</sub>
</div>

---

## News

- **[2026.11]** Launched interactive **[Project Page & In-Browser CPU Studio](https://chao-yun-arbdr.static.hf.space/)** ([HF Space](https://huggingface.co/spaces/Chao-Yun/ArbDR)), uploaded official PyTorch/ONNX/RAFT weights to **[Hugging Face Hub](https://huggingface.co/Chao-Yun/ArbDR)**, and released the complete zero-PyTorch CPU engine (`deploy/`), benchmark evaluation suite (`ACER/AED`, `AD-M/AAD-M`), and `WarpDoc-Crop` inputs.
- **[2026.02]** Released pre-computed benchmark predictions via [Baidu Cloud](https://pan.baidu.com/s/1aI7WpmOU8YjXGtkneknCSw?pwd=mdqd) (Code: `mdqd`).
- **[2026.01]** Accepted by **IEEE Transactions on Multimedia (TMM)** (`DOI: 10.1109/TMM.2026.3689432`).

---

## Method Overview

<p align="center">
  <img src="assets/teaser_pipeline.png" width="96%" alt="ArbDR Three-Stage Cascaded Architecture"/>
</p>

**ArbDR** decomposes arbitrary in-the-wild document warps into three lightweight (`24.0M` total parameters) cascaded `45 × 31` control-grid stages collapsed into a **single high-resolution backward warp**:

1. **Stage 1 — `L-Net` (Canonical Affine Normalization)**: Estimates a foreground control grid and projects it into an affine transform $A = S_{\text{norm}} \cdot A_{\text{init}}$, normalizing arbitrary scale, rotation, and cluttered framing into canonical view $O_0$.
2. **Stage 2 — `C-Net` (Coarse Shape Unwarping)**: Flattens paper curls and folds on $O_0$ and analytically pulls predictions back into original image space ($D_1 = G_1 \cdot A^{-1}$).
3. **Stage 3 — `F-Net` (Adaptive Line-Entropy Refinement)**: Iteratively composes residual grids ($D_{m+1} = D_m \triangleleft G_{m+1}$) until unsupervised **Axis-Aligned Line Entropy** ($H_{\text{align}}$) converges (~1.2 steps avg.), reducing AAD error by **14.1%–34.7%** over prior SOTA.

Alongside the model, this repository provides two paper evaluation protocols:
- **Layout-Aligned OCR (`ACER` / `AED`)** via `eval/ocr_eval.py`: decouples geometric rectification quality from OCR reading-order failures using RAFT optical flow.
- **Masked Geometric Metrics (`AD-M` / `AAD-M`)** via `eval/matlab/evalScriptUDIR.m`: masks out background artifacts when scoring partial/incomplete-boundary documents.

---

## Quick Start

### 1. Online Browser Demo (Zero Install)
Open **[https://chao-yun-arbdr.static.hf.space/](https://chao-yun-arbdr.static.hf.space/)** and drop any document photo directly onto the interactive demo canvas. All three FP32 ONNX stages execute inside your browser via WebAssembly (`onnxruntime-web`).

### 2. Local CPU Inference (`deploy/`, Zero PyTorch Required)
```bash
git clone https://github.com/chaoyunwang/ArbDR.git && cd ArbDR
pip install -r deploy/requirements_cpu_onnx.txt
python scripts/download_weights.py --onnx

# Batch rectify on CPU (Adaptive stopping or Fast 1-Iter preset)
python deploy/infer_onnx.py --input assets/samples --output outputs/onnx_demo --threads 8 --benchmark
python deploy/infer_onnx.py --input assets/samples --output outputs/onnx_fast --threads 8 --fast_mode

# Launch local Project Page + Multi-threaded CPU Studio at http://127.0.0.1:7860
python deploy/web_server.py --host 127.0.0.1 --port 7860 --threads 8
```
*(CPU ONNX matches PyTorch FP32 Adaptive output to **50.33 dB PSNR / 0.295 MAE** in isolated synthetic tests and **44.96 dB PSNR** across sampled DocUNet released predictions. See [`deploy/README.md`](./deploy/README.md) for Python API & ONNX export.)*

### 3. Full PyTorch GPU Environment (Paper Benchmarks & Training)
```bash
conda create -n arbdr python=3.10 -y && conda activate arbdr
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt          # or requirements_infer.txt for inference only
python scripts/download_weights.py --all

python demo.py --input assets/samples --output outputs/demo --save_stages
python infer.py --input /path/to/DocUNet/crop --output outputs/docunet --ckpt checkpoints/arbdr.pkl
python tests/test_smoke.py
```
*(For exact paper evaluation tables, install system Tesseract OCR v5.4 with `chi_sim` for DocReal and MATLAB R2024b + `matlabengine`; see [`docs/TRAINING_AND_DATA.md`](./docs/TRAINING_AND_DATA.md) for all 6 benchmark download links and 3-stage training.)*

---

## Model Zoo & Release Assets

| Asset | Purpose | Target Path | Download |
| :--- | :--- | :--- | :--- |
| `arbdr.pkl` (91.6 MB) | Pretrained 3-stage checkpoint (`24.0M` params) | `checkpoints/arbdr.pkl` | [Hugging Face Hub](https://huggingface.co/Chao-Yun/ArbDR/blob/main/arbdr.pkl) |
| CPU ONNX Models (90.4 MB) | Standalone `arbdr_{lnet,cnet,fnet}.onnx` FP32 graphs | `deploy/models/` | [Hugging Face Hub (`onnx/`)](https://huggingface.co/Chao-Yun/ArbDR/tree/main/onnx) |
| `optical_flow_estimation_raft_2023aug.onnx` (61.2 MB) | RAFT optical flow ONNX for `ACER`/`AED` eval | `eval/raft/` | [Hugging Face Hub](https://huggingface.co/Chao-Yun/ArbDR/blob/main/optical_flow_estimation_raft_2023aug.onnx) |
| `WarpDoc-Crop_images.zip` (909 MB) | Tight-cropped WarpDoc benchmark (1,020 images) | `datasets/WarpDoc_crop/image/` | [Hugging Face Hub (`datasets/`)](https://huggingface.co/Chao-Yun/ArbDR/blob/main/datasets/WarpDoc-Crop_images.zip) |
| Pre-computed Results | Predicted pages across all 6 benchmarks | `outputs/` | [Baidu Cloud (`mdqd`)](https://pan.baidu.com/s/1aI7WpmOU8YjXGtkneknCSw?pwd=mdqd) |

---

## Benchmark Summary (Paper Table I & Supp. Table I)

| Benchmark | Split / Eval | MSSIM(-M) ↑ | LD(-M) ↓ | AD(-M) ↓ | AAD(-M) ↓ | CER (std) ↓ | ACER (std) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DocUNet** | Complete (130 imgs) | 0.519 | **6.198** | **0.260** | **0.085** | 0.166 (0.195) | **0.049** (0.050) |
| **UDIR** | Incomplete (195 imgs, Masked) | **0.489** | **10.345** | **0.404** | **0.126** | 0.286 (0.306) | **0.103** (0.151) |
| **WarpDoc** | Cluttered In-the-Wild (1,020 imgs) | **0.534** | **9.528** | **0.201** | **0.062** | **0.079** (0.157) | **0.031** (0.038) |
| **WarpDoc-Crop** | Tight-Cropped (1,020 imgs) | 0.544 | **8.900** | **0.198** | **0.059** | **0.073** (0.137) | **0.034** (0.044) |
| **DIR300** | Complete (300 imgs) | 0.658 | 5.044 | 0.143 | **0.054** | 0.174 (0.638) | **0.042** (0.057) |
| **DocReal** | Chinese Real Pages (200 imgs) | 0.577 | 9.168 | **0.190** | **0.061** | **0.469** (0.476) | **0.339** (0.348) |

<p align="center">
  <img src="assets/qualitative_comparison.png" width="96%" alt="Qualitative Comparison on DocUNet, UDIR, WarpDoc, and WarpDoc-Crop"/>
</p>

---

## Detailed Guides & Reproducibility

<details>
<summary><strong>Reproducing Paper Ablations (Table II), 4K FPS Benchmarks & Full Quantitative Evaluation</strong></summary>

#### Benchmark Inference & Ablations
```bash
# Flat benchmarks (DocUNet, UDIR, DIR300, DocReal)
python infer.py --input /path/to/DocUNet/crop --output outputs/docunet --ckpt checkpoints/arbdr.pkl

# Multi-category benchmarks (WarpDoc, WarpDoc-Crop)
python infer.py --input /path/to/WarpDoc/image --output outputs/warpdoc --ckpt checkpoints/arbdr.pkl --recursive
```

| Paper Table | Experiment | Command |
| :--- | :--- | :--- |
| **Table I & Supp. Table I** | Full ArbDR | `python infer.py --input ... --output ...` |
| **Table II(a)** (`GT:S/P/A/G`) | Stage 1 Transform (`similarity` / `perspective` / `affine` / `grid`) | `python infer.py --input ... --transform similarity` |
| **Table II(b)** (`IS:0..5`, `IS:A`) | Fixed vs. Adaptive Iterations | `python infer.py --input ... --iter_mode fixed --max_iter 2` |
| **Component Ablations** | `lnet_only`, `cnet_only`, `no_lnet`, `no_cnet`, `no_fnet` | `python infer.py --input ... --ablation lnet_only` |
| **Table II(c)** (`AL: w/o`) | Train without affine loss | `accelerate launch train.py --stage cnet --lam 0.0 ...` |
| **Efficiency (4K)** | Model FPS & End-to-End Total FPS | `python benchmark_fps.py --ckpt checkpoints/arbdr.pkl --num_images 300 --resolution 4096 3072` |
| **Supp. Sec. III** | `CER`/`ACER` vs. Geometric Correlation | `python scripts/analyze_acer_correlation.py --benchmark_dir ... --x_metric aad --y_metric both --output_dir outputs/corr` |

#### Quantitative Evaluation
OCR evaluation uses Tesseract OCR (`v5.4` recommended; `chi_sim` needed for DocReal). Official geometric metrics (`MS-SSIM`, `LD`, `AD`, `AAD`, `AD-M`, `AAD-M`) use MATLAB (`R2024b` + `matlabengine`).

```bash
# OCR + Layout-Aligned OCR (CER, ED, ACER, AED)
python eval/evaluate.py --benchmark docunet --gt_dir /path/to/DocUNet/scan --input_dir /path/to/DocUNet/crop --pred_dir outputs/docunet --metrics ocr

# MATLAB-free 5-scale MS-SSIM + RAFT diagnostic metrics
python eval/evaluate.py --benchmark docunet --gt_dir /path/to/DocUNet/scan --pred_dir outputs/docunet --metrics python_visual

# Official MATLAB + SIFTflow + OCR metrics (all-in-one)
python eval/evaluate.py --benchmark warpdoc --gt_dir /path/to/WarpDoc/digital_margin --input_dir /path/to/WarpDoc/image --pred_dir outputs/warpdoc --metrics all

# Aggregate raw res.txt / ocr_res.json across methods & benchmarks into CSV/JSON/Markdown
python scripts/aggregate_benchmark_metrics.py --metrics_root /path/to/Benchmark_results --output_dir outputs/summary
```

#### Reproducibility & Parity Notes
- **PyTorch GPU vs. Paper Tables**: Verified on DIR300 sampled predictions (`42.65 dB` PSNR) and full DocUNet inference + 50-page OCR (`1.18` avg. F-Net iters, `CER = 0.1668`, `ACER = 0.0464` using Tesseract `5.2.0` vs. `CER = 0.166` / `ACER = 0.049` reported with Tesseract `5.4` in Table I).
- **Zero-PyTorch CPU ONNX Parity**: Sampled DocUNet predictions match PyTorch GPU reference PNGs to **`44.96 dB` mean PSNR (`0.663 / 255` MAE)**; UDIR sampled predictions match to **`39.45 dB` mean PSNR** (`0.50`–`0.89 / 255` MAE on typical samples, with slight LSD threshold variance on flat edge cases).
- **Exact Environment for Paper Numbers**: Official geometric metrics (`MS-SSIM`, `LD`, `AD`, `AAD`, `-M`) require **MATLAB R2024b** with `eval/matlab/SIFTflow` MEX binaries; OCR evaluation uses **Tesseract v5.4** (`chi_sim` language pack for DocReal).

</details>

<details>
<summary><strong>Training Recipe & Dataset Preparation</strong></summary>

See [`docs/TRAINING_AND_DATA.md`](./docs/TRAINING_AND_DATA.md) for dataset setup (Doc3D + `Doc3D_grid`, UVDoc, MIT Indoor Scenes), augmentations, and the sequential 3-stage `accelerate` training pipeline (`--stage lnet` → `--stage cnet` → `--stage fnet --init_fnet_from_cnet`).

</details>

<details>
<summary><strong>Repository Structure</strong></summary>

```text
ArbDR/
├── arbdr/                    # Core PyTorch model, geometry, adaptive stopping, losses
├── assets/                   # Sample inputs & README teaser visuals
├── checkpoints/              # Pretrained arbdr.pkl target folder (.gitignored)
├── data/                     # Doc3D, UVDoc, MixDataset & crop/background augmentations
├── deploy/                   # Zero-PyTorch CPU ONNX Runtime CLI, API, web_server.py & HF Space bundle
├── docs/                     # Interactive Project Page (index.html + static/browser_onnx.js) & TRAINING_AND_DATA.md
├── eval/                     # Unified evaluator, OCR/ACER, RAFT ONNX wrapper, MATLAB SIFTflow
├── scripts/                  # Weight downloader (GitHub / HF), metric aggregator, ACER correlation analysis
├── tests/test_smoke.py       # CPU self-test covering PyTorch, NumPy/CV2 parity & ablations
├── benchmark_fps.py          # 4K Model FPS & Total FPS benchmark
├── demo.py                   # Single-command rectification + intermediate stage visualization
├── infer.py                  # Benchmark inference & all Table I/II ablation modes
└── train.py                  # Sequential 3-stage training with HuggingFace Accelerate
```

</details>

---

## Citation

```bibtex
@article{wang2026arbdr,
  title={Cascaded Robust Rectification for Arbitrary Document Images},
  author={Wang, Chaoyun and Huang, Quanxin and Shen, I-Chao and Igarashi, Takeo and Zheng, Nanning and Jiang, Caigui},
  journal={IEEE Transactions on Multimedia},
  year={2026},
  doi={10.1109/TMM.2026.3689432}
}
```

## Acknowledgements

This codebase builds upon [UVDoc](https://github.com/tanguymagne/UVDoc) and integrates evaluation utilities from [DocUNet](https://www3.cs.stonybrook.edu/~cvl/docunet.html), [DocTr++](https://github.com/fh2019ustc/DocTr-plus), [PaperEdge](https://github.com/cvlab-stonybrook/PaperEdge), and [SIFTflow](https://people.csail.mit.edu/celiu/SIFTflow/). Supported by NSFC Grant No. 62495092, Shaanxi Natural Science Basic Research Plan (2025SYS-SYSZD-023), and CSC (202406280284).

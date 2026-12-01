# Training Data, Preprocessing, and Sequential 3-Stage Protocol

This document details how **ArbDR** (*Cascaded Robust Rectification for Arbitrary Document Images*, IEEE TMM 2026) prepares its training data, trains its three cascaded stages (`L-Net -> C-Net -> F-Net`), and evaluates across all six benchmarks.

---

## 1. Training Datasets & Directory Layout

Consistent with the paper (Section IV-A), ArbDR is trained on a composite dataset of **Doc3D** (88k samples), **UVDoc** (20k samples), and **MIT Indoor Scenes** (complex background compositing):

1. **Doc3D & Preprocessed Sparse 2D/3D Grids (`Doc3D_grid`)**
   - Raw Doc3D dataset: [cvlab-stonybrook/doc3D-dataset](https://github.com/cvlab-stonybrook/doc3D-dataset)
   - Preprocessed 45 x 31 control grids: [`Doc3D_grid.zip`](https://igl.ethz.ch/projects/uvdoc/Doc3D_grid.zip) (from UVDoc)
   - Split lists (`traindoc.txt` / `traindoc_all.txt` / `valdoc3D.txt`): `Doc3DDataset` reads `traindoc.txt` (or falls back to `traindoc_all.txt`, or walks `img/` if no list exists).

2. **UVDoc (`UVDoc_final`)**
   - Dataset archive: [`UVDoc_final.zip`](https://igl.ethz.ch/projects/uvdoc/UVDoc_final.zip) (20,000 samples across 4,032 geometric templates)

3. **MIT Indoor Scenes (`indoorCVPR_09`)**
   - Dataset page: [MIT Indoor Scenes](https://web.mit.edu/torralba/www/indoor.html) ([`indoorCVPR_09.tar`](http://groups.csail.mit.edu/vision/LabelMe/NewImages/indoorCVPR_09.tar), ~2.4 GB)
   - Used as background imagery (15,620 indoor images under `Images/`) composited onto document silhouettes to simulate cluttered real-world capturing environments.

Arrange your datasets as follows (exact paths are passed via CLI flags):

```text
datasets/
├── doc3D-dataset/
│   ├── img/            # Distorted document renders
│   ├── grid2D/         # Preprocessed 2D sparse grids (.mat from Doc3D_grid.zip)
│   ├── grid3D/         # Optional 3D grids (.mat)
│   ├── traindoc.txt    # Optional training split list (falls back to traindoc_all.txt)
│   └── valdoc3D.txt
├── UVDoc_final/
│   ├── img/            # 20,000 distorted images (00000.png ... 19999.png)
│   ├── grid2d/         # 4,032 2D sparse grids (.mat)
│   └── metadata_sample/
└── indoorCVPR_09/
    └── Images/         # 15,620 cluttered indoor background images
```

---

## 2. Preprocessing & Online Augmentation Pipeline

- **Network Resolution & Grid Parameterization**: Every input image is resized to **`712 x 488`** (`IMG_SIZE = (488, 712)` in `(W, H)`), and each stage predicts a **`45 x 31`** 2D backward control grid (`GRID_SIZE = (45, 31)`).
- **Incomplete-Boundary 4-Step Label Synthesis (Supplementary Sec. I, Supp. Fig. 1)** (`data/crop_augmentation.py`):
  1. Randomly crop the distorted image and its dense flow / grid correspondence (`pipeline_crop_flow`).
  2. Re-normalize cropped backward coordinates to the canonical unit target domain.
  3. Reconstruct valid foreground polygon masks (`RegionExtractor`, `pipeline_with_mask_polygon`).
  4. Query the cropped region via thin-plate/RBF interpolation (`interpolate_sparse_points`) to obtain physically consistent `45 x 31` ground-truth control points.
- **Cluttered Background Compositing & Appearance Augmentation** (`data/augmentations.py`):
  - Document silhouettes are randomly pasted onto sampled `indoorCVPR_09/Images` backgrounds.
  - Geometric rotations (`+/-10 deg` to `+/-30 deg` depending on stage) and scaling margins are applied online alongside Albumentations 2.x appearance augmentations (`visual`, `color`, `shadow`, `blur`, `noise`; default `visual` and `color`).

---

## 3. Sequential 3-Stage Training Protocol

ArbDR consists of three lightweight `UVDocnet` blocks (`num_filter=32`, `kernel_size=5`, ~8.0M params each; ~24.0M total):

| Stage | `--stage` | Trainable Sub-network | Frozen Sub-networks | Epochs | Objective (`ArbDRLoss`) |
| :---: | :---: | :--- | :--- | :---: | :--- |
| **1** | `lnet` | **L-Net** (`resnet_*`) | `C-Net`, `F-Net` | **30** | $\alpha \mathcal{L}_{2D} + \beta \mathcal{L}_{SSIM} + \gamma \mathcal{L}_{AL} + \lambda \mathcal{L}_{Affine}$ |
| **2** | `cnet` | **C-Net** (`*_coarse`) | `L-Net`, `F-Net` | **30** | $\alpha \mathcal{L}_{2D} + \beta \mathcal{L}_{SSIM} + \gamma \mathcal{L}_{AL} + \lambda \mathcal{L}_{Affine}$ |
| **3** | `fnet` | **F-Net** (`*_refine`, initialized from converged `C-Net` via `--init_fnet_from_cnet`) | `L-Net`, `C-Net` (`torch.no_grad()` + `compose_grids`) | **10** | $\alpha \mathcal{L}_{2D} + \beta \mathcal{L}_{SSIM} + \gamma \mathcal{L}_{AL}$ (no $\mathcal{L}_{Affine}$) |

- **Optimizer & Schedule**: `AdamW`, `lr = 1e-5`, linear decay (`LinearLR` to 0), `weight_decay = 1e-4`, per-GPU `batch_size = 9` on 4 x RTX 4090 GPUs (global `batch_size = 36`; pass `--batch_size 36` on a single GPU if VRAM permits, or adjust via Accelerate gradient accumulation).
- **Checkpoints, Resuming & Model Selection**: `train.py` saves `ep_{epoch}_{avg_loss}.pkl` per epoch without an in-loop benchmark evaluator; run `infer.py` + `eval/evaluate.py` on saved checkpoints to select the best epoch, and pass an **exact `.pkl` file path** to `--resume` (missing paths raise `FileNotFoundError`).
- **Default Loss Weights**: $\alpha = 1.0$ (`L_2D`), $\beta = 0.05$ (`L_SSIM`), $\gamma = 0.2$ (`L_AL`), $\lambda = 5.0$ (`L_Affine`).
  - *Note on Table II(c) (`AL: w/o`)*: Pass `--lam 0.0` during Stages 1–2 to ablate the affine matrix regularization loss.

### Runnable Training Commands

```bash
# Stage 1: Localization Network (L-Net) — 30 epochs (per-GPU batch_size=9 x 4 GPUs = global 36)
accelerate launch --multi_gpu --num_processes 4 train.py \
  --stage lnet --data_to_use both \
  --data_path_doc3d /path/to/doc3D-dataset \
  --data_path_uvdoc /path/to/UVDoc_final \
  --bg_dir /path/to/indoorCVPR_09/Images \
  --batch_size 9 --epochs 30 --lr 1e-5 --seed 42 \
  --output_dir ./runs/arbdr

# Stage 2: Coarse Rectification Network (C-Net) — 30 epochs
accelerate launch --multi_gpu --num_processes 4 train.py \
  --stage cnet --data_to_use both \
  --data_path_doc3d /path/to/doc3D-dataset \
  --data_path_uvdoc /path/to/UVDoc_final \
  --bg_dir /path/to/indoorCVPR_09/Images \
  --resume ./runs/arbdr/lnet/ep_30_<loss>.pkl \
  --batch_size 9 --epochs 30 --lr 1e-5 --seed 42 \
  --output_dir ./runs/arbdr

# Stage 3: Fine Iterative Refinement Network (F-Net) — 10 epochs
accelerate launch --multi_gpu --num_processes 4 train.py \
  --stage fnet --init_fnet_from_cnet --data_to_use both \
  --data_path_doc3d /path/to/doc3D-dataset \
  --data_path_uvdoc /path/to/UVDoc_final \
  --bg_dir /path/to/indoorCVPR_09/Images \
  --resume ./runs/arbdr/cnet/ep_30_<loss>.pkl \
  --batch_size 9 --epochs 10 --lr 1e-5 --seed 42 \
  --output_dir ./runs/arbdr
```

---

## 4. Six Evaluation Benchmarks & Protocols

| Benchmark | Images (Distorted / GT) | OCR Subset | Language | Geometric Metrics | OCR Metrics | Expected Folder Structure |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **DocUNet** | 130 / 65 | 50 (`eval/ocr_files.txt`) | `eng` | MSSIM, LD, AD, AAD | CER, ED, ACER, AED | `DocUNet/{crop,scan}` |
| **UDIR** | 195 / 195 | 70 (`OCR_FILES_UDIR`) | `eng` | **Masked** MSSIM-M, LD-M, AD-M, AAD-M | CER, ED, ACER, AED | `UDIR/{images,scan}` |
| **WarpDoc** | 1,020 (6 x 170) | 120 (20/cat) | `eng` | MSSIM, LD, AD, AAD | CER, ED, ACER, AED | `WarpDoc/{image,digital_margin}/{curved,fold,incomplete,perspective,random,rotate}` |
| **WarpDoc-Crop** | 1,020 (6 x 170) | 120 (20/cat) | `eng` | MSSIM, LD, AD, AAD | CER, ED, ACER, AED | `WarpDoc_crop/image/{6 cats}` + `WarpDoc/digital_margin/{6 cats}` |
| **DIR300** | 300 / 300 | 90 (`OCR_FILES_DIR300`) | `eng` | MSSIM, LD, AD, AAD | CER, ED, ACER, AED | `DIR300/{dist,gt}` |
| **DocReal** | 200 / 50 | 200 (50 x 4) | `chi_sim` | MSSIM, LD, AD, AAD | CER, ED, ACER, AED | `DocReal/{distorted,scanned}` |

- **Benchmark Sources & Downloads**:
  - **DocUNet**: [cvlab-stonybrook / DocUNet Project Page](https://www3.cs.stonybrook.edu/~cvl/docunet.html)
  - **UDIR**: [fh2019ustc/DocTr-Plus](https://github.com/fh2019ustc/DocTr-Plus)
  - **WarpDoc**: [Visual Intelligence Lab / WarpDoc](https://sg-vilab.github.io/dataset/warpdoc/)
  - **WarpDoc-Crop**: [`WarpDoc-Crop_images.zip` on Hugging Face Hub](https://huggingface.co/Chao-Yun/ArbDR/blob/main/datasets/WarpDoc-Crop_images.zip) (pairs with `WarpDoc/digital_margin/` ground truth)
  - **DIR300**: [fh2019ustc/DocGeoNet](https://github.com/fh2019ustc/DocGeoNet)
  - **DocReal**: [irisXcoding/DocReal](https://github.com/irisXcoding/DocReal)
- **System Prerequisites for Full Paper Evaluation**:
  - **OCR (`--metrics ocr`)**: System `tesseract-ocr` (`v5.4` recommended) + `tesseract-ocr-chi-sim` (required for DocReal) and RAFT ONNX flow (`eval/raft/optical_flow_estimation_raft_2023aug.onnx`).
  - **Official Geometric Metrics (`--metrics visual` / `all`)**: MATLAB (`R2024b`) with Python `matlabengine` and bundled SIFTflow MEX utilities (`eval/matlab/`); if MATLAB is unavailable, pass `--metrics python_visual` for MATLAB-free 5-scale MS-SSIM and RAFT flow diagnostics.

"""
Statistical correlation analysis between geometric distortion metrics
(MS-SSIM, LD, AD, AAD) and OCR metrics (CER vs. ACER).

Refactored cleanly from `CCF_ocr_correction_aad.py` to reproduce the
correlation plots and Pearson/Spearman/OLS statistics in Supplementary Sec. III
(Supp. Fig. 3). Works without hardcoded paths.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from scipy.stats import pearsonr, spearmanr
except ImportError:
    pearsonr = None
    spearmanr = None

DEFAULT_METHODS = [
    "DDCP", "DocScanner", "DewarpNet", "DocGeoNet", "PaperEdge",
    "UVDoc", "DocTr", "DocTr++", "Foreground", "DocRes", "AADD", "OURS",
]
WARPDOC_CATEGORIES = ["curved", "fold", "incomplete", "perspective", "random", "rotate"]

METRIC_LABELS = {
    "ms": "MS-SSIM",
    "ld": "LD",
    "ad": "AD",
    "aad": "AAD",
    "CER": "CER",
    "ACER": "ACER",
}


def parse_individual_res(txt_path: Path) -> Dict[str, Dict[str, float]]:
    """
    Parse MATLAB `individual_res.txt` into {image_id: {'ms', 'ld', 'ad', 'aad'}}.
    Safely ignores trailing summary lines if fewer numeric columns appear.
    """
    records: Dict[str, Dict[str, float]] = {}
    if not txt_path.is_file():
        return records
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                vals = [float(x) for x in parts[-4:]]
                id_tokens = parts[:-4]
                if len(id_tokens) == 1:
                    key = str(int(float(id_tokens[0])))
                elif len(id_tokens) == 2:
                    key = f"{int(float(id_tokens[0]))}_{int(float(id_tokens[1]))}"
                else:
                    key = "_".join(id_tokens)
                records[key] = {"ms": vals[0], "ld": vals[1], "ad": vals[2], "aad": vals[3]}
            except ValueError:
                continue
    return records


def load_paired_samples(
    benchmark_dir: Path,
    methods: List[str],
    categories: Optional[List[str]],
    x_metric: str,
    y_metric: str,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Load paired (x_metric, y_metric) samples across methods (and optional categories)."""
    xs: List[float] = []
    ys: List[float] = []
    sources_used = 0

    cat_list = categories if categories else [None]
    for method in methods:
        for cat in cat_list:
            # Handle OURS vs OURS/adaptive_iter automatically if OURS has no direct files
            cand_dirs = [benchmark_dir / method / cat] if cat else [benchmark_dir / method]
            if not cat and method == "OURS":
                cand_dirs.append(benchmark_dir / "OURS" / "adaptive_iter")

            folder = next((d for d in cand_dirs if (d / "ocr_res.json").is_file() and (d / "individual_res.txt").is_file()), None)
            if folder is None:
                continue

            with open(folder / "ocr_res.json", "r", encoding="utf-8", errors="ignore") as f:
                ocr_data = json.load(f)
            geom_map = parse_individual_res(folder / "individual_res.txt")
            if not isinstance(ocr_data, dict) or not geom_map:
                continue

            sources_used += 1
            for raw_key, ocr_entry in ocr_data.items():
                if not isinstance(ocr_entry, dict) or y_metric not in ocr_entry:
                    continue
                stem = Path(str(raw_key)).stem
                geom = geom_map.get(stem) or geom_map.get(str(raw_key))
                if geom is None or x_metric not in geom:
                    continue
                xv = float(geom[x_metric])
                yv = float(ocr_entry[y_metric])
                if np.isfinite(xv) and np.isfinite(yv):
                    xs.append(xv)
                    ys.append(yv)

    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), sources_used


def compute_regression_stats(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Compute OLS fit (slope, intercept, R2, RMSE), Pearson r, and Spearman rho."""
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))

    if pearsonr is not None and spearmanr is not None:
        pr, pp = pearsonr(x, y)
        sr, sp = spearmanr(x, y)
        pr, pp, sr, sp = float(pr), float(pp), float(sr), float(sp)
    else:
        pr = float(np.corrcoef(x, y)[0, 1])
        rx = np.argsort(np.argsort(x)).astype(np.float64)
        ry = np.argsort(np.argsort(y)).astype(np.float64)
        sr = float(np.corrcoef(rx, ry)[0, 1])
        pp, sp = float("nan"), float("nan")

    return {
        "n_samples": int(len(x)),
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "rmse": float(rmse),
        "pearson_r": pr,
        "pearson_p": pp,
        "spearman_rho": sr,
        "spearman_p": sp,
    }


def plot_pair(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    stats: Dict[str, float],
    x_label: str,
    y_label: str,
    title: str = "",
) -> None:
    ax.scatter(x, y, color="royalblue", alpha=0.65, s=36, edgecolors="none")
    order = np.argsort(x)
    y_line = stats["slope"] * x[order] + stats["intercept"]
    ax.plot(x[order], y_line, color="crimson", linewidth=2.5, label="OLS fit")

    box = (
        f"N = {stats['n_samples']}\n"
        f"R$^2$ = {stats['r2']:.4f}\n"
        f"Pearson r = {stats['pearson_r']:.4f}\n"
        f"Spearman $\\rho$ = {stats['spearman_rho']:.4f}\n"
        f"RMSE = {stats['rmse']:.4f}"
    )
    ax.text(
        0.04, 0.96, box,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.4", fc="wheat", alpha=0.85),
    )
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    if title:
        ax.set_title(title, fontsize=13)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=10)


def main() -> None:
    parser = argparse.ArgumentParser(description="Correlate geometric metrics with CER/ACER (Supp. Sec. III).")
    parser.add_argument("--benchmark_dir", type=str, required=True, help="Path to a benchmark metric folder (e.g., UDIR or WarpDoc_crop).")
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, help="Method directory names to include.")
    parser.add_argument("--categories", nargs="*", default=None, help="Optional category subdirs (auto-detects WarpDoc 6 categories if present).")
    parser.add_argument("--x_metric", type=str, default="aad", choices=["ms", "ld", "ad", "aad"], help="Geometric metric for X axis.")
    parser.add_argument("--y_metric", type=str, default="both", choices=["CER", "ACER", "both"], help="OCR metric for Y axis (`both` plots CER & ACER side-by-side).")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save plot and JSON stats.")
    parser.add_argument("--format", type=str, default="svg", choices=["svg", "png", "pdf"])
    args = parser.parse_args()

    bench_dir = Path(args.benchmark_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    categories = args.categories
    if categories is None:
        # Auto-detect WarpDoc category layout under first available method
        for m in args.methods:
            if (bench_dir / m / WARPDOC_CATEGORIES[0]).is_dir():
                categories = WARPDOC_CATEGORIES
                break

    y_targets = ["CER", "ACER"] if args.y_metric == "both" else [args.y_metric]
    summary: Dict[str, Dict[str, float]] = {}

    fig, axes = plt.subplots(1, len(y_targets), figsize=(7 * len(y_targets), 5.5))
    if len(y_targets) == 1:
        axes = [axes]

    for ax, ym in zip(axes, y_targets):
        x, y, n_src = load_paired_samples(bench_dir, args.methods, categories, args.x_metric, ym)
        if len(x) < 2:
            raise RuntimeError(
                f"Insufficient paired samples ({len(x)}) for {bench_dir.name} ({args.x_metric} vs {ym}). "
                f"Ensure ocr_res.json and individual_res.txt exist under method folders."
            )
        stats = compute_regression_stats(x, y)
        stats["sources_used"] = n_src
        summary[ym] = stats
        plot_pair(
            ax, x, y, stats,
            x_label=METRIC_LABELS[args.x_metric],
            y_label=METRIC_LABELS[ym],
            title=f"{bench_dir.name}: {METRIC_LABELS[args.x_metric]} vs {METRIC_LABELS[ym]}",
        )
        print(
            f"[{bench_dir.name}] {args.x_metric.upper()} vs {ym}: "
            f"N={stats['n_samples']}, R2={stats['r2']:.4f}, "
            f"Pearson r={stats['pearson_r']:.4f}, Spearman rho={stats['spearman_rho']:.4f}, RMSE={stats['rmse']:.4f}"
        )

    plt.tight_layout()
    plot_path = out_dir / f"{bench_dir.name}_{args.x_metric}_vs_{args.y_metric}.{args.format}"
    plt.savefig(plot_path, format=args.format, bbox_inches="tight")
    plt.close(fig)

    json_path = out_dir / f"{bench_dir.name}_{args.x_metric}_vs_{args.y_metric}_stats.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved correlation plot -> {plot_path}")
    print(f"Saved correlation stats -> {json_path}")


if __name__ == "__main__":
    main()

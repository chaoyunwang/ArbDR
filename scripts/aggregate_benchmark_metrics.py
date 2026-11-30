"""
Aggregate raw benchmark metric files (`res.txt` and `ocr_res.json`) across all
six benchmarks, ablations, and commercial baselines for ArbDR (IEEE TMM 2026).

Generates CSV tables, `all_metrics_master.json`, and `EXPERIMENTS_SUMMARY.md`.
"""

import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

WARPDOC_CATEGORIES = ["curved", "fold", "incomplete", "perspective", "random", "rotate"]

RES_PATTERN = re.compile(r"^Mean\s+([A-Za-z0-9_-]+)\s*:\s*([-+]?[0-9]*\.?[0-9]+)")

TABLE1_DOCUNET_UDIR_METHODS = [
    ("DewarpNet", "DewarpNet", "DewarpNet"),
    ("DDCP", "DDCP", "DDCP"),
    ("DocTr", "DocTr", "DocTr"),
    ("DocGeoNet", "DocGeoNet", "DocGeoNet"),
    ("PaperEdge", "PaperEdge", "PaperEdge"),
    ("Foreground", "Foreground", "Foreground"),
    ("DocScanner", "DocScanner", "DocScanner"),
    ("Layout", None, "Layout"),
    ("DocTr++", "DocTr++", "DocTr++"),
    ("UVDoc", "UVDoc", "UVDoc"),
    ("DocRes", "DocRes", "DocRes"),
    ("AADD", "AADD", "AADD"),
    ("OURS", "OURS/adaptive_iter", "Ours (ArbDR)"),
]

TABLE1_WARPDOC_METHODS = [
    ("DewarpNet", "DewarpNet", "DewarpNet"),
    ("DDCP", "DDCP", "DDCP"),
    ("DocTr", "DocTr", "DocTr"),
    ("DocGeoNet", "DocGeoNet", "DocGeoNet"),
    ("PaperEdge", "PaperEdge", "PaperEdge"),
    ("Foreground", "Foreground", "Foreground"),
    ("DocScanner", "DocScanner", "DocScanner"),
    ("DocTr++", "DocTr++", "DocTr++"),
    ("UVDoc", "UVDoc", "UVDoc"),
    ("DocRes", "DocRes", "DocRes"),
    ("AADD", "AADD", "AADD"),
    ("OURS/adaptive_iter", "OURS", "Ours (ArbDR)"),
]

TABLE1_DIR300_DOCREAL_METHODS = [
    ("DewarpNet", "DewarpNet", "DewarpNet"),
    ("DDCP", "DDCP", "DDCP"),
    ("DocTr", "DocTr", "DocTr"),
    ("DocGeoNet", "DocGeoNet", "DocGeoNet"),
    ("PaperEdge", "PaperEdge", "PaperEdge"),
    ("Foreground", "Foreground", "Foreground"),
    ("DocScanner", "DocScanner", "DocScanner"),
    ("Layout", None, "Layout"),
    ("DocTr++", "DocTr++", "DocTr++"),
    ("UVDoc", "UVDoc", "UVDoc"),
    ("DocRes", "DocRes", "DocRes"),
    (None, "DocReal", "DocReal"),
    ("AADD", "AADD", "AADD"),
    ("OURS", "OURS", "Ours (ArbDR)"),
]

TABLE3_PRODUCTS = [
    ("product_youdao", "Youdao"),
    ("product_baidu", "Baidu"),
    ("product_textin", "TextIn"),
    ("OURS/adaptive_iter", "Ours (ArbDR)"),
]


def parse_res_txt(path: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not path.is_file():
        return out
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = RES_PATTERN.match(line.strip())
            if m:
                out[m.group(1)] = float(m.group(2))
    return out


def parse_ocr_json(path: Path) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    if not path.is_file():
        return {}, []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not data:
        return {}, []
    entries = list(data.values())
    stats: Dict[str, float] = {"ocr_count": float(len(entries))}
    for metric in ("CER", "ED", "ACER", "AED"):
        vals = [float(e[metric]) for e in entries if isinstance(e, dict) and metric in e]
        if vals:
            stats[f"{metric}_mean"] = float(np.mean(vals))
            stats[f"{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return stats, entries


def load_flat_method(method_dir: Path) -> Optional[Dict[str, float]]:
    if not method_dir.is_dir():
        return None
    res = parse_res_txt(method_dir / "res.txt")
    ocr_stats, _ = parse_ocr_json(method_dir / "ocr_res.json")
    merged = {**res, **ocr_stats}
    return merged if merged else None


def load_warpdoc_method(method_dir: Path) -> Tuple[Optional[Dict[str, float]], Dict[str, Dict[str, float]]]:
    if not method_dir.is_dir():
        return None, {}
    per_cat: Dict[str, Dict[str, float]] = {}
    all_entries: List[Dict[str, Any]] = []
    for cat in WARPDOC_CATEGORIES:
        cat_dir = method_dir / cat
        if not cat_dir.is_dir():
            continue
        res = parse_res_txt(cat_dir / "res.txt")
        ocr_stats, entries = parse_ocr_json(cat_dir / "ocr_res.json")
        all_entries.extend(entries)
        cat_merged = {**res, **ocr_stats}
        if cat_merged:
            per_cat[cat] = cat_merged

    if not per_cat:
        return None, {}

    agg: Dict[str, float] = {}
    all_keys = sorted({k for v in per_cat.values() for k in v.keys() if not k.endswith("_std") and k != "ocr_count"})
    for k in all_keys:
        vals = [per_cat[c][k] for c in per_cat if k in per_cat[c]]
        if vals:
            agg[k] = float(np.mean(vals))

    if all_entries:
        agg["ocr_count"] = float(len(all_entries))
        for metric in ("CER", "ED", "ACER", "AED"):
            vals = [float(e[metric]) for e in all_entries if isinstance(e, dict) and metric in e]
            if vals:
                agg[f"{metric}_mean"] = float(np.mean(vals))
                agg[f"{metric}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    return agg, per_cat


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def fmt(val: Optional[float], decimals: int = 3) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{val:.{decimals}f}"


def fmt_mean_std(d: Optional[Dict[str, float]], key: str, decimals: int = 3) -> str:
    if not d:
        return "—"
    m = d.get(f"{key}_mean", d.get(key))
    s = d.get(f"{key}_std")
    if m is None:
        return "—"
    return f"{m:.{decimals}f} ({s:.{decimals}f})" if s is not None else f"{m:.{decimals}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate ArbDR raw benchmark metrics into CSV, JSON, and Markdown.")
    parser.add_argument(
        "--metrics_root",
        type=str,
        required=True,
        help="Root directory containing DocUnet/, UDIR/, WarpDoc/, WarpDoc_crop/, DIR300/, DocReal/.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for CSVs and all_metrics_master.json.",
    )
    parser.add_argument(
        "--summary_md",
        type=str,
        default=None,
        help="Optional path for EXPERIMENTS_SUMMARY.md (defaults to <output_dir>/EXPERIMENTS_SUMMARY.md).",
    )
    args = parser.parse_args()

    root = Path(args.metrics_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = Path(args.summary_md) if args.summary_md else (out_dir / "EXPERIMENTS_SUMMARY.md")

    master: Dict[str, Any] = {
        "DocUNet": {},
        "UDIR": {},
        "WarpDoc": {},
        "WarpDoc_crop": {},
        "DIR300": {},
        "DocReal": {},
        "Ablations": {"UDIR": {}, "WarpDoc": {}, "DocUNet": {}, "WarpDoc_crop": {}},
    }

    # 1. Table I(a): DocUNet & UDIR
    t1a_rows: List[Dict[str, Any]] = []
    for doc_m, udir_m, label in TABLE1_DOCUNET_UDIR_METHODS:
        d_res = load_flat_method(root / "DocUnet" / doc_m) if doc_m else None
        u_res = load_flat_method(root / "UDIR" / udir_m) if udir_m else None
        if d_res:
            master["DocUNet"][label] = d_res
        if u_res:
            master["UDIR"][label] = u_res
        row = {"Method": label}
        for prefix, res in [("DocUNet", d_res), ("UDIR", u_res)]:
            for k in ["MS-SSIM", "LD", "AD", "AAD", "CER", "CER_std", "ED", "ACER", "ACER_std", "AED"]:
                v = res.get(k) if res else None
                if v is None and res and k in {"CER", "ED", "ACER", "AED"}:
                    v = res.get(f"{k}_mean")
                row[f"{prefix}_{k}"] = round(v, 6) if isinstance(v, float) else ""
        t1a_rows.append(row)
    write_csv(out_dir / "table1_docunet_udir.csv", list(t1a_rows[0].keys()), t1a_rows)

    # 2. Table I(b): WarpDoc & WarpDoc-Crop
    t1b_rows: List[Dict[str, Any]] = []
    per_cat_rows: List[Dict[str, Any]] = []
    for wd_m, wc_m, label in TABLE1_WARPDOC_METHODS:
        wd_res, wd_cats = load_warpdoc_method(root / "WarpDoc" / wd_m)
        wc_res, wc_cats = load_warpdoc_method(root / "WarpDoc_crop" / wc_m)
        if wd_res:
            master["WarpDoc"][label] = {"overall": wd_res, "per_category": wd_cats}
        if wc_res:
            master["WarpDoc_crop"][label] = {"overall": wc_res, "per_category": wc_cats}

        row = {"Method": label}
        for prefix, res in [("WarpDoc", wd_res), ("WarpDoc_crop", wc_res)]:
            for k in ["MS-SSIM", "LD", "AD", "AAD", "CER", "CER_std", "ED", "ACER", "ACER_std", "AED"]:
                v = res.get(k) if res else None
                if v is None and res and k in {"CER", "ED", "ACER", "AED"}:
                    v = res.get(f"{k}_mean")
                row[f"{prefix}_{k}"] = round(v, 6) if isinstance(v, float) else ""
        t1b_rows.append(row)

        for bname, cats in [("WarpDoc", wd_cats), ("WarpDoc_crop", wc_cats)]:
            for cat in WARPDOC_CATEGORIES:
                if cat in cats:
                    crow = {"Benchmark": bname, "Method": label, "Category": cat}
                    for k in ["MS-SSIM", "LD", "AD", "AAD", "CER", "CER_std", "ED", "ACER", "ACER_std", "AED"]:
                        v = cats[cat].get(k)
                        if v is None and k in {"CER", "ED", "ACER", "AED"}:
                            v = cats[cat].get(f"{k}_mean")
                        crow[k] = round(v, 6) if isinstance(v, float) else ""
                    per_cat_rows.append(crow)

    write_csv(out_dir / "table1_warpdoc_warpdoc_crop.csv", list(t1b_rows[0].keys()), t1b_rows)
    if per_cat_rows:
        write_csv(out_dir / "warpdoc_per_category.csv", list(per_cat_rows[0].keys()), per_cat_rows)

    # 3. Table I(c): DIR300 & DocReal
    t1c_rows: List[Dict[str, Any]] = []
    for d3_m, dr_m, label in TABLE1_DIR300_DOCREAL_METHODS:
        d3_res = load_flat_method(root / "DIR300" / d3_m) if d3_m else None
        dr_res = load_flat_method(root / "DocReal" / dr_m) if dr_m else None
        if d3_res:
            master["DIR300"][label] = d3_res
        if dr_res:
            master["DocReal"][label] = dr_res
        row = {"Method": label}
        for prefix, res in [("DIR300", d3_res), ("DocReal", dr_res)]:
            for k in ["MS-SSIM", "LD", "AD", "AAD", "CER", "CER_std", "ED", "ACER", "ACER_std", "AED"]:
                v = res.get(k) if res else None
                if v is None and res and k in {"CER", "ED", "ACER", "AED"}:
                    v = res.get(f"{k}_mean")
                row[f"{prefix}_{k}"] = round(v, 6) if isinstance(v, float) else ""
        t1c_rows.append(row)
    write_csv(out_dir / "table1_dir300_docreal.csv", list(t1c_rows[0].keys()), t1c_rows)

    # 4. Table II: Ablations on UDIR & WarpDoc (+ DocUNet/WarpDoc_crop component variants)
    ablation_specs = [
        ("Model_Ablation", "L-Net only (L)", "Model_ablation/L"),
        ("Model_Ablation", "C-Net only (C)", "Model_ablation/C"),
        ("Model_Ablation", "L-Net + F-Net (LF)", "Model_ablation/LF"),
        ("Model_Ablation", "C-Net + F-Net (CF)", "Model_ablation/CF"),
        ("Model_Ablation", "Full L+C+F (adaptive)", "adaptive_iter"),
        ("LNet_Ablation", "Grid (no affine norm)", "LNet_ablation/grid"),
        ("LNet_Ablation", "Similarity transform", "LNet_ablation/similarity"),
        ("LNet_Ablation", "Perspective transform", "LNet_Ablation/perspective"),
        ("LNet_Ablation", "Affine transform (Ours)", "adaptive_iter"),
        ("Loss_Ablation", "Without L_Affine", "Loss_ablation/without"),
        ("Loss_Ablation", "With L_Affine (Ours)", "adaptive_iter"),
        ("Iter_Ablation", "Iter 0 (C-Net only)", "Iter_ablation/iter0"),
        ("Iter_Ablation", "Iter 1", "Iter_ablation/iter1"),
        ("Iter_Ablation", "Iter 2", "Iter_ablation/iter2"),
        ("Iter_Ablation", "Iter 3", "Iter_ablation/iter3"),
        ("Iter_Ablation", "Iter 4", "Iter_ablation/iter4"),
        ("Iter_Ablation", "Iter 5", "Iter_ablation/iter5"),
        ("Iter_Ablation", "Adaptive stopping (Ours)", "adaptive_iter"),
    ]
    t2_rows: List[Dict[str, Any]] = []
    for group, label, rel_sub in ablation_specs:
        u_res = load_flat_method(root / "UDIR" / "OURS" / rel_sub)
        wd_res, _ = load_warpdoc_method(root / "WarpDoc" / "OURS" / rel_sub)
        if u_res:
            master["Ablations"]["UDIR"][label] = u_res
        if wd_res:
            master["Ablations"]["WarpDoc"][label] = wd_res
        row = {"Group": group, "Variant": label}
        for prefix, res in [("UDIR", u_res), ("WarpDoc", wd_res)]:
            for k in ["MS-SSIM", "LD", "AD", "AAD", "CER", "CER_std", "ED", "ACER", "ACER_std", "AED"]:
                v = res.get(k) if res else None
                if v is None and res and k in {"CER", "ED", "ACER", "AED"}:
                    v = res.get(f"{k}_mean")
                row[f"{prefix}_{k}"] = round(v, 6) if isinstance(v, float) else ""
        t2_rows.append(row)

    # Extra component ablations in DocUNet / WarpDoc_crop (OURS_LC, OURS_LF, OURS_CF)
    for var_dir, label in [("OURS_LC", "L+C (OURS_LC)"), ("OURS_LF", "L+F (OURS_LF)"), ("OURS_CF", "C+F (OURS_CF)")]:
        du = load_flat_method(root / "DocUnet" / var_dir)
        wc, _ = load_warpdoc_method(root / "WarpDoc_crop" / var_dir)
        if du:
            master["Ablations"]["DocUNet"][label] = du
        if wc:
            master["Ablations"]["WarpDoc_crop"][label] = wc

    write_csv(out_dir / "table2_ablations.csv", list(t2_rows[0].keys()), t2_rows)

    # 5. Table III: Commercial Products on UDIR
    t3_rows: List[Dict[str, Any]] = []
    for folder, label in TABLE3_PRODUCTS:
        res = load_flat_method(root / "UDIR" / folder)
        if res:
            master.setdefault("Commercial_UDIR", {})[label] = res
        row = {"Method": label}
        for k in ["MS-SSIM", "LD", "AD", "AAD", "CER", "CER_std", "ED", "ACER", "ACER_std", "AED"]:
            v = res.get(k) if res else None
            if v is None and res and k in {"CER", "ED", "ACER", "AED"}:
                v = res.get(f"{k}_mean")
            row[k] = round(v, 6) if isinstance(v, float) else ""
        t3_rows.append(row)
    write_csv(out_dir / "table3_commercial_products.csv", list(t3_rows[0].keys()), t3_rows)

    # 6. Write master JSON
    with open(out_dir / "all_metrics_master.json", "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)

    # 7. Render EXPERIMENTS_SUMMARY.md
    lines: List[str] = [
        "# ArbDR 实验评测结果汇总 (`EXPERIMENTS_SUMMARY.md`)\n",
        "> 本文档由 `ArbDR/scripts/aggregate_benchmark_metrics.py` 从 `Raw_Benchmark_Metrics/` 中的原始 `res.txt` 与 `ocr_res.json` 自动汇总生成，对应论文 **Tables I–III**。格式中括号内数值为样本标准差 `Mean (Std)`。\n",
        "\n---\n",
        "## 表 I(a)：DocUNet 与 UDIR 对比（对应论文 Table I 左半部分）\n",
        "| Method | DocUNet MS-SSIM↑ | DocUNet LD↓ | DocUNet AD↓ | DocUNet AAD↓ | DocUNet CER↓ | DocUNet ACER↓ | UDIR MS-SSIM-M↑ | UDIR LD-M↓ | UDIR AD-M↓ | UDIR AAD-M↓ | UDIR CER↓ | UDIR ACER↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, _, label in TABLE1_DOCUNET_UDIR_METHODS:
        d = master["DocUNet"].get(label)
        u = master["UDIR"].get(label)
        lines.append(
            f"| {label} | {fmt(d.get('MS-SSIM') if d else None)} | {fmt(d.get('LD') if d else None)} | {fmt(d.get('AD') if d else None)} | {fmt(d.get('AAD') if d else None)} | {fmt_mean_std(d, 'CER')} | {fmt_mean_std(d, 'ACER')} "
            f"| {fmt(u.get('MS-SSIM') if u else None)} | {fmt(u.get('LD') if u else None)} | {fmt(u.get('AD') if u else None)} | {fmt(u.get('AAD') if u else None)} | {fmt_mean_std(u, 'CER')} | {fmt_mean_std(u, 'ACER')} |"
        )

    lines.extend([
        "\n## 表 I(b)：WarpDoc 与 WarpDoc-Crop 6 类平均对比（对应论文 Table I 右半部分）\n",
        "| Method | WarpDoc MS-SSIM↑ | WarpDoc LD↓ | WarpDoc AD↓ | WarpDoc AAD↓ | WarpDoc CER↓ | WarpDoc ACER↓ | WarpDoc-Crop MS-SSIM↑ | WarpDoc-Crop LD↓ | WarpDoc-Crop AD↓ | WarpDoc-Crop AAD↓ | WarpDoc-Crop CER↓ | WarpDoc-Crop ACER↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, _, label in TABLE1_WARPDOC_METHODS:
        wd = master["WarpDoc"].get(label, {}).get("overall")
        wc = master["WarpDoc_crop"].get(label, {}).get("overall")
        lines.append(
            f"| {label} | {fmt(wd.get('MS-SSIM') if wd else None)} | {fmt(wd.get('LD') if wd else None)} | {fmt(wd.get('AD') if wd else None)} | {fmt(wd.get('AAD') if wd else None)} | {fmt_mean_std(wd, 'CER')} | {fmt_mean_std(wd, 'ACER')} "
            f"| {fmt(wc.get('MS-SSIM') if wc else None)} | {fmt(wc.get('LD') if wc else None)} | {fmt(wc.get('AD') if wc else None)} | {fmt(wc.get('AAD') if wc else None)} | {fmt_mean_std(wc, 'CER')} | {fmt_mean_std(wc, 'ACER')} |"
        )

    lines.extend([
        "\n## 表 I(c)：DIR300 与 DocReal 对比（对应论文 Table II / 扩展全边界与真实场景表）\n",
        "| Method | DIR300 MS-SSIM↑ | DIR300 LD↓ | DIR300 AD↓ | DIR300 AAD↓ | DIR300 CER↓ | DIR300 ACER↓ | DocReal MS-SSIM↑ | DocReal LD↓ | DocReal AD↓ | DocReal AAD↓ | DocReal CER↓ | DocReal ACER↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, _, label in TABLE1_DIR300_DOCREAL_METHODS:
        d3 = master["DIR300"].get(label)
        dr = master["DocReal"].get(label)
        lines.append(
            f"| {label} | {fmt(d3.get('MS-SSIM') if d3 else None)} | {fmt(d3.get('LD') if d3 else None)} | {fmt(d3.get('AD') if d3 else None)} | {fmt(d3.get('AAD') if d3 else None)} | {fmt_mean_std(d3, 'CER')} | {fmt_mean_std(d3, 'ACER')} "
            f"| {fmt(dr.get('MS-SSIM') if dr else None)} | {fmt(dr.get('LD') if dr else None)} | {fmt(dr.get('AD') if dr else None)} | {fmt(dr.get('AAD') if dr else None)} | {fmt_mean_std(dr, 'CER')} | {fmt_mean_std(dr, 'ACER')} |"
        )

    lines.extend([
        "\n## 表 II：UDIR 与 WarpDoc 消融实验汇总（模型结构 / L-Net 变换 / 仿射损失 / 迭代次数）\n",
        "| Ablation Group | Variant | UDIR MS-SSIM-M↑ | UDIR LD-M↓ | UDIR AAD-M↓ | UDIR CER↓ | UDIR ACER↓ | WarpDoc MS-SSIM↑ | WarpDoc LD↓ | WarpDoc AAD↓ | WarpDoc CER↓ | WarpDoc ACER↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for group, label, _ in ablation_specs:
        u = master["Ablations"]["UDIR"].get(label)
        w = master["Ablations"]["WarpDoc"].get(label)
        lines.append(
            f"| {group} | {label} | {fmt(u.get('MS-SSIM') if u else None)} | {fmt(u.get('LD') if u else None)} | {fmt(u.get('AAD') if u else None)} | {fmt_mean_std(u, 'CER')} | {fmt_mean_std(u, 'ACER')} "
            f"| {fmt(w.get('MS-SSIM') if w else None)} | {fmt(w.get('LD') if w else None)} | {fmt(w.get('AAD') if w else None)} | {fmt_mean_std(w, 'CER')} | {fmt_mean_std(w, 'ACER')} |"
        )

    lines.extend([
        "\n## 表 III：UDIR 上与商业文档矫正产品对比\n",
        "| Method | MS-SSIM-M↑ | LD-M↓ | AD-M↓ | AAD-M↓ | CER↓ | ACER↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, label in TABLE3_PRODUCTS:
        p = master.get("Commercial_UDIR", {}).get(label)
        lines.append(
            f"| {label} | {fmt(p.get('MS-SSIM') if p else None)} | {fmt(p.get('LD') if p else None)} | {fmt(p.get('AD') if p else None)} | {fmt(p.get('AAD') if p else None)} | {fmt_mean_std(p, 'CER')} | {fmt_mean_std(p, 'ACER')} |"
        )

    lines.extend([
        "\n## Notes\n",
        "- Values in parentheses denote sample standard deviations `Mean (Std)`.",
        "- Official benchmark speed (Model FPS / Total FPS) can be reproduced with `benchmark_fps.py`.",
    ])

    md_path.parent.mkdir(parents=True, exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Generated CSVs + master JSON in {out_dir}")
    print(f"Generated Markdown summary -> {md_path}")


if __name__ == "__main__":
    main()

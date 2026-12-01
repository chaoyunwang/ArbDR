"""
OCR and Layout-Aligned OCR (CER, ED, ACER, AED) evaluation suite (Paper Sec. III-B).
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import Levenshtein as lv
import cv2
import numpy as np
import pytesseract
from PIL import Image
from jiwer import cer
from tqdm import tqdm

from eval.raft.raft_utils import calculate_flow, initialize_raft_model

EVAL_DIR = Path(__file__).resolve().parent
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")

OCR_FILES_DIR300 = [
    5, 7, 8, 10, 12, 27, 28, 29, 31, 36, 53, 55, 60, 61, 62, 63, 64, 65, 66,
    67, 68, 69, 70, 71, 72, 73, 74, 85, 94, 96, 103, 107, 108, 111, 115, 126, 128, 129,
    130, 133, 135, 139, 140, 148, 149, 151, 159, 160, 161, 162, 163, 164, 165, 166, 167,
    169, 170, 173, 174, 177, 201, 202, 203, 205, 217, 218, 222, 223, 225, 227, 228, 237,
    238, 239, 264, 265, 266, 271, 273, 277, 278, 285, 286, 288, 291, 294, 295, 296, 298, 300,
]

OCR_FILES_UDIR = [
    2, 5, 17, 19, 20, 23, 31, 37, 38, 39, 40, 41, 43, 45, 47, 48, 51, 54, 57, 60, 61, 62,
    64, 65, 67, 68, 70, 75, 76, 77, 78, 80, 81, 83, 84, 85, 87, 88, 90, 91, 93, 96, 99, 100,
    101, 102, 103, 104, 105, 134, 137, 138, 140, 150, 151, 155, 158, 162, 163, 164, 165, 166,
    169, 170, 172, 173, 175, 177, 178, 182,
]

WARPDOC_OCR_LISTS = {
    "curved": [0, 6, 7, 11, 12, 24, 38, 43, 44, 63, 68, 74, 79, 83, 89, 92, 130, 132, 135, 153],
    "fold": [2, 12, 26, 34, 39, 44, 45, 46, 47, 50, 54, 60, 66, 67, 75, 77, 84, 92, 120, 157],
    "incomplete": [6, 8, 10, 12, 15, 23, 29, 31, 42, 44, 49, 53, 59, 60, 66, 67, 70, 74, 82, 158],
    "perspective": [1, 7, 9, 18, 19, 20, 26, 32, 35, 41, 45, 51, 52, 56, 57, 59, 61, 74, 81, 144],
    "random": [3, 5, 14, 23, 27, 29, 32, 34, 36, 40, 42, 43, 52, 54, 55, 62, 64, 70, 72, 78],
    "rotate": [0, 1, 4, 7, 10, 13, 19, 21, 27, 28, 31, 35, 38, 46, 52, 67, 72, 74, 82, 96],
}


def resolve_image_path(folder: str, stem: str, exts=IMAGE_EXTS) -> str:
    for ext in exts:
        candidate = os.path.join(folder, f"{stem}{ext}")
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"Image not found for stem '{stem}' in '{folder}' (tried {exts})")


def ocr_eval_file(filepath: str, scan_filepath: str, input_filepath: str, lang: str = "eng") -> Tuple[float, float]:
    """Conventional full-page OCR evaluation (CER and Edit Distance)."""
    with Image.open(input_filepath) as input_img:
        input_shape = input_img.size

    with Image.open(filepath) as our_img:
        ocr_text = pytesseract.image_to_string(our_img.resize(input_shape), config="--oem 1", lang=lang)
    with Image.open(scan_filepath) as scan_img:
        gt_text = pytesseract.image_to_string(scan_img.resize(input_shape), config="--oem 1", lang=lang)

    if not gt_text or gt_text.strip() == "":
        return 0.0, 0.0
    return float(cer(gt_text, ocr_text)), float(lv.distance(gt_text, ocr_text))


def _imread_color(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None and os.path.isfile(path):
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image '{path}'")
    return img


def ocr_eval_file_aligned(
    filepath: str,
    scan_filepath: str,
    input_filepath: str,
    raft_model,
    lang: str = "eng",
) -> Tuple[float, float]:
    """Layout-Aligned OCR evaluation (ACER and AED) using RAFT optical flow alignment."""
    input_img = _imread_color(input_filepath)
    our_img = _imread_color(filepath)
    scan_img = _imread_color(scan_filepath)

    h, w = input_img.shape[:2]
    target_size = (w, h)
    our_img = cv2.resize(our_img, target_size, interpolation=cv2.INTER_AREA)
    scan_img = cv2.resize(scan_img, target_size, interpolation=cv2.INTER_AREA)

    flow = calculate_flow(raft_model, scan_img, our_img)
    our_gray = cv2.cvtColor(our_img, cv2.COLOR_BGR2GRAY)
    scan_gray = cv2.cvtColor(scan_img, cv2.COLOR_BGR2GRAY)

    data = pytesseract.image_to_data(
        scan_gray, output_type=pytesseract.Output.DICT, config="--oem 1 --psm 3", lang=lang
    )
    valid_blocks = {
        bnum
        for lvl, text, bnum in zip(data["level"], data["text"], data["block_num"])
        if lvl == 5 and text.strip() != ""
    }
    blocks = [
        (left, top, bw, bh)
        for lvl, bnum, left, top, bw, bh in zip(
            data["level"], data["block_num"], data["left"], data["top"], data["width"], data["height"]
        )
        if lvl == 2 and bnum in valid_blocks
    ]

    gt_text_all = ""
    ocr_text_all = ""
    for x, y, bw, bh in blocks:
        scan_block = scan_gray[y : y + bh, x : x + bw]
        gt_block_txt = pytesseract.image_to_string(scan_block, config="--oem 1 --psm 6", lang=lang)
        if len(gt_block_txt.strip()) == 0:
            continue
        gt_text_all += gt_block_txt + "\n"

        flow_block = flow[y : y + bh, x : x + bw]
        y_coords, x_coords = np.indices(flow_block.shape[:2])
        mapped_x = (x_coords + x + flow_block[..., 0]).astype(int)
        mapped_y = (y_coords + y + flow_block[..., 1]).astype(int)

        valid_mask = (
            (mapped_x >= 0) & (mapped_x < target_size[0]) & (mapped_y >= 0) & (mapped_y < target_size[1])
        )
        if not np.any(valid_mask):
            continue

        min_x = max(0, int(np.min(mapped_x[valid_mask])))
        min_y = max(0, int(np.min(mapped_y[valid_mask])))
        max_x = min(target_size[0] - 1, int(np.max(mapped_x[valid_mask])))
        max_y = min(target_size[1] - 1, int(np.max(mapped_y[valid_mask])))

        dewarp_block = our_gray[min_y:max_y, min_x:max_x]
        if dewarp_block.size == 0:
            continue
        ocr_block_txt = pytesseract.image_to_string(dewarp_block, config="--oem 1 --psm 6", lang=lang)
        ocr_text_all += ocr_block_txt + "\n"

    if not gt_text_all or gt_text_all.strip() == "":
        return 0.0, 0.0
    return float(cer(gt_text_all, ocr_text_all)), float(lv.distance(gt_text_all, ocr_text_all))


def _summarize_ocr(records: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    vals = list(records.values())
    if not vals:
        return {k: 0.0 for k in ["cer", "cer_std", "ed", "ed_std", "acer", "acer_std", "aed", "aed_std"]}

    def _mean_std(key: str) -> Tuple[float, float]:
        arr = np.array([v[key] for v in vals], dtype=np.float64)
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        return float(np.nanmean(arr)), std

    cer_m, cer_s = _mean_std("CER")
    ed_m, ed_s = _mean_std("ED")
    acer_m, acer_s = _mean_std("ACER")
    aed_m, aed_s = _mean_std("AED")
    return {
        "cer": cer_m,
        "cer_std": cer_s,
        "ed": ed_m,
        "ed_std": ed_s,
        "acer": acer_m,
        "acer_std": acer_s,
        "aed": aed_m,
        "aed_std": aed_s,
        "count": len(vals),
    }


def _run_pairs(pairs: List[Tuple[str, str, str, str]], lang: str = "eng") -> Tuple[Dict[str, float], Dict]:
    raft_model = initialize_raft_model()
    dict_results: Dict[str, Dict[str, float]] = {}
    for key, pred_p, scan_p, inp_p in tqdm(pairs, desc=f"OCR eval ({lang})"):
        cer_val, ed_val = ocr_eval_file(pred_p, scan_p, inp_p, lang=lang)
        acer_val, aed_val = ocr_eval_file_aligned(pred_p, scan_p, inp_p, raft_model, lang=lang)
        dict_results[key] = {"CER": cer_val, "ED": ed_val, "ACER": acer_val, "AED": aed_val}
    return _summarize_ocr(dict_results), dict_results


def evaluate_ocr_benchmark(
    benchmark: str,
    gt_dir: str,
    pred_dir: str,
    input_dir: Optional[str] = None,
    category: Optional[str] = None,
    limit: int = 0,
) -> Tuple[Dict[str, float], Dict]:
    """
    Evaluate OCR and Layout-Aligned OCR metrics on one of:
    `docunet`, `udir`, `warpdoc`, `warpdoc_crop`, `dir300`, `docreal`.
    """
    b = benchmark.lower()
    pairs: List[Tuple[str, str, str, str]] = []
    lang = "eng"

    if b == "docunet":
        ocr_list_file = EVAL_DIR / "ocr_files.txt"
        with open(ocr_list_file, "r", encoding="utf-8") as f:
            stems = [line.strip().split("/")[-1] for line in f if line.strip()]
        inp_base = input_dir or os.path.join(os.path.dirname(gt_dir.rstrip("/\\")), "crop")
        for s in stems:
            for i in (1, 2):
                k = f"{s}_{i}"
                try:
                    pred_p = resolve_image_path(pred_dir, k)
                except FileNotFoundError:
                    pred_p = resolve_image_path(pred_dir, f"{k} copy")
                scan_p = resolve_image_path(gt_dir, s)
                inp_p = resolve_image_path(inp_base, f"{k} copy")
                pairs.append((k, pred_p, scan_p, inp_p))

    elif b == "udir":
        inp_base = input_dir or gt_dir.replace("scan", "images")
        for fid in OCR_FILES_UDIR:
            s = str(fid)
            pairs.append((s, resolve_image_path(pred_dir, s), resolve_image_path(gt_dir, s), resolve_image_path(inp_base, s)))

    elif b == "dir300":
        inp_base = input_dir or gt_dir.replace("gt", "dist")
        for fid in OCR_FILES_DIR300:
            s = str(fid)
            pairs.append((s, resolve_image_path(pred_dir, s), resolve_image_path(gt_dir, s), resolve_image_path(inp_base, s)))

    elif b == "docreal":
        lang = "chi_sim"
        inp_base = input_dir or gt_dir.replace("scanned", "distorted")
        for fid in range(1, 51):
            for i in (1, 2, 3, 4):
                k = f"{fid}_{i}"
                pairs.append((k, resolve_image_path(pred_dir, k), resolve_image_path(gt_dir, str(fid)), resolve_image_path(inp_base, k)))

    elif b in {"warpdoc", "warpdoc_crop"}:
        if not category or category not in WARPDOC_OCR_LISTS:
            raise ValueError(f"category must be one of {list(WARPDOC_OCR_LISTS.keys())} for {b}")
        inp_base = input_dir or gt_dir.replace("digital_margin", "image")
        for fid in WARPDOC_OCR_LISTS[category]:
            s = f"{fid:04d}"
            pairs.append((s, resolve_image_path(pred_dir, s), resolve_image_path(gt_dir, s), resolve_image_path(inp_base, s)))

    else:
        raise ValueError(f"Unsupported benchmark '{benchmark}'")

    if limit > 0:
        pairs = pairs[:limit]
    return _run_pairs(pairs, lang=lang)

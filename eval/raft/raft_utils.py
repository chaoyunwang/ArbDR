import os
from pathlib import Path
from typing import Optional

import cv2 as cv
import numpy as np

from eval.raft.raft import Raft

DEFAULT_RAFT_MODEL = Path(__file__).resolve().parent / "optical_flow_estimation_raft_2023aug.onnx"


def initialize_raft_model(model_path: Optional[str] = None) -> Optional[Raft]:
    path = str(model_path or DEFAULT_RAFT_MODEL)
    if not os.path.isfile(path):
        print(
            f"[ERROR] RAFT ONNX model not found at '{path}'. "
            "Run `python scripts/download_weights.py --raft` to download `optical_flow_estimation_raft_2023aug.onnx`."
        )
        return None
    try:
        return Raft(modelPath=path)
    except Exception as exc:
        print(f"[ERROR] Failed to initialize RAFT model at '{path}': {exc}")
        return None


def calculate_flow(raft_model: Raft, image1: np.ndarray, image2: np.ndarray) -> Optional[np.ndarray]:
    if raft_model is None:
        return None

    h, w = image1.shape[:2]
    low_res_flow = raft_model.infer(image1, image2)
    if low_res_flow is None:
        return None

    scale_h = float(h) / float(low_res_flow.shape[0])
    scale_w = float(w) / float(low_res_flow.shape[1])
    full_size_flow = cv.resize(low_res_flow, (w, h), interpolation=cv.INTER_LINEAR)
    full_size_flow[:, :, 0] *= scale_w
    full_size_flow[:, :, 1] *= scale_h
    return full_size_flow

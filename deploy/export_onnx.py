"""
Export ArbDR L-Net, C-Net, and F-Net stages to standalone FP32 (and optional INT8) ONNX models,
and verify exact numerical parity against PyTorch via ONNX Runtime.

Usage:
    python deploy/export_onnx.py --ckpt checkpoints/arbdr.pkl --output_dir deploy/models
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from arbdr.model import IMG_SIZE, ArbDRNet, load_arbdr_model


class _StageWrapper(nn.Module):
    def __init__(self, model: ArbDRNet, stage: str) -> None:
        super().__init__()
        self.model = model
        self.stage = stage

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stage == "lnet":
            return self.model.forward_lnet(x)
        if self.stage == "cnet":
            return self.model.forward_cnet(x)
        if self.stage == "fnet":
            return self.model.forward_fnet(x)
        raise ValueError(f"Unknown stage '{self.stage}'")


def export_and_verify_stage(
    model: ArbDRNet,
    stage: str,
    onnx_path: Path,
    opset: int = 17,
    quantize_int8: bool = False,
) -> None:
    wrapper = _StageWrapper(model, stage).eval()
    dummy = torch.rand(1, 3, IMG_SIZE[1], IMG_SIZE[0], dtype=torch.float32)

    with torch.no_grad():
        torch_out = wrapper(dummy).cpu().numpy()

    export_kwargs = dict(
        f=str(onnx_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["grid2d"],
    )
    try:
        torch.onnx.export(wrapper, dummy, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, **export_kwargs)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["grid2d"], {"image": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[EXPORTED] {onnx_path.name:18s} | {mb:6.2f} MB | PyTorch vs ORT max_abs_diff={max_diff:.2e}")
    if max_diff >= 1e-3:
        raise RuntimeError(f"Parity check failed for {onnx_path.name}: max_diff={max_diff}")

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q_path = onnx_path.with_name(onnx_path.stem + "_int8.onnx")
        quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QUInt8)
        qsess = ort.InferenceSession(str(q_path), providers=["CPUExecutionProvider"])
        q_out = qsess.run(["grid2d"], {"image": dummy.numpy()})[0]
        q_diff = float(np.max(np.abs(torch_out - q_out)))
        q_mb = q_path.stat().st_size / (1024 * 1024)
        print(f"  [INT8]   {q_path.name:18s} | {q_mb:6.2f} MB | PyTorch vs INT8 max_abs_diff={q_diff:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ArbDR stages to ONNX for CPU deployment.")
    parser.add_argument("--ckpt", type=str, default=str(ROOT_DIR / "checkpoints" / "arbdr.pkl"))
    parser.add_argument("--output_dir", type=str, default=str(Path(__file__).resolve().parent / "models"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--quantize_int8", action="store_true", help="Also export weight-only INT8 variants.")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt_path}'. Run `python scripts/download_weights.py` first."
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_arbdr_model(str(ckpt_path), device="cpu", strict=True).eval()
    for stage in ("lnet", "cnet", "fnet"):
        export_and_verify_stage(
            model=model,
            stage=stage,
            onnx_path=out_dir / f"arbdr_{stage}.onnx",
            opset=args.opset,
            quantize_int8=args.quantize_int8,
        )
    print(f"All ONNX models saved cleanly to {out_dir}")


if __name__ == "__main__":
    main()

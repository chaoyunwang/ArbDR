"""
Zero-extra-dependency Online CPU Inference Web Service + Project Page Host for ArbDR.

Serves the static academic project page (`docs/`) at `/` and provides CORS-enabled
REST endpoints (`/api/health`, `/api/rectify`) backed by `ArbDROnnxEngine` (ONNX Runtime CPU).

Usage:
    python deploy/web_server.py --port 7860 --threads 8
    python deploy/web_server.py --host 0.0.0.0 --port 7860 --threads 2 --auto_download
"""

import argparse
import base64
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Dict, Optional

import cv2
import numpy as np

DEPLOY_DIR = Path(__file__).resolve().parent
ROOT_DIR = DEPLOY_DIR.parent
DOCS_DIR = ROOT_DIR / "docs"
for p in (str(DEPLOY_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from infer_onnx import ArbDROnnxEngine


def _encode_data_url(img_bgr: np.ndarray, ext: str = ".jpg", quality: int = 92) -> str:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext.lower() in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, img_bgr, params)
    if not ok:
        raise RuntimeError(f"Failed to encode image as {ext}")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    mime = "image/jpeg" if ext.lower() in {".jpg", ".jpeg"} else "image/png"
    return f"data:{mime};base64,{b64}"


def _resize_max_side(img_bgr: np.ndarray, max_side: int) -> np.ndarray:
    if max_side <= 0:
        return img_bgr
    h, w = img_bgr.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img_bgr
    scale = float(max_side) / float(m)
    return cv2.resize(img_bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def _decode_image_payload(raw_body: bytes) -> np.ndarray:
    data = json.loads(raw_body.decode("utf-8"))
    b64 = str(data.get("image_base64", "")).strip()
    if not b64:
        raise ValueError("Missing 'image_base64' in request JSON.")
    if "," in b64 and b64.startswith("data:"):
        b64 = b64.split(",", 1)[1]
    img_bytes = base64.b64decode(b64)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode image bytes.")
    return img_bgr, data


class ArbDRWebState:
    def __init__(self, engine: ArbDROnnxEngine, num_threads: int, max_upload_mb: float) -> None:
        self.engine = engine
        self.lock = threading.Lock()
        self.num_threads = num_threads
        self.max_upload_bytes = int(max_upload_mb * 1024 * 1024)


class ArbDRRequestHandler(SimpleHTTPRequestHandler):
    server_version = "ArbDR-ONNX-CPU/1.0"

    def __init__(self, *args, state: ArbDRWebState, directory: str, **kwargs) -> None:
        self.state = state
        super().__init__(*args, directory=directory, **kwargs)

    def end_headers(self) -> None:
        path_only = getattr(self, "path", "").split("?", 1)[0]
        if path_only.startswith("/api/") or path_only in {"", "/"} or path_only.endswith((".html", ".css", ".js")):
            self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path_only = self.path.split("?", 1)[0]
        if path_only == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "engine": "ArbDR ONNX Runtime CPU",
                    "threads": self.state.num_threads,
                    "models_ready": True,
                },
            )
            return
        super().do_GET()

    def do_POST(self) -> None:
        path_only = self.path.split("?", 1)[0]
        if path_only != "/api/rectify":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path_only}"})
            return

        try:
            content_len = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return

        if content_len <= 0 or content_len > self.state.max_upload_bytes:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE if content_len > self.state.max_upload_bytes else HTTPStatus.BAD_REQUEST,
                {"error": f"Payload size {content_len} bytes out of allowed range (max {self.state.max_upload_bytes} bytes)."},
            )
            return

        raw_body = self.rfile.read(content_len)
        try:
            img_bgr, data = _decode_image_payload(raw_body)
            mode = str(data.get("mode", "adaptive")).lower()
            if mode not in {"adaptive", "fast"}:
                mode = "adaptive"
            return_stages = bool(data.get("return_stages", True))
            max_iter = max(0, min(5, int(data.get("max_iter", 5))))
            fast_mode = mode == "fast"

            with self.state.lock:
                res = self.state.engine.rectify(
                    img_bgr,
                    max_iter=max_iter,
                    iter_mode="fixed" if fast_mode else "adaptive",
                    fast_mode=fast_mode,
                    return_intermediates=return_stages,
                )

            h_out, w_out = res["rectified_bgr"].shape[:2]
            resp: Dict[str, Any] = {
                "status": "ok",
                "mode": mode,
                "width": int(w_out),
                "height": int(h_out),
                "iters_used": int(res["iters_used"]),
                "entropy_trace": res.get("entropy_trace", []),
                "num_lines": int(res.get("num_lines", 0)),
                "stop_reason": res.get("stop_reason", mode),
                "timing_ms": {k: round(float(v), 2) for k, v in res["timing_ms"].items()},
                "rectified_base64": _encode_data_url(res["rectified_bgr"], ext=".png"),
            }
            if return_stages and res.get("stage1_bgr") is not None and res.get("stage2_bgr") is not None:
                resp["stage1_base64"] = _encode_data_url(_resize_max_side(res["stage1_bgr"], 1000), ext=".jpg", quality=88)
                resp["stage2_base64"] = _encode_data_url(_resize_max_side(res["stage2_bgr"], 1000), ext=".jpg", quality=88)

            self._send_json(HTTPStatus.OK, resp)
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def ensure_models_available(model_dir: Path, auto_download: bool) -> None:
    expected = ("arbdr_lnet.onnx", "arbdr_cnet.onnx", "arbdr_fnet.onnx")
    if all((model_dir / fn).is_file() for fn in expected):
        return
    if not auto_download:
        raise FileNotFoundError(
            f"Missing ONNX models under '{model_dir}'. Run `python scripts/download_weights.py --onnx` or pass `--auto_download`."
        )
    print("[INFO] ONNX weights missing; downloading from GitHub Releases...")
    cmd = [sys.executable, str(ROOT_DIR / "scripts" / "download_weights.py"), "--onnx"]
    base_url = os.environ.get("ARBDR_MODEL_BASE_URL", "").strip()
    if base_url:
        cmd.extend(["--base_url", base_url])
    subprocess.check_call(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description="ArbDR Online CPU Inference Web Server & Project Page")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    parser.add_argument("--model_dir", type=str, default=str(DEPLOY_DIR / "models"))
    parser.add_argument("--docs_dir", type=str, default=str(DOCS_DIR))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("ARBDR_THREADS", "0")), help="ONNX intra-op threads (0 = half cores).")
    parser.add_argument("--max_upload_mb", type=float, default=15.0)
    parser.add_argument("--auto_download", action="store_true", help="Auto-download ONNX weights if missing.")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    ensure_models_available(model_dir, auto_download=args.auto_download)
    effective_threads = args.threads if args.threads > 0 else max(1, (os.cpu_count() or 4) // 2)
    print(f"Loading ArbDROnnxEngine from {model_dir} (threads={effective_threads})...")
    engine = ArbDROnnxEngine(model_dir=str(model_dir), num_threads=effective_threads)
    state = ArbDRWebState(engine=engine, num_threads=effective_threads, max_upload_mb=args.max_upload_mb)

    handler_cls = partial(ArbDRRequestHandler, state=state, directory=str(args.docs_dir))
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(f"ArbDR Web Service running at http://{args.host}:{args.port}/ (docs: {args.docs_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ArbDR Web Service.")
        server.server_close()


if __name__ == "__main__":
    main()

"""
Download and verify pretrained ArbDR, CPU ONNX, and RAFT ONNX weights.

Primary mirror: Hugging Face Model Hub `Chao-Yun/ArbDR` (`--source hf`, tried first in `--source auto`).
Fallback mirror: GitHub Releases `v1.0.0` (`--source github`).

Usage:
    python scripts/download_weights.py                # Download arbdr.pkl
    python scripts/download_weights.py --onnx         # Download CPU ONNX models
    python scripts/download_weights.py --raft         # Download RAFT ONNX only
    python scripts/download_weights.py --all          # Download arbdr.pkl + CPU ONNX + RAFT ONNX
    python scripts/download_weights.py --verify_only  # Verify existing local SHA256 checksums
"""

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BASE_URL = "https://github.com/chaoyunwang/ArbDR/releases/download/v1.0.0"
HF_BASE_URL = "https://huggingface.co/Chao-Yun/ArbDR/resolve/main"

ASSETS: Dict[str, Dict[str, str]] = {
    "arbdr": {
        "filename": "arbdr.pkl",
        "hf_path": "arbdr.pkl",
        "dest": "checkpoints/arbdr.pkl",
        "sha256": "20e23c409fe9df1fc7cb9e6566a2164399ba3b54b2fc830d9dc0d5ccb4f1f26c",
    },
    "raft": {
        "filename": "optical_flow_estimation_raft_2023aug.onnx",
        "hf_path": "optical_flow_estimation_raft_2023aug.onnx",
        "dest": "eval/raft/optical_flow_estimation_raft_2023aug.onnx",
        "sha256": "a50a1130f4b83fce0e3132e6f4503e28fbc652bf8d0239a47bd4687f148252be",
    },
    "onnx": {
        "filename": "arbdr_onnx_cpu.zip",
        "hf_prefix": "onnx",
        "dest": "deploy/models",
        "sha256": "22f0199cbf988bba03ef4fc0aed1049e4f7c782984cbe5a3210162c52cf9efb1",
    },
}

ONNX_EXPECTED_FILES = ("arbdr_lnet.onnx", "arbdr_cnet.onnx", "arbdr_fnet.onnx")
ONNX_SHA256 = {
    "arbdr_lnet.onnx": "9f18453c365465f45572d9506d551d1c5bedc0ff33731e8d0693be59ac647e18",
    "arbdr_cnet.onnx": "1554c78b77d255fa2e1f2906b295f92fc4d98667ea927240ca143730398721ec",
    "arbdr_fnet.onnx": "dfcec19e898859628c2eaea59cc6b4d8854f5038ee599a78de869851c2103cdd",
}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_asset(key: str) -> bool:
    if key == "onnx":
        mdir = ROOT_DIR / ASSETS["onnx"]["dest"]
        ok = True
        for fn in ONNX_EXPECTED_FILES:
            p = mdir / fn
            if not p.is_file():
                print(f"[MISSING] deploy/models/{fn}")
                ok = False
            else:
                digest = compute_sha256(p)
                expected = ONNX_SHA256[fn]
                mb = p.stat().st_size / (1024 * 1024)
                if digest.lower() != expected.lower():
                    print(f"[MISMATCH] deploy/models/{fn}: got {digest}, expected {expected}")
                    ok = False
                else:
                    print(f"[OK] deploy/models/{fn} ({mb:.2f} MB, sha256={digest[:16]}...)")
        return ok

    info = ASSETS[key]
    dest = ROOT_DIR / info["dest"]
    if not dest.is_file():
        print(f"[MISSING] {info['dest']}")
        return False
    digest = compute_sha256(dest)
    expected = info["sha256"]
    if digest.lower() != expected.lower():
        print(f"[MISMATCH] {info['dest']}: got {digest}, expected {expected}")
        return False
    mb = dest.stat().st_size / (1024 * 1024)
    print(f"[OK] {info['dest']} ({mb:.2f} MB, sha256={digest[:16]}...)")
    return True


def _download_with_progress(url: str, dest: Path) -> None:
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    print(f"Downloading {url} -> {dest}")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            pct = min(100.0, block_num * block_size * 100.0 / total_size)
            sys.stdout.write(f"\r  {pct:5.1f}%")
            sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, str(tmp_path), reporthook=_progress)
        print()
        shutil.move(str(tmp_path), str(dest))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _download_onnx_from_hf(mdir: Path, hf_url: str) -> None:
    prefix = f"{hf_url.rstrip('/')}/{ASSETS['onnx']['hf_prefix']}"
    for fn in ONNX_EXPECTED_FILES:
        _download_with_progress(f"{prefix}/{fn}", mdir / fn)


def download_asset(key: str, base_url: str, hf_url: str = HF_BASE_URL, source: str = "auto", force: bool = False) -> None:
    info = ASSETS[key]
    url = f"{base_url.rstrip('/')}/{info['filename']}"

    if key == "onnx":
        mdir = ROOT_DIR / info["dest"]
        mdir.mkdir(parents=True, exist_ok=True)
        if not force and all((mdir / fn).is_file() for fn in ONNX_EXPECTED_FILES):
            if verify_asset("onnx"):
                return
            print("[WARN] Re-downloading corrupted ONNX files...")
        if source in {"auto", "hf"}:
            try:
                _download_onnx_from_hf(mdir, hf_url)
                if verify_asset("onnx"):
                    return
            except Exception as exc:
                if source == "hf":
                    raise
                print(f"[WARN] Hugging Face download failed ({exc}); falling back to GitHub Releases...")
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / info["filename"]
            _download_with_progress(url, zip_path)
            digest = compute_sha256(zip_path)
            if digest.lower() != info["sha256"].lower():
                raise RuntimeError(f"Checksum mismatch for {info['filename']}: {digest}")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(mdir)
        if not verify_asset("onnx"):
            raise RuntimeError("Downloaded ONNX files failed SHA256 verification.")
        return

    dest = ROOT_DIR / info["dest"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and not force:
        if verify_asset(key):
            return
        print(f"[WARN] Re-downloading corrupted file: {dest}")

    hf_file_url = f"{hf_url.rstrip('/')}/{info['hf_path']}"
    if source == "hf":
        _download_with_progress(hf_file_url, dest)
    elif source == "github":
        _download_with_progress(url, dest)
    else:
        try:
            _download_with_progress(hf_file_url, dest)
        except Exception as exc:
            print(f"[WARN] Hugging Face download failed ({exc}); falling back to GitHub Releases...")
            _download_with_progress(url, dest)

    if not verify_asset(key):
        raise RuntimeError(f"Downloaded file {dest} failed SHA256 verification.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify ArbDR pretrained weights.")
    parser.add_argument("--all", action="store_true", help="Download arbdr.pkl, CPU ONNX models, and RAFT ONNX.")
    parser.add_argument("--onnx", action="store_true", help="Download CPU ONNX deployment models.")
    parser.add_argument("--raft", action="store_true", help="Download RAFT ONNX model only.")
    parser.add_argument("--verify_only", action="store_true", help="Verify existing weights without downloading.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if checksum matches.")
    parser.add_argument("--source", type=str, default="auto", choices=["auto", "github", "hf"], help="Download mirror source.")
    parser.add_argument("--base_url", type=str, default=DEFAULT_BASE_URL, help="GitHub Releases base URL.")
    parser.add_argument("--hf_url", type=str, default=HF_BASE_URL, help="Hugging Face Model Repo base URL.")
    args = parser.parse_args()

    if args.verify_only:
        ok = True
        for k in ("arbdr", "raft"):
            if (ROOT_DIR / ASSETS[k]["dest"]).is_file():
                ok = verify_asset(k) and ok
            else:
                print(f"[SKIP] {ASSETS[k]['dest']} not present locally.")
        mdir = ROOT_DIR / ASSETS["onnx"]["dest"]
        if any((mdir / fn).is_file() for fn in ONNX_EXPECTED_FILES):
            ok = verify_asset("onnx") and ok
        else:
            print("[SKIP] deploy/models/*.onnx not present locally.")
        if not ok:
            sys.exit(1)
        return

    if args.all:
        targets = ["arbdr", "onnx", "raft"]
    else:
        targets = []
        if args.onnx:
            targets.append("onnx")
        if args.raft:
            targets.append("raft")
        if not targets:
            targets = ["arbdr"]

    for k in targets:
        download_asset(k, args.base_url, hf_url=args.hf_url, source=args.source, force=args.force)


if __name__ == "__main__":
    main()

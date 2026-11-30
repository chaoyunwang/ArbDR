"""Prepare a self-contained, immediately pushable Hugging Face Spaces Docker bundle for ArbDR.

Usage:
    python deploy/huggingface_space/prepare_space.py --output ../06_HuggingFace_Space_Bundle
"""

import argparse
from pathlib import Path
import shutil

HF_DIR = Path(__file__).resolve().parent
DEPLOY_DIR = HF_DIR.parent
ROOT_DIR = DEPLOY_DIR.parent

GITATTRIBUTES_CONTENT = """*.onnx filter=lfs diff=lfs merge=lfs -text
*.png filter=lfs diff=lfs merge=lfs -text
*.jpg filter=lfs diff=lfs merge=lfs -text
*.jpeg filter=lfs diff=lfs merge=lfs -text
"""

REQUIRED_ONNX = ("arbdr_lnet.onnx", "arbdr_cnet.onnx", "arbdr_fnet.onnx")


def build_space_bundle(output_dir: Path, overwrite: bool = True) -> None:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Target directory already exists: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Root Space metadata & Dockerfile
    shutil.copy2(HF_DIR / "Dockerfile", output_dir / "Dockerfile")
    shutil.copy2(HF_DIR / "README.md", output_dir / "README.md")
    (output_dir / ".gitattributes").write_text(GITATTRIBUTES_CONTENT, encoding="utf-8")

    # 2. Inference engine, web server & ONNX models (skip __pycache__ & huggingface_space)
    def _ignore_deploy(_src: str, names):
        return [n for n in names if n in {"__pycache__", "huggingface_space"} or n.endswith(".pyc")]

    shutil.copytree(DEPLOY_DIR, output_dir / "deploy", ignore=_ignore_deploy)

    # 3. Static project page & scripts/download_weights.py fallback
    shutil.copytree(ROOT_DIR / "docs", output_dir / "docs")
    (output_dir / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT_DIR / "scripts" / "download_weights.py", output_dir / "scripts" / "download_weights.py")

    # 4. Verify required files
    missing_onnx = [fn for fn in REQUIRED_ONNX if not (output_dir / "deploy" / "models" / fn).is_file()]
    if missing_onnx:
        print(f"[WARN] Bundle created without ONNX weights ({missing_onnx}); container will rely on --auto_download.")
    else:
        print(f"[OK] Self-contained ONNX weights bundled: {', '.join(REQUIRED_ONNX)}")

    required_root = ["Dockerfile", "README.md", ".gitattributes", "deploy/web_server.py", "docs/index.html"]
    for rel in required_root:
        if not (output_dir / rel).is_file():
            raise RuntimeError(f"Bundle validation failed: missing {rel}")
    print(f"[OK] Ready-to-push Hugging Face Space bundle created at: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build self-contained Hugging Face Space Docker bundle.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT_DIR.parent / "06_HuggingFace_Space_Bundle"),
        help="Destination folder for the Space bundle.",
    )
    parser.add_argument("--no_overwrite", action="store_true")
    args = parser.parse_args()

    out = Path(args.output).resolve()
    build_space_bundle(out, overwrite=not args.no_overwrite)
    print("\nNext steps to deploy live on Hugging Face Spaces (Free CPU tier):")
    print("  1. hf auth login")
    print("  2. hf repo create arbdr-demo --repo-type space --space_sdk docker")
    print(f"  3. hf upload <YOUR_USERNAME>/arbdr-demo \"{out}\" . --repo-type space")


if __name__ == "__main__":
    main()

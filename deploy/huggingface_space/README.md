---
title: ArbDR — Document Rectification
emoji: 📄
colorFrom: red
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
---

# ArbDR Online CPU Demo (Hugging Face Static Space + In-Browser ONNX WASM)

Official IEEE TMM 2026 project page and zero-cost live in-browser CPU rectification studio for:

> **Cascaded Robust Rectification for Arbitrary Document Images**  
> Code: https://github.com/chaoyunwang/ArbDR  
> Space Page: https://huggingface.co/spaces/Chao-Yun/ArbDR  
> Direct Full-Page Demo: https://chao-yun-arbdr.static.hf.space/  
> Official Weights Hub (`arbdr.pkl`, ONNX, RAFT): https://huggingface.co/Chao-Yun/ArbDR

## How It Works (Zero Server Cost)

- On Hugging Face Static Spaces and GitHub Pages, `docs/static/browser_onnx.js` downloads the official FP32 ONNX weights (`arbdr_lnet.onnx`, `arbdr_cnet.onnx`, `arbdr_fnet.onnx`) from `https://huggingface.co/Chao-Yun/ArbDR`, caches them in your browser, and executes all 3 cascaded stages (`L-Net -> C-Net -> F-Net`) locally via `onnxruntime-web` WebAssembly.
- When running `python deploy/web_server.py --port 7860` locally (or self-hosting Docker via `deploy/huggingface_space/Dockerfile`), the studio automatically connects to the multi-threaded Python ONNX Runtime backend.

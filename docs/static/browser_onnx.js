/**
 * ArbDR Pure In-Browser CPU ONNX Inference Engine (onnxruntime-web WASM SIMD).
 *
 * Mirrors `deploy/geometry_np.py` and `deploy/infer_onnx.py` in pure TypedArrays
 * so static hosts (Hugging Face Static Space & GitHub Pages) run live CPU
 * rectification directly in the visitor's browser with zero server cost.
 */
(() => {
  const MODEL_BASE_URL = "https://huggingface.co/Chao-Yun/ArbDR/resolve/main/onnx";
  const CACHE_NAME = "arbdr-onnx-models-v1";
  const ORT_VERSION = "1.20.1";
  const ORT_CDNS = [
    `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`,
    `https://unpkg.com/onnxruntime-web@${ORT_VERSION}/dist/`,
  ];

  const IMG_W = 488;
  const IMG_H = 712;
  const GRID_H = 45;
  const GRID_W = 31;
  const GRID_PTS = GRID_H * GRID_W;
  const MAX_BROWSER_SIDE = 1600;

  let ortLoadPromise = null;
  const sessionCache = new Map();
  const baseGrid = makeBaseGrid(GRID_H, GRID_W);

  function loadScript(url) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = url;
      s.async = true;
      s.onload = () => resolve();
      s.onerror = () => reject(new Error(`Failed to load ${url}`));
      document.head.appendChild(s);
    });
  }

  async function ensureOrtLoaded(onStatus) {
    if (window.ort) return window.ort;
    if (!ortLoadPromise) {
      ortLoadPromise = (async () => {
        let lastErr = null;
        for (const base of ORT_CDNS) {
          try {
            if (onStatus) onStatus("Loading ONNX Runtime WebAssembly engine...");
            await loadScript(`${base}ort.wasm.min.js`);
            if (window.ort) {
              window.ort.env.wasm.numThreads = 1;
              window.ort.env.wasm.proxy = false;
              window.ort.env.wasm.wasmPaths = base;
              return window.ort;
            }
          } catch (err) {
            lastErr = err;
          }
        }
        throw lastErr || new Error("Unable to load onnxruntime-web");
      })();
    }
    return ortLoadPromise;
  }

  async function fetchModelBytes(filename, label, onStatus) {
    const url = `${MODEL_BASE_URL}/${filename}`;
    if ("caches" in window) {
      try {
        const cache = await caches.open(CACHE_NAME);
        const cached = await cache.match(url);
        if (cached && cached.ok) {
          const buf = await cached.arrayBuffer();
          if (buf.byteLength > 1024 * 1024) {
            return new Uint8Array(buf);
          }
        }
      } catch (_) {}
    }

    if (onStatus) onStatus(`Downloading ${label} weights (cached after 1st run)...`);
    const resp = await fetch(url, { mode: "cors" });
    if (!resp.ok) {
      throw new Error(`Failed to fetch ${filename}: HTTP ${resp.status}`);
    }

    const total = Number(resp.headers.get("Content-Length") || "0");
    let bytes;
    if (resp.body && total > 0) {
      const reader = resp.body.getReader();
      const chunks = [];
      let received = 0;
      let lastPct = -1;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;
        const pct = Math.min(100, Math.floor((received / total) * 100));
        if (onStatus && pct >= lastPct + 10) {
          lastPct = pct;
          const mb = (received / (1024 * 1024)).toFixed(1);
          const totMb = (total / (1024 * 1024)).toFixed(1);
          onStatus(`Downloading ${label}: ${mb} / ${totMb} MB (${pct}%)`);
        }
      }
      bytes = new Uint8Array(received);
      let offset = 0;
      for (const c of chunks) {
        bytes.set(c, offset);
        offset += c.byteLength;
      }
    } else {
      bytes = new Uint8Array(await resp.arrayBuffer());
    }

    if ("caches" in window) {
      try {
        const cache = await caches.open(CACHE_NAME);
        await cache.put(
          url,
          new Response(bytes, {
            headers: { "Content-Type": "application/octet-stream" },
          })
        );
      } catch (_) {}
    }
    return bytes;
  }

  async function getSession(filename, label, onStatus) {
    if (sessionCache.has(filename)) return sessionCache.get(filename);
    const ort = await ensureOrtLoaded(onStatus);
    const bytes = await fetchModelBytes(filename, label, onStatus);
    if (onStatus) onStatus(`Compiling ${label} WebAssembly session...`);
    const sess = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    sessionCache.set(filename, sess);
    return sess;
  }

  function makeBaseGrid(gh, gw) {
    const out = new Float32Array(gh * gw * 2);
    const dx = gw > 1 ? 2.0 / (gw - 1) : 0.0;
    const dy = gh > 1 ? 2.0 / (gh - 1) : 0.0;
    let idx = 0;
    for (let y = 0; y < gh; y++) {
      const vy = -1.0 + y * dy;
      for (let x = 0; x < gw; x++) {
        out[idx++] = -1.0 + x * dx;
        out[idx++] = vy;
      }
    }
    return out;
  }

  function nchwGridToHW2(data) {
    const out = new Float32Array(GRID_PTS * 2);
    for (let i = 0; i < GRID_PTS; i++) {
      out[i * 2] = data[i];
      out[i * 2 + 1] = data[GRID_PTS + i];
    }
    return out;
  }

  function resizeRGBAToNCHW(srcRgba, srcW, srcH, targetW, targetH) {
    const c1 = document.createElement("canvas");
    c1.width = srcW;
    c1.height = srcH;
    const ctx1 = c1.getContext("2d");
    ctx1.putImageData(new ImageData(new Uint8ClampedArray(srcRgba), srcW, srcH), 0, 0);

    const c2 = document.createElement("canvas");
    c2.width = targetW;
    c2.height = targetH;
    const ctx2 = c2.getContext("2d");
    ctx2.imageSmoothingEnabled = true;
    ctx2.imageSmoothingQuality = "high";
    ctx2.drawImage(c1, 0, 0, targetW, targetH);
    const resized = ctx2.getImageData(0, 0, targetW, targetH).data;
    return rgbaToNCHW(resized, targetW, targetH);
  }

  function rgbaToNCHW(rgba, w, h) {
    const plane = w * h;
    const out = new Float32Array(3 * plane);
    const inv255 = 1.0 / 255.0;
    for (let i = 0, p = 0; i < plane; i++, p += 4) {
      out[i] = rgba[p] * inv255;
      out[plane + i] = rgba[p + 1] * inv255;
      out[2 * plane + i] = rgba[p + 2] * inv255;
    }
    return out;
  }

  function solveLinear3x3(mat, rhs) {
    // Gauss-Jordan in Float64 for 3x3 matrix and 2 RHS columns
    const a = [
      [mat[0], mat[1], mat[2], rhs[0], rhs[1]],
      [mat[3], mat[4], mat[5], rhs[2], rhs[3]],
      [mat[6], mat[7], mat[8], rhs[4], rhs[5]],
    ];
    for (let col = 0; col < 3; col++) {
      let piv = col;
      for (let r = col + 1; r < 3; r++) {
        if (Math.abs(a[r][col]) > Math.abs(a[piv][col])) piv = r;
      }
      if (piv !== col) {
        const tmp = a[col];
        a[col] = a[piv];
        a[piv] = tmp;
      }
      const div = a[col][col] || 1e-12;
      for (let j = col; j < 5; j++) a[col][j] /= div;
      for (let r = 0; r < 3; r++) {
        if (r === col) continue;
        const factor = a[r][col];
        for (let j = col; j < 5; j++) a[r][j] -= factor * a[col][j];
      }
    }
    return [a[0][3], a[1][3], a[2][3], a[0][4], a[1][4], a[2][4]];
  }

  function invertAffine3x3(m) {
    const a = m[0], b = m[1], c = m[2];
    const d = m[3], e = m[4], f = m[5];
    const det = a * e - b * d;
    const safeDet = Math.abs(det) < 1e-12 ? (det >= 0 ? 1e-12 : -1e-12) : det;
    const inv = 1.0 / safeDet;
    return new Float32Array([
      e * inv,
      -b * inv,
      (b * f - c * e) * inv,
      -d * inv,
      a * inv,
      (c * d - a * f) * inv,
    ]);
  }

  function recAffineFromGrid(gridHW2, margin = 0.03, eps = 1e-8) {
    let maskSum = 0;
    const mask = new Uint8Array(GRID_PTS);
    for (let i = 0; i < GRID_PTS; i++) {
      const sx = gridHW2[i * 2];
      const sy = gridHW2[i * 2 + 1];
      if (sx >= -1.0 && sx <= 1.0 && sy >= -1.0 && sy <= 1.0) {
        mask[i] = 1;
        maskSum++;
      }
    }
    const useAll = maskSum < 3;

    const xtx = new Float64Array(9);
    const xty = new Float64Array(6);
    const dx = 2.0 / (GRID_W - 1);
    const dy = 2.0 / (GRID_H - 1);

    let idx = 0;
    for (let gy = 0; gy < GRID_H; gy++) {
      const dvy = -1.0 + gy * dy;
      for (let gx = 0; gx < GRID_W; gx++, idx++) {
        if (!useAll && !mask[idx]) continue;
        const dvx = -1.0 + gx * dx;
        const sx = gridHW2[idx * 2];
        const sy = gridHW2[idx * 2 + 1];
        xtx[0] += sx * sx;
        xtx[1] += sx * sy;
        xtx[2] += sx;
        xtx[4] += sy * sy;
        xtx[5] += sy;
        xtx[8] += 1.0;

        xty[0] += sx * dvx;
        xty[1] += sx * dvy;
        xty[2] += sy * dvx;
        xty[3] += sy * dvy;
        xty[4] += dvx;
        xty[5] += dvy;
      }
    }
    xtx[3] = xtx[1];
    xtx[6] = xtx[2];
    xtx[7] = xtx[5];
    xtx[0] += eps;
    xtx[4] += eps;
    xtx[8] += eps;

    const [a00, a01, a02, a10, a11, a12] = solveLinear3x3(xtx, xty);
    const denom = 1.0 + eps;

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < GRID_PTS; i++) {
      const sx = gridHW2[i * 2];
      const sy = gridHW2[i * 2 + 1];
      const nx = (a00 * sx + a01 * sy + a02) / denom;
      const ny = (a10 * sx + a11 * sy + a12) / denom;
      if (nx < minX) minX = nx;
      if (nx > maxX) maxX = nx;
      if (ny < minY) minY = ny;
      if (ny > maxY) maxY = ny;
    }

    const scX = 2.0 / (maxX - minX + eps);
    const scY = 2.0 / (maxY - minY + eps);
    const trX = -scX * minX - 1.0;
    const trY = -scY * minY - 1.0;
    const sxEff = scX * (1.0 - 2.0 * margin);
    const syEff = scY * (1.0 - 2.0 * margin);

    const aFinal = [
      sxEff * a00,
      sxEff * a01,
      sxEff * a02 + trX,
      syEff * a10,
      syEff * a11,
      syEff * a12 + trY,
    ];
    return invertAffine3x3(aFinal);
  }

  function convertGridToOriginalAffine(g1, hInv) {
    const out = new Float32Array(GRID_PTS * 2);
    const h00 = hInv[0], h01 = hInv[1], h02 = hInv[2];
    const h10 = hInv[3], h11 = hInv[4], h12 = hInv[5];
    for (let i = 0; i < GRID_PTS; i++) {
      const x = g1[i * 2];
      const y = g1[i * 2 + 1];
      out[i * 2] = h00 * x + h01 * y + h02;
      out[i * 2 + 1] = h10 * x + h11 * y + h12;
    }
    return out;
  }

  function reflect101(idx, size) {
    if (size <= 1) return 0;
    const period = 2 * (size - 1);
    const mod = ((idx % period) + period) % period;
    return mod >= size ? period - mod : mod;
  }

  function composeGrids(cumulative, local) {
    const out = new Float32Array(GRID_PTS * 2);
    const sxScale = 0.5 * (GRID_W - 1);
    const syScale = 0.5 * (GRID_H - 1);
    for (let i = 0; i < GRID_PTS; i++) {
      const px = (local[i * 2] + 1.0) * sxScale;
      const py = (local[i * 2 + 1] + 1.0) * syScale;
      const x0Raw = Math.floor(px);
      const y0Raw = Math.floor(py);
      const wx = px - x0Raw;
      const wy = py - y0Raw;

      const x0 = reflect101(x0Raw, GRID_W);
      const x1 = reflect101(x0Raw + 1, GRID_W);
      const y0 = reflect101(y0Raw, GRID_H);
      const y1 = reflect101(y0Raw + 1, GRID_H);

      const i00 = (y0 * GRID_W + x0) * 2;
      const i01 = (y0 * GRID_W + x1) * 2;
      const i10 = (y1 * GRID_W + x0) * 2;
      const i11 = (y1 * GRID_W + x1) * 2;

      const w00 = (1.0 - wx) * (1.0 - wy);
      const w01 = wx * (1.0 - wy);
      const w10 = (1.0 - wx) * wy;
      const w11 = wx * wy;

      out[i * 2] =
        cumulative[i00] * w00 + cumulative[i01] * w01 + cumulative[i10] * w10 + cumulative[i11] * w11;
      out[i * 2 + 1] =
        cumulative[i00 + 1] * w00 +
        cumulative[i01 + 1] * w01 +
        cumulative[i10 + 1] * w10 +
        cumulative[i11 + 1] * w11;
    }
    return out;
  }

  function sampleRGBABilinear(src, srcW, srcH, mx, my, dst, dstIdx) {
    if (mx < 0.0 || mx > srcW - 1 || my < 0.0 || my > srcH - 1) {
      dst[dstIdx] = 0;
      dst[dstIdx + 1] = 0;
      dst[dstIdx + 2] = 0;
      dst[dstIdx + 3] = 255;
      return;
    }
    const x0 = mx | 0;
    const y0 = my | 0;
    const x1 = x0 + 1 < srcW ? x0 + 1 : x0;
    const y1 = y0 + 1 < srcH ? y0 + 1 : y0;
    const fx = mx - x0;
    const fy = my - y0;
    const w00 = (1.0 - fx) * (1.0 - fy);
    const w01 = fx * (1.0 - fy);
    const w10 = (1.0 - fx) * fy;
    const w11 = fx * fy;

    const p00 = (y0 * srcW + x0) * 4;
    const p01 = (y0 * srcW + x1) * 4;
    const p10 = (y1 * srcW + x0) * 4;
    const p11 = (y1 * srcW + x1) * 4;

    dst[dstIdx] = (src[p00] * w00 + src[p01] * w01 + src[p10] * w10 + src[p11] * w11 + 0.5) | 0;
    dst[dstIdx + 1] =
      (src[p00 + 1] * w00 + src[p01 + 1] * w01 + src[p10 + 1] * w10 + src[p11 + 1] * w11 + 0.5) | 0;
    dst[dstIdx + 2] =
      (src[p00 + 2] * w00 + src[p01 + 2] * w01 + src[p10 + 2] * w10 + src[p11 + 2] * w11 + 0.5) | 0;
    dst[dstIdx + 3] = 255;
  }

  function affineWarpRGBA(srcRgba, srcW, srcH, hInv, outW, outH) {
    const out = new Uint8ClampedArray(outW * outH * 4);
    const h00 = hInv[0], h01 = hInv[1], h02 = hInv[2];
    const h10 = hInv[3], h11 = hInv[4], h12 = hInv[5];
    const halfX = 0.5 * Math.max(srcW - 1, 1);
    const halfY = 0.5 * Math.max(srcH - 1, 1);
    const dx = outW > 1 ? 2.0 / (outW - 1) : 0.0;
    const dy = outH > 1 ? 2.0 / (outH - 1) : 0.0;

    let d = 0;
    for (let y = 0; y < outH; y++) {
      const gy = -1.0 + y * dy;
      const baseX = h01 * gy + h02;
      const baseY = h11 * gy + h12;
      for (let x = 0; x < outW; x++, d += 4) {
        const gx = -1.0 + x * dx;
        const mx = (h00 * gx + baseX + 1.0) * halfX;
        const my = (h10 * gx + baseY + 1.0) * halfY;
        sampleRGBABilinear(srcRgba, srcW, srcH, mx, my, out, d);
      }
    }
    return out;
  }

  function bilinearUnwarpRGBA(srcRgba, srcW, srcH, gridHW2, outW, outH) {
    // Separable align_corners=True grid upsampling
    const hInterp = new Float32Array(GRID_H * outW * 2);
    const xStep = outW > 1 ? (GRID_W - 1) / (outW - 1) : 0.0;
    for (let ox = 0; ox < outW; ox++) {
      const fx = ox * xStep;
      const x0 = fx | 0;
      const x1 = x0 + 1 < GRID_W ? x0 + 1 : x0;
      const wx = fx - x0;
      const omx = 1.0 - wx;
      for (let gy = 0; gy < GRID_H; gy++) {
        const s0 = (gy * GRID_W + x0) * 2;
        const s1 = (gy * GRID_W + x1) * 2;
        const d = (gy * outW + ox) * 2;
        hInterp[d] = gridHW2[s0] * omx + gridHW2[s1] * wx;
        hInterp[d + 1] = gridHW2[s0 + 1] * omx + gridHW2[s1 + 1] * wx;
      }
    }

    const out = new Uint8ClampedArray(outW * outH * 4);
    const halfX = 0.5 * Math.max(srcW - 1, 1);
    const halfY = 0.5 * Math.max(srcH - 1, 1);
    const yStep = outH > 1 ? (GRID_H - 1) / (outH - 1) : 0.0;

    let d = 0;
    for (let oy = 0; oy < outH; oy++) {
      const fy = oy * yStep;
      const y0 = fy | 0;
      const y1 = y0 + 1 < GRID_H ? y0 + 1 : y0;
      const wy = fy - y0;
      const omy = 1.0 - wy;
      const row0 = y0 * outW * 2;
      const row1 = y1 * outW * 2;
      for (let ox = 0; ox < outW; ox++, d += 4) {
        const c = ox * 2;
        const nx = hInterp[row0 + c] * omy + hInterp[row1 + c] * wy;
        const ny = hInterp[row0 + c + 1] * omy + hInterp[row1 + c + 1] * wy;
        const mx = (nx + 1.0) * halfX;
        const my = (ny + 1.0) * halfY;
        sampleRGBABilinear(srcRgba, srcW, srcH, mx, my, out, d);
      }
    }
    return out;
  }

  function rgbaToDataUrl(rgba, w, h, mime = "image/png", quality = 0.9, maxPreviewSide = 0) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    c.getContext("2d").putImageData(new ImageData(rgba, w, h), 0, 0);
    if (maxPreviewSide > 0 && Math.max(w, h) > maxPreviewSide) {
      const sc = maxPreviewSide / Math.max(w, h);
      const pw = Math.max(1, Math.round(w * sc));
      const ph = Math.max(1, Math.round(h * sc));
      const c2 = document.createElement("canvas");
      c2.width = pw;
      c2.height = ph;
      const ctx2 = c2.getContext("2d");
      ctx2.imageSmoothingEnabled = true;
      ctx2.imageSmoothingQuality = "high";
      ctx2.drawImage(c, 0, 0, pw, ph);
      return c2.toDataURL(mime, quality);
    }
    return c.toDataURL(mime, quality);
  }

  function decodeDataUrl(dataUrl) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        let w = img.naturalWidth || img.width;
        let h = img.naturalHeight || img.height;
        if (Math.max(w, h) > MAX_BROWSER_SIDE) {
          const sc = MAX_BROWSER_SIDE / Math.max(w, h);
          w = Math.max(1, Math.round(w * sc));
          h = Math.max(1, Math.round(h * sc));
        }
        const c = document.createElement("canvas");
        c.width = w;
        c.height = h;
        const ctx = c.getContext("2d");
        ctx.drawImage(img, 0, 0, w, h);
        const rgba = ctx.getImageData(0, 0, w, h).data;
        resolve({ rgba, width: w, height: h });
      };
      img.onerror = () => reject(new Error("Could not decode input image."));
      img.src = dataUrl;
    });
  }

  async function rectifyDataUrl(dataUrl, options = {}) {
    const { mode = "adaptive", returnStages = true, onStatus = null } = options;
    const t0 = performance.now();
    const { rgba, width, height } = await decodeDataUrl(dataUrl);

    const ort = await ensureOrtLoaded(onStatus);
    const lnetSess = await getSession("arbdr_lnet.onnx", "Stage 1 L-Net (30 MB)", onStatus);
    const cnetSess = await getSession("arbdr_cnet.onnx", "Stage 2 C-Net (30 MB)", onStatus);
    const fnetSess = await getSession("arbdr_fnet.onnx", "Stage 3 F-Net (30 MB)", onStatus);

    // Stage 1: L-Net
    if (onStatus) onStatus("Running Stage 1 (L-Net canonical affine) in browser WASM...");
    let ts = performance.now();
    const inpL = resizeRGBAToNCHW(rgba, width, height, IMG_W, IMG_H);
    const resL = await lnetSess.run({ image: new ort.Tensor("float32", inpL, [1, 3, IMG_H, IMG_W]) });
    const ptsL = nchwGridToHW2(resL.grid2d.data);
    const hInv = recAffineFromGrid(ptsL, 0.03);
    const o0Rgba = affineWarpRGBA(rgba, width, height, hInv, IMG_W, IMG_H);
    const lnetMs = performance.now() - ts;

    // Stage 2: C-Net
    if (onStatus) onStatus("Running Stage 2 (C-Net coarse unwarping) in browser WASM...");
    ts = performance.now();
    const inpC = rgbaToNCHW(o0Rgba, IMG_W, IMG_H);
    const resC = await cnetSess.run({ image: new ort.Tensor("float32", inpC, [1, 3, IMG_H, IMG_W]) });
    const g1 = nchwGridToHW2(resC.grid2d.data);
    let currentGrid = convertGridToOriginalAffine(g1, hInv);
    const cnetMs = performance.now() - ts;

    // Stage 3: F-Net refinement
    const iters = mode === "fast" ? 1 : 2;
    if (onStatus) onStatus(`Running Stage 3 (F-Net ×${iters}) in browser WASM...`);
    ts = performance.now();
    for (let it = 0; it < iters; it++) {
      const unwarp712 = bilinearUnwarpRGBA(rgba, width, height, currentGrid, IMG_W, IMG_H);
      const inpF = rgbaToNCHW(unwarp712, IMG_W, IMG_H);
      const resF = await fnetSess.run({ image: new ort.Tensor("float32", inpF, [1, 3, IMG_H, IMG_W]) });
      const localBm = nchwGridToHW2(resF.grid2d.data);
      currentGrid = composeGrids(currentGrid, localBm);
    }
    const fnetMs = performance.now() - ts;

    // Final single-step high-resolution remap
    if (onStatus) onStatus("Rendering native-resolution rectified image...");
    ts = performance.now();
    const finalRgba = bilinearUnwarpRGBA(rgba, width, height, currentGrid, width, height);
    const rectifiedUrl = rgbaToDataUrl(finalRgba, width, height, "image/png");
    const remapMs = performance.now() - ts;

    let stage1Url = null;
    let stage2Url = null;
    if (returnStages) {
      const s1Rgba = affineWarpRGBA(rgba, width, height, hInv, width, height);
      const s2Rgba = bilinearUnwarpRGBA(rgba, width, height, convertGridToOriginalAffine(g1, hInv), width, height);
      stage1Url = rgbaToDataUrl(s1Rgba, width, height, "image/jpeg", 0.88, 960);
      stage2Url = rgbaToDataUrl(s2Rgba, width, height, "image/jpeg", 0.88, 960);
    }

    const totalMs = performance.now() - t0;
    return {
      status: "ok",
      engine: "browser_wasm",
      width,
      height,
      iters_used: iters,
      entropy_trace: [],
      num_lines: 0,
      stop_reason: mode === "fast" ? "browser_fast_1iter" : "browser_fixed_2iter",
      timing_ms: {
        lnet_ms: Math.round(lnetMs * 100) / 100,
        cnet_ms: Math.round(cnetMs * 100) / 100,
        fnet_ms: Math.round(fnetMs * 100) / 100,
        remap_ms: Math.round(remapMs * 100) / 100,
        total_ms: Math.round(totalMs * 100) / 100,
      },
      rectified_base64: rectifiedUrl,
      stage1_base64: stage1Url,
      stage2_base64: stage2Url,
    };
  }

  window.ArbDRBrowserEngine = {
    MODEL_BASE_URL,
    rectifyDataUrl,
  };
})();

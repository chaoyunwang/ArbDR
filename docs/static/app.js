(() => {
  // Optional hosted FastAPI/HTTP CPU backend (leave blank to use free in-browser ONNX WASM).
  const DEFAULT_HOSTED_BACKEND = "";

  const DEMO_ASSETS = {
    docunet: {
      title: "DocUNet Curved Page",
      input: "static/demos/docunet_input.jpg",
      stage1: "static/demos/docunet_stage1.jpg",
      stage2: "static/demos/docunet_stage2.jpg",
      final: "static/demos/docunet_final.jpg",
      meta: { width: 1050, height: 1405, iters_used: 3, total_ms: 1485.8 },
    },
    udir: {
      title: "UDIR Incomplete Boundary",
      input: "static/demos/udir_input.jpg",
      stage1: "static/demos/udir_stage1.jpg",
      stage2: "static/demos/udir_stage2.jpg",
      final: "static/demos/udir_final.jpg",
      meta: { width: 775, height: 485, iters_used: 2, total_ms: 1011.8 },
    },
    warpdoc: {
      title: "WarpDoc Cluttered Scene",
      input: "static/demos/warpdoc_input.jpg",
      stage1: "static/demos/warpdoc_stage1.jpg",
      stage2: "static/demos/warpdoc_stage2.jpg",
      final: "static/demos/warpdoc_final.jpg",
      meta: { width: 1050, height: 1400, iters_used: 1, total_ms: 2176.4 },
    },
  };

  fetch("static/demos/demo_meta.json")
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (!data) return;
      for (const k of Object.keys(DEMO_ASSETS)) {
        if (data[k]) {
          DEMO_ASSETS[k].meta = {
            width: data[k].width,
            height: data[k].height,
            iters_used: data[k].iters_used,
            total_ms: data[k].timing_ms?.total_ms ?? 0,
            timing_ms: data[k].timing_ms,
          };
        }
      }
    })
    .catch(() => {});

  // -------- Optical Curtain Slider Controller --------
  function bindCurtain(frameEl) {
    if (!frameEl) return;
    const after = frameEl.querySelector(".curtain-after");
    const divider = frameEl.querySelector(".curtain-divider");
    const handle = frameEl.querySelector(".curtain-handle");
    let pct = 50;

    const render = (p) => {
      pct = Math.max(2, Math.min(98, p));
      after.style.clipPath = `inset(0 0 0 ${pct}%)`;
      divider.style.left = `${pct}%`;
      handle.style.left = `${pct}%`;
    };
    render(pct);

    const updateFromClientX = (clientX) => {
      const rect = frameEl.getBoundingClientRect();
      if (rect.width <= 0) return;
      render(((clientX - rect.left) / rect.width) * 100);
    };

    let dragging = false;
    frameEl.addEventListener("pointerdown", (e) => {
      dragging = true;
      frameEl.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    });
    frameEl.addEventListener("pointermove", (e) => {
      if (dragging) updateFromClientX(e.clientX);
    });
    const stop = () => {
      dragging = false;
    };
    frameEl.addEventListener("pointerup", stop);
    frameEl.addEventListener("pointercancel", stop);

    frameEl.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        render(pct - 4);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        render(pct + 4);
      }
    });
  }

  bindCurtain(document.getElementById("hero-curtain"));
  bindCurtain(document.getElementById("demo-curtain"));

  // -------- Hero Interactive Optical Teaser (Defaults to WarpDoc) --------
  const heroBefore = document.getElementById("hero-before-img");
  const heroAfter = document.getElementById("hero-after-img");
  const heroStageTitle = document.getElementById("hero-stage-title");
  const heroStage1 = document.getElementById("hero-stage-1");
  const heroStage2 = document.getElementById("hero-stage-2");
  const heroStage3 = document.getElementById("hero-stage-3");

  document.querySelectorAll("[data-hero-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-hero-sample");
      const item = DEMO_ASSETS[key];
      if (!item) return;
      document.querySelectorAll("[data-hero-sample]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      heroBefore.src = item.input;
      heroAfter.src = item.final;
      heroStage1.src = item.stage1;
      heroStage2.src = item.stage2;
      heroStage3.src = item.final;
      if (heroStageTitle) {
        heroStageTitle.textContent = `Cascaded Stages · ${item.title} (Click stage to zoom)`;
      }
    });
  });

  // -------- Unified Tab Switcher --------
  function bindTabGroup(groupAttr, scopeSelector) {
    const buttons = document.querySelectorAll(`[${groupAttr}]`);
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.getAttribute(groupAttr);
        const container = btn.closest(scopeSelector) || document;
        container.querySelectorAll(`[${groupAttr}]`).forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const panelTargets = Array.from(container.querySelectorAll(`[${groupAttr}]`)).map((b) =>
          b.getAttribute(groupAttr)
        );
        panelTargets.forEach((id) => {
          const panel = document.getElementById(id);
          if (panel) panel.classList.toggle("active", id === targetId);
        });
      });
    });
  }

  bindTabGroup("data-proto-tab", ".insight-pair");
  bindTabGroup("data-gallery-tab", "#results");
  bindTabGroup("data-result-tab", ".drawer-body");
  bindTabGroup("data-usage-tab", "#usage");

  // -------- Lightbox --------
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxCap = document.getElementById("lightbox-caption");

  const openLightbox = (src, alt) => {
    if (!src) return;
    lightboxImg.src = src;
    lightboxImg.alt = alt || "Expanded preview";
    if (lightboxCap) lightboxCap.textContent = alt || "";
    lightbox.classList.add("open");
  };

  document.addEventListener("click", (e) => {
    const img = e.target.closest(".paper-figure img, .film-card img, .hero-stage-card img");
    if (img) openLightbox(img.src, img.alt);
  });

  lightbox?.addEventListener("click", () => lightbox.classList.remove("open"));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") lightbox?.classList.remove("open");
  });

  // -------- BibTeX & Usage Copy --------
  const copyBtn = document.getElementById("copy-bib-btn");
  const bibText = document.getElementById("bibtex-code");
  copyBtn?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(bibText.textContent.trim());
      copyBtn.textContent = "Copied!";
      setTimeout(() => {
        copyBtn.textContent = "Copy BibTeX";
      }, 1800);
    } catch {
      copyBtn.textContent = "Select & Ctrl+C";
    }
  });

  const copyUsageBtn = document.getElementById("copy-usage-btn");
  copyUsageBtn?.addEventListener("click", async () => {
    const activePre = document.querySelector("#usage .tab-panel.active pre");
    if (!activePre) return;
    try {
      await navigator.clipboard.writeText(activePre.textContent.trim());
      copyUsageBtn.textContent = "Copied!";
      setTimeout(() => {
        copyUsageBtn.textContent = "Copy Commands";
      }, 1800);
    } catch {
      copyUsageBtn.textContent = "Select & Ctrl+C";
    }
  });

  // -------- Darkroom Live CPU Studio (#demo) --------
  const statusBadge = document.getElementById("backend-status");
  const statusText = document.getElementById("backend-status-text");
  const backendInput = document.getElementById("backend-url-input");
  const saveBackendBtn = document.getElementById("backend-save-btn");

  const fileInput = document.getElementById("demo-file-input");
  const uploadBtn = document.getElementById("demo-dropzone");
  const stageDrop = document.getElementById("demo-stage-drop");
  const runBtn = document.getElementById("demo-run-btn");
  const downloadBtn = document.getElementById("demo-download-btn");
  const showStagesChk = document.getElementById("demo-show-stages");
  const modeButtons = document.querySelectorAll("[data-demo-mode]");
  const viewButtons = document.querySelectorAll("[data-demo-view]");

  const curtainView = document.getElementById("demo-curtain-view");
  const sideView = document.getElementById("demo-side-view");
  const demoBefore = document.getElementById("demo-before-img");
  const demoAfter = document.getElementById("demo-after-img");
  const sideBefore = document.getElementById("demo-side-before");
  const sideAfter = document.getElementById("demo-side-after");

  const stageGrid = document.getElementById("demo-stage-grid");
  const stageInputImg = document.getElementById("stage-img-input");
  const stage1Img = document.getElementById("stage-img-1");
  const stage2Img = document.getElementById("stage-img-2");
  const stageFinalImg = document.getElementById("stage-img-final");

  const teleTotal = document.getElementById("tele-total");
  const teleIters = document.getElementById("tele-iters");
  const teleBreakdown = document.getElementById("tele-breakdown");
  const teleRes = document.getElementById("tele-res");
  const demoMsg = document.getElementById("demo-message");

  const params = new URLSearchParams(window.location.search);
  const queryApi = (params.get("api") || "").trim();
  const forceBrowser = params.get("engine") === "browser";
  const savedApi = (localStorage.getItem("arbdr_backend_url") || "").trim();
  const host = window.location.hostname;
  const isLocalServerHost =
    window.location.protocol !== "file:" && (host === "127.0.0.1" || host === "localhost");
  let backendUrl = forceBrowser
    ? ""
    : queryApi || savedApi || (isLocalServerHost ? "" : DEFAULT_HOSTED_BACKEND);
  if (queryApi) localStorage.setItem("arbdr_backend_url", queryApi);
  if (backendInput) backendInput.value = backendUrl;
  let activeEngine = "browser"; // "server" | "browser" | "none"
  let currentMode = "adaptive";
  let currentInputDataUrl = null;
  let activeSampleKey = "udir";

  function setBrowserEngineReady() {
    if (window.ArbDRBrowserEngine) {
      activeEngine = "browser";
      statusBadge.classList.add("online");
      statusText.textContent = "Browser ONNX Ready (WASM CPU · Free)";
    } else {
      activeEngine = "none";
      statusBadge.classList.remove("online");
      statusText.textContent = "Static Preview (connect CPU server)";
    }
  }

  async function checkBackendHealth() {
    if (!statusBadge || !statusText) return;
    if (forceBrowser) {
      setBrowserEngineReady();
      return;
    }
    const shouldProbeServer = Boolean(backendUrl.trim()) || isLocalServerHost;
    if (shouldProbeServer) {
      try {
        const base = backendUrl.trim().replace(/\/+$/, "");
        const url = base ? `${base}/api/health` : "/api/health";
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), 2500);
        const res = await fetch(url, { signal: ctrl.signal });
        clearTimeout(timer);
        if (res.ok) {
          const info = await res.json();
          if (info && info.models_ready) {
            activeEngine = "server";
            statusBadge.classList.add("online");
            statusText.textContent = `Live CPU ONNX Server (${info.threads || "auto"} threads)`;
            return;
          }
        }
      } catch (_) {}
    }
    setBrowserEngineReady();
  }

  checkBackendHealth();
  saveBackendBtn?.addEventListener("click", () => {
    backendUrl = (backendInput?.value || "").trim();
    localStorage.setItem("arbdr_backend_url", backendUrl);
    checkBackendHealth();
  });

  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      currentMode = btn.getAttribute("data-demo-mode") || "adaptive";
      modeButtons.forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  viewButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.getAttribute("data-demo-view") || "split";
      viewButtons.forEach((b) => b.classList.toggle("active", b === btn));
      const isSide = mode === "side";
      curtainView?.classList.toggle("hidden", isSide);
      sideView?.classList.toggle("active", isSide);
    });
  });

  function showTelemetry({ total_ms, iters_used, timing_ms, width, height }) {
    teleTotal.textContent = total_ms ? `${total_ms} ms` : "Precomputed";
    teleIters.textContent = `${iters_used ?? "—"} iters`;
    if (timing_ms) {
      teleBreakdown.textContent = `${Math.round(timing_ms.lnet_ms)} / ${Math.round(timing_ms.cnet_ms)} / ${Math.round(timing_ms.fnet_ms)} ms`;
    } else {
      teleBreakdown.textContent = "L / C / F";
    }
    teleRes.textContent = width && height ? `${width}×${height}` : "—";
  }

  function applyResult({ beforeSrc, finalSrc, stage1Src, stage2Src, meta }) {
    demoBefore.src = beforeSrc;
    demoAfter.src = finalSrc;
    if (sideBefore) sideBefore.src = beforeSrc;
    if (sideAfter) sideAfter.src = finalSrc;

    stageInputImg.src = beforeSrc;
    stage1Img.src = stage1Src || finalSrc;
    stage2Img.src = stage2Src || finalSrc;
    stageFinalImg.src = finalSrc;
    stageGrid.style.display = showStagesChk?.checked ? "grid" : "none";

    downloadBtn.href = finalSrc;
    downloadBtn.style.display = "inline-flex";
    if (meta) showTelemetry(meta);
  }

  showStagesChk?.addEventListener("change", () => {
    stageGrid.style.display = showStagesChk.checked ? "grid" : "none";
  });

  async function urlToDataUrl(url) {
    const resp = await fetch(url);
    const blob = await resp.blob();
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = reject;
      reader.readAsDataURL(blob);
    });
  }

  async function runInferenceOnDataUrl(dataUrl, fallbackSampleKey = null) {
    if (activeEngine === "none") {
      if (fallbackSampleKey && DEMO_ASSETS[fallbackSampleKey]) {
        const s = DEMO_ASSETS[fallbackSampleKey];
        applyResult({
          beforeSrc: s.input,
          finalSrc: s.final,
          stage1Src: s.stage1,
          stage2Src: s.stage2,
          meta: s.meta,
        });
        demoMsg.textContent = "Showing precomputed stage outputs. Launch `python deploy/web_server.py` for live uploads.";
        return;
      }
      demoBefore.src = dataUrl;
      demoAfter.src = dataUrl;
      if (sideBefore) sideBefore.src = dataUrl;
      if (sideAfter) sideAfter.src = dataUrl;
      demoMsg.textContent = "Live CPU backend not connected. Run `python deploy/web_server.py --port 7860` or configure API URL below.";
      return;
    }

    runBtn.disabled = true;
    runBtn.textContent = "Running...";
    try {
      let payload;
      if (activeEngine === "server") {
        demoMsg.textContent = `Running ONNX Runtime CPU server (${currentMode} mode)...`;
        const base = backendUrl.trim().replace(/\/+$/, "");
        const endpoint = base ? `${base}/api/rectify` : "/api/rectify";
        const resp = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image_base64: dataUrl,
            mode: currentMode,
            return_stages: Boolean(showStagesChk?.checked),
          }),
        });
        payload = await resp.json();
        if (!resp.ok || payload.error) {
          throw new Error(payload.error || `HTTP ${resp.status}`);
        }
        demoMsg.textContent = `Completed via live CPU ONNX server in ${payload.timing_ms?.total_ms} ms (${payload.iters_used} F-Net iterations).`;
      } else {
        demoMsg.textContent = `Initializing browser ONNX Runtime WASM (${currentMode} mode)...`;
        payload = await window.ArbDRBrowserEngine.rectifyDataUrl(dataUrl, {
          mode: currentMode,
          returnStages: Boolean(showStagesChk?.checked),
          onStatus: (msg) => {
            demoMsg.textContent = msg;
          },
        });
        demoMsg.textContent = `Completed locally in browser WASM CPU in ${payload.timing_ms?.total_ms} ms (${payload.iters_used} F-Net iterations).`;
      }

      applyResult({
        beforeSrc: dataUrl,
        finalSrc: payload.rectified_base64,
        stage1Src: payload.stage1_base64,
        stage2Src: payload.stage2_base64,
        meta: {
          total_ms: payload.timing_ms?.total_ms,
          iters_used: payload.iters_used,
          timing_ms: payload.timing_ms,
          width: payload.width,
          height: payload.height,
        },
      });
    } catch (err) {
      demoMsg.textContent = `Inference error: ${err.message}`;
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = "Rectify";
    }
  }

  // Load initial Studio sample cleanly (distinct from Hero's WarpDoc default)
  const initSample = DEMO_ASSETS.udir;
  applyResult({
    beforeSrc: initSample.input,
    finalSrc: initSample.final,
    stage1Src: initSample.stage1,
    stage2Src: initSample.stage2,
    meta: initSample.meta,
  });

  document.querySelectorAll("[data-demo-sample]").forEach((el) => {
    el.addEventListener("click", async () => {
      const key = el.getAttribute("data-demo-sample");
      const item = DEMO_ASSETS[key];
      if (!item) return;
      activeSampleKey = key;
      currentInputDataUrl = null;
      document.querySelectorAll("[data-demo-sample]").forEach((x) => x.classList.remove("active"));
      el.classList.add("active");

      if (activeEngine !== "none") {
        const b64 = await urlToDataUrl(item.input);
        currentInputDataUrl = b64;
        await runInferenceOnDataUrl(b64, key);
      } else {
        applyResult({
          beforeSrc: item.input,
          finalSrc: item.final,
          stage1Src: item.stage1,
          stage2Src: item.stage2,
          meta: item.meta,
        });
        demoMsg.textContent = `Loaded precomputed ${item.title} stages.`;
      }
    });
  });

  function handleUploadedFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    activeSampleKey = null;
    document.querySelectorAll("[data-demo-sample]").forEach((x) => x.classList.remove("active"));
    const reader = new FileReader();
    reader.onload = async () => {
      currentInputDataUrl = reader.result;
      await runInferenceOnDataUrl(currentInputDataUrl, null);
    };
    reader.readAsDataURL(file);
  }

  uploadBtn?.addEventListener("click", () => fileInput?.click());
  fileInput?.addEventListener("change", (e) => handleUploadedFile(e.target.files?.[0]));

  stageDrop?.addEventListener("dragover", (e) => {
    e.preventDefault();
    stageDrop.classList.add("dragover");
  });
  stageDrop?.addEventListener("dragleave", () => stageDrop.classList.remove("dragover"));
  stageDrop?.addEventListener("drop", (e) => {
    e.preventDefault();
    stageDrop.classList.remove("dragover");
    handleUploadedFile(e.dataTransfer?.files?.[0]);
  });

  runBtn?.addEventListener("click", async () => {
    if (!currentInputDataUrl && activeSampleKey && DEMO_ASSETS[activeSampleKey]) {
      if (activeEngine !== "none") {
        currentInputDataUrl = await urlToDataUrl(DEMO_ASSETS[activeSampleKey].input);
      }
    }
    await runInferenceOnDataUrl(currentInputDataUrl || DEMO_ASSETS.udir.input, activeSampleKey);
  });
})();

(() => {
  // Optional hosted FastAPI/HTTP CPU backend (leave blank to use free in-browser ONNX WASM).
  const DEFAULT_HOSTED_BACKEND = "";

  const CASE_ORDER = [
    "bg_lotto",
    "bg_fold",
    "bg_time",
    "inc_amex",
    "inc_magazine",
    "comp_door",
    "comp_chinese",
    "adapt_table",
  ];

  const DEMO_ASSETS = {
    bg_lotto: {
      key: "bg_lotto",
      category: "large_bg",
      category_label: "Large Cluttered Background",
      title: "LOTTO Receipt on Gravel Soil",
      short_label: "LOTTO 65%",
      dataset: "WarpDoc (random)",
      regime_badge: "65% Background · WarpDoc",
      description:
        "Crumpled receipt occupying only 35% of the frame over rough soil and rocks; L-Net crops background clutter before C/F-Net flatten creases.",
      input: "static/demos/bg_lotto_input.jpg",
      stage1: "static/demos/bg_lotto_stage1.jpg",
      stage2: "static/demos/bg_lotto_stage2.jpg",
      final: "static/demos/bg_lotto_final.jpg",
      meta: {
        width: 825,
        height: 1100,
        bg_pct: 65,
        iters_used: 2,
        num_lines: 168,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 1.9825, accepted: true },
          { iter: 1, entropy: 1.7857, accepted: true },
          { iter: 2, entropy: 1.7585, accepted: true },
          { iter: 3, entropy: 1.7917, accepted: false },
        ],
        timing_ms: { lnet_ms: 141.0, cnet_ms: 128.57, fnet_ms: 1084.28, remap_ms: 71.58, total_ms: 1580.09 },
      },
    },
    bg_fold: {
      key: "bg_fold",
      category: "large_bg",
      category_label: "Large Cluttered Background",
      title: "Creased Map Sheet in Kitchen Basket",
      short_label: "Basket Fold",
      dataset: "WarpDoc (fold)",
      regime_badge: "54% Background · Fold",
      description:
        "Deeply folded map paper inside a busy red plastic basket with surrounding clutter; L-Net + C-Net isolate and iron out sharp fold ridges.",
      input: "static/demos/bg_fold_input.jpg",
      stage1: "static/demos/bg_fold_stage1.jpg",
      stage2: "static/demos/bg_fold_stage2.jpg",
      final: "static/demos/bg_fold_final.jpg",
      meta: {
        width: 825,
        height: 1100,
        bg_pct: 54,
        iters_used: 2,
        num_lines: 424,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 0.8358, accepted: true },
          { iter: 1, entropy: 0.7643, accepted: true },
          { iter: 2, entropy: 0.7487, accepted: true },
          { iter: 3, entropy: 0.7678, accepted: false },
        ],
        timing_ms: { lnet_ms: 127.23, cnet_ms: 131.32, fnet_ms: 1172.96, remap_ms: 76.78, total_ms: 1615.94 },
      },
    },
    bg_time: {
      key: "bg_time",
      category: "large_bg",
      category_label: "Large Cluttered Background",
      title: "Handheld TIME Page (Extreme Tilt)",
      short_label: "TIME Tilt",
      dataset: "WarpDoc (perspective)",
      regime_badge: "49% Background · Perspective",
      description:
        "Held in hand at an extreme oblique viewpoint; L-Net normalizes aspect scale via SVD before fine text alignment.",
      input: "static/demos/bg_time_input.jpg",
      stage1: "static/demos/bg_time_stage1.jpg",
      stage2: "static/demos/bg_time_stage2.jpg",
      final: "static/demos/bg_time_final.jpg",
      meta: {
        width: 825,
        height: 1100,
        bg_pct: 49,
        iters_used: 2,
        num_lines: 341,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 1.1158, accepted: true },
          { iter: 1, entropy: 0.9257, accepted: true },
          { iter: 2, entropy: 0.9068, accepted: true },
          { iter: 3, entropy: 0.9183, accepted: false },
        ],
        timing_ms: { lnet_ms: 129.36, cnet_ms: 144.03, fnet_ms: 1039.42, remap_ms: 59.79, total_ms: 1519.09 },
      },
    },
    inc_amex: {
      key: "inc_amex",
      category: "incomplete",
      category_label: "Incomplete Boundary",
      title: "Amex Platinum Brochure (No Boundaries)",
      short_label: "Amex Cut",
      dataset: "UDIR",
      regime_badge: "Incomplete Boundary · UDIR",
      description:
        "Close-up partial capture with all four page margins cut off and heavy upward text arch; fails quad-based methods cleanly solved by ArbDR.",
      input: "static/demos/inc_amex_input.jpg",
      stage1: "static/demos/inc_amex_stage1.jpg",
      stage2: "static/demos/inc_amex_stage2.jpg",
      final: "static/demos/inc_amex_final.jpg",
      meta: {
        width: 1100,
        height: 689,
        bg_pct: 0,
        iters_used: 2,
        num_lines: 169,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 2.203, accepted: true },
          { iter: 1, entropy: 1.9359, accepted: true },
          { iter: 2, entropy: 1.9139, accepted: true },
          { iter: 3, entropy: 1.9133, accepted: false },
        ],
        timing_ms: { lnet_ms: 127.39, cnet_ms: 140.39, fnet_ms: 996.9, remap_ms: 72.85, total_ms: 1435.76 },
      },
    },
    inc_magazine: {
      key: "inc_magazine",
      category: "incomplete",
      category_label: "Incomplete Boundary",
      title: "Chinese OTT TV Guide (Cut-Off Margins)",
      short_label: "OTT Mag",
      dataset: "UDIR",
      regime_badge: "Incomplete Boundary · CN",
      description:
        "Partial Chinese magazine layout missing bottom/side paper borders; canonical affine framing preserves reading columns without border hallucination.",
      input: "static/demos/inc_magazine_input.jpg",
      stage1: "static/demos/inc_magazine_stage1.jpg",
      stage2: "static/demos/inc_magazine_stage2.jpg",
      final: "static/demos/inc_magazine_final.jpg",
      meta: {
        width: 984,
        height: 662,
        bg_pct: 0,
        iters_used: 2,
        num_lines: 199,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 1.1973, accepted: true },
          { iter: 1, entropy: 1.0506, accepted: true },
          { iter: 2, entropy: 1.0258, accepted: true },
          { iter: 3, entropy: 1.0391, accepted: false },
        ],
        timing_ms: { lnet_ms: 173.38, cnet_ms: 168.72, fnet_ms: 1101.84, remap_ms: 49.89, total_ms: 1614.2 },
      },
    },
    comp_door: {
      key: "comp_door",
      category: "complete",
      category_label: "Complete Severe Warp",
      title: "Dark Crumpled Magazine (For Whom The Door Opens)",
      short_label: "Door Crease",
      dataset: "DocUNet",
      regime_badge: "Complete Boundary · DocUNet",
      description:
        "Low-contrast dark print page with a severe diagonal bend and warped border frame; restores rectangular geometry and readable columns.",
      input: "static/demos/comp_door_input.jpg",
      stage1: "static/demos/comp_door_stage1.jpg",
      stage2: "static/demos/comp_door_stage2.jpg",
      final: "static/demos/comp_door_final.jpg",
      meta: {
        width: 874,
        height: 1100,
        bg_pct: 13,
        iters_used: 2,
        num_lines: 550,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 1.5986, accepted: true },
          { iter: 1, entropy: 1.3925, accepted: true },
          { iter: 2, entropy: 1.3321, accepted: true },
          { iter: 3, entropy: 1.3355, accepted: false },
        ],
        timing_ms: { lnet_ms: 143.28, cnet_ms: 145.7, fnet_ms: 1068.81, remap_ms: 72.04, total_ms: 1545.07 },
      },
    },
    comp_chinese: {
      key: "comp_chinese",
      category: "complete",
      category_label: "Complete Severe Warp",
      title: "Chinese Travel Contract Table (DocReal)",
      short_label: "CN Contract",
      dataset: "DocReal",
      regime_badge: "Complete Boundary · Table",
      description:
        "Real-world Chinese tourism contract packed with thin grid cells captured outdoors over bushes; produces crisp orthogonal table borders.",
      input: "static/demos/comp_chinese_input.jpg",
      stage1: "static/demos/comp_chinese_stage1.jpg",
      stage2: "static/demos/comp_chinese_stage2.jpg",
      final: "static/demos/comp_chinese_final.jpg",
      meta: {
        width: 825,
        height: 1100,
        bg_pct: 26,
        iters_used: 1,
        num_lines: 287,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 0.8759, accepted: true },
          { iter: 1, entropy: 0.6279, accepted: true },
          { iter: 2, entropy: 0.6419, accepted: false },
        ],
        timing_ms: { lnet_ms: 129.61, cnet_ms: 135.54, fnet_ms: 1028.88, remap_ms: 111.96, total_ms: 1559.35 },
      },
    },
    adapt_table: {
      key: "adapt_table",
      category: "complete",
      category_label: "Complete Severe Warp",
      title: "Curved Scientific Table (4 Adaptive Iterations)",
      short_label: "Table 4-Iter",
      dataset: "WarpDoc (curved)",
      regime_badge: "4 Adaptive Iters · H_align -41%",
      description:
        "Dense wavy data table on dark purple foliage requiring 4 adaptive F-Net steps; Line Entropy drops monotonically from 1.887° to 1.109° before auto-stopping.",
      input: "static/demos/adapt_table_input.jpg",
      stage1: "static/demos/adapt_table_stage1.jpg",
      stage2: "static/demos/adapt_table_stage2.jpg",
      final: "static/demos/adapt_table_final.jpg",
      meta: {
        width: 825,
        height: 1100,
        bg_pct: 35,
        iters_used: 4,
        num_lines: 456,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 1.8867, accepted: true },
          { iter: 1, entropy: 1.325, accepted: true },
          { iter: 2, entropy: 1.1654, accepted: true },
          { iter: 3, entropy: 1.1531, accepted: true },
          { iter: 4, entropy: 1.1094, accepted: true },
          { iter: 5, entropy: 1.1232, accepted: false },
        ],
        timing_ms: { lnet_ms: 162.67, cnet_ms: 191.79, fnet_ms: 2329.86, remap_ms: 67.49, total_ms: 2925.11 },
      },
    },
  };

  function formatEntropySummary(item) {
    const tr = item?.meta?.entropy_trace || [];
    const accepted = tr.filter((x) => x.accepted);
    if (accepted.length >= 2) {
      const h0 = accepted[0].entropy;
      const hEnd = accepted[accepted.length - 1].entropy;
      const drop = (((h0 - hEnd) / h0) * 100).toFixed(1);
      return `${item.meta.iters_used} iters · H: ${h0.toFixed(2)}° → ${hEnd.toFixed(2)}° (−${drop}%)`;
    }
    return `${item?.meta?.iters_used ?? "—"} iters`;
  }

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

  // -------- Hero Interactive Optical Teaser (Defaults to bg_lotto) --------
  const heroBefore = document.getElementById("hero-before-img");
  const heroAfter = document.getElementById("hero-after-img");
  const heroStageTitle = document.getElementById("hero-stage-title");
  const heroStage1 = document.getElementById("hero-stage-1");
  const heroStage2 = document.getElementById("hero-stage-2");
  const heroStage3 = document.getElementById("hero-stage-3");
  const heroAdaptPill = document.getElementById("hero-adapt-pill");
  const heroTryBtn = document.getElementById("hero-try-btn");
  let activeHeroKey = "bg_lotto";

  function updateHeroPill(key) {
    const item = DEMO_ASSETS[key];
    if (!item || !heroAdaptPill) return;
    const prefix = item.meta.bg_pct >= 20 ? `${item.meta.bg_pct}% Background` : item.category_label;
    heroAdaptPill.textContent = `${prefix} · Auto-stopped · ${formatEntropySummary(item)}`;
  }

  document.querySelectorAll("[data-hero-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-hero-sample");
      const item = DEMO_ASSETS[key];
      if (!item) return;
      activeHeroKey = key;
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
      updateHeroPill(key);
    });
  });

  heroTryBtn?.addEventListener("click", () => openSampleInStudio(activeHeroKey));

  // -------- Adaptive Stopping Spotlight Interactive Stepper (#method) --------
  const ADAPT_STEPS = [
    {
      step: 0,
      img: "static/demos/adapt_table_iter0.jpg",
      cx: 68,
      cy: 51.0,
      html: "<strong>Step 0 (C-Net Baseline):</strong> H<sub>align</sub> = <strong>1.887°</strong> (456 LSD lines). Residual curvature remains across middle table rows — triggers F-Net refinement.",
    },
    {
      step: 1,
      img: "static/demos/adapt_table_iter1.jpg",
      cx: 138,
      cy: 105.3,
      html: "<strong>Step 1 (Accepted):</strong> H<sub>align</sub> drops <strong>1.887° → 1.325°</strong> (−29.8%). Major horizontal table arch is flattened cleanly.",
    },
    {
      step: 2,
      img: "static/demos/adapt_table_iter2.jpg",
      cx: 208,
      cy: 120.7,
      html: "<strong>Step 2 (Accepted):</strong> H<sub>align</sub> = <strong>1.165°</strong> (&lt; 0.99×1.325°). Right-margin rows align tightly along the grid.",
    },
    {
      step: 3,
      img: "static/demos/adapt_table_iter3.jpg",
      cx: 278,
      cy: 121.9,
      html: "<strong>Step 3 (Accepted):</strong> H<sub>align</sub> = <strong>1.153°</strong> (&lt; 0.99×1.165°). Fine text cell boundaries keep improving.",
    },
    {
      step: 4,
      img: "static/demos/adapt_table_iter4.jpg",
      cx: 348,
      cy: 126.1,
      html: "<strong>Step 4 / 4 (Accepted → Converged):</strong> H<sub>align</sub> = <strong>1.109°</strong> (−41.2% vs C-Net). Step 5 rebounds to 1.123° ≥ 0.99×1.109° → <strong>Auto-Stopped</strong>.",
    },
  ];

  const adaptStepImg = document.getElementById("adapt-step-img");
  const adaptReadout = document.getElementById("adapt-step-readout");
  const adaptSvgFocus = document.getElementById("adapt-svg-focus");
  const adaptPlayBtn = document.getElementById("adapt-play-btn");
  const adaptStepBtns = document.querySelectorAll("[data-adapt-step]");
  let adaptPlayTimer = null;
  let currentAdaptStep = 4;

  function setAdaptStep(idx) {
    const info = ADAPT_STEPS[idx];
    if (!info) return;
    currentAdaptStep = idx;
    adaptStepBtns.forEach((b) => b.classList.toggle("active", Number(b.getAttribute("data-adapt-step")) === idx));
    if (adaptStepImg) {
      adaptStepImg.src = info.img;
      adaptStepImg.alt = `Adaptive F-Net Iteration ${idx} on Curved Table`;
    }
    if (adaptReadout) adaptReadout.innerHTML = info.html;
    if (adaptSvgFocus) {
      adaptSvgFocus.setAttribute("cx", String(info.cx));
      adaptSvgFocus.setAttribute("cy", String(info.cy));
    }
  }

  adaptStepBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (adaptPlayTimer) {
        clearInterval(adaptPlayTimer);
        adaptPlayTimer = null;
        if (adaptPlayBtn) {
          adaptPlayBtn.textContent = "▶ Play Progression";
          adaptPlayBtn.classList.remove("playing");
        }
      }
      setAdaptStep(Number(btn.getAttribute("data-adapt-step")));
    });
  });

  adaptPlayBtn?.addEventListener("click", () => {
    if (adaptPlayTimer) {
      clearInterval(adaptPlayTimer);
      adaptPlayTimer = null;
      adaptPlayBtn.textContent = "▶ Play Progression";
      adaptPlayBtn.classList.remove("playing");
      return;
    }
    let idx = 0;
    setAdaptStep(0);
    adaptPlayBtn.textContent = "⏸ Playing Steps...";
    adaptPlayBtn.classList.add("playing");
    adaptPlayTimer = setInterval(() => {
      idx += 1;
      if (idx >= ADAPT_STEPS.length) {
        clearInterval(adaptPlayTimer);
        adaptPlayTimer = null;
        adaptPlayBtn.textContent = "▶ Replay Progression";
        adaptPlayBtn.classList.remove("playing");
        return;
      }
      setAdaptStep(idx);
    }, 1050);
  });

  // -------- Multi-Regime 8-Case Showcase Gallery (#cases) --------
  const caseGrid = document.getElementById("case-gallery-grid");
  let activeCaseFilter = "all";

  function renderCaseGallery() {
    if (!caseGrid) return;
    caseGrid.innerHTML = "";
    for (const key of CASE_ORDER) {
      const item = DEMO_ASSETS[key];
      const card = document.createElement("article");
      card.className = "case-card";
      if (activeCaseFilter !== "all" && item.category !== activeCaseFilter) {
        card.classList.add("hidden");
      }
      card.setAttribute("data-category", item.category);
      card.innerHTML = `
        <div class="case-top">
          <span class="case-tag cat-${item.category}">${item.regime_badge}</span>
          <span class="case-entropy-pill">${formatEntropySummary(item)}</span>
        </div>
        <div class="case-pair">
          <div class="case-img-box">
            <span class="case-img-label">Input</span>
            <img src="${item.input}" alt="${item.title} — Distorted Input" loading="lazy" />
          </div>
          <div class="case-img-box">
            <span class="case-img-label after">ArbDR</span>
            <img src="${item.final}" alt="${item.title} — ArbDR Rectified Output" loading="lazy" />
          </div>
        </div>
        <div>
          <h3 class="case-title">${item.title}</h3>
          <p class="case-desc">${item.description}</p>
        </div>
        <div class="case-foot">
          <span>${item.dataset} · ${item.meta.width}×${item.meta.height} · ${item.meta.num_lines} LSD lines</span>
          <button type="button" class="case-studio-btn" data-open-in-studio="${key}">Run in Studio →</button>
        </div>
      `;
      caseGrid.appendChild(card);
    }

    caseGrid.querySelectorAll("[data-open-in-studio]").forEach((btn) => {
      btn.addEventListener("click", () => {
        openSampleInStudio(btn.getAttribute("data-open-in-studio"));
      });
    });
  }

  document.querySelectorAll("[data-case-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeCaseFilter = btn.getAttribute("data-case-filter") || "all";
      document.querySelectorAll("[data-case-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll("#case-gallery-grid .case-card").forEach((card) => {
        const cat = card.getAttribute("data-category");
        card.classList.toggle("hidden", activeCaseFilter !== "all" && cat !== activeCaseFilter);
      });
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
    const img = e.target.closest(
      ".paper-figure img, .film-card img, .hero-stage-card img, .case-img-box img, .adapt-visual-box img"
    );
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
  const presetBar = document.getElementById("demo-preset-bar");
  const entropyStrip = document.getElementById("demo-entropy-strip");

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
  let activeSampleKey = "adapt_table";

  function renderEntropyStrip(meta) {
    if (!entropyStrip) return;
    const trace = meta?.entropy_trace || [];
    const lines = meta?.num_lines || 0;
    const stopReason = meta?.stop_reason || "adaptive";

    if (trace.length > 0) {
      const chips = trace
        .map((step, idx) => {
          const arrow = idx > 0 ? '<span class="trace-arrow">→</span>' : "";
          const label =
            step.iter === 0
              ? `Iter 0 (C-Net): ${step.entropy.toFixed(3)}°`
              : step.accepted
              ? `Iter ${step.iter}: ${step.entropy.toFixed(3)}° ✓`
              : `Iter ${step.iter}: ${step.entropy.toFixed(3)}° ✕ Auto-Stop`;
          const cls = step.accepted ? (step.iter === 0 ? "" : "accepted") : "rejected";
          return `${arrow}<span class="trace-pill ${cls}">${label}</span>`;
        })
        .join("");
      const lineTxt = lines > 0 ? ` (${lines} LSD lines · τ=0.99)` : " (τ=0.99)";
      entropyStrip.innerHTML = `<span class="trace-title">Adaptive H<sub>align</sub> Trace${lineTxt}:</span>${chips}`;
      return;
    }

    if (stopReason === "fast_1iter" || stopReason === "browser_fast_1iter") {
      entropyStrip.innerHTML =
        '<span class="trace-title">Mode:</span><span class="trace-pill">Fast 1-Iter F-Net preset (skips LSD + RBF adaptive entropy tracking for lower latency)</span>';
    } else if (stopReason === "browser_fixed_2iter") {
      entropyStrip.innerHTML =
        '<span class="trace-title">Browser WASM:</span><span class="trace-pill accepted">2× F-Net refinement applied locally in WASM · Run <code>deploy/web_server.py</code> for live LSD+RBF H<sub>align</sub> entropy traces</span>';
    } else {
      entropyStrip.innerHTML =
        '<span class="trace-title">Adaptive H<sub>align</sub>:</span><span class="trace-pill">Ready — selects 0–5 F-Net iterations automatically per image</span>';
    }
  }

  function renderPresetButtons() {
    if (!presetBar) return;
    presetBar.innerHTML = '<span class="preset-group-label">8 Presets:</span>';
    for (const key of CASE_ORDER) {
      const item = DEMO_ASSETS[key];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip" + (key === activeSampleKey ? " active" : "");
      btn.setAttribute("data-demo-sample", key);
      btn.title = `${item.category_label} — ${item.title}`;
      btn.innerHTML = `
        <img src="${item.input}" alt="${item.short_label}" loading="lazy" />
        <span class="preset-cat-dot cat-${item.category}"></span>
        <span>${item.short_label}</span>
      `;
      btn.addEventListener("click", () => selectStudioSample(key));
      presetBar.appendChild(btn);
    }
  }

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

  function showTelemetry(meta) {
    const totalMs = meta?.timing_ms?.total_ms ?? meta?.total_ms ?? 0;
    teleTotal.textContent = totalMs ? `${totalMs} ms` : "Precomputed";
    teleIters.textContent = `${meta?.iters_used ?? "—"} iters`;
    if (meta?.timing_ms) {
      teleBreakdown.textContent = `${Math.round(meta.timing_ms.lnet_ms)} / ${Math.round(meta.timing_ms.cnet_ms)} / ${Math.round(meta.timing_ms.fnet_ms)} ms`;
    } else {
      teleBreakdown.textContent = "L / C / F";
    }
    teleRes.textContent = meta?.width && meta?.height ? `${meta.width}×${meta.height}` : "—";
    renderEntropyStrip(meta);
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
          timing_ms: payload.timing_ms,
          iters_used: payload.iters_used,
          entropy_trace: payload.entropy_trace || [],
          num_lines: payload.num_lines || 0,
          stop_reason: payload.stop_reason || currentMode,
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

  async function selectStudioSample(key) {
    const item = DEMO_ASSETS[key];
    if (!item) return;
    activeSampleKey = key;
    currentInputDataUrl = null;
    document.querySelectorAll("[data-demo-sample]").forEach((x) => {
      x.classList.toggle("active", x.getAttribute("data-demo-sample") === key);
    });

    if (activeEngine !== "none") {
      try {
        const b64 = await urlToDataUrl(item.input);
        currentInputDataUrl = b64;
        await runInferenceOnDataUrl(b64, key);
        return;
      } catch (_) {}
    }

    applyResult({
      beforeSrc: item.input,
      finalSrc: item.final,
      stage1Src: item.stage1,
      stage2Src: item.stage2,
      meta: item.meta,
    });
    demoMsg.textContent = `Loaded precomputed ${item.title} stages.`;
  }

  function openSampleInStudio(key) {
    const demoEl = document.getElementById("demo");
    if (demoEl) demoEl.scrollIntoView({ behavior: "smooth" });
    selectStudioSample(key);
  }

  // Initial Studio & Gallery Render
  renderCaseGallery();
  renderPresetButtons();
  updateHeroPill(activeHeroKey);

  const initSample = DEMO_ASSETS[activeSampleKey];
  applyResult({
    beforeSrc: initSample.input,
    finalSrc: initSample.final,
    stage1Src: initSample.stage1,
    stage2Src: initSample.stage2,
    meta: initSample.meta,
  });

  // Refresh metadata from demo_meta.json if hosted over HTTP
  fetch("static/demos/demo_meta.json")
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (!data) return;
      for (const k of CASE_ORDER) {
        if (data[k] && DEMO_ASSETS[k]) {
          DEMO_ASSETS[k].meta = data[k];
          DEMO_ASSETS[k].title = data[k].title || DEMO_ASSETS[k].title;
          DEMO_ASSETS[k].description = data[k].description || DEMO_ASSETS[k].description;
          DEMO_ASSETS[k].regime_badge = data[k].regime_badge || DEMO_ASSETS[k].regime_badge;
        }
      }
      renderCaseGallery();
      updateHeroPill(activeHeroKey);
      if (activeSampleKey && DEMO_ASSETS[activeSampleKey] && !currentInputDataUrl) {
        showTelemetry(DEMO_ASSETS[activeSampleKey].meta);
      }
    })
    .catch(() => {});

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
    await runInferenceOnDataUrl(currentInputDataUrl || DEMO_ASSETS.adapt_table.input, activeSampleKey);
  });
})();

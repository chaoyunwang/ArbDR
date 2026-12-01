(() => {
  // Optional hosted CPU backend URL (leave empty to use local Python server or browser WASM).
  const DEFAULT_HOSTED_BACKEND = "";

  const CASE_ORDER = [
    "bg_ufo",
    "bg_chronicle",
    "bg_rsp",
    "inc_reboot",
    "inc_camera",
    "inc_ott",
    "comp_game",
    "comp_gop",
    "comp_charts",
  ];

  const DEMO_ASSETS = {
    bg_ufo: {
      key: "bg_ufo",
      category: "large_bg",
      category_label: "Large Background",
      title: "Handheld TIME Page in Parking Garage",
      short_label: "TIME UFO (57% BG)",
      dataset: "WarpDoc (perspective)",
      regime_badge: "Large BG · 57%",
      description:
        "Magazine page held at steep 3D tilt in front of overhead parking-lot concrete (57% background); L-Net isolates and normalizes the page cleanly.",
      input: "static/demos/bg_ufo_input.jpg",
      stage1: "static/demos/bg_ufo_stage1.jpg",
      stage2: "static/demos/bg_ufo_stage2.jpg",
      final: "static/demos/bg_ufo_final.jpg",
      meta: {
        width: 825,
        height: 1100,
        bg_pct: 57,
        iters_used: 1,
        num_lines: 235,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 0.6266, accepted: true },
          { iter: 1, entropy: 0.6124, accepted: true },
          { iter: 2, entropy: 0.6361, accepted: false },
        ],
        timing_ms: { lnet_ms: 390.82, cnet_ms: 218.79, fnet_ms: 3178.44, remap_ms: 118.8, total_ms: 4188.67 },
      },
    },
    bg_chronicle: {
      key: "bg_chronicle",
      category: "large_bg",
      category_label: "Large Background",
      title: "Academic Page Over Newspaper Display (Fig. 6)",
      short_label: "Chronicle (0-Iter)",
      dataset: "WarpDoc (rotate)",
      regime_badge: "Large BG · 44%",
      description:
        "Tilted table-and-columns page photographed over bold red display text (Fig. 6c1); C-Net converges directly at H_align = 0.580 deg so F-Net stops at 0 iters.",
      input: "static/demos/bg_chronicle_input.jpg",
      stage1: "static/demos/bg_chronicle_stage1.jpg",
      stage2: "static/demos/bg_chronicle_stage2.jpg",
      final: "static/demos/bg_chronicle_final.jpg",
      meta: {
        width: 825,
        height: 1100,
        bg_pct: 44,
        iters_used: 0,
        num_lines: 691,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 0.5796, accepted: true },
          { iter: 1, entropy: 0.5811, accepted: false },
        ],
        timing_ms: { lnet_ms: 213.83, cnet_ms: 209.72, fnet_ms: 627.78, remap_ms: 101.41, total_ms: 1382.02 },
      },
    },
    bg_rsp: {
      key: "bg_rsp",
      category: "large_bg",
      category_label: "Large Background",
      title: "RSP Journal Sheet Outdoors on Slab '27' (Fig. 7)",
      short_label: "RSP Journal (52% BG)",
      dataset: "WarpDoc (random)",
      regime_badge: "Large BG · 52%",
      description:
        "Curled journal page resting over labeled concrete and foliage (Fig. 7 Row 1); 2 adaptive F-Net steps reduce H_align by 27.4%.",
      input: "static/demos/bg_rsp_input.jpg",
      stage1: "static/demos/bg_rsp_stage1.jpg",
      stage2: "static/demos/bg_rsp_stage2.jpg",
      final: "static/demos/bg_rsp_final.jpg",
      meta: {
        width: 825,
        height: 1100,
        bg_pct: 52,
        iters_used: 2,
        num_lines: 366,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 1.2309, accepted: true },
          { iter: 1, entropy: 0.9258, accepted: true },
          { iter: 2, entropy: 0.8941, accepted: true },
          { iter: 3, entropy: 0.8909, accepted: false },
        ],
        timing_ms: { lnet_ms: 232.77, cnet_ms: 188.75, fnet_ms: 1381.69, remap_ms: 108.22, total_ms: 2058.27 },
      },
    },
    inc_reboot: {
      key: "inc_reboot",
      category: "incomplete",
      category_label: "Incomplete Boundary",
      title: "The Reboot Problem (Cut-Off Margins, Supp. Fig. 2)",
      short_label: "Reboot (UDIR 84)",
      dataset: "UDIR",
      regime_badge: "Incomplete · 2 Iters",
      description:
        "Close-up article with cropped margins and downward warp in lower paragraphs (Supp. Fig. 2 Row 2); 2 adaptive steps flatten all text lines.",
      input: "static/demos/inc_reboot_input.jpg",
      stage1: "static/demos/inc_reboot_stage1.jpg",
      stage2: "static/demos/inc_reboot_stage2.jpg",
      final: "static/demos/inc_reboot_final.jpg",
      meta: {
        width: 764,
        height: 1100,
        bg_pct: 0,
        iters_used: 2,
        num_lines: 491,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 1.2268, accepted: true },
          { iter: 1, entropy: 1.0731, accepted: true },
          { iter: 2, entropy: 1.0436, accepted: true },
          { iter: 3, entropy: 1.0553, accepted: false },
        ],
        timing_ms: { lnet_ms: 196.65, cnet_ms: 168.52, fnet_ms: 2039.99, remap_ms: 89.75, total_ms: 2669.26 },
      },
    },
    inc_camera: {
      key: "inc_camera",
      category: "incomplete",
      category_label: "Incomplete Boundary",
      title: "Imaging Technology Article (No Page Borders)",
      short_label: "Camera (UDIR 38)",
      dataset: "UDIR",
      regime_badge: "Incomplete · 2 Iters",
      description:
        "Two-column magazine spread missing all four outer page corners; foreground grid estimation preserves column aspect ratio.",
      input: "static/demos/inc_camera_input.jpg",
      stage1: "static/demos/inc_camera_stage1.jpg",
      stage2: "static/demos/inc_camera_stage2.jpg",
      final: "static/demos/inc_camera_final.jpg",
      meta: {
        width: 821,
        height: 958,
        bg_pct: 0,
        iters_used: 2,
        num_lines: 214,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 1.5242, accepted: true },
          { iter: 1, entropy: 1.35, accepted: true },
          { iter: 2, entropy: 1.333, accepted: true },
          { iter: 3, entropy: 1.3364, accepted: false },
        ],
        timing_ms: { lnet_ms: 143.15, cnet_ms: 137.68, fnet_ms: 1123.15, remap_ms: 54.02, total_ms: 1573.69 },
      },
    },
    inc_ott: {
      key: "inc_ott",
      category: "incomplete",
      category_label: "Incomplete Boundary",
      title: "Chinese Tech Magazine (Fig. 3 Reference Case)",
      short_label: "CN Mag (UDIR 111)",
      dataset: "UDIR",
      regime_badge: "Incomplete · CN · 2 Iters",
      description:
        "Chinese multi-column article featured in Fig. 3; extracted LSD segments guide unsupervised F-Net stopping without border cues.",
      input: "static/demos/inc_ott_input.jpg",
      stage1: "static/demos/inc_ott_stage1.jpg",
      stage2: "static/demos/inc_ott_stage2.jpg",
      final: "static/demos/inc_ott_final.jpg",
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
        timing_ms: { lnet_ms: 177.17, cnet_ms: 178.54, fnet_ms: 1041.79, remap_ms: 50.18, total_ms: 1551.65 },
      },
    },
    comp_game: {
      key: "comp_game",
      category: "complete",
      category_label: "Complete Boundary",
      title: "Japanese Gaming Spread with Vertical & Horizontal Script",
      short_label: "JP Mag (DocUNet)",
      dataset: "DocUNet",
      regime_badge: "Complete · JP · 2 Iters",
      description:
        "Crumpled Japanese magazine page mixing dense vertical text, portrait inset photos, and dark screenshot panels.",
      input: "static/demos/comp_game_input.jpg",
      stage1: "static/demos/comp_game_stage1.jpg",
      stage2: "static/demos/comp_game_stage2.jpg",
      final: "static/demos/comp_game_final.jpg",
      meta: {
        width: 897,
        height: 1100,
        bg_pct: 9,
        iters_used: 2,
        num_lines: 208,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 1.5515, accepted: true },
          { iter: 1, entropy: 1.4335, accepted: true },
          { iter: 2, entropy: 1.4182, accepted: true },
          { iter: 3, entropy: 1.4263, accepted: false },
        ],
        timing_ms: { lnet_ms: 159.11, cnet_ms: 181.64, fnet_ms: 975.08, remap_ms: 66.52, total_ms: 1519.17 },
      },
    },
    comp_gop: {
      key: "comp_gop",
      category: "complete",
      category_label: "Complete Boundary",
      title: "TIME Feature Page with Illustrations (Fig. 7)",
      short_label: "TIME GOP (Fig. 7)",
      dataset: "DocUNet",
      regime_badge: "Complete · 1 Iter",
      description:
        "Three-column magazine sheet with arched header and bottom illustration row (Fig. 7 Row 2); single adaptive step reduces H_align by 14.1%.",
      input: "static/demos/comp_gop_input.jpg",
      stage1: "static/demos/comp_gop_stage1.jpg",
      stage2: "static/demos/comp_gop_stage2.jpg",
      final: "static/demos/comp_gop_final.jpg",
      meta: {
        width: 935,
        height: 1100,
        bg_pct: 10,
        iters_used: 1,
        num_lines: 535,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 1.1184, accepted: true },
          { iter: 1, entropy: 0.9609, accepted: true },
          { iter: 2, entropy: 0.9561, accepted: false },
        ],
        timing_ms: { lnet_ms: 131.96, cnet_ms: 160.78, fnet_ms: 735.93, remap_ms: 72.84, total_ms: 1243.59 },
      },
    },
    comp_charts: {
      key: "comp_charts",
      category: "complete",
      category_label: "Complete Boundary",
      title: "Crumpled Multi-Chart Scientific Paper (3 Adaptive Iters)",
      short_label: "Charts (3 Iters)",
      dataset: "WarpDoc (random)",
      regime_badge: "Complete · 3 Iters",
      description:
        "Paper sheet with strong internal folds on brick/gravel (Supp. Fig. 2 Row 4); runs 3 adaptive F-Net steps as bar-chart axes and captions snap flat.",
      input: "static/demos/comp_charts_input.jpg",
      stage1: "static/demos/comp_charts_stage1.jpg",
      stage2: "static/demos/comp_charts_stage2.jpg",
      final: "static/demos/comp_charts_final.jpg",
      meta: {
        width: 825,
        height: 1100,
        bg_pct: 59,
        iters_used: 3,
        num_lines: 349,
        stop_reason: "converged",
        entropy_trace: [
          { iter: 0, entropy: 1.4831, accepted: true },
          { iter: 1, entropy: 1.2573, accepted: true },
          { iter: 2, entropy: 1.1408, accepted: true },
          { iter: 3, entropy: 1.1223, accepted: true },
          { iter: 4, entropy: 1.137, accepted: false },
        ],
        timing_ms: { lnet_ms: 137.16, cnet_ms: 164.6, fnet_ms: 1533.42, remap_ms: 68.29, total_ms: 2019.81 },
      },
    },
  };

  function formatEntropySummary(item) {
    const tr = item?.meta?.entropy_trace || [];
    const acc = tr.filter((x) => x.accepted);
    if (acc.length >= 2) {
      const h0 = acc[0].entropy;
      const hend = acc[acc.length - 1].entropy;
      return `${item.meta.iters_used} iters · H_align: ${h0.toFixed(3)}° to ${hend.toFixed(3)}°`;
    }
    return `${item?.meta?.iters_used ?? 0} iters · H_align: ${acc[0]?.entropy?.toFixed(3) ?? "—"}°`;
  }

  // -------- Curtain Slider Controller --------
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

  // -------- Hero Regime Switcher --------
  const heroBefore = document.getElementById("hero-before-img");
  const heroAfter = document.getElementById("hero-after-img");
  const heroStageTitle = document.getElementById("hero-stage-title");
  const heroStage1 = document.getElementById("hero-stage-1");
  const heroStage2 = document.getElementById("hero-stage-2");
  const heroStage3 = document.getElementById("hero-stage-3");
  const heroAdaptPill = document.getElementById("hero-adapt-pill");
  const heroTryBtn = document.getElementById("hero-try-btn");
  let activeHeroKey = "bg_ufo";

  function updateHeroPill(key) {
    const item = DEMO_ASSETS[key];
    if (!item || !heroAdaptPill) return;
    const prefix = item.meta.bg_pct >= 20 ? `${item.meta.bg_pct}% background` : item.category_label;
    heroAdaptPill.textContent = `${prefix} · ${formatEntropySummary(item)}`;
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
        heroStageTitle.textContent = `Intermediate Stages: ${item.title}`;
      }
      updateHeroPill(key);
    });
  });

  heroTryBtn?.addEventListener("click", () => openSampleInStudio(activeHeroKey));

  // -------- Adaptive Stopping Case + Step Controller (#method) --------
  const ADAPT_CASES = {
    comp_charts: {
      steps: [
        {
          step: 0,
          label: "Iter 0 (C-Net)",
          full: "static/demos/comp_charts_iter0.jpg",
          crop: "static/demos/comp_charts_crop0.jpg",
          cx: 64,
          cy: 52.0,
          color: "#1d4ed8",
          text: "Step 0 (C-Net): H_align = 1.483 deg (349 LSD lines). Notice chart baselines and caption text still bow noticeably relative to the blue guide lines.",
        },
        {
          step: 1,
          label: "Iter 1",
          full: "static/demos/comp_charts_iter1.jpg",
          crop: "static/demos/comp_charts_crop1.jpg",
          cx: 152,
          cy: 79.1,
          color: "#1d4ed8",
          text: "Step 1 (Accepted): H_align = 1.257 deg (-15.2%). Bar-chart bottom axis begins leveling onto the reference rule.",
        },
        {
          step: 2,
          label: "Iter 2",
          full: "static/demos/comp_charts_iter2.jpg",
          crop: "static/demos/comp_charts_crop2.jpg",
          cx: 240,
          cy: 93.1,
          color: "#1d4ed8",
          text: "Step 2 (Accepted): H_align = 1.141 deg (< 0.99 * 1.257 deg). Text baselines in the right-hand plot align further.",
        },
        {
          step: 3,
          label: "Iter 3 (Stop)",
          full: "static/demos/comp_charts_iter3.jpg",
          crop: "static/demos/comp_charts_crop3.jpg",
          cx: 328,
          cy: 95.3,
          color: "#1d4ed8",
          text: "Step 3 (Final Accepted): H_align = 1.122 deg (-24.3% vs C-Net). Next step rebounds to 1.137 deg; halted automatically.",
        },
      ],
    },
    inc_reboot: {
      steps: [
        {
          step: 0,
          label: "Iter 0 (C-Net)",
          full: "static/demos/inc_reboot_iter0.jpg",
          crop: "static/demos/inc_reboot_crop0.jpg",
          cx: 64,
          cy: 82.8,
          color: "#0f766e",
          text: "Step 0 (C-Net): H_align = 1.227 deg (491 LSD lines). Lower paragraph lines clearly sag across the horizontal blue rules.",
        },
        {
          step: 1,
          label: "Iter 1",
          full: "static/demos/inc_reboot_iter1.jpg",
          crop: "static/demos/inc_reboot_crop1.jpg",
          cx: 152,
          cy: 101.2,
          color: "#0f766e",
          text: "Step 1 (Accepted): H_align = 1.073 deg (-12.5%). Bowed middle paragraphs pull up toward level.",
        },
        {
          step: 2,
          label: "Iter 2 (Stop)",
          full: "static/demos/inc_reboot_iter2.jpg",
          crop: "static/demos/inc_reboot_crop2.jpg",
          cx: 240,
          cy: 104.8,
          color: "#0f766e",
          text: "Step 2 (Final Accepted): H_align = 1.044 deg (-14.9% vs C-Net). Next step rebounds to 1.055 deg; halted automatically.",
        },
      ],
    },
  };

  const adaptStepBar = document.getElementById("adapt-step-pills");
  const adaptCropImg = document.getElementById("adapt-crop-img");
  const adaptFullImg = document.getElementById("adapt-full-img");
  const adaptReadout = document.getElementById("adapt-step-readout");
  const adaptSvgFocus = document.getElementById("adapt-svg-focus");
  const adaptPlayBtn = document.getElementById("adapt-play-btn");
  let activeAdaptCase = "comp_charts";
  let adaptPlayTimer = null;

  function stopAdaptPlayback() {
    if (adaptPlayTimer) {
      clearInterval(adaptPlayTimer);
      adaptPlayTimer = null;
    }
    if (adaptPlayBtn) adaptPlayBtn.textContent = "Play Steps";
  }

  function setAdaptStep(idx) {
    const steps = ADAPT_CASES[activeAdaptCase].steps;
    const info = steps[idx] || steps[steps.length - 1];
    adaptStepBar?.querySelectorAll("[data-adapt-step]").forEach((b) => {
      b.classList.toggle("active", Number(b.getAttribute("data-adapt-step")) === info.step);
    });
    if (adaptCropImg) {
      adaptCropImg.src = info.crop;
      adaptCropImg.alt = `${activeAdaptCase} ${info.label} zoomed horizontal strip`;
    }
    if (adaptFullImg) {
      adaptFullImg.src = info.full;
      adaptFullImg.alt = `${activeAdaptCase} ${info.label} full rectified page`;
    }
    if (adaptReadout) adaptReadout.textContent = info.text;
    if (adaptSvgFocus) {
      adaptSvgFocus.setAttribute("cx", String(info.cx));
      adaptSvgFocus.setAttribute("cy", String(info.cy));
      adaptSvgFocus.setAttribute("stroke", info.color);
    }
  }

  function renderAdaptCase(caseKey, initialStep = null) {
    activeAdaptCase = caseKey;
    const steps = ADAPT_CASES[caseKey].steps;
    if (adaptStepBar) {
      adaptStepBar.innerHTML = "";
      for (const s of steps) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "seg-btn";
        btn.setAttribute("data-adapt-step", String(s.step));
        btn.textContent = s.label;
        btn.addEventListener("click", () => {
          stopAdaptPlayback();
          setAdaptStep(s.step);
        });
        adaptStepBar.appendChild(btn);
      }
    }
    const targetStep = initialStep !== null ? initialStep : steps.length - 1;
    setAdaptStep(targetStep);
  }

  document.querySelectorAll("[data-adapt-case]").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopAdaptPlayback();
      const k = btn.getAttribute("data-adapt-case");
      document.querySelectorAll("[data-adapt-case]").forEach((b) => b.classList.toggle("active", b === btn));
      renderAdaptCase(k);
    });
  });

  adaptPlayBtn?.addEventListener("click", () => {
    if (adaptPlayTimer) {
      stopAdaptPlayback();
      return;
    }
    const steps = ADAPT_CASES[activeAdaptCase].steps;
    let idx = 0;
    setAdaptStep(0);
    adaptPlayBtn.textContent = "Pause";
    adaptPlayTimer = setInterval(() => {
      idx += 1;
      if (idx >= steps.length) {
        stopAdaptPlayback();
        return;
      }
      setAdaptStep(idx);
    }, 1050);
  });

  renderAdaptCase("comp_charts");

  // -------- 9-Case Visual Gallery (#cases) --------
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
        <div class="case-meta-top">
          <span class="case-badge">${item.regime_badge}</span>
          <span>${item.meta.iters_used} iters</span>
        </div>
        <div class="case-pair">
          <div class="case-thumb">
            <span>Input</span>
            <img src="${item.input}" alt="${item.title} Input" loading="lazy" />
          </div>
          <div class="case-thumb">
            <span class="is-ours">ArbDR</span>
            <img src="${item.final}" alt="${item.title} Rectified" loading="lazy" />
          </div>
        </div>
        <h3 class="case-title">${item.title}</h3>
        <p class="case-desc">${item.description}</p>
        <div class="case-foot">
          <span>${item.dataset} · ${item.meta.width}&times;${item.meta.height}</span>
          <button type="button" class="text-link-btn" data-open-in-studio="${key}">Try in Demo</button>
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

  // -------- Generic Tab Controller --------
  function bindTabGroup(groupAttr, scopeSelector) {
    document.querySelectorAll(`[${groupAttr}]`).forEach((btn) => {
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

  bindTabGroup("data-proto-tab", ".subsection");
  bindTabGroup("data-gallery-tab", "#results");
  bindTabGroup("data-result-tab", ".subsection");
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
      ".paper-figure img, .film-card img, .stage-mini img, .case-thumb img, .adapt-panel img"
    );
    if (img) openLightbox(img.src, img.alt);
  });

  lightbox?.addEventListener("click", () => lightbox.classList.remove("open"));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") lightbox?.classList.remove("open");
  });

  // -------- Clipboard Copy --------
  const copyBtn = document.getElementById("copy-bib-btn");
  const bibText = document.getElementById("bibtex-code");
  copyBtn?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(bibText.textContent.trim());
      copyBtn.textContent = "Copied";
      setTimeout(() => {
        copyBtn.textContent = "Copy";
      }, 1600);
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
      copyUsageBtn.textContent = "Copied";
      setTimeout(() => {
        copyUsageBtn.textContent = "Copy";
      }, 1600);
    } catch {
      copyUsageBtn.textContent = "Select & Ctrl+C";
    }
  });

  // -------- Online CPU Demo (#demo) --------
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
  let activeEngine = "browser";
  let currentMode = "adaptive";
  let currentInputDataUrl = null;
  let activeSampleKey = "comp_charts";

  function renderEntropyStrip(meta) {
    if (!entropyStrip) return;
    const trace = meta?.entropy_trace || [];
    const lines = meta?.num_lines || 0;
    const stopReason = meta?.stop_reason || "adaptive";

    if (trace.length > 0) {
      const chips = trace
        .map((step) => {
          const label =
            step.iter === 0
              ? `Iter 0 (C-Net): ${step.entropy.toFixed(3)} deg`
              : step.accepted
              ? `Iter ${step.iter}: ${step.entropy.toFixed(3)} deg (Accepted)`
              : `Iter ${step.iter}: ${step.entropy.toFixed(3)} deg (Auto-Stopped)`;
          const cls = step.accepted ? (step.iter === 0 ? "" : "accepted") : "stopped";
          return `<span class="trace-chip ${cls}">${label}</span>`;
        })
        .join("");
      const lineTxt = lines > 0 ? ` (${lines} LSD lines, tau=0.99)` : " (tau=0.99)";
      entropyStrip.innerHTML = `<span style="font-weight:600;color:var(--ink);">H_align Trace${lineTxt}:</span>${chips}`;
      return;
    }

    if (stopReason === "fast_1iter" || stopReason === "browser_fast_1iter") {
      entropyStrip.innerHTML =
        '<span style="font-weight:600;color:var(--ink);">Mode:</span><span class="trace-chip">Fast 1-iter fixed preset (skips LSD/RBF stopping)</span>';
    } else if (stopReason === "browser_fixed_2iter") {
      entropyStrip.innerHTML =
        '<span style="font-weight:600;color:var(--ink);">Browser WASM:</span><span class="trace-chip accepted">2 F-Net iterations executed locally in WebAssembly (use deploy/web_server.py for live LSD+RBF traces)</span>';
    } else {
      entropyStrip.innerHTML =
        '<span style="font-weight:600;color:var(--ink);">Adaptive H_align:</span><span class="trace-chip">Selects 0–5 F-Net steps automatically per image</span>';
    }
  }

  function renderPresetButtons() {
    if (!presetBar) return;
    presetBar.innerHTML = '<span class="preset-label">Presets:</span>';
    for (const key of CASE_ORDER) {
      const item = DEMO_ASSETS[key];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip" + (key === activeSampleKey ? " active" : "");
      btn.setAttribute("data-demo-sample", key);
      btn.title = `${item.category_label}: ${item.title}`;
      btn.innerHTML = `<img src="${item.input}" alt="${item.short_label}" loading="lazy" /><span>${item.short_label}</span>`;
      btn.addEventListener("click", () => selectStudioSample(key));
      presetBar.appendChild(btn);
    }
  }

  function setBrowserEngineReady() {
    if (window.ArbDRBrowserEngine) {
      activeEngine = "browser";
      statusBadge.classList.add("online");
      statusText.textContent = "Browser ONNX Ready (WASM CPU)";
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
            statusText.textContent = `Local CPU ONNX Server (${info.threads || "auto"} threads)`;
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
    teleRes.textContent = meta?.width && meta?.height ? `${meta.width}x${meta.height}` : "—";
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
        demoMsg.textContent = "Showing precomputed stage outputs.";
        return;
      }
      demoBefore.src = dataUrl;
      demoAfter.src = dataUrl;
      if (sideBefore) sideBefore.src = dataUrl;
      if (sideAfter) sideAfter.src = dataUrl;
      demoMsg.textContent = "CPU backend not connected.";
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
        demoMsg.textContent = `Completed via CPU ONNX server in ${payload.timing_ms?.total_ms} ms (${payload.iters_used} F-Net steps).`;
      } else {
        demoMsg.textContent = `Initializing browser ONNX Runtime WASM (${currentMode} mode)...`;
        payload = await window.ArbDRBrowserEngine.rectifyDataUrl(dataUrl, {
          mode: currentMode,
          returnStages: Boolean(showStagesChk?.checked),
          onStatus: (msg) => {
            demoMsg.textContent = msg;
          },
        });
        demoMsg.textContent = `Completed locally in browser WASM CPU in ${payload.timing_ms?.total_ms} ms (${payload.iters_used} F-Net steps).`;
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
    await runInferenceOnDataUrl(currentInputDataUrl || DEMO_ASSETS.comp_charts.input, activeSampleKey);
  });
})();

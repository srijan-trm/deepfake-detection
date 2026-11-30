(() => {
  const secUpload = document.getElementById("state-upload");
  const secSamples = document.getElementById("state-samples");
  const secAnalysing = document.getElementById("state-analysing");
  const secResult = document.getElementById("state-result");

  const uploadForm = document.getElementById("upload-form");
  const dropzone = document.getElementById("dropzone");
  const videoInput = document.getElementById("video-input");
  const selectedFileEl = document.getElementById("selected-file");
  const uploadErrorEl = document.getElementById("upload-error");
  const enhCheckBox = document.getElementById("enhancement-check");

  const elapsedEl = document.getElementById("elapsed-timer");
  const stageItems = Array.from(document.querySelectorAll("#stage-list .stage-item"));
  const stageEnhance = document.getElementById("stage-enhance");
  const cancelBtn = document.getElementById("cancel-btn");

  const aboutDetails = document.getElementById("about-details");
  const resetBtn = document.getElementById("reset-btn");
  const pdfBtn = document.getElementById("pdf-btn");
  const tabX = document.getElementById("tab-x");
  const tabEnh = document.getElementById("tab-enh");

  let activeJobId = null;
  let pollTimer = null;
  let elapsedTimer = null;
  let startMs = 0;
  let cancelled = false;

  let currentResult = null;
  let selectedTopItem = null;
  let activeStreamTab = "x";

  function showError(msg) {
    uploadErrorEl.textContent = msg;
    uploadErrorEl.classList.remove("hidden");
  }

  function clearError() {
    uploadErrorEl.textContent = "";
    uploadErrorEl.classList.add("hidden");
  }

  function setState(stateName) {
    secUpload.classList.toggle("hidden", stateName !== "upload");
    if (secSamples) secSamples.classList.toggle("hidden", stateName !== "upload");
    secAnalysing.classList.toggle("hidden", stateName !== "analysing");
    secResult.classList.toggle("hidden", stateName !== "result");
  }

  function stopTimers() {
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
    if (elapsedTimer) {
      clearInterval(elapsedTimer);
      elapsedTimer = null;
    }
  }

  function fmtElapsed(ms) {
    const s = Math.floor(ms / 1000);
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `Elapsed ${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }

  function updateStages(pct, msg, showEnhance) {
    stageEnhance.classList.toggle("hidden", !showEnhance);
    const thresholds = [
      { key: "sampling", min: 10 },
      { key: "face", min: 30 },
      { key: "enhance", min: 55 },
      { key: "score", min: 80 },
      { key: "gradcam", min: 92 },
    ];
    let activeKey = "sampling";
    for (const t of thresholds) {
      if (pct >= t.min) activeKey = t.key;
    }

    let seenActive = false;
    for (const li of stageItems) {
      if (li.classList.contains("hidden")) continue;
      const key = li.dataset.stage;
      const icon = li.querySelector(".stage-icon");
      li.classList.remove("active", "done");
      if (key === activeKey && pct < 100) {
        li.classList.add("active");
        icon.textContent = "●";
        seenActive = true;
      } else if (!seenActive || pct >= 100) {
        li.classList.add("done");
        icon.textContent = "✓";
      } else {
        icon.textContent = "○";
      }
    }
  }

  function startPolling(jobId, showEnhance) {
    activeJobId = jobId;
    cancelled = false;
    startMs = Date.now();
    elapsedEl.textContent = "Elapsed 00:00";
    setState("analysing");
    updateStages(10, "Starting analysis.", showEnhance);

    elapsedTimer = setInterval(() => {
      elapsedEl.textContent = fmtElapsed(Date.now() - startMs);
    }, 500);

    async function poll() {
      if (cancelled || activeJobId !== jobId) return;
      try {
        const resp = await fetch(`/status/${jobId}`, { headers: { Accept: "application/json" } });
        const data = await resp.json();
        if (cancelled) return;

        if (data.status === "done") {
          stopTimers();
          renderResult(data.result);
          setState("result");
          return;
        }
        if (data.status === "error") {
          stopTimers();
          setState("upload");
          showError(data.error_message || "Processing failed.");
          return;
        }
        updateStages(data.progress || 10, data.message || "Processing...", showEnhance);
        pollTimer = setTimeout(poll, 350);
      } catch (_err) {
        if (!cancelled) {
          stopTimers();
          setState("upload");
          showError("Lost connection to local server. Check that the app is running and try again.");
        }
      }
    }
    pollTimer = setTimeout(poll, 250);
  }

  function renderGradCamPanel() {
    if (!selectedTopItem || !currentResult) return;
    const isC = currentResult.model_choice === "C";
    const camTabs = document.getElementById("cam-tabs");
    camTabs.classList.toggle("hidden", !isC || !selectedTopItem.cam_enh_b64);

    if (!isC || activeStreamTab === "x" || !selectedTopItem.cam_enh_b64) {
      activeStreamTab = "x";
      tabX.setAttribute("aria-selected", "true");
      tabEnh.setAttribute("aria-selected", "false");
      document.getElementById("cam-input-img").src = `data:image/png;base64,${selectedTopItem.x_b64}`;
      document.getElementById("cam-input-img").alt = `Frame ${selectedTopItem.k} as uploaded`;
      document.getElementById("cam-input-cap").textContent = "As uploaded (cropped and prepared)";
      document.getElementById("cam-overlay-img").src = `data:image/png;base64,${selectedTopItem.cam_x_b64}`;
      document.getElementById("cam-overlay-img").alt = `Grad-CAM heatmap for frame ${selectedTopItem.k} (as uploaded)`;
      document.getElementById("cam-overlay-cap").textContent = `Attention map on uploaded frame (P(FAKE) = ${selectedTopItem.p_fake.toFixed(3)})`;
    } else {
      tabX.setAttribute("aria-selected", "false");
      tabEnh.setAttribute("aria-selected", "true");
      document.getElementById("cam-input-img").src = `data:image/png;base64,${selectedTopItem.enh_b64}`;
      document.getElementById("cam-input-img").alt = `Frame ${selectedTopItem.k} enhanced`;
      document.getElementById("cam-input-cap").textContent = "Enhanced stream input";
      document.getElementById("cam-overlay-img").src = `data:image/png;base64,${selectedTopItem.cam_enh_b64}`;
      document.getElementById("cam-overlay-img").alt = `Grad-CAM heatmap for frame ${selectedTopItem.k} (enhanced)`;
      document.getElementById("cam-overlay-cap").textContent = `Attention map on enhanced frame (P(FAKE) = ${selectedTopItem.p_fake.toFixed(3)})`;
    }

    document.getElementById("cam-heading").textContent =
      `Where the model looked — Frame ${selectedTopItem.k} (P(FAKE) = ${selectedTopItem.p_fake.toFixed(3)})`;
  }

  function renderResult(res) {
    currentResult = res;
    activeStreamTab = "x";

    // Notices
    const noticesEl = document.getElementById("result-notices");
    noticesEl.innerHTML = "";
    for (const n of res.notices || []) {
      const div = document.createElement("div");
      div.className = "notice-banner";
      div.textContent = n;
      noticesEl.appendChild(div);
    }

    // Verdict
    const isFlagged = res.verdict === "FAKE";
    const verdictEl = document.getElementById("verdict-line");
    verdictEl.className = `verdict-line ${isFlagged ? "verdict-flagged" : "verdict-clear"}`;
    verdictEl.textContent = isFlagged
      ? "▲ Likely manipulated."
      : "✓ No strong evidence of manipulation.";

    const pctScore = Math.max(0, Math.min(100, res.score * 100));
    const pctThresh = Math.max(0, Math.min(100, res.threshold * 100));
    document.getElementById("main-thresh").style.left = `${pctThresh}%`;
    const marker = document.getElementById("main-marker");
    marker.style.left = `${pctScore}%`;
    marker.className = `scale-marker ${isFlagged ? "flagged" : "clear"}`;
    document.getElementById("main-score-label").textContent = `Video score: ${res.score.toFixed(3)}`;
    document.getElementById("main-thresh-label").textContent = `Decision threshold: ${res.threshold.toFixed(3)}`;

    // 8-frame strip
    const topByK = new Map();
    for (const item of res.top3_gradcam || []) {
      topByK.set(item.k, item);
    }
    const stripEl = document.getElementById("frame-strip");
    stripEl.innerHTML = "";
    const barFills = [];

    for (const f of res.per_frame_scores || []) {
      const topItem = topByK.get(f.k);
      const cell = document.createElement(topItem ? "button" : "div");
      if (topItem) cell.type = "button";
      cell.className = `frame-cell${topItem ? " suspicious" : ""}`;
      cell.dataset.k = String(f.k);

      if (topItem) {
        const img = document.createElement("img");
        img.className = "frame-thumb";
        img.src = `data:image/png;base64,${topItem.x_b64}`;
        img.alt = `Sampled frame ${f.k}, score ${f.p_fake.toFixed(2)}`;
        cell.appendChild(img);
      } else {
        const ph = document.createElement("div");
        ph.className = "frame-placeholder";
        ph.textContent = `Frame ${f.k}`;
        cell.appendChild(ph);
      }

      const track = document.createElement("div");
      track.className = "frame-bar-track";
      const fill = document.createElement("div");
      fill.className = `frame-bar-fill${f.p_fake >= res.threshold ? " high" : ""}`;
      fill.dataset.targetWidth = `${Math.max(2, Math.min(100, f.p_fake * 100))}%`;
      track.appendChild(fill);
      cell.appendChild(track);
      barFills.push(fill);

      const meta = document.createElement("div");
      meta.className = "frame-meta num";
      meta.innerHTML = `<span>f${f.k}</span><span>${f.p_fake.toFixed(2)}</span>`;
      cell.appendChild(meta);

      if (topItem) {
        cell.addEventListener("click", () => {
          selectedTopItem = topItem;
          for (const c of stripEl.querySelectorAll(".frame-cell")) {
            c.classList.toggle("selected", c.dataset.k === String(f.k));
          }
          renderGradCamPanel();
        });
      }
      stripEl.appendChild(cell);
    }

    // Select top-1 suspicious frame by default
    if (res.top3_gradcam && res.top3_gradcam.length > 0) {
      selectedTopItem = res.top3_gradcam[0];
      const firstCell = stripEl.querySelector(`.frame-cell[data-k="${selectedTopItem.k}"]`);
      if (firstCell) firstCell.classList.add("selected");
      renderGradCamPanel();
    }

    // Animate 8 score bars left-to-right (single motion moment)
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduceMotion) {
      for (const bf of barFills) bf.style.width = bf.dataset.targetWidth;
    } else {
      requestAnimationFrame(() => {
        barFills.forEach((bf, idx) => {
          setTimeout(() => {
            bf.style.width = bf.dataset.targetWidth;
          }, idx * 45);
        });
      });
    }

    // Enhancement check section
    const enhSec = document.getElementById("enh-check-section");
    if (res.enhancement_check) {
      enhSec.classList.remove("hidden");
      const altScore = res.enhancement_check.score;
      const altFlagged = res.enhancement_check.verdict === "FAKE";
      document.getElementById("enh-std-score").textContent =
        `${res.score.toFixed(3)} (${res.verdict === "FAKE" ? "Likely manipulated" : "No strong evidence"})`;
      document.getElementById("enh-alt-score").textContent =
        `${altScore.toFixed(3)} (${altFlagged ? "Likely manipulated" : "No strong evidence"})`;

      document.getElementById("enh-std-thresh").style.left = `${pctThresh}%`;
      const m1 = document.getElementById("enh-std-marker");
      m1.style.left = `${pctScore}%`;
      m1.className = `scale-marker ${isFlagged ? "flagged" : "clear"}`;

      document.getElementById("enh-alt-thresh").style.left = `${pctThresh}%`;
      const m2 = document.getElementById("enh-alt-marker");
      m2.style.left = `${Math.max(0, Math.min(100, altScore * 100))}%`;
      m2.className = `scale-marker ${altFlagged ? "flagged" : "clear"}`;

      const delta = altScore - res.score;
      const dir = delta >= 0 ? "raised" : "lowered";
      document.getElementById("enh-summary-sentence").textContent =
        `Enhancement ${dir} the score by ${Math.abs(delta).toFixed(3)}.`;
    } else {
      enhSec.classList.add("hidden");
    }

    // About these results: open on first run, collapsible afterwards
    if (sessionStorage.getItem("hasSeenResult") === "1") {
      aboutDetails.removeAttribute("open");
    } else {
      aboutDetails.setAttribute("open", "");
      sessionStorage.setItem("hasSeenResult", "1");
    }

    // Small print
    const t = res.stage_timings_sec || {};
    document.getElementById("run-smallprint").textContent =
      `Model ${res.model_choice} | ${res.num_frames_scored} frames | Total ${Number(t.total || 0).toFixed(2)}s ` +
      `(sampling ${Number(t.frame_sampling || 0).toFixed(2)}s, face ${Number(t.face_detection || 0).toFixed(2)}s, ` +
      `prepare ${Number(t.degrade_and_enhance || 0).toFixed(2)}s, score ${Number(t.inference || 0).toFixed(2)}s, ` +
      `heatmaps ${Number(t.gradcam || 0).toFixed(2)}s)`;
  }

  // Event listeners
  videoInput.addEventListener("change", () => {
    clearError();
    if (videoInput.files && videoInput.files.length > 0) {
      selectedFileEl.textContent = `Selected: ${videoInput.files[0].name}`;
      selectedFileEl.classList.remove("hidden");
    }
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });
  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("drag-over");
  });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    clearError();
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      videoInput.files = e.dataTransfer.files;
      selectedFileEl.textContent = `Selected: ${e.dataTransfer.files[0].name}`;
      selectedFileEl.classList.remove("hidden");
    }
  });

  uploadForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();
    if (!videoInput.files || videoInput.files.length === 0) {
      showError("Choose a video file to check.");
      return;
    }
    const fd = new FormData(uploadForm);
    try {
      const resp = await fetch("/analyse", {
        method: "POST",
        body: fd,
        headers: { Accept: "application/json" },
      });
      const data = await resp.json();
      if (!resp.ok) {
        showError(data.error_message || "Could not start analysis.");
        return;
      }
      startPolling(data.job_id, enhCheckBox.checked);
    } catch (_err) {
      showError("Could not upload video. Check file size (max 50 MB) and try again.");
    }
  });

  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      clearError();
      const modelChoice = uploadForm.querySelector('input[name="model_choice"]:checked').value;
      try {
        const resp = await fetch("/analyse-sample", {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "application/json" },
          body: JSON.stringify({
            sample: btn.dataset.sample,
            model_choice: modelChoice,
            enhancement_check: enhCheckBox.checked,
          }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          showError(data.error_message || "Could not start sample analysis.");
          return;
        }
        startPolling(data.job_id, enhCheckBox.checked);
      } catch (_err) {
        showError("Could not start sample analysis.");
      }
    });
  });

  cancelBtn.addEventListener("click", async () => {
    cancelled = true;
    stopTimers();
    if (activeJobId) {
      fetch(`/cancel/${activeJobId}`, { method: "POST" }).catch(() => {});
    }
    activeJobId = null;
    setState("upload");
  });

  tabX.addEventListener("click", () => {
    activeStreamTab = "x";
    renderGradCamPanel();
  });
  tabEnh.addEventListener("click", () => {
    activeStreamTab = "enh";
    renderGradCamPanel();
  });

  resetBtn.addEventListener("click", () => {
    clearError();
    setState("upload");
  });
  pdfBtn.addEventListener("click", () => {
    window.print();
  });
})();

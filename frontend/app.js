import {
  FaceLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const AI_THRESHOLD = 80;

// Shared capture shutter sound (/sound/captured_06FNaal2.mp3)
const capturedAudio = new Audio("/sound/captured_06FNaal2.mp3");
capturedAudio.preload = "auto";
let audioUnlocked = false;
function unlockCapturedSound() {
  if (audioUnlocked) return;
  capturedAudio.muted = true;
  capturedAudio
    .play()
    .then(() => {
      capturedAudio.pause();
      capturedAudio.currentTime = 0;
      capturedAudio.muted = false;
      audioUnlocked = true;
    })
    .catch(() => {
      capturedAudio.muted = false;
    });
}
function playCapturedSound() {
  try {
    capturedAudio.currentTime = 0;
    capturedAudio.play().catch(() => {});
  } catch (e) {}
}

// ════════════════════════════════════════════════════════════════
// CONTROLLER 1: ROOTINLY CAPTURE
// The live loop sends 224x224 crops to the model.
// On success, the full frame is captured and shown in the summary modal.
// ════════════════════════════════════════════════════════════════
const RootinlyController = (() => {
  const videoWrapper = document.getElementById("videoWrapper");
  const summaryModal = document.getElementById("rootinlySummaryModal");
  const summaryImg = document.getElementById("rootinlySummaryImg");
  const REQUIRED_STEADY_FRAMES = 8;

  let currentStream = null;
  let isScanning = false;
  let steadyCount = 0;
  let beta = 0;
  let gamma = 0;
  let TARGET_BETA = 45;
  let BETA_TOL = 3;
  let GAMMA_TOL = 3;
  const TARGET_GAMMA = 0;
  let currentFacingMode = "environment";
  let currentDeviceId = null;
  let capturedUrl = null;

  function handleOrientation(e) {
    beta = e.beta || 0;
    gamma = e.gamma || 0;
  }

  async function open() {
    if (
      typeof DeviceOrientationEvent !== "undefined" &&
      typeof DeviceOrientationEvent.requestPermission === "function"
    ) {
      try {
        const perm = await DeviceOrientationEvent.requestPermission();
        if (perm !== "granted") throw new Error("Permission denied");
      } catch (e) {
        alert("Motion permission required to guide camera angle.");
        return;
      }
    }
    window.addEventListener("deviceorientation", handleOrientation);
    await startCameraStream(currentFacingMode);
  }

  async function startCameraStream(facing, deviceId = null) {
    if (currentStream)
      currentStream.getTracks().forEach((track) => track.stop());
    currentFacingMode = facing;
    const isFront = facing === "user";

    if (isFront) {
      document.getElementById("gauge").style.display = "none";
      document.getElementById("statusRow").style.display = "none";
      document.getElementById("subtitleText").innerText =
        "Front cam (AI Auto-Capture)";
    } else {
      TARGET_BETA = 45;
      BETA_TOL = 3;
      GAMMA_TOL = 3;
      document.getElementById("gauge").style.display = "block";
      document.getElementById("statusRow").style.display = "flex";
      document.getElementById("subtitleText").innerText =
        "Target: 45° tilt · Rear cam";
    }

    const constraints = {
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    };
    if (deviceId && !isFront) constraints.video.deviceId = { exact: deviceId };
    else constraints.video.facingMode = { ideal: facing };

    try {
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      currentStream = stream;
      currentDeviceId = stream.getVideoTracks()[0].getSettings().deviceId;
      const video = document.getElementById("cameraVideo");
      video.srcObject = stream;
      await video.play();
      video.classList.toggle("mirrored", isFront);

      const allDevices = await navigator.mediaDevices.enumerateDevices();
      const backCameras = allDevices.filter(
        (d) =>
          d.kind === "videoinput" &&
          (!d.label ||
            d.label.toLowerCase().includes("back") ||
            d.label.toLowerCase().includes("environment")),
      );
      document.getElementById("lensBtn").style.display =
        !isFront && backCameras.length > 1 ? "inline-flex" : "none";

      document.getElementById("cameraContainer").style.display = "block";
      document.body.style.overflow = "hidden";
      summaryModal.style.display = "none";

      isScanning = true;
      steadyCount = 0;
      document.getElementById("liveHoldProgress").style.width = "0%";
      videoWrapper.classList.remove("detected", "gyro-ok");
      runInferenceLoop();
    } catch (err) {
      alert("Could not access camera.");
      stop();
    }
  }

  async function toggleLens() {
    if (currentFacingMode !== "environment") return;
    const allDevices = await navigator.mediaDevices.enumerateDevices();
    let backCameras = allDevices.filter(
      (d) =>
        d.kind === "videoinput" &&
        (!d.label ||
          d.label.toLowerCase().includes("back") ||
          d.label.toLowerCase().includes("environment")),
    );
    if (backCameras.length === 0)
      backCameras = allDevices.filter((d) => d.kind === "videoinput");
    if (backCameras.length <= 1)
      return alert("No additional rear lenses detected.");
    let idx = backCameras.findIndex((d) => d.deviceId === currentDeviceId);
    idx = (idx + 1) % backCameras.length;
    await startCameraStream("environment", backCameras[idx].deviceId);
  }

  function updateGyroHUD(tiltOk, rollOk, betaErr, isFront) {
    if (isFront) return;
    const maxBeta = 90;
    const betaClamped = Math.max(0, Math.min(maxBeta, Math.abs(beta)));
    const offset = 144.51 * (1 - betaClamped / maxBeta);
    document
      .getElementById("gaugeArc")
      .setAttribute("stroke-dashoffset", offset.toFixed(2));
    document
      .getElementById("gaugeArc")
      .setAttribute("stroke", tiltOk ? "#00e68a" : "#ff6b6b");

    const gaugeVal = document.getElementById("gaugeVal");
    gaugeVal.textContent = Math.round(beta) + "°";
    gaugeVal.style.color = tiltOk ? "#00e68a" : "#fff";

    document.getElementById("pipAngle").className =
      "pip " + (tiltOk ? "on" : "off");
    document.getElementById("chipAngle").className =
      "chip " + (tiltOk ? "pass" : "fail");
    document.getElementById("lblAngle").textContent = tiltOk
      ? Math.round(beta) + "° ✓"
      : Math.round(beta) + "°";

    document.getElementById("pipRoll").className =
      "pip " + (rollOk ? "on" : "off");
    document.getElementById("chipRoll").className =
      "chip " + (rollOk ? "pass" : "fail");
    document.getElementById("lblRoll").textContent = rollOk
      ? "Level ✓"
      : "Tilted";

    if (!tiltOk || !rollOk) {
      const hints = [];
      if (!tiltOk)
        hints.push(
          betaErr > 0 && Math.abs(beta) < TARGET_BETA
            ? "Tilt phone Forward ↓"
            : "Tilt phone Upright ↑",
        );
      if (!rollOk)
        hints.push(gamma < TARGET_GAMMA ? "Rotate Left ↶" : "Rotate Right ↷");
      document.getElementById("guideMsg").textContent = hints.join("  ·  ");
      document.getElementById("guideMsg").className = "guide-main bad";
      document.getElementById("guideSub").textContent =
        `Target: ${TARGET_BETA}° tilt (±${BETA_TOL}°), level hold`;
    }
  }

  async function runInferenceLoop() {
    const video = document.getElementById("cameraVideo");
    const sampleCanvas = document.createElement("canvas");
    sampleCanvas.width = 224;
    sampleCanvas.height = 224;
    const sampleCtx = sampleCanvas.getContext("2d");

    while (isScanning) {
      if (video.readyState === video.HAVE_ENOUGH_DATA) {
        const isFront = currentFacingMode === "user";
        let gyroOk = true;

        if (!isFront) {
          let betaErr = Math.abs(beta - TARGET_BETA);
          if (betaErr > 180) betaErr = 360 - betaErr;
          const gammaErr = Math.abs(gamma - TARGET_GAMMA);
          const tiltOk = betaErr <= BETA_TOL;
          const rollOk = gammaErr <= GAMMA_TOL;
          gyroOk = tiltOk && rollOk;
          updateGyroHUD(tiltOk, rollOk, betaErr, isFront);

          if (!gyroOk) {
            steadyCount = 0;
            document.getElementById("liveHoldProgress").style.width = "0%";
            videoWrapper.classList.remove("detected", "gyro-ok");
          } else {
            videoWrapper.classList.add("gyro-ok");
            document.getElementById("guideMsg").textContent =
              "Angle Perfect. Analyzing Scalp...";
            document.getElementById("guideMsg").className = "guide-main ok";
          }
        } else {
          videoWrapper.classList.add("gyro-ok");
          document.getElementById("guideMsg").textContent =
            "Analyzing Scalp...";
          document.getElementById("guideMsg").className = "guide-main ok";
          document.getElementById("guideSub").textContent =
            "Keep vertex in the target box";
        }

        if (gyroOk) {
          const vw = video.videoWidth;
          const vh = video.videoHeight;
          const cropSize = Math.min(vw, vh) * 0.8;
          sampleCtx.drawImage(
            video,
            (vw - cropSize) / 2,
            (vh - cropSize) / 2,
            cropSize,
            cropSize,
            0,
            0,
            224,
            224,
          );
          const blob = await new Promise((res) =>
            sampleCanvas.toBlob(res, "image/webp", 0.8),
          );
          const formData = new FormData();
          formData.append("file", blob, "frame.webp");
          const thresholdVal = AI_THRESHOLD / 100.0;
          try {
            const res = await fetch(`/validate?threshold=${thresholdVal}`, {
              method: "POST",
              body: formData,
            });
            const data = await res.json();
            if (data.is_valid || data.confidence >= AI_THRESHOLD) {
              steadyCount++;
              videoWrapper.classList.add("detected");
              document.getElementById("guideMsg").textContent =
                "Hold still...";
            } else {
              steadyCount = 0;
              videoWrapper.classList.remove("detected");
              document.getElementById("guideMsg").textContent =
                "Scalp not detected in box.";
              document.getElementById("guideMsg").className = "guide-main bad";
            }
            document.getElementById("liveHoldProgress").style.width =
              `${Math.min((steadyCount / REQUIRED_STEADY_FRAMES) * 100, 100)}%`;

            if (steadyCount >= REQUIRED_STEADY_FRAMES) {
              isScanning = false;
              captureSnapshot();
              break;
            }
          } catch (e) {}
        }
      }
      await new Promise((res) => setTimeout(res, 120));
    }
  }

  function captureSnapshot() {
    isScanning = false;
    const video = document.getElementById("cameraVideo");
    const vw = video.videoWidth,
      vh = video.videoHeight;
    const isFront = currentFacingMode === "user";

    // Full frame, mirrored on the front cam to match the preview
    const fullCanvas = document.createElement("canvas");
    fullCanvas.width = vw;
    fullCanvas.height = vh;
    const fullCtx = fullCanvas.getContext("2d");
    if (isFront) {
      fullCtx.translate(vw, 0);
      fullCtx.scale(-1, 1);
    }
    fullCtx.drawImage(video, 0, 0, vw, vh);

    // Frame is drawn, so it is safe to stop the camera now
    stop();
    playCapturedSound();

    fullCanvas.toBlob(
      (fullBlob) => {
        if (capturedUrl) URL.revokeObjectURL(capturedUrl);
        capturedUrl = URL.createObjectURL(fullBlob);
        showSummary(`${isFront ? "Front cam" : "Rear cam"} · ${vw}×${vh}`);
      },
      "image/jpeg",
      0.92,
    );
  }

  function showSummary(label) {
    summaryImg.src = capturedUrl;
    summaryModal.style.display = "block";
  }

  function downloadCapture() {
    if (!capturedUrl) return;
    const a = document.createElement("a");
    a.href = capturedUrl;
    a.download = "1-top-vertex.jpg";
    a.click();
  }

  function stop() {
    isScanning = false;
    window.removeEventListener("deviceorientation", handleOrientation);
    if (currentStream) {
      currentStream.getTracks().forEach((track) => track.stop());
      currentStream = null;
    }
    document.getElementById("cameraVideo").srcObject = null;
    document.getElementById("cameraContainer").style.display = "none";
    document.body.style.overflow = "auto";
  }

  const guidelinesDialog = document.getElementById("rootinlyGuidelinesDialog");
  document.getElementById("rootinlyLaunchBtn").onclick = () => {
    unlockCapturedSound();
    guidelinesDialog.showModal();
  };
  document.getElementById("rootinlyCancelGuidelinesBtn").onclick = () => {
    guidelinesDialog.close();
  };
  document.getElementById("rootinlyContinueBtn").onclick = () => {
    guidelinesDialog.close();
    open();
  };
  document.getElementById("rootinlyFlipBtn").onclick = () =>
    startCameraStream(
      currentFacingMode === "environment" ? "user" : "environment",
    );
  document.getElementById("lensBtn").onclick = toggleLens;
  document.getElementById("rootinlyCancelBtn").onclick = stop;
  document.getElementById("rootinlyRetakeBtn").onclick = () => {
    summaryModal.style.display = "none";
    open();
  };
  document.getElementById("rootinlyDownloadBtn").onclick = downloadCapture;
  document.getElementById("rootinlyDoneBtn").onclick = () => {
    summaryModal.style.display = "none";
  };
})();

// ════════════════════════════════════════════════════════════════
// CONTROLLER 2: PEEKAI CAPTURE (Separate 5-Step Flow)
// ════════════════════════════════════════════════════════════════
const PeekAIController = (() => {
  const RING_CIRCUMFERENCE = 213.63;
  const stage = document.getElementById("peekaiStage");
  const video = document.getElementById("peekaiVideo");
  const lumaCanvas = document.createElement("canvas");
  lumaCanvas.width = 160;
  lumaCanvas.height = 120;
  const lumaCtx = lumaCanvas.getContext("2d", { willReadFrequently: true });
  const vertexCanvas = document.createElement("canvas");
  vertexCanvas.width = 224;
  vertexCanvas.height = 224;
  const vertexCtx = vertexCanvas.getContext("2d");

  let landmarker = null;
  let config = null;
  let stream = null;
  let currentFacing = "user";
  let stepIdx = 0;
  let captures = [];
  let retakeIdx = null;
  let running = false;
  let manualMode = false;
  let faceReadyForStep = false;
  let holdStartMs = null;
  let settleUntilMs = 0;
  let stepEnterMs = 0;
  let lastVideoTime = -1;
  let sweepArmed = false;
  let sweepLastSeenMs = 0;
  let sweepTimer = null;
  let vertexSteady = 0;
  let vertexBusy = false;

  async function initMediaPipe() {
    if (landmarker) return;
    const fileset = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm",
    );
    const modelUrl =
      "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
    try {
      landmarker = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: modelUrl, delegate: "GPU" },
        outputFaceBlendshapes: false,
        outputFacialTransformationMatrixes: true,
        runningMode: "VIDEO",
        numFaces: 1,
      });
    } catch (e) {
      landmarker = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: modelUrl, delegate: "CPU" },
        outputFaceBlendshapes: false,
        outputFacialTransformationMatrixes: true,
        runningMode: "VIDEO",
        numFaces: 1,
      });
    }
  }

  function extractEuler(m) {
    const r00 = m[0],
      r10 = m[1],
      r20 = m[2],
      r21 = m[6],
      r22 = m[10];
    const sy = Math.hypot(r00, r10);
    const pitch = sy > 1e-6 ? Math.atan2(r21, r22) : Math.atan2(-m[9], m[5]);
    const yaw = Math.atan2(-r20, sy);
    const roll = sy > 1e-6 ? Math.atan2(r10, r00) : 0;
    const deg = 180 / Math.PI;
    // Negate pitch so chin-down is negative (-25° to -40°) and chin-up is positive
    return { yaw: yaw * deg, pitch: -pitch * deg, roll: roll * deg };
  }

  function computeLuma(bbox) {
    const w = lumaCanvas.width,
      h = lumaCanvas.height;
    lumaCtx.drawImage(video, 0, 0, w, h);
    const x0 = Math.max(0, Math.floor(bbox.minX * w));
    const y0 = Math.max(0, Math.floor(bbox.minY * h));
    const x1 = Math.min(w, Math.ceil(bbox.maxX * w));
    const y1 = Math.min(h, Math.ceil(bbox.maxY * h));
    const data = lumaCtx.getImageData(
      x0,
      y0,
      Math.max(1, x1 - x0),
      Math.max(1, y1 - y0),
    ).data;
    let sum = 0;
    for (let i = 0; i < data.length; i += 4)
      sum += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    return sum / (data.length / 4 || 1);
  }

  async function startCamera(facing) {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    currentFacing = facing;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: facing },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
        audio: false,
      });
    } catch (e) {
      stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      });
    }
    video.srcObject = stream;
    await video.play();
    video.classList.toggle("mirrored", facing === "user");
  }

  async function enterStep(idx) {
    stepIdx = idx;
    const step = config.steps[idx];
    holdStartMs = null;
    settleUntilMs = 0;
    sweepArmed = false;
    clearTimeout(sweepTimer);
    sweepTimer = null;
    vertexSteady = 0;
    manualMode = false;
    stepEnterMs = Date.now();

    document.getElementById("peekaiManualFallbackBtn").style.display = "none";
    const shutter = document.getElementById("peekaiShutterBtn");
    shutter.disabled = true;
    shutter.classList.remove("manual-ready");
    shutter.textContent = "AUTO";
    document
      .getElementById("peekaiHoldRingArc")
      .setAttribute("stroke-dashoffset", RING_CIRCUMFERENCE.toFixed(2));

    document
      .querySelectorAll("#peekaiStepPills .step-pill")
      .forEach((el, i) => {
        el.classList.toggle("active", i === idx);
        el.classList.toggle("done", Boolean(captures[i]));
      });

    document.getElementById("peekaiScannerBox").classList.remove("aligned");
    const arrowEl = document.getElementById("peekaiDirArrow");
    arrowEl.style.display = "none";
    arrowEl.className = "dir-arrow";
    document.getElementById("peekaiTelemetryRow").style.display =
      step.mode === "vertex" ? "none" : "flex";

    if (!stream || currentFacing !== step.facing) {
      await startCamera(step.facing);
    }

    if (step.mode === "vertex") {
      faceReadyForStep = true;
      if (step.arrow) {
        document.getElementById("peekaiDirArrowIcon").textContent = step.arrow;
        document.getElementById("peekaiDirArrowText").textContent =
          step.arrowLabel || "";
        arrowEl.className = `dir-arrow dir-${step.arrowDir || "up"}`;
        arrowEl.style.display = "flex";
      }
      document.getElementById("peekaiGuideTitle").textContent = step.name;
      document.getElementById("peekaiGuideTitle").className = "guide-title";
      document.getElementById("peekaiGuideSub").textContent = step.hint;
    } else {
      faceReadyForStep = false;
      document.getElementById("peekaiGuideTitle").textContent =
        "Position your full face in view";
      document.getElementById("peekaiGuideTitle").className =
        "guide-title warn";
      document.getElementById("peekaiGuideSub").textContent =
        "Instructions will start once your entire face is visible";
    }
  }

  async function capturePhoto(meta = {}) {
    const step = config.steps[stepIdx];
    const vw = video.videoWidth,
      vh = video.videoHeight;
    const c = document.createElement("canvas");
    c.width = vw;
    c.height = vh;
    c.getContext("2d").drawImage(video, 0, 0, vw, vh);
    const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.92));
    const url = URL.createObjectURL(blob);

    const flash = document.getElementById("peekaiFlashOverlay");
    flash.classList.add("active");
    setTimeout(() => flash.classList.remove("active"), 180);
    playCapturedSound();

    captures[stepIdx] = { stepId: step.id, stepName: step.name, url, meta };
    document.getElementById("peekaiCheckText").textContent =
      `${step.name} Captured!`;
    document.getElementById("peekaiCheckOverlay").style.display = "flex";
    await new Promise((r) => setTimeout(r, 850));
    document.getElementById("peekaiCheckOverlay").style.display = "none";

    if (retakeIdx !== null) {
      retakeIdx = null;
      showSummary();
    } else if (stepIdx + 1 < config.steps.length) {
      await enterStep(stepIdx + 1);
    } else {
      showSummary();
    }
  }

  function showSummary() {
    stop();
    playCapturedSound();
    const grid = document.getElementById("peekaiSummaryGrid");
    grid.innerHTML = "";
    captures.forEach((cap, idx) => {
      if (!cap) return;
      const div = document.createElement("div");
      div.className = "summary-card";
      div.innerHTML = `
        <img src="${cap.url}" alt="${cap.stepName}" />
        <div class="summary-meta">
          <strong>${idx + 1}. ${cap.stepName}</strong>
          <div class="mini-btn-row">
            <button class="mini-btn" data-retake="${idx}">Retake</button>
            <button class="mini-btn" data-save="${idx}">Save</button>
          </div>
        </div>`;
      grid.appendChild(div);
    });
    grid.querySelectorAll("[data-retake]").forEach((b) => {
      b.onclick = async () => {
        retakeIdx = parseInt(b.dataset.retake, 10);
        document.getElementById("peekaiSummaryModal").style.display = "none";
        await launch(retakeIdx);
      };
    });
    grid.querySelectorAll("[data-save]").forEach((b) => {
      b.onclick = () => {
        const i = parseInt(b.dataset.save, 10);
        const a = document.createElement("a");
        a.href = captures[i].url;
        a.download = `${i + 1}-${captures[i].stepId}.jpg`;
        a.click();
      };
    });
    document.getElementById("peekaiSummaryModal").style.display = "block";
  }

  async function frameLoop() {
    if (!running) return;
    const step = config.steps[stepIdx];
    const now = performance.now();

    if (
      !manualMode &&
      faceReadyForStep &&
      Date.now() - stepEnterMs > config.manualFallbackMs
    ) {
      document.getElementById("peekaiManualFallbackBtn").style.display =
        "inline-flex";
    }

    if (step.mode === "vertex") {
      if (!manualMode && !vertexBusy && video.readyState >= 2) {
        vertexBusy = true;
        try {
          const vw = video.videoWidth,
            vh = video.videoHeight;
          const crop = Math.min(vw, vh) * 0.8;
          vertexCtx.drawImage(
            video,
            (vw - crop) / 2,
            (vh - crop) / 2,
            crop,
            crop,
            0,
            0,
            224,
            224,
          );
          const blob = await new Promise((res) =>
            vertexCanvas.toBlob(res, "image/webp", 0.8),
          );
          const fd = new FormData();
          fd.append("file", blob, "vertex.webp");
          const thr = AI_THRESHOLD / 100.0;
          const res = await fetch(`/validate?threshold=${thr}`, {
            method: "POST",
            body: fd,
          });
          const data = await res.json();
          if (data.is_valid) {
            vertexSteady++;
            document
              .getElementById("peekaiScannerBox")
              .classList.add("aligned");
            document.getElementById("peekaiGuideTitle").textContent =
              `Hold still... (${Math.round(data.confidence)}%)`;
            document.getElementById("peekaiGuideTitle").className =
              "guide-title ok";
            const pct = Math.min(1, vertexSteady / 6);
            document
              .getElementById("peekaiHoldRingArc")
              .setAttribute(
                "stroke-dashoffset",
                (RING_CIRCUMFERENCE * (1 - pct)).toFixed(2),
              );
            if (vertexSteady >= 6) {
              running = false;
              await capturePhoto({ confidence: data.confidence });
              running = true;
            }
          } else {
            vertexSteady = 0;
            document
              .getElementById("peekaiScannerBox")
              .classList.remove("aligned");
            document
              .getElementById("peekaiHoldRingArc")
              .setAttribute("stroke-dashoffset", RING_CIRCUMFERENCE.toFixed(2));
            document.getElementById("peekaiGuideTitle").textContent =
              "Center top of scalp in box";
            document.getElementById("peekaiGuideTitle").className =
              "guide-title";
          }
        } catch (e) {
        } finally {
          vertexBusy = false;
        }
      }
      requestAnimationFrame(frameLoop);
      return;
    }

    if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      const res = landmarker.detectForVideo(video, now);
      if (
        res.faceLandmarks?.length > 0 &&
        res.facialTransformationMatrixes?.length > 0
      ) {
        const lm = res.faceLandmarks[0];
        const { yaw, pitch, roll } = extractEuler(
          res.facialTransformationMatrixes[0].data,
        );
        let minX = 1,
          maxX = 0,
          minY = 1,
          maxY = 0;
        for (const p of lm) {
          if (p.x < minX) minX = p.x;
          if (p.x > maxX) maxX = p.x;
          if (p.y < minY) minY = p.y;
          if (p.y > maxY) maxY = p.y;
        }
        const boxH = maxY - minY;
        const cx = (minX + maxX) / 2,
          cy = (minY + maxY) / 2;
        const fullyVisible =
          minX >= 0.01 &&
          maxX <= 0.99 &&
          minY >= 0.01 &&
          maxY <= 0.99 &&
          boxH >= 0.2;

        if (!faceReadyForStep) {
          if (fullyVisible) {
            faceReadyForStep = true;
            stepEnterMs = Date.now();
            settleUntilMs = now + (step.id === "front" ? 2200 : 1000);
            const arrow = document.getElementById("peekaiDirArrow");
            if (step.arrow) {
              document.getElementById("peekaiDirArrowIcon").textContent =
                step.arrow;
              document.getElementById("peekaiDirArrowText").textContent =
                step.arrowLabel || "";
              arrow.className = `dir-arrow dir-${step.arrowDir || "left"}`;
              arrow.style.display = "flex";
            }
            document.getElementById("peekaiGuideTitle").textContent =
              step.id === "front"
                ? "Capture Front — Look straight ahead"
                : step.name;
            document.getElementById("peekaiGuideTitle").className =
              "guide-title";
            document.getElementById("peekaiGuideSub").textContent = step.hint;
          } else {
            document.getElementById("peekaiGuideTitle").textContent =
              "Position your full face in view";
            document.getElementById("peekaiGuideTitle").className =
              "guide-title warn";
            document.getElementById("peekaiGuideSub").textContent =
              "Make sure your entire face is inside the frame";
            requestAnimationFrame(frameLoop);
            return;
          }
        }

        if (now < settleUntilMs) {
          const secs = Math.ceil((settleUntilMs - now) / 1000);
          document.getElementById("peekaiGuideTitle").textContent =
            step.id === "front"
              ? `Capture Front — Get ready (${secs}s)`
              : `${step.name} — Get ready (${secs}s)`;
          document.getElementById("peekaiGuideTitle").className =
            "guide-title";
          document.getElementById("peekaiGuideSub").textContent = step.hint;
          requestAnimationFrame(frameLoop);
          return;
        }

        const f = config.framing;
        const distOk =
          boxH >= f.minFaceHeightRatio && boxH <= f.maxFaceHeightRatio;
        const centerOk = cx >= 0.15 && cx <= 0.85 && cy >= 0.15 && cy <= 0.85;
        const luma = computeLuma({ minX, minY, maxX, maxY });
        const lightOk = luma >= f.minLuma && luma <= f.maxLuma;
        const yawOk = yaw >= step.yawMin && yaw <= step.yawMax;
        const pitchOk = pitch >= step.pitchMin && pitch <= step.pitchMax;
        const rollOk = roll >= step.rollMin && roll <= step.rollMax;

        if (step.sweepThreshold !== undefined) {
          const past =
            step.sweepThreshold > 0
              ? yaw >= step.sweepThreshold
              : yaw <= step.sweepThreshold;
          if (past && pitchOk && rollOk && fullyVisible) {
            sweepArmed = true;
            sweepLastSeenMs = now;
          }
        }

        const setChip = (id, text, ok) => {
          const el = document.getElementById(id);
          el.textContent = text;
          el.className = `t-chip ${ok ? "ok" : "bad"}`;
        };
        setChip("chipYaw", `Yaw ${Math.round(yaw)}°`, yawOk);
        setChip("chipPitch", `Pitch ${Math.round(pitch)}°`, pitchOk);
        setChip("chipRollP", `Roll ${Math.round(roll)}°`, rollOk);
        setChip("chipDist", `Size ${Math.round(boxH * 100)}%`, distOk);
        setChip("chipLight", `Light ${Math.round(luma)}`, lightOk);

        const allOk =
          fullyVisible &&
          distOk &&
          centerOk &&
          lightOk &&
          yawOk &&
          pitchOk &&
          rollOk;
        document
          .getElementById("peekaiScannerBox")
          .classList.toggle("aligned", allOk);

        if (!manualMode) {
          if (allOk) {
            document.getElementById("peekaiDirArrow").style.display = "none";
            if (!holdStartMs) holdStartMs = now;
            const pct = Math.min(1, (now - holdStartMs) / config.holdDurationMs);
            document
              .getElementById("peekaiHoldRingArc")
              .setAttribute(
                "stroke-dashoffset",
                (RING_CIRCUMFERENCE * (1 - pct)).toFixed(2),
              );
            document.getElementById("peekaiGuideTitle").textContent =
              "Hold steady...";
            document.getElementById("peekaiGuideTitle").className =
              "guide-title ok";
            if (pct >= 1) {
              running = false;
              await capturePhoto({
                yaw: Math.round(yaw),
                pitch: Math.round(pitch),
                roll: Math.round(roll),
                luma: Math.round(luma),
              });
              running = true;
            }
          } else {
            holdStartMs = null;
            document
              .getElementById("peekaiHoldRingArc")
              .setAttribute("stroke-dashoffset", RING_CIRCUMFERENCE.toFixed(2));
            if (step.arrow) {
              const arrow = document.getElementById("peekaiDirArrow");
              document.getElementById("peekaiDirArrowIcon").textContent =
                step.arrow;
              document.getElementById("peekaiDirArrowText").textContent =
                step.arrowLabel || "";
              arrow.className = `dir-arrow dir-${step.arrowDir || "left"}`;
              arrow.style.display = "flex";
            }
            const title = document.getElementById("peekaiGuideTitle");
            if (!fullyVisible) {
              title.textContent = "Keep your full face inside the frame";
              title.className = "guide-title warn";
            } else if (!lightOk) {
              title.textContent =
                luma < f.minLuma
                  ? "Move to a brighter area"
                  : "Avoid harsh backlight";
              title.className = "guide-title warn";
            } else if (!distOk) {
              title.textContent =
                boxH < f.minFaceHeightRatio
                  ? "Move closer to camera"
                  : "Move slightly back";
              title.className = "guide-title warn";
            } else if (!centerOk) {
              title.textContent = "Center your face in the outline";
              title.className = "guide-title warn";
            } else {
              title.textContent = step.hint;
              title.className = "guide-title";
            }
          }
        }
      } else if (
        sweepArmed &&
        now - sweepLastSeenMs < 400 &&
        !sweepTimer &&
        !manualMode
      ) {
        sweepArmed = false;
        document.getElementById("peekaiGuideTitle").textContent =
          "Hold that profile...";
        document.getElementById("peekaiGuideTitle").className =
          "guide-title ok";
        sweepTimer = setTimeout(async () => {
          sweepTimer = null;
          if (!running) return;
          running = false;
          await capturePhoto({ mode: "sweep_delayed" });
          running = true;
        }, 1000);
      } else if (!sweepTimer) {
        holdStartMs = null;
        document
          .getElementById("peekaiScannerBox")
          .classList.remove("aligned");
        document.getElementById("peekaiGuideTitle").textContent =
          "Face not detected";
        document.getElementById("peekaiGuideTitle").className =
          "guide-title warn";
      }
    }
    requestAnimationFrame(frameLoop);
  }

  function stop() {
    running = false;
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    video.srcObject = null;
    stage.style.display = "none";
  }

  let prepCancelled = false;

  async function openPrepModal() {
    prepCancelled = false;
    const modal = document.getElementById("peekaiPrepModal");
    const statusEl = document.getElementById("peekaiPrepStatus");
    const startBtn = document.getElementById("peekaiStartCaptureBtn");
    modal.style.display = "flex";

    if (landmarker && config) {
      statusEl.textContent = "AI tracker ready";
      statusEl.className = "prep-status ready";
      startBtn.disabled = false;
      startBtn.textContent = "Start Capture";
      return;
    }

    statusEl.textContent = "Loading AI tracker...";
    statusEl.className = "prep-status";
    startBtn.disabled = true;
    startBtn.textContent = "Loading...";

    try {
      if (!config) {
        const res = await fetch("/api/guided-config");
        config = await res.json();
      }
      await initMediaPipe();
      if (!prepCancelled) {
        statusEl.textContent = "AI tracker ready";
        statusEl.className = "prep-status ready";
        startBtn.disabled = false;
        startBtn.textContent = "Start Capture";
      }
    } catch (e) {
      statusEl.textContent = "Failed to load AI tracker";
      startBtn.disabled = true;
      startBtn.textContent = "Unavailable";
    }
  }

  async function launch(startStep = 0) {
    if (!config) {
      const res = await fetch("/api/guided-config");
      config = await res.json();
    }
    await initMediaPipe();
    if (retakeIdx === null) captures = new Array(config.steps.length).fill(null);
    stage.style.display = "block";
    await enterStep(startStep);
    running = true;
    requestAnimationFrame(frameLoop);
  }

  document.getElementById("peekaiLaunchBtn").onclick = () => openPrepModal();
  document.getElementById("peekaiCancelPrepBtn").onclick = () => {
    prepCancelled = true;
    document.getElementById("peekaiPrepModal").style.display = "none";
  };
  document.getElementById("peekaiStartCaptureBtn").onclick = () => {
    unlockCapturedSound();
    document.getElementById("peekaiPrepModal").style.display = "none";
    launch(0).catch((e) => alert(e.message));
  };
  document.getElementById("peekaiExitBtn").onclick = stop;
  document.getElementById("peekaiFlipBtn").onclick = () =>
    startCamera(currentFacing === "user" ? "environment" : "user");
  document.getElementById("peekaiManualFallbackBtn").onclick = () => {
    manualMode = true;
    document.getElementById("peekaiManualFallbackBtn").style.display = "none";
    const b = document.getElementById("peekaiShutterBtn");
    b.disabled = false;
    b.classList.add("manual-ready");
    b.textContent = "SNAP";
  };
  document.getElementById("peekaiShutterBtn").onclick = async () => {
    if (!manualMode) return;
    running = false;
    await capturePhoto({ manual: true });
    if (stepIdx < config.steps.length) {
      running = true;
      requestAnimationFrame(frameLoop);
    }
  };
  document.getElementById("peekaiDownloadAllBtn").onclick = () => {
    captures.forEach((cap, idx) => {
      if (!cap) return;
      const a = document.createElement("a");
      a.href = cap.url;
      a.download = `${idx + 1}-${cap.stepId}.jpg`;
      a.click();
    });
  };
  document.getElementById("peekaiCloseSummaryBtn").onclick = () => {
    document.getElementById("peekaiSummaryModal").style.display = "none";
  };
})();
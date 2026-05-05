const fileInput = document.getElementById("fileInput");
const uploadBtn = document.getElementById("uploadBtn");
const startCamBtn = document.getElementById("startCamBtn");
const captureBtn = document.getElementById("captureBtn");
const stopCamBtn = document.getElementById("stopCamBtn");
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const statusEl = document.getElementById("status");
const confidenceEl = document.getElementById("confidence");
const modeEl = document.getElementById("mode");
const resultImg = document.getElementById("resultImg");
const spinner = document.getElementById("spinner");
const apiBaseInput = document.getElementById("apiBase");

let stream = null;

function apiBase() {
  return (apiBaseInput.value || "http://127.0.0.1:5000").replace(/\/+$/, "");
}

function setLoading(isLoading) {
  spinner.classList.toggle("hidden", !isLoading);
  uploadBtn.disabled = isLoading;
  captureBtn.disabled = isLoading || !stream;
}

function setStatus(text, kind) {
  statusEl.textContent = text;
  statusEl.classList.remove("good", "bad", "neutral");
  statusEl.classList.add(kind || "neutral");
}

function setMeta({ confidence, simulated }) {
  if (typeof confidence === "number") {
    confidenceEl.textContent = confidence.toFixed(2);
  } else {
    confidenceEl.textContent = "—";
  }
  modeEl.textContent = simulated ? "Simulated class (fallback)" : "Gun/Weapon class";
}

function showResultImage(relativeUrl) {
  const url = `${apiBase()}${relativeUrl}?t=${Date.now()}`; // cache-buster
  resultImg.src = url;
  resultImg.style.display = "block";
}

async function detectWithBlob(blob, filename = "image.jpg") {
  const form = new FormData();
  form.append("image", blob, filename);

  setLoading(true);
  setStatus("Detecting…", "neutral");
  setMeta({ confidence: null, simulated: false });

  try {
    const res = await fetch(`${apiBase()}/detect`, {
      method: "POST",
      body: form,
    });
    const data = await res.json().catch(() => ({}));

    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }

    const detected = !!data.detected;
    const simulated = !!data.simulated;
    const confidence = typeof data.confidence === "number" ? data.confidence : null;
    setMeta({ confidence, simulated });

    if (detected) {
      setStatus(simulated ? "Gun Detected (Simulated)" : "Gun Detected", "bad");
    } else {
      setStatus("No Gun Detected", "good");
    }

    if (data.image_url) showResultImage(data.image_url);
  } catch (e) {
    setStatus(`Error: ${e.message}`, "neutral");
  } finally {
    setLoading(false);
  }
}

uploadBtn.addEventListener("click", async () => {
  const file = fileInput.files && fileInput.files[0];
  if (!file) {
    setStatus("Please choose an image first.", "neutral");
    return;
  }
  await detectWithBlob(file, file.name || "upload.jpg");
});

startCamBtn.addEventListener("click", async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    video.srcObject = stream;
    captureBtn.disabled = false;
    stopCamBtn.disabled = false;
    setStatus("Webcam started. Click Capture & Detect.", "neutral");
  } catch (e) {
    setStatus(`Webcam error: ${e.message}`, "neutral");
  }
});

stopCamBtn.addEventListener("click", () => {
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  video.srcObject = null;
  captureBtn.disabled = true;
  stopCamBtn.disabled = true;
  setStatus("Webcam stopped.", "neutral");
});

captureBtn.addEventListener("click", async () => {
  if (!stream) return;
  const w = video.videoWidth || 640;
  const h = video.videoHeight || 480;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0, w, h);

  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
  if (!blob) {
    setStatus("Failed to capture frame.", "neutral");
    return;
  }
  await detectWithBlob(blob, "webcam.jpg");
});

// Small UX: test backend reachability on load
(async function ping() {
  try {
    const res = await fetch(`${apiBase()}/health`);
    if (res.ok) setStatus("Ready. Upload an image or start webcam.", "neutral");
  } catch {
    setStatus("Start the backend (see README), then try again.", "neutral");
  }
})();

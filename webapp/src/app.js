// The phone is only a camera: record a silent clip from the front camera and POST it to the laptop (/api/transcribe).
// The laptop reads the lips, looks at its own screen for context and shows the sentence (/desk); this page shows a status only.
// No audio is captured.
"use strict";

const $ = (id) => document.getElementById(id);
const COUNTDOWN = 2;     // seconds to settle after tapping record
const MAX_SECONDS = 30;  // auto-stop
const TOKEN_KEY = "mc-token";

let stream, recorder, chunks, timerId, tickId, state = "starting"; // starting | idle | countdown | recording | busy | error

function setState(s) {
  state = s;
  document.body.classList.toggle("recording", s === "recording");
  $("rec").disabled = s === "starting" || s === "busy" || s === "error";
  $("rec").setAttribute("aria-label", s === "recording" ? "Stop" : "Record");
  $("hint").hidden = s !== "idle";
  $("timer").hidden = s !== "recording";
  $("overlay").hidden = s !== "countdown";
}

function status(msg, cls = "") {
  $("status").textContent = msg;
  $("status").className = "status " + cls;
}

function pickMime() {
  const types = ["video/mp4;codecs=avc1", "video/mp4", "video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
  return types.find((t) => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || "";
}

async function startCamera() {
  setState("starting");
  status("Starting camera…");
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    setState("error");
    return status("This browser cannot record video. Use Safari on iPhone or Chrome, over HTTPS.", "error");
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 720 }, height: { ideal: 1280 }, frameRate: { ideal: 30, max: 30 } },
    });
  } catch (e) {
    setState("error");
    return status(`Camera unavailable (${e.name}). Allow camera access and reload.`, "error");
  }
  $("cam").srcObject = stream;
  const h = await health();
  if (h && !h.model) status("The server has no model loaded yet; recording will fail.", "warn");
  else status("Tap the red button, then mouth your words.");
  setState("idle");
}

async function health() {
  try { return await (await fetch("api/health")).json(); } catch { return null; }
}

function onRecordTap() {
  if (state === "idle") return countdown();
  if (state === "countdown") { clearInterval(tickId); return idle(); }
  if (state === "recording") return recorder.stop();
}

function idle() { setState("idle"); status("Tap the red button, then mouth your words."); }

function countdown() {
  let n = COUNTDOWN;
  setState("countdown");
  status("Get ready…");
  $("overlay").textContent = n;
  tickId = setInterval(() => {
    n -= 1;
    if (n > 0) return ($("overlay").textContent = n);
    clearInterval(tickId);
    startRecording();
  }, 1000);
}

function startRecording() {
  const mimeType = pickMime();
  chunks = [];
  recorder = new MediaRecorder(stream, { ...(mimeType && { mimeType }), videoBitsPerSecond: 4_000_000 });
  recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  recorder.onstop = () => { clearInterval(timerId); upload(new Blob(chunks, { type: recorder.mimeType || mimeType })); };
  recorder.start(250);
  const t0 = Date.now();
  setState("recording");
  status("Recording… tap to stop when you are done.");
  $("timer").textContent = "0:00";
  timerId = setInterval(() => {
    const s = Math.floor((Date.now() - t0) / 1000);
    $("timer").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
    if (s >= MAX_SECONDS) recorder.stop();
  }, 250);
}

async function upload(blob, retried = false) {
  setState("busy");
  status("Sent. Reading your lips on the laptop…");
  let res, body;
  try {
    // raw body (not multipart): the laptop starts looking at its screen as soon as this request begins, i.e. when you stopped
    res = await fetch("api/transcribe", { method: "POST", body: blob, headers: { "Content-Type": blob.type || "video/mp4", "X-Access-Token": localStorage.getItem(TOKEN_KEY) || "" } });
    body = await res.json().catch(() => ({}));
  } catch {
    setState("idle");
    return status("Could not reach the laptop.", "error");
  }
  if (res.status === 401 && !retried) {
    const t = prompt("Access token (printed by the server on the laptop)");
    if (t) { localStorage.setItem(TOKEN_KEY, t); return upload(blob, true); }
  }
  setState("idle");
  if (!res.ok) return status(body.detail || `Server error (${res.status}).`, "error");
  if (!body.words) status("No speech detected. Mouth the words more slowly and keep your face in the oval.", "warn");
  else if (body.error) status("The laptop could not finish. See its screen.", "error");
  else if (body.face < 0.9) status("Your face left the frame for part of that clip.", "warn");
  else status(`Done (${body.seconds} s). The sentence is on the laptop. Tap to record another.`);
}

$("rec").addEventListener("click", onRecordTap);
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !$("rec").disabled) { e.preventDefault(); onRecordTap(); }
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden && state === "recording") recorder.stop();
});

startCamera();

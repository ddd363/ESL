import { getLocalRecognition, LANGUAGE, LocalTrackRecognition, packOptions } from "./recognition.js";
import { transcriptLines } from "./transcript.js";

const byId = (id) => document.getElementById(id);
const punctuationEnabled = document.querySelector("main").dataset.localPunctuation === "true";
const punctuationStatus = byId("punctuation-status");
const quality = byId("quality");
const pack = byId("pack");
const install = byId("install");
const checkPack = byId("check-pack");
const deviceButton = byId("devices");
const deviceStatus = byId("device-status");
const sessionStatus = byId("session");
const diagnostics = byId("diagnostics");
const controls = Object.fromEntries(["start", "pause", "resume", "end", "export"].map((id) => [id, byId(id)]));
const lanes = ["teacher", "student"].map((speaker) => {
  const panel = byId(speaker);
  return {
    speaker,
    input: byId(`${speaker}-input`),
    status: panel.querySelector(".status"),
    meter: panel.querySelector("meter"),
    finals: panel.querySelector(".finals"),
    interim: panel.querySelector(".interim"),
  };
});
const qualities = [["command", "Command"], ["dictation", "Dictation"], ["conversation", "Conversation"]];
let mode = "idle";
let packState = "";
let checkingPack = false;
let selectingDevices = false;
let audioContext;
let meterTimer;
let session;
let zero;
let attemptOffsets = {};
let pendingPunctuation = new Set();

function show(element, message, error = false) {
  element.textContent = message;
  element.dataset.error = error;
}

function updateControls() {
  const idle = mode === "idle" || mode === "ended";
  const validInputs = lanes.every(({ input }) => input.value) && lanes[0].input.value !== lanes[1].input.value;
  controls.start.disabled = !idle || !validInputs || selectingDevices || checkingPack || packState !== "available";
  controls.pause.disabled = mode !== "running";
  controls.resume.disabled = mode !== "paused";
  controls.end.disabled = mode !== "running" && mode !== "paused";
  controls.export.disabled = !session || mode === "pausing" || mode === "ending";
  deviceButton.disabled = !idle || selectingDevices;
  quality.disabled = !idle || checkingPack || quality.options.length < 2;
  install.disabled = !idle || checkingPack || packState !== "downloadable";
  checkPack.disabled = !idle || checkingPack;
  for (const lane of lanes) lane.input.disabled = !idle || selectingDevices;
}

function setMode(next, message, error = false) {
  mode = next;
  show(sessionStatus, message, error);
  updateControls();
}

async function checkPacks(installSelected = false) {
  checkingPack = true;
  updateControls();
  show(pack, installSelected ? "Installing the Chrome language pack…" : "Checking local language packs…");
  try {
    const Recognition = getLocalRecognition();
    if (!quality.options.length) {
      const choices = "quality" in Recognition.prototype ? qualities : [["", "Browser default"]];
      quality.replaceChildren(...choices.map(([value, label]) => new Option(label, value)));
    }
    if (installSelected && !await Recognition.install(packOptions(quality.value))) {
      throw new Error("Chrome could not install this pack. Check internet access and retry.");
    }
    const states = await Promise.all(Array.from(quality.options, async (option) => {
      const state = await Recognition.available(packOptions(option.value));
      const label = qualities.find(([value]) => value === option.value)?.[1] ?? "Browser default";
      option.text = `${label} · ${state}`;
      return state;
    }));
    packState = states[quality.selectedIndex];
    const messages = {
      available: "Local pack ready",
      downloadable: "Local pack setup required",
      downloading: "Chrome is downloading the pack. Check again shortly.",
      unavailable: "This local model is unavailable on this Chrome installation.",
    };
    show(pack, messages[packState] ?? "Chrome did not report a usable local pack.", packState === "unavailable");
  } catch (error) {
    packState = "";
    show(pack, error.message, true);
    // A failed download can be retried; Start always verifies availability itself.
    if (installSelected) packState = "downloadable";
  } finally {
    checkingPack = false;
    updateControls();
  }
}

async function refreshInputs(requestAccess = false) {
  const api = navigator.mediaDevices;
  if (!api) {
    show(deviceStatus, "Chrome audio capture is unavailable on this page.", true);
    return;
  }
  if (selectingDevices) return;
  selectingDevices = true;
  updateControls();
  let permissionStream;
  try {
    if (requestAccess) {
      permissionStream = await api.getUserMedia({ audio: true, video: false });
    }
    const devices = (await api.enumerateDevices()).filter((item) => item.kind === "audioinput");
    const concrete = devices.filter(({ deviceId }) => deviceId && !["default", "communications"].includes(deviceId));
    const blackhole = concrete.find(({ label }) => /blackhole/i.test(label));
    const teacher = concrete.find(({ label }) => /macbook|built-in/i.test(label)) ??
      concrete.find(({ label }) => !/blackhole/i.test(label));
    const suggestions = [teacher, blackhole];
    lanes.forEach(({ input }, index) => {
      const previous = input.value;
      input.replaceChildren(new Option("Select an input", ""), ...concrete.map(({ deviceId, label }, deviceIndex) =>
        new Option(label || `Input ${deviceIndex + 1}`, deviceId)));
      input.value = concrete.some(({ deviceId }) => deviceId === previous) ? previous : suggestions[index]?.deviceId ?? "";
    });
    show(deviceStatus, concrete.length ?
      `${concrete.length} inputs found. Use a different device for each speaker.` :
      "No named inputs are available. Enable inputs and check macOS microphone permissions.", !concrete.length);
  } catch (error) {
    show(deviceStatus, `Chrome could not list the inputs: ${error.message}`, true);
  } finally {
    permissionStream?.getTracks().forEach((track) => track.stop());
    selectingDevices = false;
    updateControls();
  }
}

function relative(time = performance.now()) {
  return Math.max(0, Math.round(time - zero));
}

function formatTime(ms) {
  const tenths = Math.floor(ms / 100);
  const minutes = Math.floor(tenths / 600);
  const seconds = Math.floor(tenths / 10) % 60;
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}.${tenths % 10}`;
}

function appendTimed(list, ms, text, label) {
  const nearBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 30;
  const row = document.createElement("li");
  const time = document.createElement("span");
  time.className = "result-time";
  time.textContent = formatTime(ms);
  const content = document.createElement("span");
  if (Array.isArray(text)) renderLines(content, text);
  else content.textContent = text;
  if (label) {
    const note = document.createElement("strong");
    note.textContent = label;
    content.prepend(note);
    row.className = "provisional";
  }
  row.append(time, content);
  list.append(row);
  if (nearBottom) list.scrollTop = list.scrollHeight;
  return content;
}

function renderLines(content, lines) {
  content.replaceChildren(...lines.map((text) => {
    const line = document.createElement("span");
    line.className = "transcript-line";
    line.textContent = text;
    return line;
  }));
}

function punctuateFinal(entry, content, list) {
  const jobs = pendingPunctuation;
  const job = (async () => {
    try {
      const response = await fetch("/punctuate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: entry.text }),
        signal: AbortSignal.timeout(2000),
      });
      if (!response.ok) throw new Error("Local punctuation failed");
      const { marks } = await response.json();
      entry.displaySegments = transcriptLines(entry.text, marks);
      const nearBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 30;
      renderLines(content, entry.displaySegments);
      if (nearBottom) list.scrollTop = list.scrollHeight;
      if (content.isConnected) show(punctuationStatus, "Local punctuation active. Chrome’s original text is kept in the export.");
    } catch {
      if (content.isConnected) show(punctuationStatus, "Local punctuation failed for a result. Chrome’s original text was kept.", true);
    }
  })();
  jobs.add(job);
  void job.finally(() => jobs.delete(job));
}

function log(event, fields = {}) {
  const ms = relative();
  session.diagnostics.push({ ms, event, ...fields });
  if (diagnostics.childElementCount >= 100) diagnostics.firstElementChild.remove();
  const label = [fields.speaker, event, fields.attempt && `attempt ${fields.attempt}`, fields.code,
    fields.gapMs !== undefined && `${fields.gapMs} ms between audio events`, fields.message];
  appendTimed(diagnostics, ms, label.filter(Boolean).join(" · "));
  byId("diagnostic-count").textContent = `(${session.diagnostics.length})`;
}

async function capture({ input }) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { deviceId: { exact: input.value }, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    video: false,
  });
  const [track] = stream.getAudioTracks();
  if (!track || (track.getSettings().deviceId && track.getSettings().deviceId !== input.value)) {
    stream.getTracks().forEach((item) => item.stop());
    throw new Error("Chrome did not open the selected input.");
  }
  return track;
}

function beginMetering() {
  meterTimer = setInterval(() => {
    for (const lane of lanes) {
      lane.analyser.getFloatTimeDomainData(lane.samples);
      let sum = 0;
      for (const sample of lane.samples) sum += sample * sample;
      lane.meter.value = Math.min(1, Math.sqrt(sum / lane.samples.length) * 5);
    }
  }, 100);
}

function bindLane(lane, track) {
  const { speaker } = lane;
  lane.track = track;
  lane.source = audioContext.createMediaStreamSource(new MediaStream([track]));
  lane.analyser = audioContext.createAnalyser();
  lane.analyser.fftSize = 512;
  lane.samples = new Float32Array(lane.analyser.fftSize);
  lane.source.connect(lane.analyser);
  const offset = attemptOffsets[speaker] ?? 0;
  lane.recognition = new LocalTrackRecognition({
    track,
    quality: session.quality,
    status: (message, error) => show(lane.status, message, error),
    diagnostic: (type, details) => {
      const adjusted = { ...details, speaker };
      if ("attempt" in details) adjusted.attempt = details.attempt + offset;
      if ("afterAttempt" in details) adjusted.afterAttempt = details.afterAttempt + offset;
      log(type, adjusted);
    },
    final: ({ deliveredAt, attempt, ...result }) => {
      const entry = { speaker, ms: relative(deliveredAt), attempt: attempt + offset, ...result };
      entry.displaySegments = transcriptLines(entry.text);
      session.results.push(entry);
      const content = appendTimed(lane.finals, entry.ms, entry.displaySegments);
      if (punctuationEnabled && entry.text.trim()) punctuateFinal(entry, content, lane.finals);
    },
    provisional: ({ deliveredAt, attempt, ...result }) => {
      const entry = { speaker, ms: relative(deliveredAt), attempt: attempt + offset, ...result };
      session.provisionalResults.push(entry);
      appendTimed(lane.finals, entry.ms, entry.text, `Unconfirmed at ${entry.reason}`);
    },
    interim: (text) => {
      const nearBottom = lane.interim.scrollHeight - lane.interim.scrollTop - lane.interim.clientHeight < 30;
      lane.interim.textContent = text ? `${formatTime(relative())} · ${transcriptLines(text).join("\n")}` : "";
      if (nearBottom) lane.interim.scrollTop = lane.interim.scrollHeight;
    },
  });
}

async function releaseInputs(boundary) {
  clearInterval(meterTimer);
  await Promise.all(lanes.map(async (lane) => {
    lane.meter.value = 0;
    if (lane.recognition) {
      if (boundary) await lane.recognition.stop(boundary);
      else lane.recognition.cancel();
      attemptOffsets[lane.speaker] = (attemptOffsets[lane.speaker] ?? 0) + lane.recognition.attempt;
      lane.recognition = undefined;
    }
    lane.track?.stop();
    lane.track = undefined;
    lane.source?.disconnect();
    lane.source = undefined;
    lane.analyser = undefined;
    lane.samples = undefined;
  }));
  if (audioContext) {
    await audioContext.close();
    audioContext = undefined;
  }
}

async function openInputs(resuming) {
  const requestedAt = performance.now();
  const previousMode = mode;
  setMode("opening", "Opening the two local inputs…");
  let tracks = [];
  try {
    const Recognition = getLocalRecognition();
    const model = resuming ? session.quality : quality.value;
    audioContext = new AudioContext();
    const resumeAudio = audioContext.resume();
    // Handle the promise while the independent language-pack check is pending.
    const [availability] = await Promise.all([Recognition.available(packOptions(model)), resumeAudio]);
    if (availability !== "available") throw new Error(`The selected local pack is ${availability}.`);
    const results = await Promise.allSettled(lanes.map(capture));
    tracks = results.filter(({ status }) => status === "fulfilled").map(({ value }) => value);
    const failed = results.findIndex(({ status }) => status === "rejected");
    if (failed !== -1) {
      throw new Error(`Could not open the ${lanes[failed].speaker} input: ${results[failed].reason.message}`);
    }
    if (!resuming) {
      zero = requestedAt;
      attemptOffsets = {};
      pendingPunctuation = new Set();
      session = {
        startedAt: new Date(performance.timeOrigin + zero).toISOString(),
        language: LANGUAGE,
        quality: model,
        processLocally: true,
        timeBasis: "Milliseconds from Start to event delivery, including pauses",
        results: [],
        provisionalResults: [],
        diagnostics: [],
      };
      diagnostics.replaceChildren();
      for (const lane of lanes) lane.finals.replaceChildren();
    }
    log(resuming ? "session-resume" : "session-start");
    lanes.forEach((lane, index) => bindLane(lane, tracks[index]));
    setMode("running", "Local session open. Times show when Chrome delivered results.");
    lanes.forEach(({ recognition }) => recognition.start());
    beginMetering();
  } catch (error) {
    tracks.forEach((track) => track.stop());
    await releaseInputs();
    if (!resuming) void checkPacks();
    setMode(previousMode, error.message, true);
  }
}

async function stopSession(ending) {
  const alreadyPaused = mode === "paused";
  setMode(ending ? "ending" : "pausing", ending ? "Ending the session…" : "Pausing the session…");
  log(ending ? "end-request" : "pause-request");
  if (!alreadyPaused) await releaseInputs(ending ? "stop" : "pause");
  for (const lane of lanes) show(lane.status, ending ? "Ended" : "Paused");
  log(ending ? "session-end" : "session-paused");
  setMode(ending ? "ended" : "paused", ending ?
    "Session ended. Export the transcript before starting a new session or closing this tab." :
    "Session paused. Both input devices are released.");
}

async function exportSession() {
  const data = {
    ...session,
    results: session.results.slice(),
    provisionalResults: session.provisionalResults.slice(),
    diagnostics: session.diagnostics.slice(),
    quality: session.quality || "browser-default",
    exportedAt: new Date().toISOString(),
  };
  await Promise.all(pendingPunctuation);
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `local-speech-${data.startedAt.replace(/[:.]/g, "-")}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

quality.addEventListener("change", () => void checkPacks());
checkPack.addEventListener("click", () => void checkPacks());
install.addEventListener("click", () => void checkPacks(true));
deviceButton.addEventListener("click", () => void refreshInputs(true));
for (const lane of lanes) lane.input.addEventListener("change", updateControls);
controls.start.addEventListener("click", () => void openInputs(false));
controls.resume.addEventListener("click", () => void openInputs(true));
controls.pause.addEventListener("click", () => void stopSession(false));
controls.end.addEventListener("click", () => void stopSession(true));
controls.export.addEventListener("click", () => void exportSession());
window.addEventListener("pagehide", () => {
  for (const lane of lanes) {
    lane.recognition?.cancel();
    lane.track?.stop();
  }
});
if (punctuationEnabled) show(punctuationStatus, "Local punctuation active. Chrome’s original text is kept in the export.");
void checkPacks();
void refreshInputs();

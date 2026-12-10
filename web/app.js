/* Helpify — Hardened Frontend Controller (Live 16kHz Monitor, Multi-Sound Siren, Animations & Logs) */
"use strict";

const SAMPLE_RATE = 16000;
const WINDOW_SECONDS = 2.0;
const UPDATE_INTERVAL_MS = 950;
const VALID_SOUNDS = new Set([
  "dual-siren",
  "police-sweep",
  "morse-sos",
  "klaxon-pulse",
  "urgent-chime",
]);

const state = {
  classes: [],
  classMeta: {},
  audioAlarmEnabled: true,
  selectedSound: "dual-siren",
  alarmCtx: null,
  monitoring: false,
  audioCtx: null,
  micStream: null,
  processor: null,
  ringBuffer: new Float32Array(SAMPLE_RATE * WINDOW_SECONDS),
  samplesCollected: 0,
  inferTimer: null,
  inferBusy: false,
  recentProbs: [],
  candidateLabel: null,
  candidateStreak: 0,
  sosLatched: false,
  sosShockwaveAt: 0,
  logs: [],
  lastEnvelope: null,
  previewObjectUrl: null,
  csrfToken: null,
};

const el = {
  engineText: document.getElementById("engine-text"),
  selectAlarmSound: document.getElementById("select-alarm-sound"),
  btnTestAlarm: document.getElementById("btn-test-alarm"),
  btnAudioAlarm: document.getElementById("btn-audio-alarm"),
  alarmIcon: document.getElementById("alarm-icon"),
  alarmLabel: document.getElementById("alarm-label"),
  brandBeacon: document.getElementById("brand-beacon"),
  sosBanner: document.getElementById("sos-banner"),
  alertIcon: document.getElementById("alert-icon"),
  alertEyebrow: document.getElementById("alert-eyebrow"),
  alertTitle: document.getElementById("alert-title"),
  alertMeta: document.getElementById("alert-meta"),
  detectedLangChip: document.getElementById("detected-lang-chip"),
  detectedLangValue: document.getElementById("detected-lang-value"),
  btnAcknowledge: document.getElementById("btn-acknowledge"),
  micStateBadge: document.getElementById("mic-state-badge"),
  canvas: document.getElementById("waveform-canvas"),
  statSignal: document.getElementById("stat-signal"),
  statLatency: document.getElementById("stat-latency"),
  btnMicToggle: document.getElementById("btn-mic-toggle"),
  micBtnIcon: document.getElementById("mic-btn-icon"),
  micBtnText: document.getElementById("mic-btn-text"),
  inputThreshold: document.getElementById("input-threshold"),
  valThreshold: document.getElementById("val-threshold"),
  inputConfirm: document.getElementById("input-confirm"),
  valConfirm: document.getElementById("val-confirm"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  previewBar: document.getElementById("audio-preview-bar"),
  previewFilename: document.getElementById("preview-filename"),
  audioPlayer: document.getElementById("audio-player"),
  demoButtons: document.getElementById("demo-buttons"),
  probList: document.getElementById("prob-list"),
  totalSosPill: document.getElementById("total-sos-pill"),
  logCount: document.getElementById("log-count"),
  logList: document.getElementById("log-list"),
  btnExportLogs: document.getElementById("btn-export-logs"),
  btnClearLogs: document.getElementById("btn-clear-logs"),
};

const ctx2d = el.canvas.getContext("2d");

/* ---------------- Security Helpers (CSRF, Sanitization, CSV Safety) ---------------- */
function getCookie(name) {
  const prefix = name + "=";
  const parts = document.cookie.split(";");
  for (const part of parts) {
    const trimmed = part.trim();
    if (trimmed.startsWith(prefix)) {
      return decodeURIComponent(trimmed.slice(prefix.length));
    }
  }
  return null;
}

async function ensureCsrfToken(forceRefresh = false) {
  if (!forceRefresh) {
    const fromCookie = getCookie("helpify_csrf");
    if (fromCookie) {
      state.csrfToken = fromCookie;
      return fromCookie;
    }
    if (state.csrfToken) return state.csrfToken;
  }
  const resp = await fetch("/api/csrf-token", { credentials: "same-origin" });
  if (resp.ok) {
    const data = await resp.json();
    state.csrfToken = data.csrf_token || getCookie("helpify_csrf");
  }
  return state.csrfToken;
}

async function secureFetch(url, options = {}) {
  const method = (options.method || "GET").toUpperCase();
  const buildOpts = async (forceRefresh) => {
    const headers = new Headers(options.headers || {});
    if (method !== "GET" && method !== "HEAD") {
      const token = await ensureCsrfToken(forceRefresh);
      if (token) headers.set("X-CSRF-Token", token);
    }
    return { ...options, method, headers, credentials: "same-origin" };
  };

  let resp = await fetch(url, await buildOpts(false));
  if (resp.status === 403 && method !== "GET") {
    resp = await fetch(url, await buildOpts(true));
  }
  return resp;
}

function sanitizeHexColor(color, fallback = "#38bdf8") {
  return typeof color === "string" && /^#[0-9a-fA-F]{6}$/.test(color) ? color : fallback;
}

function safeCsvCell(value) {
  let s = String(value ?? "");
  // CWE-1236: neutralize spreadsheet formula triggers
  if (/^[=+\-@\t\r]/.test(s)) {
    s = "'" + s;
  }
  return '"' + s.replace(/"/g, '""') + '"';
}

/* ---------------- WAV Encoder (Float32 -> 16-bit PCM WAV Blob) ---------------- */
function encodeWavBlob(samples, sampleRate = SAMPLE_RATE) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

/* ---------------- Multi-Sound Web Audio Emergency Synthesizer ---------------- */
let lastSirenAt = 0;

function getAlarmContext() {
  if (!state.alarmCtx || state.alarmCtx.state === "closed") {
    state.alarmCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  if (state.alarmCtx.state === "suspended") {
    state.alarmCtx.resume().catch(() => {});
  }
  return state.alarmCtx;
}

function scheduleTone(actx, startTime, duration, freqStart, freqEnd, type = "triangle", peakGain = 0.18) {
  const osc = actx.createOscillator();
  const gain = actx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freqStart, startTime);
  if (freqEnd !== freqStart) {
    osc.frequency.linearRampToValueAtTime(freqEnd, startTime + duration);
  }
  gain.gain.setValueAtTime(0.0001, startTime);
  gain.gain.exponentialRampToValueAtTime(peakGain, startTime + Math.min(0.025, duration * 0.2));
  gain.gain.setValueAtTime(peakGain, startTime + Math.max(0.03, duration - 0.04));
  gain.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);
  osc.connect(gain);
  gain.connect(actx.destination);
  osc.start(startTime);
  osc.stop(startTime + duration + 0.02);
}

function playEmergencySound(forcePreview = false) {
  if (!forcePreview && !state.audioAlarmEnabled) return;
  const nowMs = Date.now();
  if (!forcePreview && nowMs - lastSirenAt < 2600) return;
  lastSirenAt = nowMs;

  const mode = VALID_SOUNDS.has(state.selectedSound) ? state.selectedSound : "dual-siren";
  try {
    const actx = getAlarmContext();
    const t = actx.currentTime + 0.02;

    if (mode === "dual-siren") {
      [784, 1046.5, 784, 1046.5].forEach((freq, idx) => {
        scheduleTone(actx, t + idx * 0.16, 0.15, freq, freq, "triangle", 0.2);
      });
    } else if (mode === "police-sweep") {
      // Smooth rising and falling emergency sweep siren
      const osc = actx.createOscillator();
      const gain = actx.createGain();
      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(520, t);
      osc.frequency.exponentialRampToValueAtTime(1240, t + 0.35);
      osc.frequency.exponentialRampToValueAtTime(520, t + 0.72);
      osc.frequency.exponentialRampToValueAtTime(1240, t + 1.05);
      osc.frequency.exponentialRampToValueAtTime(520, t + 1.38);
      gain.gain.setValueAtTime(0.001, t);
      gain.gain.exponentialRampToValueAtTime(0.14, t + 0.06);
      gain.gain.setValueAtTime(0.14, t + 1.28);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 1.4);
      osc.connect(gain);
      gain.connect(actx.destination);
      osc.start(t);
      osc.stop(t + 1.42);
    } else if (mode === "morse-sos") {
      // Authentic SOS Morse code: ... --- ...
      const dot = 0.09;
      const dash = 0.24;
      const gap = 0.07;
      let cur = t;
      const pattern = [dot, dot, dot, dash, dash, dash, dot, dot, dot];
      pattern.forEach((len, idx) => {
        scheduleTone(actx, cur, len, 880, 880, "sine", 0.22);
        cur += len + (idx === 2 || idx === 5 ? gap * 2.2 : gap);
      });
    } else if (mode === "klaxon-pulse") {
      // Deep dual-oscillator hazard klaxon (3 urgent blasts)
      for (let i = 0; i < 3; i++) {
        const start = t + i * 0.28;
        scheduleTone(actx, start, 0.2, 340, 320, "sawtooth", 0.14);
        scheduleTone(actx, start, 0.2, 460, 440, "square", 0.08);
      }
    } else if (mode === "urgent-chime") {
      // Escalating 3-note crystal alarm bell repeated twice
      const notes = [880, 1174.66, 1567.98];
      [0, 0.45].forEach((offset) => {
        notes.forEach((f, idx) => {
          scheduleTone(actx, t + offset + idx * 0.11, 0.18, f, f, "sine", 0.2);
        });
      });
    }
  } catch (_) {}
}

/* ---------------- Safe DOM Probability Bars & Alert Banner Rendering ---------------- */
function buildProbabilityBars(classes, classMeta) {
  el.probList.textContent = "";
  classes.forEach((cls) => {
    const meta = classMeta[cls] || { language: cls, native_name: "", badge_color: "#38bdf8", is_sos: true };
    const safeColor = sanitizeHexColor(meta.badge_color, "#38bdf8");

    const item = document.createElement("div");
    item.className = "prob-item";
    item.id = `prob-item-${cls}`;

    const top = document.createElement("div");
    top.className = "prob-top";

    const labelWrap = document.createElement("div");
    const nameSpan = document.createElement("span");
    nameSpan.className = "prob-name";
    nameSpan.textContent = meta.is_sos ? `🚨 ${meta.language} SOS` : `🛡️ ${meta.language}`;
    labelWrap.appendChild(nameSpan);

    if (meta.native_name) {
      const nativeSpan = document.createElement("span");
      nativeSpan.className = "prob-native";
      nativeSpan.textContent = `(${meta.native_name})`;
      labelWrap.appendChild(nativeSpan);
    }

    const pctSpan = document.createElement("span");
    pctSpan.className = "prob-pct";
    pctSpan.id = `prob-pct-${cls}`;
    pctSpan.textContent = "0.0%";

    top.appendChild(labelWrap);
    top.appendChild(pctSpan);

    const track = document.createElement("div");
    track.className = "prob-track";

    const fill = document.createElement("div");
    fill.className = "prob-fill";
    fill.id = `prob-fill-${cls}`;
    fill.style.backgroundColor = safeColor;
    fill.style.width = "0%";

    track.appendChild(fill);
    item.appendChild(top);
    item.appendChild(track);
    el.probList.appendChild(item);
  });
}

function updateProbabilityUI(probsMap, winnerLabel, sosDetected, sosTotalProb) {
  state.classes.forEach((cls) => {
    const p = probsMap[cls] || 0;
    const pct = (p * 100).toFixed(1) + "%";
    const pctEl = document.getElementById(`prob-pct-${cls}`);
    const fillEl = document.getElementById(`prob-fill-${cls}`);
    const itemEl = document.getElementById(`prob-item-${cls}`);
    if (pctEl) pctEl.textContent = pct;
    if (fillEl) fillEl.style.width = `${Math.min(100, p * 100)}%`;
    if (itemEl) {
      itemEl.classList.remove("winner-sos", "winner-safe");
      if (cls === winnerLabel) {
        const isSos = (state.classMeta[cls] || {}).is_sos;
        itemEl.classList.add(isSos && sosDetected ? "winner-sos" : "winner-safe");
      }
    }
  });

  const riskPct = Math.round((sosTotalProb || 0) * 100);
  el.totalSosPill.textContent = `SOS Risk: ${riskPct}%`;
  el.totalSosPill.classList.toggle("high-risk", riskPct >= 45);
}

function setBannerState(mode, payload = {}) {
  el.sosBanner.classList.remove("safe", "monitoring", "sos-active");
  if (mode === "sos") {
    state.sosLatched = true;
    state.sosShockwaveAt = performance.now();
    el.sosBanner.classList.add("sos-active");
    el.brandBeacon.classList.add("sos-flash");
    el.alertIcon.textContent = "🚨";
    el.alertEyebrow.textContent = `EMERGENCY DISTRESS DETECTED · ${payload.source || "AUDIO INPUT"}`;
    el.alertTitle.textContent = `SOS Call Identified in ${payload.language}!`;
    el.alertMeta.textContent = `Confidence: ${(payload.confidence * 100).toFixed(1)}% · Margin: +${(payload.margin * 100).toFixed(1)}% · Response: ${payload.inference_ms} ms`;
    el.detectedLangChip.classList.remove("hidden");
    el.detectedLangValue.textContent = `${payload.language} (${payload.native_name})`;
    el.btnAcknowledge.classList.remove("hidden");
    playEmergencySound(false);
  } else if (mode === "monitoring") {
    if (state.sosLatched) return;
    el.sosBanner.classList.add("monitoring");
    el.brandBeacon.classList.remove("sos-flash");
    el.alertIcon.textContent = "🎙️";
    el.alertEyebrow.textContent = "LIVE MICROPHONE ACTIVE · SCANNING 4 LANGUAGES";
    el.alertTitle.textContent = payload.silent ? "Listening — Quiet Ambient Environment" : "Monitoring Voice Stream (Safe)";
    el.alertMeta.textContent = payload.subtitle || "Listening for SOS calls in English, Kannada, Hindi, and Marathi...";
    el.detectedLangChip.classList.add("hidden");
    el.btnAcknowledge.classList.add("hidden");
  } else {
    state.sosLatched = false;
    el.sosBanner.classList.add("safe");
    el.brandBeacon.classList.remove("sos-flash");
    el.alertIcon.textContent = "🛡️";
    el.alertEyebrow.textContent = payload.eyebrow || "HELPIFY SHIELD ACTIVE · ACOUSTIC GUARD READY";
    el.alertTitle.textContent = payload.title || "No Emergency SOS Detected";
    el.alertMeta.textContent = payload.meta || "Classified as safe / normal speech or ambient background.";
    el.detectedLangChip.classList.add("hidden");
    el.btnAcknowledge.classList.add("hidden");
  }
}

/* ---------------- Animated Audio-Reactive Canvas Visualizer ---------------- */
function drawCanvasLoop(now = 0) {
  const w = el.canvas.width;
  const h = el.canvas.height;
  const t = now * 0.001;

  // Deep radial backdrop
  const bgGrad = ctx2d.createLinearGradient(0, 0, 0, h);
  bgGrad.addColorStop(0, "#050914");
  bgGrad.addColorStop(1, "#081024");
  ctx2d.fillStyle = bgGrad;
  ctx2d.fillRect(0, 0, w, h);

  // Subtle horizontal center & quarter grid lines
  ctx2d.strokeStyle = "rgba(148, 163, 184, 0.08)";
  ctx2d.lineWidth = 1;
  [0.25, 0.5, 0.75].forEach((ratio) => {
    ctx2d.beginPath();
    ctx2d.moveTo(0, h * ratio);
    ctx2d.lineTo(w, h * ratio);
    ctx2d.stroke();
  });

  const primaryColor = state.sosLatched ? "#f87171" : state.monitoring ? "#38bdf8" : "#22d3ee";
  const secondaryColor = state.sosLatched ? "rgba(239, 68, 68, 0.25)" : "rgba(56, 189, 248, 0.2)";

  if (state.monitoring) {
    const buf = state.ringBuffer;
    const bars = 64;
    const stepBar = Math.max(1, Math.floor(buf.length / bars));
    const barW = w / bars;

    // Mirrored glowing energy bars
    ctx2d.fillStyle = secondaryColor;
    for (let b = 0; b < bars; b++) {
      let peak = 0;
      const start = b * stepBar;
      for (let j = 0; j < stepBar; j += 8) {
        const val = Math.abs(buf[start + j] || 0);
        if (val > peak) peak = val;
      }
      const bh = Math.max(4, Math.min(h * 0.85, peak * h * 1.4));
      ctx2d.fillRect(b * barW + 2, (h - bh) / 2, Math.max(2, barW - 4), bh);
    }

    // Crisp neon oscilloscope waveform spline
    const step = Math.max(1, Math.floor(buf.length / w));
    ctx2d.save();
    ctx2d.strokeStyle = primaryColor;
    ctx2d.lineWidth = 2.2;
    ctx2d.shadowColor = primaryColor;
    ctx2d.shadowBlur = 10;
    ctx2d.beginPath();
    for (let x = 0; x < w; x++) {
      const sample = buf[x * step] || 0;
      const y = h / 2 - sample * (h * 0.44);
      if (x === 0) ctx2d.moveTo(x, y);
      else ctx2d.lineTo(x, y);
    }
    ctx2d.stroke();
    ctx2d.restore();
  } else if (state.lastEnvelope && state.lastEnvelope.length) {
    const env = state.lastEnvelope;
    const barW = w / env.length;
    env.forEach((v, i) => {
      const breathe = 0.92 + 0.08 * Math.sin(t * 3.5 + i * 0.28);
      const bh = Math.max(4, v * h * 0.78 * breathe);
      const grad = ctx2d.createLinearGradient(0, (h - bh) / 2, 0, (h + bh) / 2);
      grad.addColorStop(0, primaryColor);
      grad.addColorStop(0.5, state.sosLatched ? "#fca5a5" : "#bae6fd");
      grad.addColorStop(1, primaryColor);
      ctx2d.fillStyle = grad;
      ctx2d.fillRect(i * barW + 1.5, (h - bh) / 2, Math.max(2, barW - 3), bh);
    });
  } else {
    // Animated acoustic shield standby wave
    ctx2d.save();
    ctx2d.strokeStyle = "rgba(56, 189, 248, 0.42)";
    ctx2d.lineWidth = 1.8;
    ctx2d.shadowColor = "#38bdf8";
    ctx2d.shadowBlur = 8;
    ctx2d.beginPath();
    for (let x = 0; x <= w; x += 4) {
      const normX = x / w;
      const env = Math.sin(normX * Math.PI);
      const y = h / 2 + Math.sin(normX * 14 - t * 2.4) * 14 * env + Math.sin(normX * 29 + t * 1.6) * 5 * env;
      if (x === 0) ctx2d.moveTo(x, y);
      else ctx2d.lineTo(x, y);
    }
    ctx2d.stroke();
    ctx2d.restore();

    ctx2d.fillStyle = "rgba(148, 163, 184, 0.58)";
    ctx2d.font = "12px Inter, Segoe UI, sans-serif";
    ctx2d.textAlign = "center";
    ctx2d.fillText("Helpify Acoustic Shield Standby — Start Live Mic or Test a Sample", w / 2, h - 14);
  }

  // Expanding shockwave rings on SOS trigger
  if (state.sosLatched) {
    const elapsed = Math.max(0, (now - state.sosShockwaveAt) / 1000);
    const pulse = (elapsed % 1.4) / 1.4;
    const radius = Math.max(1, pulse * (w * 0.46));
    ctx2d.save();
    ctx2d.strokeStyle = `rgba(248, 113, 113, ${(1 - pulse) * 0.55})`;
    ctx2d.lineWidth = 2;
    ctx2d.beginPath();
    ctx2d.arc(w / 2, h / 2, radius, 0, Math.PI * 2);
    ctx2d.stroke();
    ctx2d.restore();
  }

  requestAnimationFrame(drawCanvasLoop);
}

/* ---------------- Live Microphone Streaming ---------------- */
async function startLiveMicrophone() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: SAMPLE_RATE });
    const source = audioCtx.createMediaStreamSource(stream);
    const processor = audioCtx.createScriptProcessor(4096, 1, 1);

    state.ringBuffer.fill(0);
    state.samplesCollected = 0;
    state.recentProbs = [];
    state.candidateLabel = null;
    state.candidateStreak = 0;

    processor.onaudioprocess = (ev) => {
      const input = ev.inputBuffer.getChannelData(0);
      const actualRate = audioCtx.sampleRate;
      let chunk = input;
      if (actualRate !== SAMPLE_RATE) {
        const ratio = actualRate / SAMPLE_RATE;
        const newLen = Math.floor(input.length / ratio);
        chunk = new Float32Array(newLen);
        for (let i = 0; i < newLen; i++) {
          const start = Math.floor(i * ratio);
          const end = Math.min(input.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
          let sum = 0;
          for (let j = start; j < end; j++) sum += input[j];
          chunk[i] = sum / (end - start);
        }
      }
      const n = chunk.length;
      const ring = state.ringBuffer;
      if (n >= ring.length) {
        ring.set(chunk.subarray(n - ring.length));
      } else {
        ring.copyWithin(0, n);
        ring.set(chunk, ring.length - n);
      }
      state.samplesCollected += n;
    };

    source.connect(processor);
    processor.connect(audioCtx.destination);

    state.micStream = stream;
    state.audioCtx = audioCtx;
    state.processor = processor;
    state.monitoring = true;

    el.btnMicToggle.classList.add("listening");
    el.micBtnIcon.textContent = "⏹";
    el.micBtnText.textContent = "Stop Live Monitoring";
    el.micStateBadge.textContent = "LIVE 16kHz";
    el.micStateBadge.classList.add("active");
    el.statSignal.textContent = "Signal: Listening";
    setBannerState("monitoring", { silent: true });

    state.inferTimer = setInterval(runLiveInferenceTick, UPDATE_INTERVAL_MS);
  } catch (err) {
    alert("Microphone access could not be started: " + err.message);
  }
}

function stopLiveMicrophone() {
  state.monitoring = false;
  if (state.inferTimer) clearInterval(state.inferTimer);
  state.inferTimer = null;
  if (state.processor) state.processor.disconnect();
  if (state.micStream) state.micStream.getTracks().forEach((t) => t.stop());
  if (state.audioCtx) state.audioCtx.close();
  state.processor = null;
  state.micStream = null;
  state.audioCtx = null;

  el.btnMicToggle.classList.remove("listening");
  el.micBtnIcon.textContent = "▶";
  el.micBtnText.textContent = "Start Live SOS Monitoring";
  el.micStateBadge.textContent = "STANDBY";
  el.micStateBadge.classList.remove("active");
  el.statSignal.textContent = "Signal: Standby";
  if (!state.sosLatched) setBannerState("safe");
}

async function runLiveInferenceTick() {
  if (!state.monitoring || state.inferBusy) return;
  if (state.samplesCollected < SAMPLE_RATE * 1.0) return;

  state.inferBusy = true;
  try {
    const wavBlob = encodeWavBlob(state.ringBuffer, SAMPLE_RATE);
    const threshold = Number(el.inputThreshold.value) / 100;
    const reqConfirm = Number(el.inputConfirm.value);

    const form = new FormData();
    form.append("file", wavBlob, "live_window.wav");
    form.append("threshold", String(threshold));
    form.append("min_margin", "0.12");
    form.append("confirm_log", String(state.candidateStreak + 1 >= reqConfirm));

    const resp = await secureFetch("/api/predict-live", { method: "POST", body: form });
    if (!resp.ok) return;
    const res = await resp.json();

    el.statSignal.textContent = res.silent ? "Signal: Quiet Room" : "Signal: Voice Active";
    el.statLatency.textContent = `Response: ${res.inference_ms} ms`;

    if (res.silent) {
      state.recentProbs = [];
      state.candidateLabel = null;
      state.candidateStreak = 0;
      updateProbabilityUI(res.probabilities, res.label, false, 0);
      setBannerState("monitoring", { silent: true });
      return;
    }

    state.recentProbs.push(res.probabilities);
    if (state.recentProbs.length > 2) state.recentProbs.shift();
    const smoothed = {};
    state.classes.forEach((cls) => {
      const avg = state.recentProbs.reduce((acc, p) => acc + (p[cls] || 0), 0) / state.recentProbs.length;
      smoothed[cls] = avg;
    });

    let bestLabel = res.label;
    let bestScore = -1;
    let secondScore = -1;
    let totalSos = 0;
    let bgProb = 0;
    state.classes.forEach((cls) => {
      const s = smoothed[cls];
      if ((state.classMeta[cls] || {}).is_sos) totalSos += s;
      else bgProb = Math.max(bgProb, s);
      if (s > bestScore) {
        secondScore = bestScore;
        bestScore = s;
        bestLabel = cls;
      } else if (s > secondScore) {
        secondScore = s;
      }
    });

    const margin = totalSos - bgProb;
    const isSosClass = (state.classMeta[bestLabel] || {}).is_sos;
    const passed = isSosClass && totalSos >= threshold && bestScore >= 0.35 && margin >= 0.12 && bgProb <= 0.45;

    updateProbabilityUI(smoothed, bestLabel, passed, totalSos);

    if (passed) {
      state.candidateLabel = bestLabel;
      state.candidateStreak += 1;
      if (state.candidateStreak >= reqConfirm) {
        const meta = state.classMeta[bestLabel] || {};
        setBannerState("sos", {
          language: meta.language || bestLabel,
          native_name: meta.native_name || "",
          confidence: bestScore,
          margin: margin,
          inference_ms: res.inference_ms,
          source: "LIVE MICROPHONE",
        });
        if (res.logged_incident) {
          await refreshLogs();
        }
      }
    } else {
      state.candidateLabel = null;
      state.candidateStreak = 0;
      setBannerState("monitoring", {
        silent: false,
        subtitle: `Current audio: ${bestLabel.replace("_", " ")} (${(bestScore * 100).toFixed(0)}%) — No SOS emergency`,
      });
    }
  } catch (e) {
    console.error("Live inference error:", e);
  } finally {
    state.inferBusy = false;
  }
}

/* ---------------- File Upload & Demo Sample Prediction ---------------- */
async function classifyAudioFile(fileOrBlob, filename, sourceLabel) {
  if (fileOrBlob.size > 5 * 1024 * 1024) {
    alert("Audio file exceeds the 5 MB limit.");
    return;
  }

  const threshold = Number(el.inputThreshold.value) / 100;
  const form = new FormData();
  form.append("file", fileOrBlob, filename);
  form.append("threshold", String(threshold));
  form.append("source", sourceLabel);

  el.previewBar.classList.remove("hidden");
  el.previewFilename.textContent = filename;
  if (state.previewObjectUrl) URL.revokeObjectURL(state.previewObjectUrl);
  state.previewObjectUrl = URL.createObjectURL(fileOrBlob);
  el.audioPlayer.src = state.previewObjectUrl;
  el.audioPlayer.play().catch(() => {});

  const resp = await secureFetch("/api/predict", { method: "POST", body: form });
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({}));
    alert("Audio check failed: " + (err.detail || resp.statusText));
    return;
  }
  const res = await resp.json();
  state.lastEnvelope = res.envelope;
  el.statSignal.textContent = `Clip: ${res.duration_sec}s`;
  el.statLatency.textContent = `Response: ${res.inference_ms} ms`;

  updateProbabilityUI(res.probabilities, res.label, res.sos_detected, res.sos_total_probability);

  if (res.sos_detected) {
    state.sosLatched = false;
    setBannerState("sos", {
      language: res.language,
      native_name: res.native_name,
      confidence: res.confidence,
      margin: res.margin,
      inference_ms: res.inference_ms,
      source: sourceLabel.toUpperCase(),
    });
    await refreshLogs();
  } else {
    state.sosLatched = false;
    setBannerState("safe", {
      eyebrow: `ANALYZED · ${sourceLabel.toUpperCase()}`,
      title: `Safe / Normal Speech (${(res.confidence * 100).toFixed(1)}% ${res.language})`,
      meta: `Clip "${res.filename || filename}" (${res.duration_sec}s) did not trigger an emergency SOS alert.`,
    });
  }
}

/* ---------------- Safe Logs Management ---------------- */
async function refreshLogs() {
  const resp = await secureFetch("/api/logs");
  if (!resp.ok) return;
  const data = await resp.json();
  state.logs = data.logs || [];
  el.logCount.textContent = String(state.logs.length);
  el.logList.textContent = "";

  if (!state.logs.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No SOS alerts logged yet. Start monitoring or run a quick test.";
    el.logList.appendChild(empty);
    return;
  }

  state.logs.forEach((item) => {
    const row = document.createElement("div");
    row.className = "log-row";

    const left = document.createElement("div");
    left.className = "log-row-left";

    const title = document.createElement("strong");
    title.textContent = `🚨 ${item.language} SOS (${item.native_name})`;

    const sub = document.createElement("div");
    sub.className = "log-sub";
    sub.textContent = `${item.timestamp} · ${item.source} · ${item.filename}`;

    left.appendChild(title);
    left.appendChild(sub);

    const conf = document.createElement("div");
    conf.className = "log-conf";
    conf.textContent = `${(Number(item.confidence || 0) * 100).toFixed(1)}%`;

    row.appendChild(left);
    row.appendChild(conf);
    el.logList.appendChild(row);
  });
}

function exportLogsCsv() {
  if (!state.logs.length) return;
  const header = "ID,Timestamp,Language,Label,Confidence,Source,Filename,DurationSec\n";
  const rows = state.logs
    .map((r) =>
      [
        safeCsvCell(r.id),
        safeCsvCell(r.timestamp),
        safeCsvCell(r.language),
        safeCsvCell(r.label),
        Number(r.confidence || 0),
        safeCsvCell(r.source),
        safeCsvCell(r.filename),
        Number(r.duration_sec || 0),
      ].join(",")
    )
    .join("\n");
  const blob = new Blob([header + rows], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  const url = URL.createObjectURL(blob);
  a.href = url;
  a.download = `Helpify_SOS_Log_${Date.now()}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

/* ---------------- Status & Demo Clips Initialization ---------------- */
async function loadDemoSamples() {
  const resp = await secureFetch("/api/demo-samples");
  if (!resp.ok) return;
  const data = await resp.json();
  const samples = data.samples || [];
  el.demoButtons.textContent = "";

  if (!samples.length) {
    const empty = document.createElement("span");
    empty.className = "muted-small";
    empty.textContent = "No demo clips found.";
    el.demoButtons.appendChild(empty);
    return;
  }

  samples.forEach((s) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `demo-chip ${s.is_sos ? "sos-demo" : "norm-demo"}`;
    btn.textContent = s.is_sos ? `▶ ${s.language} SOS (${s.native_name})` : "▶ Normal / Safe Speech";
    btn.addEventListener("click", async () => {
      const audioResp = await secureFetch(s.url);
      if (!audioResp.ok) return;
      const blob = await audioResp.blob();
      await classifyAudioFile(blob, s.filename, `Demo (${s.language})`);
    });
    el.demoButtons.appendChild(btn);
  });
}

async function loadSystemStatus() {
  const resp = await secureFetch("/api/status");
  if (!resp.ok) return;
  const data = await resp.json();
  state.classes = data.classes || [];
  state.classMeta = data.class_metadata || {};
  el.engineText.textContent = data.engine_ready ? "Helpify Shield Active" : "Shield Initializing";
  buildProbabilityBars(state.classes, state.classMeta);
}

function initAlarmPreference() {
  try {
    const saved = localStorage.getItem("helpify_alarm_sound");
    if (saved && VALID_SOUNDS.has(saved)) {
      state.selectedSound = saved;
      el.selectAlarmSound.value = saved;
    }
  } catch (_) {}
}

/* ---------------- Event Listeners ---------------- */
el.btnMicToggle.addEventListener("click", () => {
  if (state.monitoring) stopLiveMicrophone();
  else startLiveMicrophone();
});

el.btnAcknowledge.addEventListener("click", () => {
  state.sosLatched = false;
  if (state.monitoring) setBannerState("monitoring", { silent: true });
  else setBannerState("safe");
});

el.selectAlarmSound.addEventListener("change", () => {
  const val = el.selectAlarmSound.value;
  if (VALID_SOUNDS.has(val)) {
    state.selectedSound = val;
    try {
      localStorage.setItem("helpify_alarm_sound", val);
    } catch (_) {}
  }
});

el.btnTestAlarm.addEventListener("click", () => {
  playEmergencySound(true);
});

el.btnAudioAlarm.addEventListener("click", () => {
  state.audioAlarmEnabled = !state.audioAlarmEnabled;
  el.alarmIcon.textContent = state.audioAlarmEnabled ? "🔔" : "🔕";
  el.alarmLabel.textContent = `Alert: ${state.audioAlarmEnabled ? "ON" : "OFF"}`;
});

el.inputThreshold.addEventListener("input", () => {
  el.valThreshold.textContent = `${el.inputThreshold.value}%`;
});

el.inputConfirm.addEventListener("input", () => {
  const v = Number(el.inputConfirm.value);
  el.valConfirm.textContent = v === 1 ? "1x Instant" : `${v}x Verified`;
});

el.dropzone.addEventListener("click", () => el.fileInput.click());
el.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    el.fileInput.click();
  }
});
el.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  el.dropzone.classList.add("dragover");
});
el.dropzone.addEventListener("dragleave", () => el.dropzone.classList.remove("dragover"));
el.dropzone.addEventListener("drop", async (e) => {
  e.preventDefault();
  el.dropzone.classList.remove("dragover");
  const file = e.dataTransfer.files[0];
  if (file) await classifyAudioFile(file, file.name, "Uploaded File");
});
el.fileInput.addEventListener("change", async () => {
  const file = el.fileInput.files[0];
  if (file) await classifyAudioFile(file, file.name, "Uploaded File");
  el.fileInput.value = "";
});

el.btnExportLogs.addEventListener("click", exportLogsCsv);
el.btnClearLogs.addEventListener("click", async () => {
  const resp = await secureFetch("/api/logs", { method: "DELETE" });
  if (resp.ok) await refreshLogs();
});

// Boot
(async function init() {
  initAlarmPreference();
  requestAnimationFrame(drawCanvasLoop);
  await ensureCsrfToken();
  await loadSystemStatus();
  await loadDemoSamples();
  await refreshLogs();
})();

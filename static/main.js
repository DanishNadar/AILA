const recordBtn = document.getElementById("recordBtn");
const statusEl = document.getElementById("status");
const speakEl = document.getElementById("speak");
const useBrowserSTTEl = document.getElementById("useBrowserSTT");
const scenarioEl = document.getElementById("scenario");
const logEl = document.getElementById("log");

let stream = null;
let recorder = null;
let chunks = [];
let recording = false;
let recordStartMs = 0;
let durationTimer = null;

let recognition = null;
let recognitionShouldRun = false;
let recognitionFinalText = "";
let recognitionInterimText = "";
let lastRecognitionResultAt = 0;

let history = [];
let userTurnIndex = 0;

let speechQueue = [];
let speechBusy = false;
let speechBuffer = "";
const speechCombineMaxChars = 220;

const TIMESLICE_MS = 250;
const MIN_RECORD_MS = 450;
const FRONT = "[AILA][front]";

function logFront(message, extra) {
  if (extra === undefined) console.log(`${FRONT} ${message}`);
  else console.log(`${FRONT} ${message}`, extra);
}

function setStatus(s) {
  logFront(`status -> ${s}`);
  statusEl.textContent = s;
}

function addMsg(who, text, cls) {
  const div = document.createElement("div");
  div.className = `msg ${cls}`;
  const meta = document.createElement("span");
  meta.className = "meta";
  meta.textContent = who;
  const body = document.createElement("div");
  body.textContent = text;
  div.appendChild(meta);
  div.appendChild(body);
  logEl.appendChild(div);
  logEl.scrollTop = logEl.scrollHeight;
  return { div, body };
}

function normalizeSpeechChunk(text) {
  let s = (text || "").replace(/\s+/g, " ").trim();
  if (!s) return "";
  s = s.replace(/^[,;:]+/, "").trim();
  s = s.replace(/[,:;]+$/g, "");
  if (!s) return "";
  if (!/[.!?]$/.test(s)) s += ".";
  return s;
}

function extractCompleteSentences(buffer, flush = false) {
  const working = buffer || "";
  const matches = [...working.matchAll(/.*?[.!?](?:["”']+)?(?=\s|$)/g)];
  const chunks = [];
  let consumed = 0;

  for (const m of matches) {
    const piece = normalizeSpeechChunk(m[0]);
    if (piece) chunks.push(piece);
    consumed += m[0].length;
  }

  let remainder = working.slice(consumed).trimStart();
  if (flush) {
    const tail = normalizeSpeechChunk(remainder);
    if (tail) chunks.push(tail);
    remainder = "";
  }

  return { chunks, remainder };
}

function packSpeechChunks(chunks) {
  const packed = [];
  let current = "";
  for (const raw of chunks || []) {
    const piece = normalizeSpeechChunk(raw);
    if (!piece) continue;
    if (!current) {
      current = piece;
      continue;
    }
    const candidate = `${current} ${piece}`;
    if (candidate.length <= speechCombineMaxChars) current = candidate;
    else {
      packed.push(current);
      current = piece;
    }
  }
  if (current) packed.push(current);
  return packed;
}

function speakNext() {
  if (!speakEl.checked) return;
  if (!("speechSynthesis" in window)) return;
  if (speechBusy || speechQueue.length === 0) return;
  const text = speechQueue.shift();
  if (!text) return;
  speechBusy = true;
  logFront("tts_speak_start", { text });
  const u = new SpeechSynthesisUtterance(text);
  u.rate = 1.1;
  u.onend = () => {
    speechBusy = false;
    logFront("tts_speak_end", { text });
    speakNext();
  };
  u.onerror = (e) => {
    speechBusy = false;
    logFront("tts_speak_error", e);
    speakNext();
  };
  try {
    window.speechSynthesis.speak(u);
  } catch (e) {
    speechBusy = false;
    logFront("tts_speak_exception", e);
  }
}

function queueSpeechFromText(delta, flush = false) {
  if (!speakEl.checked) return;
  speechBuffer += delta || "";
  const parsed = extractCompleteSentences(speechBuffer, flush);
  speechBuffer = parsed.remainder;
  const packed = packSpeechChunks(parsed.chunks);
  for (const s of packed) {
    speechQueue.push(s);
    logFront("tts_chunk_queued", { chunk: s, queued: speechQueue.length });
  }
  speakNext();
}

function cancelSpeech() {
  speechQueue = [];
  speechBusy = false;
  speechBuffer = "";
  if ("speechSynthesis" in window) {
    try { window.speechSynthesis.cancel(); } catch (_) {}
  }
}

function getSpeechRecognitionCtor() {
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
}

function browserSTTAvailable() {
  return !!getSpeechRecognitionCtor();
}

function getUserMediaCompat(constraints) {
  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    return navigator.mediaDevices.getUserMedia(constraints);
  }
  const legacy = navigator.getUserMedia || navigator.webkitGetUserMedia || navigator.mozGetUserMedia || navigator.msGetUserMedia;
  if (!legacy) return Promise.reject(new Error("Microphone API not available in this browser/context."));
  return new Promise((resolve, reject) => legacy.call(navigator, constraints, resolve, reject));
}

function ensureSecureContextOrThrow() {
  if (window.isSecureContext) return;
  const host = window.location.hostname;
  const port = window.location.port || "8000";
  if (host === "0.0.0.0") throw new Error(`Microphone requires localhost. Open http://localhost:${port}/`);
  throw new Error("Microphone requires HTTPS or localhost/127.0.0.1.");
}

async function ensureMic() {
  ensureSecureContextOrThrow();
  if (stream) return stream;
  logFront("ensureMic_request");
  stream = await getUserMediaCompat({ audio: true });
  logFront("ensureMic_granted");
  return stream;
}

function pickMime() {
  const types = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/ogg"];
  for (const t of types) {
    if (window.MediaRecorder && MediaRecorder.isTypeSupported(t)) return t;
  }
  return "";
}

function clearConversation() {
  logFront("clearConversation");
  logEl.innerHTML = "";
  history = [];
  userTurnIndex = 0;
  cancelSpeech();
}

function startScenarioFromSelection() {
  logFront("startScenarioFromSelection");
  clearConversation();
  const selected = scenarioEl.options[scenarioEl.selectedIndex];
  const opening = selected?.dataset?.opening || "";
  const model = selected?.dataset?.model || "";
  const defaults = selected?.dataset?.defaults || "";
  if (opening.trim()) addMsg("Scenario:", opening, "note");
  if (model) addMsg("Runtime:", `Model: ${model} | ${defaults}`, "note");
}

async function loadScenarios() {
  logFront("loadScenarios_start");
  const r = await fetch("/api/scenarios");
  if (!r.ok) throw new Error("Failed to load scenarios");
  const data = await r.json();
  const scenarios = data.scenarios || [];
  const model = data.model || "";
  const d = data.defaults || {};
  const defaults = `browser_stt=${browserSTTAvailable()} whisper_enabled=${d.ENABLE_SERVER_WHISPER} ctx=${d.OLLAMA_NUM_CTX} threads=${d.OLLAMA_NUM_THREAD} max_tokens=${d.LLM_MAX_TOKENS} history_msgs=${d.MAX_HISTORY_MESSAGES} history_chars=${d.MAX_HISTORY_CHARS}`;

  scenarioEl.innerHTML = "";
  for (const s of scenarios) {
    const opt = document.createElement("option");
    opt.value = s.scenario_id;
    opt.textContent = `${s.title} — ${s.description}`;
    opt.dataset.opening = s.opening_message || "";
    opt.dataset.model = model;
    opt.dataset.defaults = defaults;
    scenarioEl.appendChild(opt);
  }
  startScenarioFromSelection();
  if (!browserSTTAvailable()) {
    useBrowserSTTEl.checked = false;
    useBrowserSTTEl.disabled = true;
    addMsg("Note:", d.ENABLE_SERVER_WHISPER ? "Browser speech recognition is unavailable here, so AILA will use server Whisper instead." : "Browser speech recognition is unavailable here and server Whisper is disabled. Open AILA in Chrome on localhost for the fastest proof of concept.", "note");
  } else {
    addMsg("Note:", "Fast mode is on: browser speech input + a smaller model + sentence-based browser speech output.", "note");
  }
  logFront("loadScenarios_done", { count: scenarios.length, model, defaults });
}
scenarioEl.addEventListener("change", startScenarioFromSelection);

function startDurationTicker() {
  if (durationTimer) clearInterval(durationTimer);
  durationTimer = setInterval(() => {
    const secs = ((Date.now() - recordStartMs) / 1000).toFixed(1);
    setStatus(`Listening… ${secs}s`);
  }, 100);
}

function stopDurationTicker() {
  if (durationTimer) clearInterval(durationTimer);
  durationTimer = null;
}

function setupRecognition() {
  const Ctor = getSpeechRecognitionCtor();
  if (!Ctor) throw new Error("Browser speech recognition is not available.");
  recognition = new Ctor();
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.lang = "en-US";

  recognition.onstart = () => logFront("browser_stt_onstart");
  recognition.onaudiostart = () => logFront("browser_stt_onaudiostart");
  recognition.onsoundstart = () => logFront("browser_stt_onsoundstart");
  recognition.onspeechstart = () => logFront("browser_stt_onspeechstart");
  recognition.onspeechend = () => logFront("browser_stt_onspeechend");
  recognition.onaudioend = () => logFront("browser_stt_onaudioend");
  recognition.onend = async () => {
    logFront("browser_stt_onend", { recognitionShouldRun, recognitionFinalText, recognitionInterimText });
    if (recognitionShouldRun) {
      try {
        recognition.start();
        logFront("browser_stt_restart");
        return;
      } catch (e) {
        logFront("browser_stt_restart_failed", e);
      }
    }
    const transcript = `${recognitionFinalText} ${recognitionInterimText}`.trim();
    if (recording) {
      recording = false;
      recordBtn.textContent = "Start";
      recordBtn.classList.remove("recording");
    }
    stopDurationTicker();
    if (transcript) {
      await sendTextTurnStream(transcript, "browser_stt");
    } else {
      addMsg("Note:", "No speech was captured. Try again and speak a bit longer.", "note");
      setStatus("Idle");
      recordBtn.disabled = false;
    }
  };
  recognition.onerror = (e) => {
    logFront("browser_stt_onerror", e);
    if (e.error === "no-speech") return;
    addMsg("Speech error:", String(e.error || "unknown"), "err");
  };
  recognition.onresult = (event) => {
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const result = event.results[i];
      const text = (result[0]?.transcript || "").trim();
      if (!text) continue;
      if (result.isFinal) recognitionFinalText += `${text} `;
      else interim += `${text} `;
    }
    recognitionInterimText = interim.trim();
    lastRecognitionResultAt = Date.now();
    logFront("browser_stt_onresult", { final: recognitionFinalText.trim(), interim: recognitionInterimText });
    setStatus(recognitionInterimText ? `Heard: ${recognitionInterimText}` : "Listening…");
  };
}

async function startRecording() {
  await ensureMic();
  cancelSpeech();
  recordStartMs = Date.now();
  recordBtn.disabled = false;

  if (useBrowserSTTEl.checked && browserSTTAvailable()) {
    logFront("startRecording_browser_stt");
    recognitionFinalText = "";
    recognitionInterimText = "";
    recognitionShouldRun = true;
    if (!recognition) setupRecognition();
    recognition.start();
  } else {
    logFront("startRecording_media_recorder");
    chunks = [];
    const mimeType = pickMime();
    const opts = mimeType ? { mimeType } : undefined;
    recorder = new MediaRecorder(stream, opts);
    recorder.ondataavailable = (e) => {
      logFront("mediaRecorder_ondataavailable", { size: e.data?.size || 0 });
      if (e.data && e.data.size > 0) chunks.push(e.data);
    };
    recorder.onstop = async () => {
      try {
        logFront("mediaRecorder_onstop");
        stopDurationTicker();
        const duration = Date.now() - recordStartMs;
        if (duration < MIN_RECORD_MS) {
          addMsg("Note:", "Recording was too short. Speak for about 1–2 seconds.", "note");
          setStatus("Idle");
          recordBtn.disabled = false;
          return;
        }
        const type = recorder.mimeType || "audio/webm";
        const blob = new Blob(chunks, { type });
        await sendAudioTurnStream(blob);
      } catch (err) {
        console.error(err);
        addMsg("Error:", String(err?.message || err), "err");
        setStatus("Idle");
        recordBtn.disabled = false;
      }
    };
    recorder.start(TIMESLICE_MS);
  }

  recording = true;
  recordBtn.textContent = "Stop";
  recordBtn.classList.add("recording");
  startDurationTicker();
}

function stopRecording() {
  logFront("stopRecording_start");
  if (useBrowserSTTEl.checked && browserSTTAvailable()) {
    recognitionShouldRun = false;
    try { recognition.stop(); } catch (_) {}
    setStatus("Finalizing speech…");
  } else {
    if (!recorder) return;
    try { recorder.requestData(); } catch (_) {}
    setTimeout(() => { try { recorder.stop(); } catch (_) {} }, 80);
    setStatus("Uploading audio…");
  }
  recording = false;
  recordBtn.textContent = "Start";
  recordBtn.classList.remove("recording");
  recordBtn.disabled = true;
}

async function processNDJSONStream(response, handlers) {
  logFront("processNDJSONStream_start");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, idx).trim();
      buffer = buffer.slice(idx + 1);
      if (!line) continue;
      let obj;
      try {
        obj = JSON.parse(line);
      } catch (e) {
        logFront("processNDJSONStream_bad_line", { line, error: String(e) });
        continue;
      }
      logFront("processNDJSONStream_event", obj);
      if (obj.event === "meta" && handlers.onMeta) handlers.onMeta(obj);
      if (obj.event === "delta" && handlers.onDelta) handlers.onDelta(obj);
      if (obj.event === "done" && handlers.onDone) handlers.onDone(obj);
      if (obj.event === "error" && handlers.onError) handlers.onError(obj);
    }
  }
  if (buffer.trim()) {
    try {
      const obj = JSON.parse(buffer.trim());
      if (obj.event === "done" && handlers.onDone) handlers.onDone(obj);
      if (obj.event === "error" && handlers.onError) handlers.onError(obj);
    } catch (_) {}
  }
  logFront("processNDJSONStream_done");
}

async function sendTextTurnStream(transcript, mode) {
  const scenario_id = scenarioEl.value;
  const nextTurnIndex = userTurnIndex + 1;
  const reqBody = { scenario_id, user_text: transcript, turn_index: nextTurnIndex, history };
  logFront("sendTextTurnStream_start", reqBody);

  addMsg("You:", transcript, "you");
  history.push({ role: "user", content: transcript });
  userTurnIndex = nextTurnIndex;
  const aiNode = addMsg("AILA:", "", "aila");
  let finalAIText = "";

  setStatus("AILA is responding…");
  const startedAt = performance.now();
  const response = await fetch("/api/text-turn-stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(reqBody),
  });

  if (!response.ok) {
    let detail = "";
    try { detail = JSON.stringify((await response.json()).detail, null, 2); }
    catch (_) { detail = await response.text(); }
    aiNode.body.textContent = "";
    addMsg("Backend error:", detail, "err");
    setStatus("Idle");
    recordBtn.disabled = false;
    return;
  }

  await processNDJSONStream(response, {
    onMeta: (obj) => {
      logFront("stream_meta", obj);
      setStatus(`Thinking… ${obj.ollama_model || ""}`.trim());
    },
    onDelta: (obj) => {
      finalAIText += obj.text || "";
      aiNode.body.textContent = finalAIText;
      queueSpeechFromText(obj.text || "", false);
      setStatus((speechBusy || speechQueue.length) ? "Speaking…" : "Generating…");
    },
    onDone: (obj) => {
      const doneMs = Math.round(performance.now() - startedAt);
      finalAIText = obj.ai_response || finalAIText;
      aiNode.body.textContent = finalAIText;
      history.push({ role: "assistant", content: finalAIText });
      if (history.length > 12) history = history.slice(-12);
      queueSpeechFromText("", true);
      const d = obj.debug_info || {};
      const spans = d.spans || {};
      const note = `req_id=${d.req_id} total=${d.total_ms}ms front_total=${doneMs}ms stt=${spans.stt_total || 0}ms llm=${spans.ollama_request_total || 0}ms first_tok=${d.llm_first_token_ms || 0}ms chunks=${d.llm_chunk_count || 0} reason=${d.llm_reason}`;
      addMsg("Note:", note, "note");
      setStatus("Idle");
      recordBtn.disabled = false;
      logFront("stream_done", obj);
    },
    onError: (obj) => {
      addMsg("Backend error:", JSON.stringify(obj.detail || obj, null, 2), "err");
      setStatus("Idle");
      recordBtn.disabled = false;
      logFront("stream_error", obj);
    }
  });
}

async function sendAudioTurnStream(blob) {
  const scenario_id = scenarioEl.value;
  const nextTurnIndex = userTurnIndex + 1;
  const form = new FormData();
  form.append("scenario_id", scenario_id);
  const filename = blob.type.includes("ogg") ? "recording.ogg" : "recording.webm";
  form.append("audio", blob, filename);
  form.append("turn_index", String(nextTurnIndex));
  form.append("history_json", JSON.stringify(history));
  logFront("sendAudioTurnStream_start", { scenario_id, nextTurnIndex, blobType: blob.type, blobSize: blob.size, history });

  const aiNode = addMsg("AILA:", "", "aila");
  let finalAIText = "";
  let userTranscript = "";
  setStatus("Uploading and transcribing…");
  const startedAt = performance.now();
  const response = await fetch("/api/voice-turn-stream", { method: "POST", body: form });

  if (!response.ok) {
    let detail = "";
    try { detail = JSON.stringify((await response.json()).detail, null, 2); }
    catch (_) { detail = await response.text(); }
    aiNode.body.textContent = "";
    addMsg("Backend error:", detail, "err");
    setStatus("Idle");
    recordBtn.disabled = false;
    return;
  }

  await processNDJSONStream(response, {
    onMeta: (obj) => {
      userTranscript = obj.user_transcript || "";
      addMsg("You:", userTranscript, "you");
      history.push({ role: "user", content: userTranscript });
      userTurnIndex = nextTurnIndex;
      setStatus(`Thinking… ${obj.ollama_model || ""}`.trim());
      logFront("voice_stream_meta", obj);
    },
    onDelta: (obj) => {
      finalAIText += obj.text || "";
      aiNode.body.textContent = finalAIText;
      queueSpeechFromText(obj.text || "", false);
      setStatus((speechBusy || speechQueue.length) ? "Speaking…" : "Generating…");
    },
    onDone: (obj) => {
      const doneMs = Math.round(performance.now() - startedAt);
      finalAIText = obj.ai_response || finalAIText;
      aiNode.body.textContent = finalAIText;
      history.push({ role: "assistant", content: finalAIText });
      if (history.length > 12) history = history.slice(-12);
      queueSpeechFromText("", true);
      const d = obj.debug_info || {};
      const spans = d.spans || {};
      const note = `req_id=${d.req_id} total=${d.total_ms}ms front_total=${doneMs}ms upload=${spans.read_upload || 0}ms stt=${spans.stt_total || 0}ms llm=${spans.ollama_request_total || 0}ms first_tok=${d.llm_first_token_ms || 0}ms chunks=${d.llm_chunk_count || 0} reason=${d.llm_reason}`;
      addMsg("Note:", note, "note");
      setStatus("Idle");
      recordBtn.disabled = false;
      logFront("voice_stream_done", obj);
    },
    onError: (obj) => {
      addMsg("Backend error:", JSON.stringify(obj.detail || obj, null, 2), "err");
      setStatus("Idle");
      recordBtn.disabled = false;
      logFront("voice_stream_error", obj);
    }
  });
}

recordBtn.addEventListener("click", async () => {
  try {
    logFront("recordBtn_click", { recording, useBrowserSTT: useBrowserSTTEl.checked });
    if (!recording) await startRecording();
    else stopRecording();
  } catch (err) {
    console.error(err);
    addMsg("Error:", String(err?.message || err), "err");
    setStatus("Idle");
    recordBtn.disabled = false;
    recording = false;
    recordBtn.textContent = "Start";
    recordBtn.classList.remove("recording");
  }
});

(async () => {
  try {
    logFront("bootstrap_start");
    await loadScenarios();
    setStatus("Idle");
    logFront("bootstrap_done");
  } catch (err) {
    console.error(err);
    setStatus("Failed");
    addMsg("Error:", "Could not load scenario. Is the backend running?", "err");
  }
})();

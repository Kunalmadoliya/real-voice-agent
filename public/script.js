// Voice agent POC:
//   1. Speech to text: whisper.cpp (ggml-small-q5_1.bin) running locally on your GPU.
//   2. Text to text:   OpenAI Chat Completions, streamed word by word.
//   3. Text to speech: later.
//
// The page records your voice, cuts it where you naturally pause, sends each piece to
// whisper-server's /inference, and when you stop talking sends your whole turn plus the
// conversation so far to OpenAI and streams the reply onto the page.

// ---------- Settings ----------

const OPENAI_URL = "https://api.openai.com/v1/chat/completions";
const OPENAI_MODEL = "gpt-4o-mini"; // small, fast, cheap ($0.15 in / $0.60 out per 1M tokens)

const SYSTEM_PROMPT = `You are a friendly voice assistant having a spoken conversation.
The user's messages come from speech-to-text, so they may contain small transcription mistakes. Work out what they meant instead of pointing out the errors.
Reply in the same language and style the user speaks:
- If they speak English, reply in English.
- If they speak Hinglish (Hindi and English mixed, written in English letters), reply in Hinglish written in English letters.
- If they write in Hindi script, reply in Hindi script.
Keep replies short and natural, usually one to three sentences, because they will be read aloud. Do not use markdown, lists, headings or emojis.`;

const SAMPLE_RATE = 16000;            // Whisper expects 16 kHz mono audio
const FRAME = 1024;                   // one frame = 64 ms of audio
const FRAME_MS = (FRAME / SAMPLE_RATE) * 1000;
const ms = (t) => Math.round(t / FRAME_MS); // milliseconds -> number of frames

// Pause detection (tune these if it cuts too early or too late)
const END_PAUSE = ms(500);            // quiet this long = send this piece for transcription
const TURN_PAUSE = ms(900);           // quiet this long = you've finished talking, assistant replies
const BREATH_PAUSE = ms(200);         // a short breath...
const BREATH_AFTER = ms(4000);        // ...ends the piece only once you've talked this long
const SOFT_LIMIT = ms(20000);         // talking non-stop this long: cut at the quietest moment
const QUIET_SEARCH = ms(3000);        // look back this far for that quiet moment
const MIN_SPEECH = ms(300);           // ignore clicks and blips shorter than this
const PREROLL = ms(200);              // keep a little audio before speech starts (first syllable)
const MIN_LEVEL = 0.006;              // never treat anything quieter than this as speech
const NOISE_MULTIPLIER = 3;           // speech must be this many times louder than room noise

// Whisper has no "Hinglish" language. The trick: tell it the language is English
// and give it a prompt written in Roman-letter Hinglish. Whisper copies the style
// of the prompt, so Hindi words come out as "meri awaaz" instead of "मेरी आवाज़".
const HINGLISH_PROMPT =
  "Haan bhai, meri awaaz aa rahi hai? Okay, toh aaj ka plan kya hai. " +
  "Main kal office jaunga, phir meeting karenge. Thik hai, let's start.";

const MODES = {
  hinglish: { language: "en", prompt: HINGLISH_PROMPT },
  english:  { language: "en", prompt: "" },
  hindi:    { language: "hi", prompt: "" },
  auto:     { language: "auto", prompt: "" },
};

// ---------- Page elements ----------

const micBtn = document.getElementById("mic");
const statusEl = document.getElementById("status");
const linesEl = document.getElementById("lines");
const pendingEl = document.getElementById("pending");
const emptyEl = document.getElementById("empty");
const errorEl = document.getElementById("error");
const modeSel = document.getElementById("mode");
const keyInput = document.getElementById("apiKey");
const transcriptBox = document.getElementById("transcript");

// The key is kept only in this browser (localStorage). Fine for a local POC;
// never ship a page like this to other people, because they could read the key.
keyInput.value = localStorage.getItem("openaiKey") || "";
keyInput.addEventListener("change", () => localStorage.setItem("openaiKey", keyInput.value.trim()));

// ---------- Conversation state ----------

const history = [];       // [{ role: "user" | "assistant", content }] sent to OpenAI every turn
let turnParts = [];       // transcribed pieces of what you're saying right now
let userLine = null;      // the paragraph showing your current turn
let replyChain = Promise.resolve(); // replies are generated one at a time, in order

// ---------- Audio + pause-detector state ----------

let listening = false;
let stream, ctx, processor;
let inFlight = 0;
let order = Promise.resolve(); // keeps transcripts in the order they were spoken

let frames = [];        // audio frames of the current piece
let levels = [];        // loudness of each frame in `frames`
let preroll = [];       // recent quiet frames, kept so the first syllable isn't lost
let speaking = false;
let speechFrames = 0;   // how many frames in the current piece were actual speech
let quietRun = 0;       // quiet frames in a row inside the current piece
let quietTotal = 0;     // quiet frames in a row overall (used to detect end of turn)
let turnOpen = false;   // you've said something the assistant hasn't answered yet
let noiseFloor = 0.002; // running estimate of room noise

// ---------- UI helpers ----------

function showError(msg) {
  errorEl.textContent = msg;
  errorEl.hidden = !msg;
}

function scrollDown() {
  transcriptBox.scrollTop = transcriptBox.scrollHeight;
}

function updateView() {
  pendingEl.hidden = inFlight === 0;
  emptyEl.hidden = linesEl.children.length > 0 || inFlight > 0;
  scrollDown();
}

function addLine(role, text) {
  const p = document.createElement("p");
  p.className = `line ${role}`;
  p.textContent = text;
  linesEl.appendChild(p);
  updateView();
  return p;
}

function setListening(on) {
  listening = on;
  micBtn.classList.toggle("on", on);
  micBtn.setAttribute("aria-pressed", String(on));
  micBtn.setAttribute("aria-label", on ? "Stop listening" : "Start listening");
  statusEl.textContent = on ? "Listening…" : "Not listening";
}

// ---------- Speech to text (whisper.cpp) ----------

function toWav(samples) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, s) => [...s].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);            // fmt chunk size
  view.setUint16(20, 1, true);             // PCM
  view.setUint16(22, 1, true);             // mono
  view.setUint32(24, SAMPLE_RATE, true);
  view.setUint32(28, SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);

  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function cleanText(text) {
  return text
    .replace(/\[[^\]]*\]|\([^)]*\)/g, "") // drop tags like [BLANK_AUDIO] or (music)
    .replace(/\s+/g, " ")
    .trim();
}

// A transcribed piece arrives: add it to your current turn on screen.
function addToTurn(text) {
  turnParts.push(text);
  if (!userLine) userLine = addLine("user", "");
  userLine.textContent = turnParts.join(" ");
  scrollDown();
}

function sendAudio(frameList) {
  const samples = new Float32Array(frameList.length * FRAME);
  frameList.forEach((f, i) => samples.set(f, i * FRAME));

  const { language, prompt } = MODES[modeSel.value];
  const form = new FormData();
  form.append("file", toWav(samples), "speech.wav");
  form.append("response_format", "json");
  form.append("temperature", "0.0");
  form.append("language", language);
  if (prompt) form.append("prompt", prompt);

  turnOpen = true;
  inFlight++;
  updateView();
  const request = fetch("/inference", { method: "POST", body: form }).then(async (res) => {
    const data = await res.json().catch(() => ({ error: `Server replied ${res.status}` }));
    if (!res.ok || data.error) throw new Error(data.error || `Server replied ${res.status}`);
    return cleanText(data.text || "");
  });

  order = order
    .then(() => request)
    .then((text) => { if (text) addToTurn(text); })
    .catch((err) => {
      showError(err instanceof TypeError
        ? "Can't reach whisper-server. Start it by double-clicking start.bat."
        : `Couldn't transcribe that part: ${err.message}`);
    })
    .finally(() => { inFlight--; updateView(); });
}

// ---------- Text to speech hook (plug your TTS in here) ----------

// Called once per complete sentence, in order, while the reply is still streaming.
// Text-to-speech can start on the first sentence instead of waiting for the full reply.
function speak(sentence) {
  console.log("[speak]", sentence);
  // TODO: send `sentence` to your text-to-speech and queue the audio.
}

// Collects streamed text and calls onSentence each time a sentence is complete.
// A sentence ends at . ! ? or । followed by a space or newline.
function createSentenceSplitter(onSentence) {
  let buffer = "";
  const boundary = /^([\s\S]*?[.!?।]+["')\]]*)\s+/;
  return {
    push(text) {
      buffer += text;
      let match;
      while ((match = buffer.match(boundary))) {
        const sentence = match[1].trim();
        buffer = buffer.slice(match[0].length);
        if (sentence) onSentence(sentence);
      }
    },
    flush() {
      const rest = buffer.trim();
      buffer = "";
      if (rest) onSentence(rest);
    },
  };
}

// ---------- Text to text (OpenAI, streamed) ----------

// You stopped talking: once every piece is transcribed, send the whole turn.
function endTurn() {
  turnOpen = false;
  order = order.then(() => {
    const text = turnParts.join(" ").trim();
    turnParts = [];
    userLine = null;
    if (!text) return;
    replyChain = replyChain.then(() => streamReply(text));
  });
}

function postChat(body) {
  return fetch(OPENAI_URL, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${keyInput.value.trim()}`,
    },
    body: JSON.stringify(body),
  });
}

async function readError(res) {
  const raw = await res.text();
  try { return JSON.parse(raw).error?.message || raw; } catch { return raw || `HTTP ${res.status}`; }
}

async function streamReply(userText) {
  if (!keyInput.value.trim()) {
    showError("Add your OpenAI API key at the top of the page to get replies.");
    return;
  }

  const userMessage = { role: "user", content: userText };
  history.push(userMessage);
  const replyLine = addLine("assistant", "");
  const body = {
    model: OPENAI_MODEL,
    messages: [{ role: "system", content: SYSTEM_PROMPT }, ...history],
    stream: true,
  };
  const sentences = createSentenceSplitter(speak);

  try {
    const res = await postChat(body);
    if (!res.ok) throw new Error(await readError(res));

    // The reply arrives as server-sent events: lines like `data: {...}`, ending with `data: [DONE]`.
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    let reply = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop(); // keep any half-received line for the next read
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith("data:")) continue;
        const data = trimmed.slice(5).trim();
        if (data === "[DONE]") continue;
        const delta = JSON.parse(data).choices?.[0]?.delta?.content;
        if (delta) {
          reply += delta;
          replyLine.textContent = reply;   // show words live
          sentences.push(delta);           // hand finished sentences to speak()
          scrollDown();
        }
      }
    }
    sentences.flush(); // speak whatever is left after the last full stop
    history.push({ role: "assistant", content: reply });
  } catch (err) {
    replyLine.remove();
    history.splice(history.indexOf(userMessage), 1); // forget the unanswered message
    showError(`OpenAI error: ${err.message}`);
  }
}

// ---------- Pause detection: cut only where your voice goes quiet ----------

function resetPiece() {
  frames = [];
  levels = [];
  speaking = false;
  speechFrames = 0;
  quietRun = 0;
}

function finishPiece() {
  if (speechFrames >= MIN_SPEECH) sendAudio(frames);
  resetPiece();
}

// Talking non-stop for too long: cut at the quietest moment in the last few
// seconds (most likely a gap between words) and carry the rest into the next piece.
function cutAtQuietestMoment() {
  const searchFrom = Math.max(0, frames.length - QUIET_SEARCH);
  let cut = frames.length - 1;
  for (let i = searchFrom; i < frames.length; i++) {
    if (levels[i] < levels[cut]) cut = i;
  }
  const head = frames.slice(0, cut + 1);
  frames = frames.slice(cut + 1);
  levels = levels.slice(cut + 1);
  speechFrames = frames.length;
  quietRun = 0;
  sendAudio(head);
}

function onFrame(data) {
  let sum = 0;
  for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
  const level = Math.sqrt(sum / data.length);

  const threshold = Math.max(MIN_LEVEL, noiseFloor * NOISE_MULTIPLIER);
  const isVoice = level > threshold;

  quietTotal = isVoice ? 0 : quietTotal + 1;
  if (turnOpen && !speaking && quietTotal >= TURN_PAUSE) endTurn();

  if (!speaking) {
    // Learn the room's background noise while you're not talking.
    noiseFloor = noiseFloor * 0.95 + level * 0.05;
    if (!isVoice) {
      preroll.push(data);
      if (preroll.length > PREROLL) preroll.shift();
      return;
    }
    // Speech started: include the short preroll so the first syllable isn't clipped.
    speaking = true;
    for (const f of preroll) { frames.push(f); levels.push(0); }
    preroll = [];
  }

  frames.push(data);
  levels.push(level);

  if (isVoice) {
    speechFrames++;
    quietRun = 0;
  } else {
    quietRun++;
  }

  const talkedLongEnough = frames.length >= BREATH_AFTER;
  if (quietRun >= END_PAUSE || (talkedLongEnough && quietRun >= BREATH_PAUSE)) {
    finishPiece();
  } else if (frames.length >= SOFT_LIMIT) {
    cutAtQuietestMoment();
  }
}

// ---------- Microphone ----------

async function start() {
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
  });
  ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
  const source = ctx.createMediaStreamSource(stream);
  processor = ctx.createScriptProcessor(FRAME, 1, 1);
  processor.onaudioprocess = (e) => onFrame(new Float32Array(e.inputBuffer.getChannelData(0)));
  source.connect(processor);
  processor.connect(ctx.destination);
}

function stop() {
  if (speaking) finishPiece();
  resetPiece();
  preroll = [];
  quietTotal = 0;
  processor?.disconnect();
  stream?.getTracks().forEach((t) => t.stop());
  ctx?.close();
  processor = stream = ctx = null;
  if (turnOpen) endTurn(); // stopping the mic also ends your turn
}

micBtn.addEventListener("click", async () => {
  showError("");
  if (listening) {
    setListening(false);
    stop();
    return;
  }
  setListening(true);
  try {
    await start();
  } catch (err) {
    stop();
    setListening(false);
    showError(err.name === "NotAllowedError"
      ? "Microphone access was blocked. Allow it in the address bar and try again."
      : `Couldn't start the microphone: ${err.message}`);
  }
});

document.getElementById("clear").addEventListener("click", () => {
  history.length = 0;
  turnParts = [];
  userLine = null;
  linesEl.replaceChildren();
  showError("");
  updateView();
});

document.getElementById("copy").addEventListener("click", async (e) => {
  const text = [...linesEl.children]
    .map((p) => `${p.classList.contains("assistant") ? "Assistant" : "You"}: ${p.textContent}`)
    .join("\n");
  if (!text) return;
  await navigator.clipboard.writeText(text);
  e.target.textContent = "Copied";
  setTimeout(() => (e.target.textContent = "Copy"), 1500);
});

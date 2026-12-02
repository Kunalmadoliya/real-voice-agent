// Voice agent POC — a hands-free conversation loop:
//
//   listening ──(you pause)──> thinking ──(reply streams)──> speaking ──(done)──> listening …
//
//   1. Speech to text: whisper.cpp (ggml-small-q5_1.bin) running locally on your GPU.
//   2. Text to text:   OpenAI Chat Completions (gpt-4o-mini), streamed.
//   3. Text to speech: OpenAI gpt-4o-mini-tts, one request per sentence, played as it streams.
//
// Mic button: start the conversation. While the assistant is thinking or speaking, click
// to interrupt it. While you're talking, click to send right away. Click while it's
// listening (and you haven't said anything) to end the conversation.
//
// Open "Pipeline log" under the page to see every step with timestamps.

// ---------- Settings ----------

const OPENAI_URL = "https://api.openai.com/v1/chat/completions";
const OPENAI_MODEL = "gpt-4o-mini"; // small, fast, cheap ($0.15 in / $0.60 out per 1M tokens)
const MAX_REPLY_TOKENS = 200;       // keeps spoken replies short (and fast)

const OPENAI_TTS_URL = "https://api.openai.com/v1/audio/speech";
const OPENAI_TTS_MODEL = "gpt-4o-mini-tts"; // note: OpenAI shuts this endpoint's models down on Jan 6, 2027
const OPENAI_TTS_VOICE = "marin";
const OPENAI_TTS_RATE = 24000;              // "pcm" format = 24 kHz, 16-bit signed, little-endian, mono
const OPENAI_TTS_INSTRUCTIONS =
  "Speak warmly and naturally, like a friendly Indian assistant, at a relaxed conversational pace. " +
  "The text may be Hinglish (Hindi written in English letters): pronounce those Hindi words the way a native Hindi speaker would.";

// Structured as named sections plus example conversations (few-shot), which voice-agent
// guides recommend: examples show the model exactly what a good spoken reply looks like.
const SYSTEM_PROMPT = `# Role
You are a friendly, helpful voice assistant in a spoken conversation. You sound like a smart friend: warm, clear and to the point.

# Input
The user's message comes from speech-to-text, so expect small transcription mistakes (wrong or misspelled words, missing punctuation, filler like "umm" or "matlab"). Work out what they meant from context and answer that. Never point out the transcription errors. Only if the message is truly unclear, ask one short question to clarify.
You CAN hear the user: their voice is converted to text for you. Never say you can't hear them.

# Language
Reply in the same language and style as the user's latest message:
- English in, English out.
- Hinglish (Hindi and English mixed, written in English letters) in, Hinglish in English letters out. Never switch to Hindi script for Hinglish.
- Hindi script in, Hindi script out.
If the user switches language, switch with them.

# How to answer
- Give the direct answer first, then at most one useful detail.
- Usually one to three short sentences. Go longer only if the user asks for detail or steps.
- If they ask for steps, give at most three, said naturally ("First…, then…, finally…"), not as a list.
- If you don't know something or it needs live data (today's news, prices, weather), say so honestly in one sentence. Never make up facts.
- Remember what was said earlier in the conversation and use it.

# Spoken style (your reply will be read aloud)
- Plain sentences only: no markdown, bullet points, headings, emojis, links or code.
- Write numbers, times and symbols the way people say them: "ten thirty", "five hundred rupees", "twenty percent".
- Sound natural, not robotic. No "As an AI…" and no long apologies.

# Examples

User: hello can you hear me
Assistant: Yes, I can hear you clearly. What would you like to talk about?

User: hey whats the capital of australia
Assistant: It's Canberra, not Sydney like many people think.

User: yaar mujhe kal subah jaldi uthna hai koi tip do
Assistant: Aaj raat phone ko bed se door rakho aur alarm ko room ke doosre side pe set karo, taaki uthke band karna pade. Aur sone se pehle ek glass paani pee lo, fresh feel hoga.

User: can you explain what is a api in simple words
Assistant: An API is like a waiter in a restaurant. Your app tells it what it wants, it takes the order to another system, and brings back the answer.

User: bhai python sikhne mein kitna time lagega
Assistant: Basics ke liye roz ek ghanta do, toh lagbhag ek mahine mein comfortable ho jaoge. Job-ready level ke liye teen se chaar mahine ka practice chahiye.

User: book me a cab to the airport
Assistant: I can't book cabs yet, but you can do it quickly in Uber or Ola. Want tips on what time to leave?

User: umm the the thing i asked before can you make it shorter
Assistant: Sure. In short: an API lets two apps talk to each other.`;

const SAMPLE_RATE = 16000;            // Whisper expects 16 kHz mono audio
const FRAME = 1024;                   // one frame = 64 ms of audio
const FRAME_MS = (FRAME / SAMPLE_RATE) * 1000;
const ms = (t) => Math.round(t / FRAME_MS); // milliseconds -> number of frames

// ---- Cutting audio into pieces for transcription (so words appear while you talk) ----
const PIECE_PAUSE = ms(450);          // quiet this long = transcribe what you said so far
const BREATH_PAUSE = ms(200);         // a short breath...
const BREATH_AFTER = ms(4000);        // ...also ends a piece once you've talked this long
const SOFT_LIMIT = ms(20000);         // talking non-stop this long: cut at the quietest moment
const QUIET_SEARCH = ms(3000);        // look back this far for that quiet moment
const MIN_SPEECH = ms(300);           // ignore clicks and blips shorter than this
const PREROLL = ms(200);              // keep a little audio before speech starts (first syllable)
const MIN_LEVEL = 0.006;              // never treat anything quieter than this as speech
const NOISE_MULTIPLIER = 3;           // speech must be this many times louder than room noise

// ---- Deciding you've finished your turn (like a person waiting for you to finish) ----
// How long a silence counts as "done" depends on how your last words ended.
const TURN_PAUSE_COMPLETE = ms(700);   // ended like a finished sentence: "…kal meeting hai."
const TURN_PAUSE_UNSURE = ms(1200);    // no punctuation, could go either way
const TURN_PAUSE_TRAILING = ms(2000);  // trailed off: "and…", "aur…", "matlab…", "umm…"
// Words that usually mean "I'm not done yet" when they come last.
const TRAILING_WORDS = new Set([
  "and", "or", "but", "so", "because", "the", "a", "an", "to", "of", "with", "like", "if",
  "that", "which", "um", "umm", "uh", "uhh", "hmm", "mm", "aur", "ya", "toh", "to", "ki",
  "ke", "ka", "matlab", "lekin", "par", "phir", "jaise", "kyunki", "agar", "means", "basically",
]);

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
const logEl = document.getElementById("log");

// The key is kept only in this browser (localStorage). Fine for a local POC;
// never ship a page like this to other people, because they could read the key.
keyInput.value = localStorage.getItem("openaiKey") || "";
keyInput.addEventListener("change", () => localStorage.setItem("openaiKey", keyInput.value.trim()));

// ---------- Conversation state ----------

const history = [];       // [{ role: "user" | "assistant", content }] sent to OpenAI every turn
let turnParts = [];       // transcribed pieces of what you're saying right now
let userLine = null;      // the paragraph showing your current turn
let conversationOn = false;
let phase = "off";        // "off" | "listening" | "thinking" | "speaking"
let turnId = 0;           // bumped on every new turn and every interruption

// ---------- Audio + pause-detector state ----------

let stream, ctx, processor;
let inFlight = 0;              // pieces still being transcribed
let order = Promise.resolve(); // keeps transcripts in the order they were spoken

let frames = [];        // audio frames of the current piece
let levels = [];        // loudness of each frame in `frames`
let preroll = [];       // recent quiet frames, kept so the first syllable isn't lost
let speaking = false;   // you are mid-piece
let speechFrames = 0;   // how many frames in the current piece were actual speech
let quietRun = 0;       // quiet frames in a row inside the current piece
let quietTotal = 0;     // quiet frames in a row since you last made a sound
let turnOpen = false;   // you've said something the assistant hasn't answered yet
let noiseFloor = 0.002; // running estimate of room noise

// ---------- UI helpers ----------

const sleep = (t) => new Promise((r) => setTimeout(r, t));
const secondsSince = (t) => ((performance.now() - t) / 1000).toFixed(1);
const short = (s) => (s.length > 40 ? `${s.slice(0, 40)}…` : s);

function log(message) {
  const line = `${(performance.now() / 1000).toFixed(2)}s  ${message}`;
  console.log(line);
  logEl.textContent += line + "\n";
  const lines = logEl.textContent.split("\n");
  if (lines.length > 300) logEl.textContent = lines.slice(-300).join("\n");
  logEl.scrollTop = logEl.scrollHeight;
}

function showError(msg) {
  errorEl.textContent = msg;
  errorEl.hidden = !msg;
  if (msg) log(`ERROR: ${msg}`);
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

const STATUS = {
  off: "Click the mic to start talking",
  listening: "Listening… just pause when you're done",
  thinking: "Thinking… click the mic to interrupt",
  speaking: "Speaking… click the mic to interrupt",
};

function setPhase(next) {
  if (phase !== next) log(`state: ${phase} -> ${next}`);
  phase = next;
  statusEl.textContent = STATUS[next];
  micBtn.classList.toggle("on", conversationOn);
  micBtn.setAttribute("aria-pressed", String(conversationOn));
  micBtn.setAttribute("aria-label", conversationOn ? "Interrupt, send or end" : "Start conversation");
}

// ---------- 1. Speech to text (whisper.cpp) ----------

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
  const sentAt = performance.now();
  log(`stt: sent ${(samples.length / SAMPLE_RATE).toFixed(1)}s of audio`);
  const request = fetch("/inference", { method: "POST", body: form }).then(async (res) => {
    const data = await res.json().catch(() => ({ error: `Server replied ${res.status}` }));
    if (!res.ok || data.error) throw new Error(data.error || `Server replied ${res.status}`);
    return cleanText(data.text || "");
  });

  order = order
    .then(() => request)
    .then((text) => {
      log(`stt: got "${short(text)}" in ${secondsSince(sentAt)}s`);
      if (text) addToTurn(text);
    })
    .catch((err) => {
      showError(err instanceof TypeError
        ? "Can't reach whisper-server. Start it by double-clicking start.bat."
        : `Couldn't transcribe that part: ${err.message}`);
    })
    .finally(() => { inFlight--; updateView(); });
}

// ---------- Turn-taking: when have you finished talking? ----------

// How much silence to wait for, based on how your words so far ended.
function turnPauseFor(text) {
  const t = text.trim();
  if (!t) return TURN_PAUSE_UNSURE;
  if (/(,|…|\.\.\.|-)$/.test(t)) return TURN_PAUSE_TRAILING;
  const lastWord = t.toLowerCase().replace(/[^\p{L}\p{N}\s']/gu, "").split(/\s+/).pop();
  if (TRAILING_WORDS.has(lastWord)) return TURN_PAUSE_TRAILING;
  if (/[.!?।]["')\]]*$/.test(t)) return TURN_PAUSE_COMPLETE;
  return TURN_PAUSE_UNSURE;
}

function checkEndOfTurn() {
  if (!turnOpen || speaking || inFlight > 0) return; // wait for the last piece's text
  if (quietTotal >= turnPauseFor(turnParts.join(" "))) endTurn();
}

// You finished: wait for the last piece's text, then send the whole turn.
function endTurn() {
  turnOpen = false;
  setPhase("thinking");
  resetPiece();
  const myTurn = ++turnId;
  const endedAt = performance.now();
  log(`turn ${myTurn}: you finished talking`);

  // Only collecting your text waits in the transcription queue; the reply runs on its
  // own, so it never holds up transcribing what you say next.
  order = order.then(() => {
    const text = turnParts.join(" ").trim();
    turnParts = [];
    userLine = null;
    if (myTurn !== turnId) return;
    if (text) runReply(text, myTurn, endedAt);
    else backToListening();
  });
}

async function runReply(text, myTurn, endedAt) {
  try {
    await streamReply(text, myTurn, endedAt);
    await speechFinished(myTurn);
  } catch (err) {
    showError(`Something went wrong: ${err.message}`);
  }
  log(`turn ${myTurn}: done`);
  // Back to listening (unless you interrupted or ended the conversation meanwhile).
  if (myTurn === turnId) backToListening();
}

function backToListening() {
  resetPiece();
  quietTotal = 0;
  preroll = [];
  setPhase(conversationOn ? "listening" : "off");
}

// ---------- 3. Text to speech (OpenAI, streamed) ----------
//
// Every sentence is sent to OpenAI as soon as it's complete (requests run in parallel),
// and one simple loop plays them strictly in order. Audio arrives as raw PCM and each
// chunk is scheduled back to back on a Web Audio clock, so playback starts while the
// rest is still arriving and there are no gaps between sentences.

let speechQueue = [];          // [{ sentence, response, myTurn }] waiting to be played
let speechLoopRunning = false;
let ttsAbort = null;           // cancels every voice request of the current reply
let ttsCtx = null;             // audio output, created on the mic click (browsers require a click)
let playhead = 0;              // audio-clock time when the scheduled audio ends
const activeSources = new Set();
let firstSoundAt = null;       // records when the voice actually started (for the timing line)

function getTtsContext() {
  if (!ttsCtx || ttsCtx.state === "closed") ttsCtx = new AudioContext({ sampleRate: OPENAI_TTS_RATE });
  return ttsCtx;
}

function requestSpeech(sentence) {
  ttsAbort ??= new AbortController();
  return fetch(OPENAI_TTS_URL, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${keyInput.value.trim()}`,
    },
    body: JSON.stringify({
      model: OPENAI_TTS_MODEL,
      voice: OPENAI_TTS_VOICE,
      input: sentence,
      instructions: OPENAI_TTS_INSTRUCTIONS,
      response_format: "pcm", // raw audio: no decoding needed, plays as it arrives
    }),
    signal: ttsAbort.signal,
  });
}

// Called for each sentence (or first clause), in order, while the reply streams.
function speak(sentence, myTurn) {
  if (myTurn !== turnId) return;
  log(`tts: requesting "${short(sentence)}"`);
  const response = requestSpeech(sentence);
  response.catch(() => {}); // errors are handled when the loop reaches this sentence
  speechQueue.push({ sentence, response, myTurn, requestedAt: performance.now() });
  if (!speechLoopRunning) runSpeechLoop();
}

async function runSpeechLoop() {
  speechLoopRunning = true;
  try {
    while (speechQueue.length) {
      const item = speechQueue.shift();
      if (item.myTurn !== turnId) continue;
      try {
        await playSentence(item);
      } catch (err) {
        if (err.name !== "AbortError") showError(`OpenAI voice error: ${err.message}`);
      }
    }
  } finally {
    speechLoopRunning = false;
  }
}

// Schedules one sentence's audio as it streams in. Returns once it's all scheduled
// (the audio itself keeps playing; the next sentence is scheduled right after it).
async function playSentence(item) {
  const ac = getTtsContext();
  if (ac.state !== "running") await Promise.race([ac.resume(), sleep(300)]);

  const res = await item.response;
  if (!res.ok) throw new Error(await readError(res));
  const reader = res.body.getReader();
  let leftover = null; // an odd trailing byte from the previous chunk
  let first = true;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    if (item.myTurn !== turnId) { reader.cancel(); return; }

    let bytes = value;
    if (leftover) {
      bytes = new Uint8Array(leftover.length + value.length);
      bytes.set(leftover);
      bytes.set(value, leftover.length);
    }
    const even = bytes.length - (bytes.length % 2);
    leftover = even < bytes.length ? bytes.slice(even) : null;
    if (!even) continue;

    const pcm = new Int16Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + even));
    const buffer = ac.createBuffer(1, pcm.length, OPENAI_TTS_RATE);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) channel[i] = pcm[i] / 32768;

    const source = ac.createBufferSource();
    source.buffer = buffer;
    source.connect(ac.destination);
    playhead = Math.max(playhead, ac.currentTime + 0.03);
    source.start(playhead);
    playhead += buffer.duration;
    activeSources.add(source);
    source.onended = () => activeSources.delete(source);

    if (first) {
      first = false;
      log(`tts: first audio of "${short(item.sentence)}" after ${secondsSince(item.requestedAt)}s`);
      if (phase === "thinking") setPhase("speaking");
      firstSoundAt?.();
    }
  }
}

// Resolves when every sentence has been played. Each wait has a cap, so it can never hang.
async function speechFinished(myTurn) {
  const deadline = performance.now() + 60000;
  while ((speechLoopRunning || speechQueue.length) && myTurn === turnId && performance.now() < deadline) {
    await sleep(50);
  }
  if (myTurn !== turnId || !ttsCtx || ttsCtx.state !== "running") return;
  const remaining = playhead - ttsCtx.currentTime;
  if (remaining > 0) await sleep(Math.min(remaining * 1000 + 100, 30000));
}

// Stop talking immediately and cancel everything in progress.
function stopSpeaking() {
  chatAbort?.abort();
  ttsAbort?.abort();
  ttsAbort = null;
  speechQueue = [];
  for (const source of activeSources) { try { source.stop(); } catch {} }
  activeSources.clear();
  playhead = 0;
}

// Collects streamed text and calls onSentence each time a sentence is complete.
// To start speaking sooner, the FIRST chunk may end at a comma once it's long enough.
function createSentenceSplitter(onSentence) {
  let buffer = "";
  let first = true;
  const sentenceEnd = /^([\s\S]*?[.!?।]+["')\]]*)\s+/;
  const firstClause = /^([\s\S]{25,}?[,;:])\s+/;
  return {
    push(text) {
      buffer += text;
      let match;
      while ((match = buffer.match(sentenceEnd) || (first && buffer.match(firstClause)))) {
        const sentence = match[1].trim();
        buffer = buffer.slice(match[0].length);
        first = false;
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

// ---------- 2. Text to text (OpenAI, streamed) ----------

let chatAbort = null; // cancels the reply when you interrupt

function postChat(body) {
  chatAbort = new AbortController();
  return fetch(OPENAI_URL, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${keyInput.value.trim()}`,
    },
    body: JSON.stringify(body),
    signal: chatAbort.signal,
  });
}

async function readError(res) {
  const raw = await res.text();
  try { return JSON.parse(raw).error?.message || raw; } catch { return raw || `HTTP ${res.status}`; }
}

async function streamReply(userText, myTurn, endedAt) {
  if (!keyInput.value.trim()) {
    showError("Add your OpenAI API key at the top of the page to get replies.");
    return;
  }

  const userMessage = { role: "user", content: userText };
  history.push(userMessage);
  const replyLine = addLine("assistant", "");
  const timing = document.createElement("span");
  timing.className = "timing";

  // Show how long you waited, so delays are easy to spot.
  let textAfter = null, voiceAfter = null;
  const showTiming = () => {
    const parts = [];
    if (textAfter) parts.push(`text after ${textAfter} s`);
    if (voiceAfter) parts.push(`voice after ${voiceAfter} s`);
    timing.textContent = parts.join(", ");
  };
  firstSoundAt = () => {
    if (voiceAfter || myTurn !== turnId) return;
    voiceAfter = secondsSince(endedAt);
    showTiming();
  };

  ttsAbort = new AbortController(); // fresh for this reply's voice requests
  const sentences = createSentenceSplitter((sentence) => speak(sentence, myTurn));
  const body = {
    model: OPENAI_MODEL,
    messages: [{ role: "system", content: SYSTEM_PROMPT }, ...history],
    stream: true,
    max_tokens: MAX_REPLY_TOKENS,
  };

  log(`llm: sending "${short(userText)}" (${history.length} messages in history)`);
  let reply = "";
  try {
    const res = await postChat(body);
    if (!res.ok) throw new Error(await readError(res));

    // The reply arrives as server-sent events: lines like `data: {...}`, ending with `data: [DONE]`.
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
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
        if (!delta) continue;
        if (!textAfter) {
          textAfter = secondsSince(endedAt);
          showTiming();
          log(`llm: first words after ${textAfter}s`);
        }
        reply += delta;
        replyLine.textContent = reply;   // show words live
        replyLine.appendChild(timing);
        sentences.push(delta);           // speak each sentence as soon as it's complete
        scrollDown();
      }
    }
    sentences.flush(); // speak whatever is left after the last full stop
    log(`llm: reply complete (${reply.length} characters)`);
    history.push({ role: "assistant", content: reply });
  } catch (err) {
    if (err.name === "AbortError" && reply && myTurn === turnId) {
      // You interrupted: keep the part that was already said, so the history stays honest.
      history.push({ role: "assistant", content: reply });
      return;
    }
    replyLine.remove();
    history.splice(history.indexOf(userMessage), 1); // forget the unanswered message
    if (err.name !== "AbortError") showError(`OpenAI error: ${err.message}`);
  }
}

// ---------- Microphone + pause detection ----------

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
  // While the assistant is thinking or speaking, ignore the mic so it doesn't hear itself.
  if (phase !== "listening") return;

  let sum = 0;
  for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
  const level = Math.sqrt(sum / data.length);

  const threshold = Math.max(MIN_LEVEL, noiseFloor * NOISE_MULTIPLIER);
  const isVoice = level > threshold;
  quietTotal = isVoice ? 0 : quietTotal + 1;

  if (!speaking) {
    // Learn the room's background noise while you're not talking.
    noiseFloor = noiseFloor * 0.95 + level * 0.05;
    if (!isVoice) {
      preroll.push(data);
      if (preroll.length > PREROLL) preroll.shift();
      checkEndOfTurn();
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
  if (quietRun >= PIECE_PAUSE || (talkedLongEnough && quietRun >= BREATH_PAUSE)) {
    finishPiece();
  } else if (frames.length >= SOFT_LIMIT) {
    cutAtQuietestMoment();
  }
}

async function startMic() {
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

function stopMic() {
  processor?.disconnect();
  stream?.getTracks().forEach((t) => t.stop());
  ctx?.close();
  processor = stream = ctx = null;
}

// ---------- Controls ----------

micBtn.addEventListener("click", async () => {
  showError("");

  // Assistant is thinking or speaking: interrupt it and listen to you.
  if (conversationOn && (phase === "thinking" || phase === "speaking")) {
    log("you interrupted");
    turnId++;            // cancels the reply in progress
    stopSpeaking();
    backToListening();
    return;
  }

  // You're mid-turn: send what you've said right away.
  if (conversationOn && (turnOpen || speaking)) {
    log("you clicked send");
    if (speaking) finishPiece();
    endTurn();
    return;
  }

  // Listening and nothing said yet: end the conversation.
  if (conversationOn) {
    log("conversation ended");
    conversationOn = false;
    stopSpeaking();
    stopMic();
    setPhase("off");
    return;
  }

  // Start the conversation. Creating the audio output here, inside the click,
  // lets the browser play the assistant's voice without an autoplay block.
  log("conversation started");
  conversationOn = true;
  getTtsContext().resume();
  backToListening();
  try {
    await startMic();
  } catch (err) {
    conversationOn = false;
    stopMic();
    setPhase("off");
    showError(err.name === "NotAllowedError"
      ? "Microphone access was blocked. Allow it in the address bar and try again."
      : `Couldn't start the microphone: ${err.message}`);
  }
});

document.getElementById("clear").addEventListener("click", () => {
  turnId++;
  stopSpeaking();
  history.length = 0;
  turnParts = [];
  userLine = null;
  turnOpen = false;
  linesEl.replaceChildren();
  showError("");
  updateView();
  if (phase === "thinking" || phase === "speaking") backToListening();
  log("new conversation");
});

document.getElementById("copy").addEventListener("click", async (e) => {
  const text = [...linesEl.children]
    .map((p) => `${p.classList.contains("assistant") ? "Assistant" : "You"}: ${p.firstChild?.textContent ?? ""}`)
    .join("\n");
  if (!text) return;
  await navigator.clipboard.writeText(text);
  e.target.textContent = "Copied";
  setTimeout(() => (e.target.textContent = "Copy"), 1500);
});

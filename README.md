# Real voice agent

A small voice-agent proof of concept you run on your own computer.

1. **Speech to text:** [whisper.cpp](https://github.com/ggml-org/whisper.cpp) with the `ggml-small-q5_1` model runs locally on an NVIDIA GPU. It handles English and Hinglish, writing Hinglish in English letters.
2. **Text to text:** OpenAI `gpt-4o-mini`, streamed. The reply is split into sentences as it arrives, ready for text-to-speech.
3. **Text to speech:** not built yet. The `speak()` hook in `public/script.js` gets each finished sentence.

## Setup (Windows)

The model and whisper.cpp programs are too large for git, so download them once:

1. **whisper.cpp server.** Download `whisper-bin-win-cuda-12.4.0-x64.zip` from the [whisper.cpp releases](https://github.com/ggml-org/whisper.cpp/releases) and unzip it into `whisper-gpu/`, so that `whisper-gpu/Release/whisper-server.exe` exists. You need an NVIDIA GPU with a recent driver.
   - No NVIDIA GPU? Download `whisper-bin-x64.zip` into `whisper/` instead, and change `whisper-gpu` to `whisper` in `start.bat`. This runs on the processor and is slower.
2. **Model.** Download [`ggml-small-q5_1.bin`](https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin) (190 MB) into `models/`.

## Run

1. Double-click `start.bat`.
2. Open http://localhost:8080 in Chrome or Edge.
3. Paste your OpenAI API key into the box at the top of the page, press the microphone and talk.

## About the API key

There is no backend: the page calls OpenAI directly from the browser. The key is saved only in your browser's local storage and never in this repository. That is fine for testing on your own machine, but **don't host this page publicly**, because anyone using it could read the key. Add a small backend first.

## Project layout

```
public/       the page: index.html, style.css, script.js
start.bat     starts whisper-server and serves the page on port 8080
models/       Whisper model (not in git)
whisper-gpu/  whisper.cpp NVIDIA build (not in git)
```

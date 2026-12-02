@echo off
rem Starts whisper.cpp's server on the NVIDIA GPU with the small q5_1 model and serves the page.
rem Then open http://localhost:8080 in Chrome or Edge.
rem To run on the processor instead, change "whisper-gpu" to "whisper" below.
cd /d "%~dp0"
whisper-gpu\Release\whisper-server.exe ^
  -m models\ggml-small-q5_1.bin ^
  --public public ^
  --host 127.0.0.1 --port 8080 ^
  -t 4 ^
  -l en ^
  -sns

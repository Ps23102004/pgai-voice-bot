"""Persistent local STT server (mlx-whisper). Run in the mlxwhisper venv:
    ~/.local/venvs/mlxwhisper/bin/python3 pipeline/stt_server.py
Keeps the Whisper model warm in memory -- do NOT spawn this per-utterance,
that reintroduces the ~9s cold-start overhead this architecture exists to avoid.
"""
import io
import time

import mlx_whisper
import numpy as np
import uvicorn
from fastapi import FastAPI, Request

MODEL = "mlx-community/whisper-turbo"  # speed over max accuracy -- real-time turn-taking
app = FastAPI()

_warm = False


@app.on_event("startup")
def warm_model():
    global _warm
    # one throwaway transcription to force weight load + first-call JIT cost now, not on turn 1
    silence = np.zeros(16000, dtype=np.float32)
    mlx_whisper.transcribe(silence, path_or_hf_repo=MODEL)
    _warm = True
    print(f"[stt_server] warm, model={MODEL}")


@app.post("/transcribe")
async def transcribe(request: Request):
    body = await request.body()  # raw PCM16 mono @16kHz
    t0 = time.time()
    audio = np.frombuffer(body, dtype=np.int16).astype(np.float32) / 32768.0
    result = mlx_whisper.transcribe(audio, path_or_hf_repo=MODEL, language="en", fp16=True)
    text = result.get("text", "").strip()
    return {"text": text, "latency_ms": round((time.time() - t0) * 1000)}


@app.get("/health")
def health():
    return {"warm": _warm, "model": MODEL}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8801, log_level="warning")

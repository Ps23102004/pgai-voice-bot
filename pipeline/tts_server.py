"""Persistent local TTS server (Kokoro). Run in the kokoro venv:
    ~/.local/venvs/kokoro/bin/python3 pipeline/tts_server.py
Keeps the model warm -- same rationale as stt_server.py.
"""
import io
import time

import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import Response
from kokoro import KPipeline

VOICE = "af_heart"  # a natural US-female voice; swap freely, doesn't affect protocol
KOKORO_RATE = 24000

app = FastAPI()
pipeline: KPipeline | None = None


@app.on_event("startup")
def warm_model():
    global pipeline
    pipeline = KPipeline(lang_code="a")
    list(pipeline("Warming up.", voice=VOICE))  # force weight load now
    print("[tts_server] warm")


@app.post("/synthesize")
async def synthesize(request: dict):
    text = request["text"]
    t0 = time.time()
    chunks = []
    for _, _, audio in pipeline(text, voice=VOICE):
        chunks.append(audio)
    full = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
    pcm16 = (np.clip(full, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    latency_ms = round((time.time() - t0) * 1000)
    return Response(
        content=pcm16,
        media_type="application/octet-stream",
        headers={"X-Sample-Rate": str(KOKORO_RATE), "X-Latency-Ms": str(latency_ms)},
    )


@app.get("/health")
def health():
    return {"warm": pipeline is not None}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8802, log_level="warning")

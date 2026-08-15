"""Thin client for stt_server.py."""
import httpx

STT_URL = "http://127.0.0.1:8801/transcribe"


async def transcribe_pcm16_16k(pcm: bytes) -> str:
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.post(STT_URL, content=pcm)
        r.raise_for_status()
        return r.json()["text"]

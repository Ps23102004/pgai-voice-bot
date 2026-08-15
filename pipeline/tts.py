"""Thin client for tts_server.py."""
import httpx

TTS_URL = "http://127.0.0.1:8802/synthesize"
KOKORO_RATE = 24000


async def synthesize(text: str) -> bytes:
    """Returns raw PCM16 mono bytes at KOKORO_RATE."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        r = await client.post(TTS_URL, json={"text": text})
        r.raise_for_status()
        return r.content

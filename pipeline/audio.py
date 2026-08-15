"""Audio format glue between Twilio Media Streams (mulaw, 8kHz, base64)
and our local STT (mlx-whisper wants 16kHz PCM) / TTS (Kokoro emits 24kHz PCM)."""
import audioop
import base64
import numpy as np

TWILIO_RATE = 8000
WHISPER_RATE = 16000
KOKORO_RATE = 24000


def twilio_payload_to_pcm16(payload_b64: str) -> bytes:
    """Twilio media event 'payload' (base64 mulaw @8kHz) -> PCM16 bytes @8kHz."""
    mulaw = base64.b64decode(payload_b64)
    return audioop.ulaw2lin(mulaw, 2)


def pcm16_resample(pcm: bytes, from_rate: int, to_rate: int) -> bytes:
    if from_rate == to_rate:
        return pcm
    converted, _ = audioop.ratecv(pcm, 2, 1, from_rate, to_rate, None)
    return converted


def pcm16_to_float32(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def float32_to_pcm16(arr: np.ndarray) -> bytes:
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def pcm16_to_twilio_payload(pcm: bytes, from_rate: int) -> str:
    """PCM16 bytes @from_rate -> base64 mulaw @8kHz, ready for a Twilio media event."""
    pcm_8k = pcm16_resample(pcm, from_rate, TWILIO_RATE)
    mulaw = audioop.lin2ulaw(pcm_8k, 2)
    return base64.b64encode(mulaw).decode("ascii")


def chunk_for_twilio(payload_b64: str, chunk_ms: int = 20) -> list[str]:
    """Twilio expects media frames in ~20ms chunks (160 bytes mulaw @8kHz). Re-chunk
    a larger base64 mulaw payload into properly-sized frames to avoid buffer warnings."""
    mulaw = base64.b64decode(payload_b64)
    frame_bytes = int(TWILIO_RATE * (chunk_ms / 1000))  # mulaw is 1 byte/sample
    frames = [mulaw[i:i + frame_bytes] for i in range(0, len(mulaw), frame_bytes)]
    return [base64.b64encode(f).decode("ascii") for f in frames if f]

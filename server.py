"""Core server: triggers outbound Twilio calls, serves TwiML, and runs the
bidirectional Media Streams WebSocket loop (STT -> LLM patient-brain -> TTS).

Run: uvicorn server:app --host 0.0.0.0 --port 8000
Twilio needs PUBLIC_BASE_URL to reach this (ngrok/cloudflared tunnel in dev).
"""
import asyncio
import audioop
import base64
import json
import os
import time
from datetime import datetime, timezone

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from twilio.rest import Client
from twilio.twiml.voice_response import VoiceResponse, Connect

from pipeline import audio as A
from pipeline import stt, tts, llm

load_dotenv(override=True)  # project .env wins over any ambient shell env vars (e.g. stray OLLAMA_BASE_URL)

TWILIO_SID = os.environ["TWILIO_ACCOUNT_SID"]
TWILIO_TOKEN = os.environ["TWILIO_AUTH_TOKEN"]
TWILIO_NUMBER = os.environ["TWILIO_PHONE_NUMBER"]
PGAI_TEST_NUMBER = os.environ.get("PGAI_TEST_NUMBER", "+18054398008")
PUBLIC_BASE_URL = os.environ["PUBLIC_BASE_URL"].rstrip("/")

twilio_client = Client(TWILIO_SID, TWILIO_TOKEN)
app = FastAPI()

with open(os.path.join(os.path.dirname(__file__), "scenarios", "scenarios.json")) as f:
    SCENARIOS = {s["id"]: s for s in json.load(f)}

# Silence-based turn segmentation: end a caller-agent utterance after this
# much continuous low-energy audio, so we don't cut them off mid-sentence.
# NOT a VAD-truncation bug on our end: per-channel RMS + transcription of the
# isolated agent channel in all 11 dual-channel recordings shows the target agent
# emits NO audio at all after its ~12s opener. The "Thank you." / "You" /
# "We'll see you next time." turns in our transcripts are Whisper hallucinating
# on digital silence -- do not read them as agent speech. 1200ms is fine.
SILENCE_MS_TO_END_TURN = 1200
SILENCE_RMS_THRESHOLD = 400  # PCM16 RMS; tune against real call audio


MAX_CALL_SECONDS = 150  # safety cap -- force a wrap-up if the agent never lets the call resolve naturally


def is_hallucinated_repetition(text: str) -> bool:
    """Whisper's known failure mode on near-silence/dead-air: it loops a single
    token dozens of times. Filter these out rather than feeding garbage to the
    LLM (and rather than mistaking our own STT bug for a bug in their agent)."""
    words = text.lower().split()
    if len(words) < 8:
        return False
    most_common = max(set(words), key=words.count)
    return words.count(most_common) / len(words) > 0.4


@app.post("/outbound-call")
async def outbound_call(scenario_id: str):
    if scenario_id not in SCENARIOS:
        return {"error": f"unknown scenario_id {scenario_id}"}, 400
    call = twilio_client.calls.create(
        to=PGAI_TEST_NUMBER,
        from_=TWILIO_NUMBER,
        url=f"{PUBLIC_BASE_URL}/twiml?scenario_id={scenario_id}",
        record=True,
        recording_channels="dual",
        recording_status_callback=f"{PUBLIC_BASE_URL}/recording-callback?scenario_id={scenario_id}",
        recording_status_callback_event=["completed"],
    )
    return {"call_sid": call.sid, "scenario_id": scenario_id}


@app.post("/recording-callback")
async def recording_callback(request: Request, scenario_id: str):
    form = await request.form()
    recording_url = form.get("RecordingUrl")  # base URL, no extension
    call_sid = form.get("CallSid")
    if not recording_url:
        return {"ok": False}
    mp3_url = f"{recording_url}.mp3"
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(mp3_url, auth=(TWILIO_SID, TWILIO_TOKEN))
        resp.raise_for_status()
    out_path = os.path.join(os.path.dirname(__file__), "recordings", f"{scenario_id}_{call_sid}.mp3")
    with open(out_path, "wb") as f:
        f.write(resp.content)
    print(f"[recording_callback] saved {out_path}")
    return {"ok": True, "path": out_path}


@app.post("/twiml")
@app.get("/twiml")
async def twiml(request: Request, scenario_id: str):
    response = VoiceResponse()
    connect = Connect()
    stream = connect.stream(url=f"{PUBLIC_BASE_URL.replace('https', 'wss')}/media-stream")
    stream.parameter(name="scenario_id", value=scenario_id)
    response.append(connect)
    return Response(content=str(response), media_type="application/xml")


@app.websocket("/media-stream")
async def media_stream(ws: WebSocket):
    await ws.accept()
    stream_sid = None
    call_sid = None
    scenario = None
    history: list[dict] = []
    transcript_log: list[dict] = []
    call_start = time.time()
    should_hangup = False

    in_buf = bytearray()  # accumulated PCM16 @8kHz from caller since last silence-end
    silence_ms = 0.0

    async def speak(text: str):
        nonlocal stream_sid, should_hangup
        if text.rstrip().endswith("[END_CALL]"):
            should_hangup = True
            text = text.replace("[END_CALL]", "").strip()
        history.append({"role": "patient", "text": text})
        transcript_log.append({"t": round(time.time() - call_start, 2), "role": "patient", "text": text})
        pcm24k = await tts.synthesize(text)
        payload = A.pcm16_to_twilio_payload(pcm24k, from_rate=A.KOKORO_RATE)
        for frame in A.chunk_for_twilio(payload):
            await ws.send_json({"event": "media", "streamSid": stream_sid, "media": {"payload": frame}})
        await ws.send_json({"event": "mark", "streamSid": stream_sid, "mark": {"name": "patient_turn_done"}})

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            event = msg.get("event")

            if event == "start":
                stream_sid = msg["start"]["streamSid"]
                call_sid = msg["start"]["callSid"]
                params = msg["start"].get("customParameters", {})
                scenario = SCENARIOS[params["scenario_id"]]
                # patient speaks first -- they called in
                await speak(await llm.next_patient_turn(scenario, history))
                if should_hangup:
                    await asyncio.sleep(2.5)  # let the goodbye audio actually finish playing
                    twilio_client.calls(call_sid).update(status="completed")
                    break

            elif event == "media" and should_hangup:
                pass  # goodbye already queued -- ignore further caller audio, wait for playback+hangup below

            elif event == "media":
                chunk = A.twilio_payload_to_pcm16(msg["media"]["payload"])
                in_buf.extend(chunk)
                rms = audioop.rms(chunk, 2)
                frame_ms = 1000 * (len(chunk) / 2) / A.TWILIO_RATE
                if rms < SILENCE_RMS_THRESHOLD:
                    silence_ms += frame_ms
                else:
                    silence_ms = 0.0

                if silence_ms >= SILENCE_MS_TO_END_TURN and len(in_buf) > A.TWILIO_RATE:  # >~1s of audio buffered
                    pcm_16k = A.pcm16_resample(bytes(in_buf), A.TWILIO_RATE, A.WHISPER_RATE)
                    agent_text = await stt.transcribe_pcm16_16k(pcm_16k)
                    in_buf.clear()
                    silence_ms = 0.0
                    if agent_text and is_hallucinated_repetition(agent_text):
                        print(f"[media_stream] discarded STT hallucination ({len(agent_text)} chars, likely dead-air): {agent_text[:60]!r}...")
                    elif agent_text:
                        history.append({"role": "agent", "text": agent_text})
                        transcript_log.append({"t": round(time.time() - call_start, 2), "role": "agent", "text": agent_text})
                        if time.time() - call_start > MAX_CALL_SECONDS:
                            await speak("I need to go now, thanks for your help. Bye. [END_CALL]")
                        else:
                            await speak(await llm.next_patient_turn(scenario, history))
                        if should_hangup:
                            await asyncio.sleep(2.5)  # let the goodbye audio actually finish playing
                            twilio_client.calls(call_sid).update(status="completed")
                            break

            elif event == "stop":
                break

    except WebSocketDisconnect:
        pass
    finally:
        if scenario:
            out_path = os.path.join(
                os.path.dirname(__file__), "transcripts",
                f"{scenario['id']}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json",
            )
            with open(out_path, "w") as f:
                json.dump({"scenario_id": scenario["id"], "stream_sid": stream_sid, "turns": transcript_log}, f, indent=2)
            print(f"[media_stream] transcript saved: {out_path}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

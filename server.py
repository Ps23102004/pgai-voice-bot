"""Core server: triggers outbound Twilio calls, serves TwiML, and runs the
bidirectional Media Streams WebSocket loop (STT -> LLM patient-brain -> TTS).

Run: uvicorn server:app --host 0.0.0.0 --port 8000 --env-file .env --proxy-headers --forwarded-allow-ips='*'
Twilio needs PUBLIC_BASE_URL to reach this (ngrok/cloudflared tunnel in dev).
"""
import asyncio
import audioop
import base64
import json
import os
import re
import time
from datetime import datetime, timezone

import secrets

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from twilio.request_validator import RequestValidator
from twilio.rest import Client
from twilio.twiml.voice_response import VoiceResponse, Connect

load_dotenv(override=True)  # project .env wins over any ambient shell env vars (e.g. stray OLLAMA_BASE_URL)
# Must run BEFORE the pipeline imports: pipeline.llm reads OLLAMA_BASE_URL /
# LLM_MODEL at module import time, so a later load_dotenv would never apply.
from pipeline import audio as A  # noqa: E402
from pipeline import stt, tts, llm  # noqa: E402

TWILIO_SID = os.environ["TWILIO_ACCOUNT_SID"]
TWILIO_TOKEN = os.environ["TWILIO_AUTH_TOKEN"]
TWILIO_NUMBER = os.environ["TWILIO_PHONE_NUMBER"]
PGAI_TEST_NUMBER = os.environ.get("PGAI_TEST_NUMBER", "+18054398008")
PUBLIC_BASE_URL = os.environ["PUBLIC_BASE_URL"].rstrip("/")

twilio_client = Client(TWILIO_SID, TWILIO_TOKEN)
validator = RequestValidator(TWILIO_TOKEN)
app = FastAPI()

with open(os.path.join(os.path.dirname(__file__), "scenarios", "scenarios.json")) as f:
    SCENARIOS = {s["id"]: s for s in json.load(f)}

# /outbound-call is triggered by our own caller.py, not by Twilio -- it's the
# one endpoint a Twilio signature can't protect, so it gets a local shared
# secret instead. Anyone who can call it can place real, billed calls on this
# Twilio account, so it must not be reachable by an unauthenticated stranger
# who finds the public tunnel URL.
INTERNAL_SECRET = os.environ.get("INTERNAL_SECRET") or secrets.token_urlsafe(32)
if not os.environ.get("INTERNAL_SECRET"):
    print(f"[server] no INTERNAL_SECRET in .env -- generated one for this run: {INTERNAL_SECRET}")
    print("[server] add INTERNAL_SECRET=<value above> to .env to keep it stable across restarts")


def require_internal_secret(x_internal_secret: str | None = Header(default=None)):
    if not x_internal_secret or not secrets.compare_digest(x_internal_secret, INTERNAL_SECRET):
        raise HTTPException(status_code=403, detail="forbidden")


async def require_twilio_signature(request: Request):
    """Validate the request actually came from Twilio using their request
    signature scheme, not just "something POSTed to this URL". Without this,
    anyone who finds the tunnel URL can forge TwiML/recording callbacks."""
    signature = request.headers.get("X-Twilio-Signature", "")
    url = str(request.url)
    if request.method == "POST":
        form = await request.form()
        params = dict(form)
    else:
        params = {}
    if not validator.validate(url, params, signature):
        raise HTTPException(status_code=403, detail="invalid Twilio signature")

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
ACTIVE_CALL_SID_TTL_SECONDS = MAX_CALL_SECONDS + 120  # allow time for ringing and WebSocket setup
MAX_IN_BUF_BYTES = 15 * A.TWILIO_RATE * 2  # 15s of 8kHz PCM16 -- hold music/IVR loops must not grow this forever
MIN_IN_BUF_BYTES = A.TWILIO_RATE * 2  # 1s of 8kHz PCM16 -- minimum buffered audio before a turn can end

# Only accept streams for calls this process placed -- an attacker who reaches
# the public tunnel must not be able to hang up an unrelated Twilio call. The
# insertion time also lets the expiry callback avoid removing a newer entry.
active_call_sids: dict[str, float] = {}


def expire_active_call_sid(call_sid: str, inserted_at: float) -> None:
    if active_call_sids.get(call_sid) == inserted_at:
        active_call_sids.pop(call_sid, None)


def is_hallucinated_repetition(text: str) -> bool:
    """Whisper's known failure mode on near-silence/dead-air: it loops a single
    token dozens of times. Filter these out rather than feeding garbage to the
    LLM (and rather than mistaking our own STT bug for a bug in their agent)."""
    words = text.lower().split()
    if len(words) < 8:
        normalized = " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())
        return normalized in {
            "thank you", "thanks", "you", "bye", "goodbye",
            "well see you next time", "see you next time",
            "thanks for watching", "thank you for watching",
        }
    most_common = max(set(words), key=words.count)
    return words.count(most_common) / len(words) > 0.4


@app.post("/outbound-call", dependencies=[Depends(require_internal_secret)])
async def outbound_call(scenario_id: str):
    if scenario_id not in SCENARIOS:
        raise HTTPException(status_code=400, detail=f"unknown scenario_id {scenario_id}")
    # Blocking HTTPS call to Twilio -- off the event loop, or it stalls any
    # live call's media loop (same reason hangup() uses to_thread).
    call = await asyncio.to_thread(
        twilio_client.calls.create,
        to=PGAI_TEST_NUMBER,
        from_=TWILIO_NUMBER,
        url=f"{PUBLIC_BASE_URL}/twiml?scenario_id={scenario_id}",
        record=True,
        recording_channels="dual",
        recording_status_callback=f"{PUBLIC_BASE_URL}/recording-callback?scenario_id={scenario_id}",
        recording_status_callback_event=["completed"],
    )
    inserted_at = time.monotonic()
    active_call_sids[call.sid] = inserted_at
    asyncio.get_running_loop().call_later(
        ACTIVE_CALL_SID_TTL_SECONDS,
        expire_active_call_sid,
        call.sid,
        inserted_at,
    )
    return {"call_sid": call.sid, "scenario_id": scenario_id}


@app.post("/recording-callback")
async def recording_callback(request: Request, scenario_id: str):
    await require_twilio_signature(request)

    if scenario_id not in SCENARIOS:
        raise HTTPException(status_code=400, detail=f"unknown scenario_id {scenario_id}")

    form = await request.form()
    recording_url = form.get("RecordingUrl")  # base URL, no extension
    call_sid = form.get("CallSid")
    if not recording_url:
        return {"ok": False}

    # SSRF guard: RecordingUrl is attacker-controllable form data in principle
    # (even signature-validated, defense in depth costs nothing here) -- only
    # ever fetch from Twilio's own API host, never wherever the field points.
    parsed = httpx.URL(recording_url)
    if parsed.scheme != "https" or parsed.host != "api.twilio.com":
        raise HTTPException(status_code=400, detail="RecordingUrl outside expected host")

    # call_sid comes straight from Twilio's own form field, but validate its
    # shape before it goes into a filesystem path -- real Twilio CallSids are
    # always "CA" + 32 hex chars.
    if not call_sid or not re.fullmatch(r"CA[0-9a-fA-F]{32}", call_sid):
        raise HTTPException(status_code=400, detail="malformed CallSid")

    mp3_url = f"{recording_url}.mp3"
    rec_dir = os.path.join(os.path.dirname(__file__), "recordings")

    # Twilio does NOT re-deliver recording-status callbacks, so a transient
    # timeout/5xx (or the brief 404 right after "completed") would lose this
    # recording silently. Retry a few times; if it still fails, leave a .FAILED
    # marker holding the URL so the miss is visible and re-fetchable by hand.
    for attempt in range(3):
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(mp3_url, auth=(TWILIO_SID, TWILIO_TOKEN))
                resp.raise_for_status()
            break
        except Exception as e:
            last_error = e
            if attempt < 2:
                await asyncio.sleep(2 ** attempt)
    else:
        fail_path = os.path.join(rec_dir, f"{scenario_id}_{call_sid}.FAILED")
        with open(fail_path, "w") as f:
            f.write(f"{mp3_url}\n{last_error!r}\n")
        print(f"[recording_callback] download failed after 3 attempts ({last_error!r}) -- wrote {fail_path}")
        return {"ok": False, "path": fail_path}

    out_path = os.path.join(rec_dir, f"{scenario_id}_{call_sid}.mp3")
    with open(out_path, "wb") as f:
        f.write(resp.content)
    print(f"[recording_callback] saved {out_path}")
    return {"ok": True, "path": out_path}


@app.post("/twiml")
@app.get("/twiml")
async def twiml(request: Request, scenario_id: str):
    await require_twilio_signature(request)
    if scenario_id not in SCENARIOS:
        raise HTTPException(status_code=400, detail=f"unknown scenario_id {scenario_id}")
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
        nonlocal stream_sid, should_hangup, silence_ms
        end_call = "[END_CALL]" in text
        if end_call:
            text = text.replace("[END_CALL]", "")
        text = re.sub(r"\([^)]*\)", "", text)
        text = re.sub(r"\*[^*]*\*", "", text)
        text = text.strip()
        if not text:
            # nothing to say -- nothing can fail, so the hangup promise still holds
            should_hangup = should_hangup or end_call
            return
        try:
            pcm24k = await tts.synthesize(text)
        except Exception:
            transcript_log.append({"t": round(time.time() - call_start, 2), "role": "patient", "text": text, "failed": True})
            raise
        # only now is the goodbye actually deliverable -- setting this before
        # synthesis would disable both the media branch and the MAX_CALL_SECONDS
        # cap for a hangup that never happens.
        if end_call:
            should_hangup = True
        history.append({"role": "patient", "text": text})
        transcript_log.append({"t": round(time.time() - call_start, 2), "role": "patient", "text": text})
        payload = A.pcm16_to_twilio_payload(pcm24k, from_rate=A.KOKORO_RATE)
        for frame in A.chunk_for_twilio(payload):
            await ws.send_json({"event": "media", "streamSid": stream_sid, "media": {"payload": frame}})
        # Unique name per turn: a LATE echo of a previous turn's mark (which can
        # still be in flight after that turn's ack wait timed out) must not
        # satisfy this turn's wait -- it would end playback-waiting early, and
        # our own still-playing audio would then loop back as inbound 'media'
        # and get transcribed as a bogus agent turn.
        mark_name = f"patient_turn_done_{secrets.token_hex(4)}"
        await ws.send_json({"event": "mark", "streamSid": stream_sid, "mark": {"name": mark_name}})

        # ws.send_json above only queues frames -- Twilio echoes this mark back
        # once it has actually PLAYED them. We are the only reader of this
        # socket, so we must do our own receiving here (the outer loop is
        # blocked on this call) to wait for that echo, dropping the caller
        # audio it produces meanwhile (otherwise that's our own voice bleeding
        # into in_buf and firing a bogus new turn before we've even finished
        # talking). Timeout is audio length + slack so a dropped mark can't
        # hang the call forever.
        audio_s = len(pcm24k) / 2 / A.KOKORO_RATE
        deadline = time.monotonic() + audio_s + 5.0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print("[media_stream] mark ack timed out -- proceeding without it")
                break
            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=remaining)
            except asyncio.TimeoutError:
                print("[media_stream] mark ack timed out -- proceeding without it")
                break
            msg = json.loads(raw)
            ev = msg.get("event")
            if ev == "mark" and (msg.get("mark") or {}).get("name") == mark_name:
                break
            # else: any other mark name (e.g. a stale echo from a previous
            # turn whose ack timed out) is ignored, not matched.
            elif ev == "stop":
                should_hangup = True
                break
            # else: drop "media" (our own audio looping back) and anything else while waiting

        in_buf.clear()
        silence_ms = 0.0

    async def hangup():
        nonlocal should_hangup
        should_hangup = True
        try:
            # speak() above already waited for the goodbye's mark ack, so
            # playback is done by the time we get here -- no sleep needed.
            await asyncio.to_thread(twilio_client.calls(call_sid).update, status="completed")
        except Exception as e:
            print(f"[media_stream] hangup update failed: {e!r}")

    try:
        while True:
            # Evaluated every iteration regardless of STT/silence outcome, so a
            # stuck call (hold music holding silence_ms at 0, dead air/filtered
            # hallucinations never reaching the check below) still gets capped.
            if stream_sid and not should_hangup and time.time() - call_start > MAX_CALL_SECONDS:
                await speak("I need to go now, thanks for your help. Bye. [END_CALL]")
                await hangup()
                break

            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=1.0)
            except asyncio.TimeoutError:
                if stream_sid is None and time.time() - call_start > 30:
                    # Pre-start deadline: unauthenticated sockets that never send
                    # 'start' (dead streams, tunnel scanners) are not held forever.
                    print("[media_stream] no start event within 30s, closing connection")
                    break
                continue  # no inbound frame -- loop back around to re-check the cap above
            msg = json.loads(raw)
            event = msg.get("event")

            if event == "start":
                start = msg.get("start") or {}
                stream_sid = start.get("streamSid")
                call_sid = start.get("callSid")
                params = start.get("customParameters", {}) or {}
                scenario_id = params.get("scenario_id")
                if (
                    not stream_sid
                    or not call_sid
                    or not re.fullmatch(r"CA[0-9a-fA-F]{32}", call_sid)
                    or call_sid not in active_call_sids
                    or scenario_id not in SCENARIOS
                ):
                    print(f"[media_stream] malformed start event, closing: {msg}")
                    break
                scenario = SCENARIOS[scenario_id]
                # patient speaks first -- they called in
                try:
                    await speak(await llm.next_patient_turn(scenario, history))
                except Exception as e:
                    print(f"[media_stream] initial patient turn failed, closing: {e!r}")
                    break
                if should_hangup:
                    await hangup()
                    break

            elif event == "media" and should_hangup:
                pass  # goodbye already queued -- ignore further caller audio, wait for playback+hangup below

            elif event == "media":
                try:
                    chunk = A.twilio_payload_to_pcm16(msg["media"]["payload"])
                    in_buf.extend(chunk)
                    if len(in_buf) > MAX_IN_BUF_BYTES:
                        del in_buf[:-MAX_IN_BUF_BYTES]  # continuous loud audio (hold music/IVR) never trips silence -- cap memory
                    rms = audioop.rms(chunk, 2)
                    frame_ms = 1000 * (len(chunk) / 2) / A.TWILIO_RATE
                    if rms < SILENCE_RMS_THRESHOLD:
                        silence_ms += frame_ms
                    else:
                        silence_ms = 0.0

                    if silence_ms >= SILENCE_MS_TO_END_TURN and len(in_buf) > MIN_IN_BUF_BYTES:  # >~1s of audio buffered
                        if audioop.rms(bytes(in_buf), 2) < SILENCE_RMS_THRESHOLD:
                            in_buf.clear()
                            silence_ms = 0.0
                            continue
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
                                await hangup()
                                break
                except Exception as e:
                    print(f"[media_stream] error in media turn, dropping this turn/frame: {e!r}")
                    if should_hangup:
                        # goodbye failed mid-playback -- don't leave the call up
                        await hangup()
                        break
                    continue

            elif event == "stop":
                break

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[media_stream] unexpected error, exiting loop cleanly: {e!r}")
    finally:
        if call_sid:
            active_call_sids.pop(call_sid, None)
        if scenario:
            out_path = os.path.join(
                os.path.dirname(__file__), "transcripts",
                f"{scenario['id']}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{call_sid or stream_sid}.json",
            )
            data = json.dumps({"scenario_id": scenario["id"], "stream_sid": stream_sid, "turns": transcript_log}, indent=2)
            try:
                with open(out_path, "w") as f:
                    f.write(data)
                print(f"[media_stream] transcript saved: {out_path}")
            except OSError as e:
                # the transcript is the run's only output -- if it can't be written, at least log it
                print(f"[media_stream] transcript write failed ({e!r}), dumping:\n{data}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

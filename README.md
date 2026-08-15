# Pretty Good AI voice-bot challenge submission

Automated voice bot that calls Pretty Good AI's test line, roleplays patients across 11 scenarios, records/transcribes each call, and reports bugs found in their phone agent. Runs almost entirely on local models — see [ARCHITECTURE.md](./ARCHITECTURE.md) for why and how.

## Results

- **24 test calls across two rounds** (11 initial + 13 re-test, after fixing a bug in our own harness — see the correction note in [BUG_REPORT.md](./BUG_REPORT.md)) (see `transcripts/` and `recordings/`)
- **[BUG_REPORT.md](./BUG_REPORT.md)** — headline finding: after identity verification succeeds, the agent announces a transfer and hangs up on a dead line, reproduced twice at nearly identical elapsed time; a separate identity-verification loop blocks task completion in several other scenarios

## Setup

Requirements: Python 3.11+, [Ollama](https://ollama.com) with MLX support (Apple Silicon), a Twilio account, `cloudflared` or `ngrok` for a public tunnel.

```bash
# 1. Python deps
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Local model + STT/TTS venvs (only needed once)
ollama pull gemma4:e4b-mlx
python3 -m venv ~/.local/venvs/mlxwhisper && ~/.local/venvs/mlxwhisper/bin/pip install mlx-whisper fastapi uvicorn
python3 -m venv ~/.local/venvs/kokoro && ~/.local/venvs/kokoro/bin/pip install kokoro fastapi uvicorn

# 3. Configure
cp .env.example .env
# fill in TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_PHONE_NUMBER, PUBLIC_BASE_URL
```

## Run

Four processes, in order (each blocks its terminal — run in separate tabs, or background them):

```bash
~/.local/venvs/mlxwhisper/bin/python3 pipeline/stt_server.py    # STT, port 8801
~/.local/venvs/kokoro/bin/python3 pipeline/tts_server.py         # TTS, port 8802
cloudflared tunnel --url http://localhost:8000                   # public tunnel -- copy the URL into .env as PUBLIC_BASE_URL
uvicorn server:app --host 0.0.0.0 --port 8000 --env-file .env --proxy-headers --forwarded-allow-ips='*'   # main app
```

`--proxy-headers --forwarded-allow-ips='*'` is required, not optional -- the server validates that incoming webhook requests actually came from Twilio (via `X-Twilio-Signature`), which needs the real public HTTPS URL the tunnel forwarded, not the raw local `http://127.0.0.1:8000` uvicorn sees by default.

Also set `INTERNAL_SECRET` in `.env` (any long random string) -- `/outbound-call` requires it as an `X-Internal-Secret` header, since that endpoint places real, billed calls and Twilio's own signature scheme can't protect an endpoint Twilio doesn't call. `caller.py` reads it automatically from `.env`.

Then trigger calls:

```bash
python3 caller.py <scenario_id>     # one scenario, e.g. python3 caller.py new-patient-first-visit
python3 caller.py --all             # every scenario in scenarios/scenarios.json, ~3 min apart, skips ones already called
```

Scenarios are defined in `scenarios/scenarios.json`. Transcripts land in `transcripts/`, recordings in `recordings/` (downloaded automatically after each call via Twilio's recording webhook).

## Project layout

```
server.py              FastAPI app: outbound-call trigger, TwiML, Media Streams WebSocket loop
caller.py               CLI to trigger calls
pipeline/
  audio.py              mulaw/PCM conversion between Twilio (8kHz) and STT/TTS (16kHz/24kHz)
  stt.py, tts.py, llm.py Thin clients for the three model services
  stt_server.py          Persistent mlx-whisper server
  tts_server.py           Persistent Kokoro TTS server
scenarios/scenarios.json  11 test scenarios (persona, goal, stress-test notes)
transcripts/, recordings/ Call output (JSON transcripts + MP3 recordings)
BUG_REPORT.md            Findings
ARCHITECTURE.md          Design reasoning
```

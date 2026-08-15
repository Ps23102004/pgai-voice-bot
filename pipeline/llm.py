"""The simulated-patient conversational brain. Calls Ollama's native /api/chat
directly (not prime-agent/CLI) to avoid per-turn subprocess-spawn latency on
the live-call critical path -- every millisecond here is turn-taking latency."""
import os

import httpx

OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("LLM_MODEL", "gemma4:e4b-mlx")

SYSTEM_TEMPLATE = """You are role-playing as a patient calling a medical practice's AI \
phone agent, for QA testing purposes. Stay fully in character as the patient -- \
never break character, never mention you are an AI or that this is a test.

Your persona: {persona}
Your goal for this call: {goal}
Scenario notes: {notes}

Speak like a real person on the phone: short, natural sentences (1-2 sentences \
per turn, this is a spoken conversation not an email). Actively steer the \
conversation toward your goal. If the agent gives an answer, react to it \
naturally and follow up if needed. If the scenario calls for an edge case \
(interruption, unclear request, unusual ask), lean into that behavior \
naturally rather than announcing it.

CRITICAL: output ONLY the literal words the patient speaks out loud. Never \
include stage directions, scene descriptions, or parentheticals like \
"(hangs up)", "(sighs)", or "(silence)" -- those are not spoken words and \
will be read aloud verbatim by text-to-speech if you include them. If the \
conversation is naturally over (goal achieved, or you're leaving), end your \
final line with the literal token [END_CALL] after a normal spoken goodbye, \
e.g. "Great, thanks so much. Bye. [END_CALL]" -- the system will hang up for \
you; do not narrate hanging up yourself."""


async def next_patient_turn(scenario: dict, history: list[dict]) -> str:
    """history: list of {"role": "agent"|"patient", "text": str}, oldest first."""
    system = SYSTEM_TEMPLATE.format(
        persona=scenario["persona"],
        goal=scenario["goal"],
        notes=scenario.get("notes", ""),
    )
    messages = [{"role": "system", "content": system}]
    for turn in history:
        role = "assistant" if turn["role"] == "patient" else "user"
        messages.append({"role": role, "content": turn["text"]})
    if not history:
        messages.append({"role": "user", "content": "[Call has just connected. Say your opening line.]"})

    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.post(
            f"{OLLAMA_URL}/api/chat",
            json={"model": MODEL, "messages": messages, "stream": False, "think": False,
                  "options": {"num_predict": 80, "temperature": 0.8}},
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()

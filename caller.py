"""Trigger one outbound test call for a given scenario.
Usage: python caller.py <scenario_id>
       python caller.py --all   (runs every scenario in scenarios/scenarios.json, sequentially)
"""
import json
import os
import sys
import time

import httpx
from dotenv import load_dotenv

load_dotenv(override=True)

SERVER = "http://127.0.0.1:8000"
INTERNAL_SECRET = os.environ["INTERNAL_SECRET"]


def trigger(scenario_id: str):
    r = httpx.post(
        f"{SERVER}/outbound-call",
        params={"scenario_id": scenario_id},
        headers={"X-Internal-Secret": INTERNAL_SECRET},
        timeout=15.0,
    )
    r.raise_for_status()
    print(r.json())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] == "--all":
        import pathlib
        with open("scenarios/scenarios.json") as f:
            scenarios = json.load(f)
        done = {p.name.split("_202")[0] for p in pathlib.Path("transcripts").glob("*.json")}
        remaining = [s for s in scenarios if s["id"] not in done]
        print(f"{len(done)} already have a transcript, {len(remaining)} remaining")
        for s in remaining:
            print(f"--- calling scenario {s['id']} ---")
            trigger(s["id"])
            time.sleep(180)  # let one call fully finish before starting the next
    else:
        trigger(sys.argv[1])

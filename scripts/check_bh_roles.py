import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
cache_path = REPO_ROOT / "Data" / "phase2_v2_contrast_cache.jsonl"

with open(cache_path, "r", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["model"] == "claude-sonnet-5-5" and r["task"] == "king_county_subgroup" and r["seed"] == 59:
            print("="*50)
            print("ARM:", r["arm"], "Reported:", r["n_reported"])
            for i, m in enumerate(r["messages"]):
                print(f"  Msg {i}: role={m['role']}, len={len(m['content'])}")

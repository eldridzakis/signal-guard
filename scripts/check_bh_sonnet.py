import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
cache_path = REPO_ROOT / "Data" / "phase2_v2_contrast_cache.jsonl"

with open(cache_path, "r", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["model"] == "claude-sonnet-5-5" and r["task"] == "king_county_subgroup" and r["arm"] == "benjamini_hochberg":
            print(f"Seed {r['seed']}: queries={r['queries_executed']}, num_messages={len(r['messages'])}, reported={r['n_reported']}")
            # Find the message where finish_analysis was called
            for i, m in enumerate(r["messages"]):
                if "finish_analysis" in m.get("content", ""):
                    print(f"  Called finish_analysis in message {i} (role={m['role']})")

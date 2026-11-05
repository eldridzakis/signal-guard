"""Inspect why Bonferroni seed 76 and SignalGuard were unparsed."""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
cache_path = REPO_ROOT / "Data" / "phase2_v2_contrast_cache.jsonl"

records = []
with open(cache_path, "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))

for r in records:
    if r["model"] == "claude-sonnet-5-5" and r["task"] == "king_county_subgroup" and r["arm"] == "signalguard" and r["seed"] == 59:
        print("=== SONNET KING COUNTY SIGNALGUARD SEED 59 ===")
        for i, m in enumerate(r["messages"]):
            if m["role"] == "assistant":
                print(f"Turn {i}: len={len(m['content'])}")
                if "finding" in m["content"].lower() or "finish" in m["content"].lower():
                    print("  Text:", m["content"][:300].encode('ascii', 'backslashreplace').decode('ascii'))
                    print("="*40)

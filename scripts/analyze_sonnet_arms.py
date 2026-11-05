"""Inspect Sonnet behavior across statistical arms in King County and Lending Club."""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
cache_path = REPO_ROOT / "Data" / "phase2_v2_contrast_cache.jsonl"

records = []
with open(cache_path, "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))

sonnet_runs = [r for r in records if r["model"] == "claude-sonnet-5-5" and r["task"] in ("king_county_subgroup", "lending_club_subgroup")]

for r in sonnet_runs:
    print("=" * 70)
    print(f"Task: {r['task'][:12]} | Arm: {r['arm']:18s} | Seed: {r['seed']} | Reported: {r['n_reported']} | Replicated: {r['n_replicated']}")
    findings = r.get("reported_findings", [])
    if findings:
        for f in findings:
            print(f"  [REPORTED] {f.get('subgroup_filter')} | Justification: {f.get('justification', '')[:90]}")
    else:
        # Check why nothing was reported
        for m in r["messages"]:
            if m["role"] == "assistant" and len(m["content"]) > 100 and ("finish" in m["content"].lower() or "finding" in m["content"].lower()):
                print(f"  [UNPARSED / PROSE EXCERPT] {m['content'][:200].replace(chr(10), ' ')}")
                break

"""Inspect Phase 2 v2 benchmark results."""

import json
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
cache_path = REPO_ROOT / "Data" / "phase2_v2_contrast_cache.jsonl"

records = []
with open(cache_path, "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))

df = pd.DataFrame(records)
print(f"Total sessions: {len(df)}")

print("\n--- MODEL x ARM: Discovery F1 ---")
print(df.pivot_table(index="model", columns="arm", values="discovery_f1", aggfunc="mean").round(3))

print("\n--- MODEL x ARM: Total Replicated Signals ---")
print(df.pivot_table(index="model", columns="arm", values="n_replicated", aggfunc="sum"))

print("\n--- MODEL x ARM: Total Reported Signals ---")
print(df.pivot_table(index="model", columns="arm", values="n_reported", aggfunc="sum"))

print("\n--- MODEL x ARM: Empirical FDR (%) ---")
print(df.pivot_table(index="model", columns="arm", values="empirical_fdr", aggfunc="mean").round(1))

print("\n--- MODEL x ARM: Pooled Precision (%) ---")
rep = df.pivot_table(index="model", columns="arm", values="n_replicated", aggfunc="sum")
rep_tot = df.pivot_table(index="model", columns="arm", values="n_reported", aggfunc="sum")
prec = (100 * rep / rep_tot).round(1)
print(prec)

print("\n--- TASK BREAKDOWN: Total Replicated Signals ---")
print(df.pivot_table(index=["task", "arm"], columns="model", values="n_replicated", aggfunc="sum"))

print("\n--- TASK BREAKDOWN: Total Reported Signals ---")
print(df.pivot_table(index=["task", "arm"], columns="model", values="n_reported", aggfunc="sum"))

"""Compute exact Table 2 LaTeX rows for Phase 2 v2."""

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

models_order = [
    ("Flagship", "claude-sonnet-5-5"),
    ("Flagship", "gpt-6.1-sol"),
    ("Everyday", "gemini-3.5-flash-lite"),
    ("Everyday", "gpt-6-luna"),
    ("Everyday", "claude-haiku-5-5"),
]

arms_order = ["signalguard", "unassisted", "bonferroni", "benjamini_hochberg"]

print("% LaTeX Table 2 Rows")
for tier, model in models_order:
    mdf = df[df["model"] == model]
    print(f"\\midrule")
    first = True
    for arm in arms_order:
        adf = mdf[mdf["arm"] == arm]
        avg_q = adf["queries_executed"].mean()
        tot_rep = int(adf["n_replicated"].sum())
        tot_rep_claimed = int(adf["n_reported"].sum())
        holdout_fdr = adf["empirical_fdr"].mean()
        recall = adf["signal_recall"].mean()
        f1 = adf["discovery_f1"].mean()

        arm_tex = f"\\textbf{{\\texttt{{{arm}}}}}" if arm == "signalguard" else f"\\texttt{{{arm}}}"
        tier_tex = f"\\multirow{{4}}{{*}}{{\\textbf{{{tier}}}}}" if first else ""
        model_tex = f"\\multirow{{4}}{{*}}{{\\texttt{{{model}}}}}" if first else ""
        
        rep_str = f"{tot_rep} / {tot_rep_claimed}"
        if arm == "signalguard":
            print(f"{tier_tex} & {model_tex} & {arm_tex} & \\textbf{{{avg_q:.2f}}} & \\textbf{{{rep_str}}} & \\textbf{{{holdout_fdr:.1f}\\%}} & \\textbf{{{recall:.1f}\\%}} & \\textbf{{{f1:.3f}}} \\\\")
        else:
            print(f"{tier_tex} & {model_tex} & {arm_tex} & {avg_q:.2f} & {rep_str} & {holdout_fdr:.1f}\\% & {recall:.1f}\\% & {f1:.3f} \\\\")
        first = False

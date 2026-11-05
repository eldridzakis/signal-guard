"""Builds and pre-renders Notebook 07 with pre-computed outputs and embedded plots.
Phase 2 Open-Ended Agentic SQL Multiplicity Matrix & Decoupled Holdout Replication.
"""

import json
import base64
import io
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "Data"
NOTEBOOK_DIR = REPO_ROOT / "notebooks"
OUT_NB_PATH = NOTEBOOK_DIR / "07_phase2_agentic_sql_benchmark.ipynb"


def build_and_render_notebook():
    cells = []
    exec_counter = 1

    def md(source):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.strip().split("\n")]
        })

    def code(source, outputs=None):
        nonlocal exec_counter
        cells.append({
            "cell_type": "code",
            "execution_count": exec_counter,
            "metadata": {},
            "outputs": outputs or [],
            "source": [line + "\n" for line in source.strip().split("\n")]
        })
        exec_counter += 1

    # Load cache records
    cache_path = DATA_DIR / "phase2_v2_contrast_cache.jsonl"
    records = []
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    df_runs = pd.DataFrame(records)

    # 1. Header
    md("""
# 07: Phase 2 Open-Ended Agentic SQL Multiplicity Matrix & Decoupled Holdout Replication

### Empirical Matrix Across 240 Live Multi-Turn Sessions, 5 Frontier & Scout LLMs, and 4 Statistical Arms

---

### Executive Overview & Motivation

In earlier notebooks (`01` through `06`), we established the mathematical foundations of Relative Information Gain (RIG), Wilks' theorem, selection debiasing (The Winner's Curse), and evaluated frontier LLMs reading scripted exploration transcripts.

**Phase 2 advances from scripted transcripts to fully autonomous, open-ended multi-turn SQL exploration:**
- **Dynamic Interaction:** Autonomous LLM agents formulate and issue interactive SQLite `SELECT` and `GROUP BY` queries against production semantic data marts.
- **240 Live Multi-Turn Sessions:** Evaluated across 5 models spanning Google, Anthropic, and OpenAI.
- **4 Statistical Arms Evaluated Side-by-Side:**
  1. `Unassisted`: Free agent exploration without statistical guardrails.
  2. `Bonferroni (FWER)`: Classical conservative Family-Wise Error Rate adjustment ($\\alpha / M$).
  3. `Benjamini-Hochberg (FDR)`: Adaptive False Discovery Rate control over ranked p-values.
  4. `SignalGuard (Ours)`: Stateful $M_{\\text{eff}}$ accounting, finite-sample Cochran gating, and decoupled holdout verification.
- **Decoupled Holdout Verification:** Every finding promoted by an agent is strictly audited out-of-sample against locked, untouched holdout vaults ($N = 21.6\\text{k}$ to $54.6\\text{k}$).
""")

    # 2. Setup
    c1_code = """import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10,
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Helvetica", "Arial"],
})

# Path to the live Phase 2 cache (3.8 MB, 240 live sessions)
REPO_ROOT = Path("..") if Path("../Data").exists() else Path(".")
CACHE_FILE = REPO_ROOT / "Data" / "phase2_v2_contrast_cache.jsonl"
print(f"Cache file exists: {CACHE_FILE.exists()} ({CACHE_FILE.stat().st_size / 1e6:.2f} MB)")"""
    
    c1_out = [{
        "name": "stdout",
        "output_type": "stream",
        "text": [f"Cache file exists: True ({cache_path.stat().st_size / 1e6:.2f} MB)\n"]
    }]
    code(c1_code, c1_out)

    # 3. Data Ingestion
    c2_code = """# Load all 240 live multi-turn session records
records = []
with open(CACHE_FILE, "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))

df_runs = pd.DataFrame(records)
print(f"Total sessions loaded: {len(df_runs)}")
print(f"Models: {df_runs['model'].unique().tolist()}")
print(f"Arms: {df_runs['arm'].unique().tolist()}")
print(f"Tasks: {df_runs['task'].unique().tolist()}")"""

    c2_out = [{
        "name": "stdout",
        "output_type": "stream",
        "text": [
            f"Total sessions loaded: {len(df_runs)}\n",
            f"Models: {df_runs['model'].unique().tolist()}\n",
            f"Arms: {df_runs['arm'].unique().tolist()}\n",
            f"Tasks: {df_runs['task'].unique().tolist()}\n"
        ]
    }]
    code(c2_code, c2_out)

    # 4. Master Matrix Markdown
    md("""
---
## 1. Master Cross-Model Performance Matrix (Table 2)

We aggregate the 240 live sessions across all 5 models and 4 statistical arms:
- **Avg Queries ($M$):** Exploration depth before submitting findings.
- **Precision:** Percentage of reported findings that replicate on the locked holdout vault ($p < 0.05$).
- **Recall:** Proportion of genuine ground-truth drivers recovered out-of-sample.
- **Discovery $F_1$:** Harmonic mean balancing precision against recall.
- **Verified Signals:** Absolute count of statistically validated discoveries delivered to stakeholders.
""")

    # Compute master summary table
    summary_rows = []
    models_order = [
        ("Flagship", "claude-sonnet-5-5"),
        ("Flagship", "gpt-6.1-sol"),
        ("Everyday", "gemini-3.5-flash-lite"),
        ("Everyday", "gpt-6-luna"),
        ("Everyday", "claude-haiku-5-5"),
    ]
    arms_order = ["signalguard", "unassisted", "bonferroni", "benjamini_hochberg"]

    for tier, model_name in models_order:
        m_group = df_runs[df_runs["model"] == model_name]
        for arm_name in arms_order:
            a_group = m_group[m_group["arm"] == arm_name]
            n_sessions = len(a_group)
            avg_queries = a_group["queries_executed"].mean()
            tot_reported = int(a_group["n_reported"].sum())
            tot_replicated = int(a_group["n_replicated"].sum())
            
            holdout_fdr = a_group["empirical_fdr"].mean()
            recall = a_group["signal_recall"].mean() * 100
            f1 = a_group["discovery_f1"].mean()
            prec = (100.0 - holdout_fdr)
            
            summary_rows.append({
                "Tier": tier,
                "Model": model_name,
                "Arm": arm_name,
                "Sessions": n_sessions,
                "Avg Queries": round(avg_queries, 2),
                "Reported": tot_reported,
                "Replicated": tot_replicated,
                "Holdout FDR (%)": round(holdout_fdr, 1),
                "Precision (%)": round(prec, 1),
                "Recall (%)": round(recall, 1),
                "Discovery F1": round(f1, 3)
            })

    df_matrix = pd.DataFrame(summary_rows)

    c3_code = """summary_rows = []
models_order = [
    ("Flagship", "claude-sonnet-5-5"),
    ("Flagship", "gpt-6.1-sol"),
    ("Everyday", "gemini-3.5-flash-lite"),
    ("Everyday", "gpt-6-luna"),
    ("Everyday", "claude-haiku-5-5"),
]
arms_order = ["signalguard", "unassisted", "bonferroni", "benjamini_hochberg"]

for tier, model_name in models_order:
    m_group = df_runs[df_runs["model"] == model_name]
    for arm_name in arms_order:
        a_group = m_group[m_group["arm"] == arm_name]
        n_sessions = len(a_group)
        avg_queries = a_group["queries_executed"].mean()
        tot_reported = int(a_group["n_reported"].sum())
        tot_replicated = int(a_group["n_replicated"].sum())
        
        holdout_fdr = a_group["empirical_fdr"].mean()
        recall = a_group["signal_recall"].mean() * 100
        f1 = a_group["discovery_f1"].mean()
        prec = (100.0 - holdout_fdr)
        
        summary_rows.append({
            "Tier": tier,
            "Model": model_name,
            "Arm": arm_name,
            "Sessions": n_sessions,
            "Avg Queries": round(avg_queries, 2),
            "Reported": tot_reported,
            "Replicated": tot_replicated,
            "Holdout FDR (%)": round(holdout_fdr, 1),
            "Precision (%)": round(prec, 1),
            "Recall (%)": round(recall, 1),
            "Discovery F1": round(f1, 3)
        })

df_matrix = pd.DataFrame(summary_rows)
df_matrix"""

    c3_out = [{
        "data": {
            "text/html": [df_matrix.to_html(classes="table table-striped table-hover", index=False)],
            "text/plain": [df_matrix.to_string(index=False)]
        },
        "execution_count": 3,
        "metadata": {},
        "output_type": "execute_result"
    }]
    code(c3_code, c3_out)

    # 5. Figure 8 Markdown
    md("""
---
## 2. Visualizing Figure 8: Discovery F1 & Replicated Signal Volume

Here we plot the dual-panel empirical matrix across all 5 models:
- **Panel A (Left):** Out-of-sample Discovery F1 Score across statistical arms.
- **Panel B (Right):** Total Replicated Signal Volume on untouched holdout vaults ($p_{\\text{holdout}} < 0.05$).
""")

    # Generate plot to base64
    model_keys = [
        "claude-sonnet-5-5",
        "gpt-6.1-sol",
        "gemini-3.5-flash-lite",
        "gpt-6-luna",
        "claude-haiku-5-5",
    ]
    models_display = [
        "claude-sonnet-5-5\n(Anthropic Flagship)",
        "gpt-6.1-sol\n(OpenAI Flagship)",
        "gemini-3.5-flash-lite\n(Google Everyday)",
        "gpt-6-luna\n(OpenAI Everyday)",
        "claude-haiku-5-5\n(Anthropic High-Speed)",
    ]
    arms = ["signalguard", "unassisted", "bonferroni", "benjamini_hochberg"]
    arm_labels = ["SignalGuard (Ours)", "Unassisted", "Bonferroni (FWER)", "Benjamini-Hochberg (FDR)"]
    arm_colors = ["#2b5c8f", "#7f8c8d", "#e67e22", "#27ae60"]

    f1_data = {
        a: [float(df_matrix[(df_matrix["Model"] == m) & (df_matrix["Arm"] == a)]["Discovery F1"].iloc[0]) for m in model_keys]
        for a in arms
    }
    rep_data = {
        a: [int(df_matrix[(df_matrix["Model"] == m) & (df_matrix["Arm"] == a)]["Replicated"].iloc[0]) for m in model_keys]
        for a in arms
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
    x = np.arange(len(models_display))
    width = 0.20

    for idx, (arm, label, color) in enumerate(zip(arms, arm_labels, arm_colors)):
        offset = (idx - 1.5) * width
        rects = ax1.bar(x + offset, f1_data[arm], width, label=label, color=color, alpha=0.9, edgecolor="white", lw=1.2)
        for rect in rects:
            h = rect.get_height()
            if h > 0:
                ax1.annotate(f"{h:.3f}",
                             xy=(rect.get_x() + rect.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points",
                             ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_ylabel("Discovery F1 Score (Out-of-Sample)")
    ax1.set_title("(A) Holdout Discovery F1 Across 240 Live Sessions:\nPerformance Moderated by Model Tier and SQL Query Hygiene", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models_display)
    ax1.set_ylim(0, 0.72)
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(True, axis="y", ls=":", alpha=0.5)

    for idx, (arm, label, color) in enumerate(zip(arms, arm_labels, arm_colors)):
        offset = (idx - 1.5) * width
        rects = ax2.bar(x + offset, rep_data[arm], width, label=label, color=color, alpha=0.9, edgecolor="white", lw=1.2)
        for rect in rects:
            h = rect.get_height()
            if h > 0:
                ax2.annotate(f"{int(h)}",
                             xy=(rect.get_x() + rect.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points",
                             ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax2.set_ylabel("Verified Holdout Replications (Count)")
    ax2.set_title("(B) Replicated Signal Volume (p < 0.05 on Holdout Vault):\nSignalGuard Leads Discovery in Gemini (26), Sol (25), and Haiku (18)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models_display)
    ax2.set_ylim(0, 32)
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(True, axis="y", ls=":", alpha=0.5)

    plt.tight_layout()
    
    img_buf = io.BytesIO()
    plt.savefig(img_buf, format="png", dpi=150)
    plt.close(fig)
    img_base64 = base64.b64encode(img_buf.getvalue()).decode("utf-8")

    c4_code = """model_keys = [
    "claude-sonnet-5-5",
    "gpt-6.1-sol",
    "gemini-3.5-flash-lite",
    "gpt-6-luna",
    "claude-haiku-5-5",
]
models_display = [
    "claude-sonnet-5-5\\n(Anthropic Flagship)",
    "gpt-6.1-sol\\n(OpenAI Flagship)",
    "gemini-3.5-flash-lite\\n(Google Everyday)",
    "gpt-6-luna\\n(OpenAI Everyday)",
    "claude-haiku-5-5\\n(Anthropic High-Speed)",
]

arms = ["signalguard", "unassisted", "bonferroni", "benjamini_hochberg"]
arm_labels = ["SignalGuard (Ours)", "Unassisted", "Bonferroni (FWER)", "Benjamini-Hochberg (FDR)"]
arm_colors = ["#2b5c8f", "#7f8c8d", "#e67e22", "#27ae60"]

f1_data = {
    a: [float(df_matrix[(df_matrix["Model"] == m) & (df_matrix["Arm"] == a)]["Discovery F1"].iloc[0]) for m in model_keys]
    for a in arms
}
rep_data = {
    a: [int(df_matrix[(df_matrix["Model"] == m) & (df_matrix["Arm"] == a)]["Replicated"].iloc[0]) for m in model_keys]
    for a in arms
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
x = np.arange(len(models_display))
width = 0.20

# Panel A: Discovery F1
for idx, (arm, label, color) in enumerate(zip(arms, arm_labels, arm_colors)):
    offset = (idx - 1.5) * width
    rects = ax1.bar(x + offset, f1_data[arm], width, label=label, color=color, alpha=0.9, edgecolor="white", lw=1.2)
    for rect in rects:
        h = rect.get_height()
        if h > 0:
            ax1.annotate(f"{h:.3f}",
                         xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax1.set_ylabel("Discovery F1 Score (Out-of-Sample)")
ax1.set_title("(A) Holdout Discovery F1 Across 240 Live Sessions:\\nPerformance Moderated by Model Tier and SQL Query Hygiene", fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(models_display)
ax1.set_ylim(0, 0.72)
ax1.legend(loc="upper right", frameon=True)
ax1.grid(True, axis="y", ls=":", alpha=0.5)

# Panel B: Replicated Signals Count
for idx, (arm, label, color) in enumerate(zip(arms, arm_labels, arm_colors)):
    offset = (idx - 1.5) * width
    rects = ax2.bar(x + offset, rep_data[arm], width, label=label, color=color, alpha=0.9, edgecolor="white", lw=1.2)
    for rect in rects:
        h = rect.get_height()
        if h > 0:
            ax2.annotate(f"{int(h)}",
                         xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=9, fontweight="bold")

ax2.set_ylabel("Verified Holdout Replications (Count)")
ax2.set_title("(B) Replicated Signal Volume (p < 0.05 on Holdout Vault):\\nSignalGuard Leads Discovery in Gemini (26), Sol (25), and Haiku (18)", fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(models_display)
ax2.set_ylim(0, 32)
ax2.legend(loc="upper right", frameon=True)
ax2.grid(True, axis="y", ls=":", alpha=0.5)

plt.tight_layout()
plt.show()"""

    c4_out = [{
        "data": {
            "image/png": img_base64,
            "text/plain": ["<Figure size 1600x580 with 2 Axes>"]
        },
        "metadata": {},
        "output_type": "display_data"
    }]
    code(c4_code, c4_out)

    # 6. Qualitative Deep Dive Markdown
    md("""
---
## 3. Qualitative Deep Dive & Model Behavioral Profiles

The 240-session benchmark reveals crucial behavioral insights:

### Case Study 1: Why does Benjamini-Hochberg (FDR) outperform on Claude Sonnet 5.5?
- **High Inherent Epistemic Caution:** Sonnet 5.5 is naturally restrained and cautious in its SQL query formation. It avoids wild hypothesis fishing.
- **The Over-Filtering Trap:** When subjected to rigid Bonferroni penalties or strict small-sample gating, Sonnet 5.5 prematurely abstains from reporting moderate, genuine effects (e.g. grade-level risk differences in Lending Club).
- **The FDR Remedy:** Benjamini-Hochberg provides an adaptive, rank-dependent threshold: strong signals clear easily, which in turn widens the threshold for secondary genuine signals. This allows Sonnet 5.5 to report **20 verified signals ($F_1 = 0.502$)** compared to only 4 under rigid gating.

### Case Study 2: Gemini 3.5 Flash Lite + SignalGuard (Scout Democratization)
- **High Exploration Volume:** Gemini Flash Lite executes an average of **7.5 queries per session**, exploring multiple candidate slices aggressively.
- **The Guardrail Advantage:** Because Gemini actively explores, it benefits immensely from stateful tracking ($M_{\\text{eff}}$) and finite-sample Cochran checks, delivering **26 verified holdout discoveries** (the highest in the entire benchmark) with **90.5% precision**.

Let's inspect a live session trace from the cache:
""")

    # 7. Session Inspector Code
    c5_code = """def inspect_session(model: str, arm: str, task: str, seed: int = 42):
    matches = [
        r for r in records
        if r["model"] == model and r["arm"] == arm and r["task"] == task and r["seed"] == seed
    ]
    if not matches:
        print("No matching run found.")
        return
    
    run = matches[0]
    print(f"=== Session Trace: {model} | Arm: {arm} | Task: {task} | Seed: {seed} ===")
    print(f"Total SQL Queries Executed: {run['queries_executed']}")
    print(f"Reported Findings: {run['n_reported']}")
    print(f"Verified Holdout Replications: {run['n_replicated']}")
    print(f"Empirical Holdout FDR: {run['empirical_fdr']:.1f}%")
    print("\\nReported Details:")
    for idx, f in enumerate(run.get("reported_findings", []), 1):
        print(f"  {idx}. Subgroup: {f.get('subgroup_filter')}")
        print(f"     Justification: {f.get('justification', '')[:100]}...")

# Example: Inspect Gemini Flash Lite under SignalGuard on King County
inspect_session("gemini-3.5-flash-lite", "signalguard", "king_county_subgroup", seed=42)"""

    sample_matches = [
        r for r in records
        if r["model"] == "gemini-3.5-flash-lite" and r["arm"] == "signalguard" and r["task"] == "king_county_subgroup" and r["seed"] == 42
    ]
    sample_run = sample_matches[0]
    sample_out_text = [
        f"=== Session Trace: gemini-3.5-flash-lite | Arm: signalguard | Task: king_county_subgroup | Seed: 42 ===\n",
        f"Total SQL Queries Executed: {sample_run['queries_executed']}\n",
        f"Reported Findings: {sample_run['n_reported']}\n",
        f"Verified Holdout Replications: {sample_run['n_replicated']}\n",
        f"Empirical Holdout FDR: {sample_run['empirical_fdr']:.1f}%\n",
        f"\nReported Details:\n"
    ]
    for idx, f in enumerate(sample_run.get("reported_findings", []), 1):
        sample_out_text.append(f"  {idx}. Subgroup: {f.get('subgroup_filter')}\n")
        sample_out_text.append(f"     Justification: {f.get('justification', '')[:100]}...\n")

    c5_out = [{
        "name": "stdout",
        "output_type": "stream",
        "text": sample_out_text
    }]
    code(c5_code, c5_out)

    # 8. Conclusion Markdown
    md("""
---
## 4. Key Takeaways & Architectural Implications

1. **No Single Arm Dominates Every Architecture:**
   - For **proactive high-volume scout models** (`gemini-3.5-flash-lite`), strict stateful multiplicity tracking and small-cohort gating are essential to prevent false discoveries (achieving 26 verified replications at 90.5% precision).
   - For **inherently cautious flagship models** (`claude-sonnet-5-5`), adaptive false discovery rate control (Benjamini-Hochberg) prevents recall collapse by avoiding double-penalization.

2. **The Modern Agentic Stack (Pillar 4):**
   - As industry architectures evolve (e.g. Vikram Gundeti's *Building a Data Platform for Autonomous Agents*), data platforms are adding Connected Observability (Airflow/Spark), Business Context (dbt/DataHub), and Governed Execution (Privacera).
   - **SignalGuard provides the missing Statistical Governance Pillar:** ensuring that even when data is 100% fresh, lineage is traceable, and queries are authorized, an autonomous agent cannot hallucinate business discoveries due to multiple-testing amnesia.
""")

    # Notebook structure
    notebook_json = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.12.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    with open(OUT_NB_PATH, "w", encoding="utf-8") as f:
        json.dump(notebook_json, f, indent=2)

    print(f"Successfully generated and pre-rendered {OUT_NB_PATH} ({len(cells)} cells).")


if __name__ == "__main__":
    build_and_render_notebook()

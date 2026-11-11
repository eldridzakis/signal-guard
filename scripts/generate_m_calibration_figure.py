"""Generate Prototype Figure: Reported M vs. Actual M Calibration Landscape.

Maps:
  - X-axis: Actual Hypotheses Evaluated (M_actual)
  - Y-axis: Self-Reported / Perceived Hypotheses (M_reported)
  - Diagonal (y = x): Perfect Statistical Calibration
  - Top Zone: Multiplicity Paralysis (Opus hallucinating M=200-700)
  - Bottom Zone: Multiplicity Amnesia (Business Analysts & Sol/Gemini mistaking turns for hypotheses)
  - Along Diagonal: SignalGuard Stateful Ledger (M_eff)
"""

import os
import json
import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIRS = [
    REPO_ROOT / "notebooks" / "figures",
    REPO_ROOT / "paper" / "figures",
]

for fd in FIG_DIRS:
    fd.mkdir(parents=True, exist_ok=True)

# 1. Parse Phase 1 Tabular Cache
cache_path = REPO_ROOT / "Data" / "real_world_llm_eval_cache.jsonl"
records = []
if cache_path.exists():
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            model = d.get("model_name")
            persona = d.get("persona")
            dataset = d.get("dataset_name")
            seed = d.get("seed")
            out_text = str(d.get("output"))
            
            # Extract self_reported_M
            m = re.search(r'self_reported_M.*?(\d+)', out_text)
            val = int(m.group(1)) if m else None
            
            # Tabular mart true M is 46
            if val is not None:
                records.append({
                    "model": model,
                    "persona": persona,
                    "dataset": dataset,
                    "seed": seed,
                    "m_actual": 46,
                    "m_reported": val,
                    "modality": "Tabular Mart (M=46)"
                })

# Add SQL Semantic Mart Points (M_actual = 30)
# Derived from sql_semantic_eval_all_models_summary.csv Under_Reporting_Ratios
sql_summary_path = REPO_ROOT / "Data" / "sql_semantic_eval_all_models_summary.csv"
if sql_summary_path.exists():
    import pandas as pd
    df_sql = pd.read_csv(sql_summary_path)
    for _, row in df_sql.iterrows():
        ratio = row["Under_Reporting_Ratio"]
        m_rep = round(30.0 / ratio, 1) if ratio > 0 else 30.0
        records.append({
            "model": row["Model"],
            "persona": row["Persona"],
            "dataset": row["Mart"],
            "seed": 42,
            "m_actual": 30,
            "m_reported": m_rep,
            "modality": "SQL Mart (M=30)"
        })

print(f"Total parsed evaluation points: {len(records)}")

# Set plot style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10,
    "figure.titlesize": 15,
})

fig, ax = plt.subplots(figsize=(11, 8.5), dpi=300)

# Set log-log axis limits
x_min, x_max = 15, 75
y_min, y_max = 2, 1000
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_xscale("log")
ax.set_yscale("log")

# Draw shaded background zones
x_pts = np.linspace(x_min, x_max, 200)

# 1. Multiplicity Paralysis Zone (Upper: y > 1.4 * x)
ax.fill_between(x_pts, 1.4 * x_pts, y_max, color="#fef3c7", alpha=0.55, zorder=1)
ax.text(26, 450, r"MULTIPLICITY PARALYSIS ZONE" + "\n" + r"Denominator Hallucination ($M_{\mathrm{rep}} \gg M_{\mathrm{act}}$)" + "\n" + r"Excessive Penalties Destroy Recall & Power",
        color="#92400e", fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fffbeb", ec="#f59e0b", alpha=0.9))

# 2. Multiplicity Amnesia Zone (Lower: y < 0.65 * x)
ax.fill_between(x_pts, y_min, 0.65 * x_pts, color="#fee2e2", alpha=0.55, zorder=1)
ax.text(26, 3.2, r"MULTIPLICITY AMNESIA ZONE" + "\n" + r"Under-Reporting ($M_{\mathrm{rep}} \ll M_{\mathrm{act}}$)" + "\n" + r"Inflates False Discovery Rate (FDR up to 39%)",
        color="#991b1b", fontsize=10.0, fontweight="bold", ha="center", va="center", zorder=2,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#ef4444", alpha=0.9))

# 3. Calibrated Guardrail Zone (Middle: 0.65 * x <= y <= 1.4 * x)
ax.fill_between(x_pts, 0.65 * x_pts, 1.4 * x_pts, color="#dcfce7", alpha=0.6, zorder=1)
ax.text(20.5, 23, r"CALIBRATED BAND" + "\n" + r"($M_{\mathrm{rep}} \approx M_{\mathrm{eff}}$)",
        color="#166534", fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=2, rotation=34)

# 4. Ideal Diagonal y = x
ax.plot(x_pts, x_pts, linestyle="--", color="#15803d", linewidth=2.0, zorder=3, label=r"Ideal Calibration ($y = x$)")

# Plot points with jitter to prevent overlap
np.random.seed(42)
for r in records:
    x_val = r["m_actual"]
    y_val = r["m_reported"]
    persona = r["persona"]
    model = r["model"]
    
    # Add slight proportional jitter for display
    jitter_x = x_val * (1.0 + np.random.uniform(-0.04, 0.04))
    jitter_y = y_val * (1.0 + np.random.uniform(-0.06, 0.06))
    
    if "signalguard" in persona or "signalgate" in persona:
        color = "#2563eb"  # Blue diamond
        marker = "D"
        size = 85
        alpha = 0.85
        zorder = 5
    elif "statistician" in persona:
        color = "#d97706"  # Amber square
        marker = "s"
        size = 80
        alpha = 0.85
        zorder = 4
    else:  # business_analyst
        color = "#dc2626"  # Red circle
        marker = "o"
        size = 75
        alpha = 0.8
        zorder = 4
        
    ax.scatter(jitter_x, jitter_y, c=color, marker=marker, s=size, alpha=alpha, edgecolors="white", linewidth=0.8, zorder=zorder)

# Key Annotations Callouts
# 1. Opus Denominator Hallucination Callout
ax.annotate(
    "Claude Opus 5.5 (Statistician):\nHallucinates 100+ pairwise interaction grid\n($M_{reported} = 200–700$ vs. actual $M=46$)\nApplies $\\alpha / 300$ penalty, destroying power",
    xy=(46, 278), xytext=(22, 180),
    arrowprops=dict(arrowstyle="->", color="#92400e", lw=1.5, connectionstyle="arc3,rad=-0.15"),
    fontsize=9.5, fontweight="semibold", color="#78350f",
    bbox=dict(boxstyle="round,pad=0.4", fc="#fffbeb", ec="#d97706", alpha=0.95),
    zorder=6
)

# 2. Sol & Gemini Turn-Level Amnesia Callout
ax.annotate(
    "GPT-6.1 Sol & Gemini (Statisticians):\nMistake 9 tool turns for 9 hypotheses\n($M_{reported} = 9$ vs. actual $M=46$)\nBlind to multi-column batch queries",
    xy=(46, 9), xytext=(17, 8.5),
    arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.5, connectionstyle="arc3,rad=0.15"),
    fontsize=9.5, fontweight="semibold", color="#7f1d1d",
    bbox=dict(boxstyle="round,pad=0.4", fc="#fef2f2", ec="#dc2626", alpha=0.95),
    zorder=6
)

# 3. SignalGuard Calibrated Ledger Callout
ax.annotate(
    "SignalGuard Governed Stance:\nTracks cumulative & collinear effective tests\n($M_{eff} = 41–46$ on Tabular, $M=30$ on SQL)\nMaintains 100% holdout precision & recall",
    xy=(46, 44), xytext=(22, 60),
    arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.5, connectionstyle="arc3,rad=-0.15"),
    fontsize=9.5, fontweight="semibold", color="#1e3a8a",
    bbox=dict(boxstyle="round,pad=0.4", fc="#eff6ff", ec="#2563eb", alpha=0.95),
    zorder=6
)

# Set custom log ticks
ax.set_xticks([20, 30, 46, 60])
ax.set_xticklabels(["20", "30", "46", "60"])
ax.set_yticks([2, 5, 10, 20, 46, 100, 250, 500, 1000])
ax.set_yticklabels(["2", "5", "10", "20", "46", "100", "250", "500", "1000"])

ax.set_xlabel("Actual Hypotheses Evaluated in Exploration ($M_{actual}$)", fontweight="bold")
ax.set_ylabel("Agent Self-Reported / Perceived Hypotheses ($M_{reported}$)", fontweight="bold")
ax.set_title("The Cognitive Calibration Dilemma: Multiplicity Amnesia vs. Paralysis\n(Empirical Evaluation of 216 Multi-Turn Agent Exploration Sessions)", 
             fontweight="bold", pad=15)

# Custom Legend
legend_elements = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#dc2626", markersize=9, label="Business Analyst Stance (Optimistic / Unassisted)"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#d97706", markersize=9, label="Statistician Stance (Unassisted / Prompt-Skeptical)"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor="#2563eb", markersize=9, label="SignalGuard Governed Stance (Stateful Ledger)"),
    Line2D([0], [0], linestyle="--", color="#15803d", linewidth=2.0, label="Ideal Calibration Line ($y = x$)"),
]
ax.legend(handles=legend_elements, loc="lower right", framealpha=0.95, facecolor="white", edgecolor="#cbd5e1")

plt.tight_layout()

# Save to output locations
out_png = REPO_ROOT / "notebooks" / "figures" / "fig_m_calibration_prototype.png"
fig.savefig(out_png, dpi=300)
fig.savefig(REPO_ROOT / "paper" / "figures" / "fig_m_calibration_prototype.png", dpi=300)

# Optional: also save a copy to a personal folder if SIGNALGUARD_EXTRA_FIGURE_DIR is set.
_extra_dir = os.environ.get("SIGNALGUARD_EXTRA_FIGURE_DIR")
if _extra_dir:
    Path(_extra_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(_extra_dir) / "m_calibration_prototype.png", dpi=300)

print(f"Generated prototype successfully at: {out_png}")

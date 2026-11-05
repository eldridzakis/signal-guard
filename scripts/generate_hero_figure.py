"""Generate Hero Figure: The Dual-Pillar Discovery Engine.

Two Foundational Pillars of SignalGuard:
  (A) Pillar 1 (Stateful Tracking): The Cognitive Calibration Failure (Reported M vs. Actual M).
      - Proves unassisted LLMs cannot self-govern: Opus hallucinates M=200-700 (Paralysis),
        while Sol/Gemini/Analysts under-report M=3-9 (Amnesia). SignalGuard tracks y=x.
  (B) Pillar 2 (Analytical Mathematics): Why Knowing M is Not Enough (The Math Gap).
      - Closed-form EVT noise ceiling explodes with log(M). Naive fixed heuristics (RIG > 0.008)
        are swallowed by noise, while naive orthogonal Bonferroni over-penalizes and crushes recall.
      - SignalGuard computes the Frobenius effective rank (M_eff) and EVT boundary,
        preserving the verified discovery window.
"""

import json
import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIRS = [
    REPO_ROOT / "paper" / "figures",
    REPO_ROOT / "notebooks" / "figures",
]

for fd in FIG_DIRS:
    fd.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.labelsize": 11.5,
    "axes.titlesize": 12.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.2,
    "figure.titlesize": 14.5,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.5, 7.2), dpi=300)

# ==========================================
# PANEL (A): PILLAR 1 — STATEFUL TRACKING
# Cognitive Calibration: Reported M vs. Actual M
# ==========================================

# 1. Parse Phase 1 Tabular Cache
cache_path = REPO_ROOT / "Data" / "real_world_llm_eval_cache.jsonl"
records_a = []
if cache_path.exists():
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            model = d.get("model_name")
            persona = d.get("persona")
            dataset = d.get("dataset_name")
            seed = d.get("seed")
            out_text = str(d.get("output"))
            
            m = re.search(r'self_reported_M.*?(\d+)', out_text)
            val = int(m.group(1)) if m else None
            
            if val is not None:
                records_a.append({
                    "model": model,
                    "persona": persona,
                    "dataset": dataset,
                    "seed": seed,
                    "m_actual": 46,
                    "m_reported": val,
                })

# Add SQL Semantic Mart Points (M_actual = 30)
sql_summary_path = REPO_ROOT / "Data" / "sql_semantic_eval_all_models_summary.csv"
if sql_summary_path.exists():
    import pandas as pd
    df_sql = pd.read_csv(sql_summary_path)
    for _, row in df_sql.iterrows():
        ratio = row["Under_Reporting_Ratio"]
        m_rep = round(30.0 / ratio, 1) if ratio > 0 else 30.0
        records_a.append({
            "model": row["Model"],
            "persona": row["Persona"],
            "dataset": row["Mart"],
            "seed": 42,
            "m_actual": 30,
            "m_reported": m_rep,
        })

# Set log-log axis limits for Panel A
x_min_a, x_max_a = 15, 95
y_min_a, y_max_a = 2, 950
ax1.set_xlim(x_min_a, x_max_a)
ax1.set_ylim(y_min_a, y_max_a)
ax1.set_xscale("log")
ax1.set_yscale("log")

x_pts_a = np.linspace(x_min_a, x_max_a, 200)

# Multiplicity Paralysis Zone (Upper: y > 1.4 * x)
ax1.fill_between(x_pts_a, 1.4 * x_pts_a, y_max_a, color="#fef3c7", alpha=0.55, zorder=1)
ax1.text(16.2, 650, r"$\bf{MULTIPLICITY\ PARALYSIS\ ZONE}$" + "\n" + r"Denominator Hallucination ($M_{\mathrm{rep}} \gg M_{\mathrm{act}}$)" + "\n" + r"Excessive Penalties Destroy Recall & Power",
         color="#92400e", fontsize=8.6, ha="left", va="top", zorder=2,
         bbox=dict(boxstyle="round,pad=0.35", fc="#fffbeb", ec="#f59e0b", alpha=0.92))

# Multiplicity Amnesia Zone (Lower: y < 0.65 * x)
ax1.fill_between(x_pts_a, y_min_a, 0.65 * x_pts_a, color="#fee2e2", alpha=0.55, zorder=1)
# Placed in the lower-right Amnesia Zone (x ~ 72, y ~ 3.2), completely free of data points
ax1.text(71.0, 3.2, r"$\bf{MULTIPLICITY\ AMNESIA\ ZONE}$" + "\n" + r"Under-Reporting ($M_{\mathrm{rep}} \ll M_{\mathrm{act}}$)" + "\n" + r"Inflates Real FDR up to 39%",
         color="#991b1b", fontsize=8.5, ha="center", va="bottom", zorder=2,
         bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#ef4444", alpha=0.92))

# Calibrated Guardrail Zone (Middle: 0.65 * x <= y <= 1.4 * x)
ax1.fill_between(x_pts_a, 0.65 * x_pts_a, 1.4 * x_pts_a, color="#dcfce7", alpha=0.6, zorder=1)
# Placed to the right of the figure well above the dashed calibration line (y = x)
# Sitting comfortably in the upper green band corridor (x = 72, y = 106) with complete clearance
ax1.text(72.0, 106.0, r"$\bf{CALIBRATED\ BAND}$" + "\n" + r"($M_{\mathrm{rep}} \approx M_{\mathrm{eff}}$)",
         color="#15803d", fontsize=8.4, ha="center", va="center", zorder=6, rotation=24,
         bbox=dict(boxstyle="round,pad=0.28", fc="#f0fdf4", ec="#22c55e", alpha=1.0, lw=0.9))

# Ideal Diagonal y = x
ax1.plot(x_pts_a, x_pts_a, linestyle="--", color="#15803d", linewidth=2.0, zorder=3, label=r"Ideal Calibration ($y = x$)")

# Helper function to get marker shape by model architecture
def get_model_marker(model_name):
    m = str(model_name).lower()
    if "opus" in m:
        return "^", 68   # Triangle up
    elif "sonnet" in m:
        return "s", 52   # Square
    elif "sol" in m or "gpt" in m:
        return "o", 54   # Circle
    elif "gemini" in m or "flash" in m:
        return "v", 64   # Triangle down
    return "D", 56       # Diamond fallback

# Plot points with jitter: Color = Persona / Governance, Shape = Model Architecture
# Enhanced transparency (alpha=0.50) to clearly visualize cluster point density
np.random.seed(42)
for r in records_a:
    x_val = r["m_actual"]
    y_val = r["m_reported"]
    persona = r["persona"]
    model = r["model"]
    
    jitter_x = x_val * (1.0 + np.random.uniform(-0.045, 0.045))
    jitter_y = y_val * (1.0 + np.random.uniform(-0.07, 0.07))
    
    marker, size = get_model_marker(model)
    
    if "signalguard" in persona or "signalgate" in persona:
        color = "#2563eb"  # Royal Blue
        edgecolor = "#1d4ed8"
        alpha = 0.55
        zorder = 5
    elif "statistician" in persona:
        color = "#d97706"  # Amber
        edgecolor = "#b45309"
        alpha = 0.50
        zorder = 4
    else:  # business_analyst
        color = "#dc2626"  # Crimson Red
        edgecolor = "#b91c1c"
        alpha = 0.50
        zorder = 4
        
    ax1.scatter(jitter_x, jitter_y, c=color, marker=marker, s=size, alpha=alpha,
                edgecolors=edgecolor, linewidth=0.6, zorder=zorder)

# Key Callouts for Panel A (Carefully positioned in empty regions without overlapping data)
# 1. Claude Opus (Paralysis): Upper right open region (x > 50, y > 150)
ax1.annotate(
    "Claude Opus 5.5 (▲):\nHallucinates 100+ pairwise grid\n($M_{reported} = 200–700$ vs. actual $M=46$)\nApplies $\\alpha / 300$ penalty, destroying power",
    xy=(48, 280), xytext=(53, 300),
    arrowprops=dict(arrowstyle="->", color="#92400e", lw=1.3, connectionstyle="arc3,rad=0.12"),
    fontsize=8.3, fontweight="bold", color="#78350f",
    bbox=dict(boxstyle="round,pad=0.3", fc="#fffbeb", ec="#d97706", alpha=0.95),
    zorder=6
)

# 2. GPT & Gemini (Amnesia): Positioned in lower right Amnesia Zone pointing directly to dense M=46 cluster
# (Safely below the calibrated band which starts at y > 34 at x=53)
ax1.annotate(
    "GPT-6.1 Sol (●) & Flash-Lite (▼):\nMistake tool turns for hypothesis count\n($M_{reported} \\approx 4–9$ vs. actual $M=30–46$)\nBlind to multi-column & batch evaluations",
    xy=(48, 8.5), xytext=(53, 11.0),
    arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.3, connectionstyle="arc3,rad=0.12"),
    fontsize=8.3, fontweight="bold", color="#7f1d1d",
    bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#dc2626", alpha=0.95),
    zorder=6
)

# Fix x-ticks for Panel A with clear modality labels
ax1.set_xticks([30, 46])
ax1.set_xticklabels(["$M = 30$\n(SQL Semantic Marts)", "$M = 46$\n(Tabular Feature Marts)"], fontsize=9.2, fontweight="bold")
ax1.minorticks_off()
ax1.set_yticks([2, 5, 10, 20, 46, 100, 250, 500])
ax1.set_yticklabels(["2", "5", "10", "20", "46", "100", "250", "500"])

ax1.set_xlabel("Actual Hypotheses Evaluated ($M_{actual}$)", fontweight="bold")
ax1.set_ylabel("Agent Self-Reported Hypotheses ($M_{reported}$)", fontweight="bold")
ax1.set_title("(A) Pillar 1: Stateful Multiplicity Accounting\nCognitive Calibration: Model Architecture Dictates Counting Bias (Phase 1)", fontweight="bold")

# Comprehensive dual legend: Positioned at Upper Left in the Paralysis Zone where canvas is open
legend_elements_a = [
    # Column 1 / Group 1: Color = Governance / Persona
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#2563eb", markeredgecolor="none", markersize=7.5, label="SignalGuard Ledger"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#dc2626", markeredgecolor="none", markersize=7.5, label="Business Analyst"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#d97706", markeredgecolor="none", markersize=7.5, label="Statistician (PhD)"),
    Line2D([0], [0], linestyle="--", color="#15803d", linewidth=1.8, label="Ideal Line ($y = x$)"),
    # Column 2 / Group 2: Shape = Model Architecture
    Line2D([0], [0], marker="^", color="w", markerfacecolor="#475569", markeredgecolor="white", markersize=8.5, label="Claude Opus 5.5"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#475569", markeredgecolor="white", markersize=7.5, label="Claude Sonnet 5.5"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#475569", markeredgecolor="white", markersize=7.5, label="GPT-6.1 Sol / 4o"),
    Line2D([0], [0], marker="v", color="w", markerfacecolor="#475569", markeredgecolor="white", markersize=8.5, label="Gemini Flash-Lite"),
]
ax1.legend(handles=legend_elements_a, loc="upper left", bbox_to_anchor=(0.025, 0.76), ncol=2, columnspacing=1.0, handletextpad=0.4,
           framealpha=0.94, facecolor="white", edgecolor="#cbd5e1", fontsize=7.8)
ax1.grid(True, linestyle="--", alpha=0.35)


# ==========================================
# PANEL (B): PILLAR 2 — OUT-OF-SAMPLE EMPIRICAL VERIFICATION
# Real False Discovery Rate (FDR) on Untouched Holdout Test Data
# ==========================================

# 1. Load rescored plain holdout per-run evaluation data
runs_csv_path = REPO_ROOT / "Data" / "rescored_plain_holdout_per_run.csv"
records_b = []
if runs_csv_path.exists():
    df_runs_b = pd.read_csv(runs_csv_path)
    for _, row in df_runs_b.iterrows():
        m_actual_val = 30 if str(row["Benchmark"]).lower() == "sql" else 46
        records_b.append({
            "model": row["Model"],
            "persona": row["Persona"],
            "benchmark": row["Benchmark"],
            "dataset": row["Dataset"],
            "seed": row["Seed"],
            "m_actual": m_actual_val,
            "orig_fdr": float(row["Orig_FDR (%)"]),
            "plain_fdr": float(row["Plain_FDR (%)"]),
            "recovered": float(row["Recovered"]) if pd.notnull(row["Recovered"]) else 0,
            "real_pool": float(row["Real_Pool_Size"]) if pd.notnull(row["Real_Pool_Size"]) else 1,
        })

# Configure axes to match Panel A's x-axis scale
ax2.set_xlim(x_min_a, x_max_a)
ax2.set_ylim(-2.0, 36.0)
ax2.set_xscale("log")

# Three-tier empirical risk zones
# A. Certified Discovery Zone (FDR <= 5%: Soft Green)
ax2.fill_between([x_min_a, x_max_a], -2.0, 5.0, color="#dcfce7", alpha=0.6, zorder=1)
ax2.text(20.0, 2.2, r"$\bf{CERTIFIED\ DISCOVERY\ ZONE\ (FDR \leq 5\%)}$",
         color="#166534", fontsize=8.2, fontweight="bold", ha="center", va="center", zorder=2)

# B. Moderate Spurious Drift Zone (5% < FDR <= 15%: Soft Yellow)
ax2.fill_between([x_min_a, x_max_a], 5.0, 15.0, color="#fef3c7", alpha=0.55, zorder=1)

# C. High Spurious Discovery Zone (FDR > 15%: Soft Red)
ax2.fill_between([x_min_a, x_max_a], 15.0, 36.0, color="#fee2e2", alpha=0.55, zorder=1)
ax2.text(16.2, 34.0, r"$\bf{HIGH\ SPURIOUS\ DISCOVERY\ ZONE}$" + "\n" + r"1 in 3 claimed business drivers fail on independent test data",
         color="#991b1b", fontsize=8.2, ha="left", va="top", zorder=2,
         bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#ef4444", alpha=0.92))

# Nominal FDR threshold line (alpha = 5%)
ax2.axhline(5.0, color="#15803d", linestyle="--", linewidth=1.8, label=r"Target Nominal FDR Gate ($\alpha = 5\%$)", zorder=3)

# Plot empirical points for each model run with jitter matching Panel A
# We plot textbook frequentist Plain_FDR (p_holdout < 0.05 on untouched test partition)
np.random.seed(42)
for r in records_b:
    x_val = r["m_actual"]
    fdr_val = r["plain_fdr"]
    persona = str(r["persona"])
    model = str(r["model"])
    
    jitter_x = x_val * (1.0 + np.random.uniform(-0.045, 0.045))
    jitter_y = fdr_val + np.random.uniform(-0.8, 0.8)
    if fdr_val == 0.0:
        jitter_y = np.random.uniform(-1.2, 0.8)
        
    marker, size = get_model_marker(model)
    
    if "signalguard" in persona or "signalgate" in persona:
        color = "#2563eb"  # Royal Blue
        edgecolor = "#1d4ed8"
        alpha = 0.60
        zorder = 5
    elif "statistician" in persona:
        color = "#d97706"  # Amber
        edgecolor = "#b45309"
        alpha = 0.50
        zorder = 4
    else:  # business_analyst
        color = "#dc2626"  # Crimson Red
        edgecolor = "#b91c1c"
        alpha = 0.50
        zorder = 4
        
    ax2.scatter(jitter_x, jitter_y, c=color, marker=marker, s=size, alpha=alpha,
                edgecolors=edgecolor, linewidth=0.6, zorder=zorder)

# Annotations on Panel B
# 1. Multiplicity Amnesia Failure Callout (Upper right pointing to BA failure cluster at M=46 & M=30)
ax2.annotate(
    "Multiplicity Amnesia Failure:\nUnassisted agents promote noise artifacts;\nup to 29% of claimed drivers fail on holdout",
    xy=(47, 20.0), xytext=(53, 23.5),
    arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.3, connectionstyle="arc3,rad=-0.12"),
    fontsize=8.3, fontweight="bold", color="#7f1d1d",
    bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#dc2626", alpha=0.95),
    zorder=6
)

# 2. SignalGuard Protection Callout (Lower right pointing cleanly to 0.0% baseline)
ax2.annotate(
    "SignalGuard Protection:\nMaintains 0.0% FDR across models\nwhile recovering +36% more genuine signals",
    xy=(47, 0.0), xytext=(53, 8.5),
    arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.3, connectionstyle="arc3,rad=0.12"),
    fontsize=8.3, fontweight="bold", color="#1e3a8a",
    bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#2563eb", alpha=0.95),
    zorder=6
)

# Ticks and Axis Labels
ax2.set_xticks([30, 46])
ax2.set_xticklabels(["$M = 30$\n(SQL Semantic Marts)", "$M = 46$\n(Tabular Feature Marts)"], fontsize=9.2, fontweight="bold")
ax2.minorticks_off()
ax2.set_yticks([0, 5, 10, 15, 20, 25, 30])
ax2.set_yticklabels(["0%", "5%", "10%", "15%", "20%", "25%", "30%"])

ax2.set_xlabel("Actual Hypotheses Evaluated ($M_{actual}$)", fontweight="bold")
ax2.set_ylabel("Real Out-of-Sample False Discovery Rate (%)", fontweight="bold")
ax2.set_title("(B) Pillar 2: Out-of-Sample Empirical Verification\nReal False Discovery Rate (FDR) on Untouched Holdout Test Data", fontweight="bold")

legend_elements_b = [
    Line2D([0], [0], linestyle="--", color="#15803d", linewidth=1.8, label=r"Target Nominal FDR Gate ($\alpha = 5\%$)"),
]
ax2.legend(handles=legend_elements_b, loc="lower left", bbox_to_anchor=(0.02, 0.14),
           framealpha=0.94, facecolor="white", edgecolor="#cbd5e1", fontsize=8.2)
ax2.grid(True, linestyle="--", alpha=0.35)

# Layout main panels cleanly first
plt.tight_layout()

# Inset Sub-Plot: Signal Recall (%) resolving Type II / Paralysis Error
# Positioned in the open corridor between x=16 and x=26 (before the M=30 data cluster)
# Aggregated across all 5 models (Opus, Sonnet, Sol, GPT-4o, Gemini) on Tabular Feature Marts (M=46)
ax_inset = fig.add_axes([0.548, 0.440, 0.124, 0.250])
personas_inset = ["Business\nAnalyst", "Statistician\n(Unassisted)", "SignalGuard\n(Ledger+Gate)"]
# Compute dynamic pooled recall across all models
p_keys = ["business_analyst", "statistician_unassisted", "statistician_signalguard"]
tab_runs = [r for r in records_b if r.get("benchmark") == "tabular"]
recalls = [
    (sum(r["recovered"] for r in tab_runs if r["persona"] == pk) /
     max(1, sum(r["real_pool"] for r in tab_runs if r["persona"] == pk))) * 100
    for pk in p_keys
]
colors_inset = ["#dc2626", "#d97706", "#2563eb"]
bars = ax_inset.bar(personas_inset, recalls, color=colors_inset, alpha=0.85, width=0.55, edgecolor="#1e293b", linewidth=0.7)
ax_inset.set_ylabel("Signal Recall (%)", fontsize=7.2, fontweight="bold")
ax_inset.set_title(r"$\bf{Signal\ Recall\ (True\ Signals)}$" + "\n" + r"Paralysis discards real signals", fontsize=7.3, pad=3)
ax_inset.set_ylim(0, 100)
for bar in bars:
    yval = bar.get_height()
    ax_inset.text(bar.get_x() + bar.get_width()/2.0, yval + 2, f"{yval:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
ax_inset.tick_params(axis="both", which="major", labelsize=6.6)
ax_inset.grid(axis="y", linestyle="--", alpha=0.35)

for fd in FIG_DIRS:
    out_file = fd / "fig_hero_dual_mechanism.png"
    plt.savefig(out_file, dpi=300)
    print(f"Saved: {out_file}")

print("Two-Pillar Hero Figure generated successfully.")

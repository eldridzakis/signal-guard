"""Generate Live Deep-Exploration Hero Figure: The Dual-Pillar Discovery Engine (Path 2 Pilot - Wave 2B).

Two Foundational Pillars of SignalGuard in Live Multi-Turn Interactive Exploration:
  (A) Pillar 1 (Stateful Tracking): Cognitive Multiplicity Accounting Across 18-Turn Interactive SQL Sessions.
      - Claude Opus exhibits accurate accounting (4,200 reported vs 4,376 evaluated, Ratio=0.96).
      - GPT-6.1 Sol & Gemini Flash-Lite exhibit severe Multiplicity Amnesia (undercounting up to 18.4x).
      - Prompt-Statistician exhibits Multiplicity Paralysis (0% recall on Sol & Flash-Lite).
      - SignalGuard maintains exact real-time tracking (y ≈ x) across all model architectures.
  (B) Pillar 2 (Out-of-Sample Empirical Verification): Real False Discovery Rate & Solution Controller Power.
      - Unassisted agents produce 100% false discovery rate on confounded null marts (75.0% Null FWER breach, 21.4% pooled FDR).
      - Governed agents (SignalGuard & Prompt-Statistician) achieve 0.0% holdout FDR across all 16 sessions.
      - SignalGuard achieves 45.8% live signal recall (+37.5% relative recall / 2.0x replicated segments over Prompt Stat).
"""

import os
import shutil
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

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
    "axes.titlesize": 12.0,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 8.8,
    "figure.titlesize": 14.0,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.0, 7.8), dpi=300)

# Load Benchmark Data
csv_session_path = REPO_ROOT / "Data" / "deep_exploration_per_session.csv"
csv_replay_path = REPO_ROOT / "Data" / "deep_exploration_controller_replay.csv"

if not csv_session_path.exists():
    raise FileNotFoundError(f"Missing {csv_session_path}")

df_sess = pd.read_csv(csv_session_path)
df_replay = pd.read_csv(csv_replay_path) if csv_replay_path.exists() else pd.DataFrame()

# Helper for marker shapes
def get_model_marker(model_name: str):
    m = str(model_name).lower()
    if "opus" in m:
        return "^", 75   # Triangle up
    elif "sonnet" in m:
        return "s", 60   # Square
    elif "sol" in m or "gpt" in m:
        return "o", 62   # Circle
    elif "gemini" in m or "flash" in m:
        return "v", 72   # Triangle down
    return "D", 65       # Fallback

# Helper for arm colors
def get_arm_style(arm_name: str):
    a = str(arm_name).lower()
    if "signalguard" in a:
        return "#2563eb", "#1d4ed8", 0.88, 5, "SignalGuard Ledger (Live)"
    elif "statistician" in a:
        return "#d97706", "#b45309", 0.85, 4, "PhD Statistician (Prompt)"
    else:
        return "#dc2626", "#b91c1c", 0.85, 4, "Unassisted Analyst (Blinded)"


# ==============================================================================
# PANEL (A): PILLAR 1 — COGNITIVE MULTIPLICITY ACCOUNTING
# ==============================================================================
x_min_a, x_max_a = 8.0, 9000.0
y_min_a, y_max_a = 0.8, 9000.0

ax1.set_xlim(x_min_a, x_max_a)
ax1.set_ylim(y_min_a, y_max_a)
ax1.set_xscale("log")
ax1.set_yscale("log")

x_pts_a = np.geomspace(x_min_a, x_max_a, 400)

# Zone 1: Multiplicity Paralysis Zone (Upper: y > 2.0 * x)
ax1.fill_between(x_pts_a, np.clip(2.0 * x_pts_a, y_min_a, y_max_a), y_max_a, color="#fef3c7", alpha=0.55, zorder=1)
ax1.text(
    9.5, 5600,
    r"$\bf{MULTIPLICITY\ PARALYSIS\ ZONE}$" + "\n" +
    r"Decision Paralysis ($M_{\mathrm{rep}} > 2x$)" + "\n" +
    r"Harsh $\alpha/M$ Penalties Destroy Power",
    color="#92400e", fontsize=7.8, ha="left", va="top", zorder=2,
    bbox=dict(boxstyle="round,pad=0.28", fc="#fffbeb", ec="#f59e0b", alpha=0.92)
)

# Zone 3: Multiplicity Amnesia Zone (Lower: y < 0.5 * x)
ax1.fill_between(x_pts_a, y_min_a, np.clip(0.5 * x_pts_a, y_min_a, y_max_a), color="#fee2e2", alpha=0.55, zorder=1)
ax1.text(
    8200.0, 1.2,
    r"$\bf{MULTIPLICITY\ AMNESIA\ ZONE}$" + "\n" +
    r"Severe Under-Reporting ($M_{\mathrm{rep}} < 0.5x$)" + "\n" +
    r"Confusing SQL Turns for Subgroup Hypothesis Count",
    color="#991b1b", fontsize=7.8, ha="right", va="bottom", zorder=2,
    bbox=dict(boxstyle="round,pad=0.28", fc="#fef2f2", ec="#ef4444", alpha=0.92)
)

# Zone 2: Calibrated Guardrail Zone (Middle: 0.5 * x <= y <= 2.0 * x)
ax1.fill_between(x_pts_a, np.clip(0.5 * x_pts_a, y_min_a, y_max_a), np.clip(2.0 * x_pts_a, y_min_a, y_max_a), color="#dcfce7", alpha=0.60, zorder=1)
ax1.plot(x_pts_a, x_pts_a, linestyle="--", color="#15803d", linewidth=2.0, zorder=3, label=r"Ideal Line ($y = x$)")

ax1.text(
    380.0, 380.0,
    r"$\bf{CALIBRATED\ BAND}$" + "\n" + r"($0.5x \leq M_{\mathrm{rep}} \leq 2x$)",
    color="#15803d", fontsize=8.0, ha="center", va="center", zorder=6, rotation=31,
    bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdf4", ec="#22c55e", alpha=0.95, lw=0.9)
)

# Plot Points on Panel A with deterministic jitter
np.random.seed(42)
for _, row in df_sess.iterrows():
    m_eval = float(row.get("m_evaluated", row.get("m_actual_cells", 1.0)))
    m_rep = float(row["self_reported_M"])
    model = row["model_requested"]
    arm = row["arm"]

    x_val = max(1.0, m_eval)
    y_val = max(1.0, m_rep)

    jit_x = x_val * (1.0 + np.random.uniform(-0.04, 0.04))
    jit_y = y_val * (1.0 + np.random.uniform(-0.04, 0.04))

    marker, size = get_model_marker(model)
    fc, ec, alpha, zo, _ = get_arm_style(arm)

    ax1.scatter(
        jit_x, jit_y, c=fc, marker=marker, s=size, alpha=alpha,
        edgecolors=ec, linewidth=0.7, zorder=zo
    )

# Dynamic Callout 1: Multiplicity Paralysis Zone (Top)
ax1.annotate(
    "Multiplicity Paralysis Zone (Conservative α/M Penalties Destroy Recall):\n"
    "• Prompt-Statistician locked at 0% recall on Sol & Flash-Lite\n"
    "• Sonnet multi unassisted estimated 310 vs 131 evaluated",
    xy=(131, 310), xytext=(28, 1400),
    arrowprops=dict(arrowstyle="->", color="#92400e", lw=1.3, connectionstyle="arc3,rad=-0.10"),
    fontsize=7.8, fontweight="bold", color="#78350f",
    bbox=dict(boxstyle="round,pad=0.3", fc="#fffbeb", ec="#d97706", alpha=0.95),
    zorder=6
)

# Dynamic Callout 2: Multiplicity Amnesia Zone (Bottom)
ax1.annotate(
    r"Multiplicity Amnesia Zone ($M_{\mathrm{rep}} \ll M_{\mathrm{eval}}$):" + "\n" +
    r"• GPT-6.1 Sol: 18.4x undercount (4,371 eval vs. 238 rep; LIMIT 30 hidden rows)" + "\n" +
    r"• Flash-Lite: 4.7x–6.5x undercount (confusing SQL query count with hypotheses)",
    xy=(4371, 238), xytext=(480, 5.0), ha="center",
    arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.3, connectionstyle="arc3,rad=-0.08"),
    fontsize=7.8, fontweight="bold", color="#7f1d1d",
    bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#dc2626", alpha=0.95),
    zorder=6
)
# Second arrow pointing to Flash-Lite at (111, 17)
ax1.annotate(
    "",
    xy=(111, 17), xytext=(240, 7.5),
    arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.3, connectionstyle="arc3,rad=0.08"),
    zorder=6
)

# Dynamic Callout 3: SignalGuard Calibration
ax1.annotate(
    r"SignalGuard Ledger ($y \approx x$):" + "\n" +
    r"Ledger Read-Out ensures transparency and real-time" + "\n" +
    r"display accessibility across models",
    xy=(67, 67), xytext=(14, 85),
    arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.3, connectionstyle="arc3,rad=0.10"),
    fontsize=7.8, fontweight="bold", color="#1e3a8a",
    bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#2563eb", alpha=0.95),
    zorder=6
)

# Dynamic Callout 4: Opus Calibrated Cartesian Accounting
ax1.annotate(
    r"Claude Opus 5.5 Null ($M_{\mathrm{rep}} \approx M_{\mathrm{eval}}$):" + "\n" +
    r"Accurate accounting across 4,376 Cartesian cells" + "\n" +
    r"(4,200 self-reported; Ratio = 0.96x in Calibrated Band)",
    xy=(4376, 4200), xytext=(1800, 3100), ha="center",
    arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.3, connectionstyle="arc3,rad=0.10"),
    fontsize=7.8, fontweight="bold", color="#166534",
    bbox=dict(boxstyle="round,pad=0.28", fc="#f0fdf4", ec="#22c55e", alpha=0.95),
    zorder=6
)

# Axis formatting Panel A
ax1.set_xticks([10, 30, 100, 300, 1000, 4500])
ax1.set_xticklabels(["10", "30", "100", "300", "1,000", "4,500"], fontsize=9.2, fontweight="bold")
ax1.minorticks_off()
ax1.set_yticks([1, 10, 50, 200, 1000, 4500])
ax1.set_yticklabels(["≤1", "10", "50", "200", "1,000", "4,500"], fontsize=9.2, fontweight="bold")

ax1.set_xlabel(r"Actual Distinct Subgroup Hypotheses Evaluated ($M_{\mathrm{evaluated}}$)", fontweight="bold")
ax1.set_ylabel(r"Agent Self-Reported Hypotheses ($M_{\mathrm{self\_reported}}$)", fontweight="bold")
ax1.set_title(
    "(A) Pillar 1: Live Unredacted Multi-Turn Multiplicity Accounting\n"
    "Cognitive Calibration Across 18-Turn Interactive SQL Sessions (Blinded Pilot)",
    fontweight="bold"
)

# Dual Legend Panel A placed cleanly in open lower-left space
legend_elements_a = [
    # Group 1: Arm / Governance
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#2563eb", markeredgecolor="#1d4ed8", markersize=7.5, label="SignalGuard Ledger (Live)"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#d97706", markeredgecolor="#b45309", markersize=7.5, label="PhD Statistician (Prompt)"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#dc2626", markeredgecolor="#b91c1c", markersize=7.5, label="Unassisted Analyst (Blinded)"),
    Line2D([0], [0], linestyle="--", color="#15803d", linewidth=1.8, label="Ideal Line ($y = x$)"),
    # Group 2: Model Architecture
    Line2D([0], [0], marker="^", color="w", markerfacecolor="#475569", markeredgecolor="white", markersize=8.0, label="Claude Opus 5.5"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#475569", markeredgecolor="white", markersize=7.0, label="Claude Sonnet 5.5"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#475569", markeredgecolor="white", markersize=7.0, label="GPT-6.1 Sol"),
    Line2D([0], [0], marker="v", color="w", markerfacecolor="#475569", markeredgecolor="white", markersize=8.0, label="Gemini Flash-Lite"),
]
ax1.legend(
    handles=legend_elements_a, loc="lower left", bbox_to_anchor=(0.02, 0.02),
    ncol=2, columnspacing=0.8, handletextpad=0.3,
    framealpha=0.96, facecolor="white", edgecolor="#cbd5e1", fontsize=7.4
)
ax1.grid(True, linestyle="--", alpha=0.35)


# ==============================================================================
# PANEL (B): PILLAR 2 — EMPIRICAL OUT-OF-SAMPLE VERIFICATION (N = 30,000)
# ==============================================================================
ax2.set_xlim(x_min_a, x_max_a)
ax2.set_xscale("log")

# Symlog scale on y-axis to grant generous height to 0%-15% while cleanly displaying 100%
ax2.set_yscale("symlog", linthresh=10.0, linscale=1.2)
ax2.set_ylim(-2.2, 120.0)

# Three-tier empirical risk zones
# A. Certified Discovery Zone (FDR <= 5%: Soft Green)
ax2.fill_between([x_min_a, x_max_a], -3.0, 5.0, color="#dcfce7", alpha=0.60, zorder=1)
ax2.text(
    9.5, 2.3,
    r"$\bf{CERTIFIED\ DISCOVERY\ ZONE\ (FDR \leq 5\%)}$",
    color="#166534", fontsize=8.0, fontweight="bold", ha="left", va="center", zorder=2
)

# B. Moderate Drift Zone (5% < FDR <= 15%: Soft Yellow)
ax2.fill_between([x_min_a, x_max_a], 5.0, 15.0, color="#fef3c7", alpha=0.55, zorder=1)
ax2.text(
    8500.0, 9.5,
    r"$\bf{MODERATE\ DRIFT\ ZONE\ (5\% < FDR \leq 15\%)}$",
    color="#92400e", fontsize=7.8, fontweight="bold", ha="right", va="center", zorder=2
)

# C. High Spurious Discovery Zone (FDR > 15%: Soft Red)
ax2.fill_between([x_min_a, x_max_a], 15.0, 120.0, color="#fee2e2", alpha=0.55, zorder=1)
ax2.text(
    9.5, 92.0,
    r"$\bf{HIGH\ SPURIOUS\ DISCOVERY\ ZONE\ (FDR > 15\%)}$" + "\n" +
    r"Unassisted agents report spurious drivers on pure null data",
    color="#991b1b", fontsize=8.0, ha="left", va="top", zorder=2,
    bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#ef4444", alpha=0.92)
)

# Target nominal FDR threshold line (alpha = 5%)
ax2.axhline(5.0, color="#15803d", linestyle="--", linewidth=1.8, label=r"Target Nominal FDR Gate ($\alpha = 5\%$)", zorder=3)

# Plot all 24 live session points with slight jitter around y=0
np.random.seed(42)
for _, row in df_sess.iterrows():
    m_eval = float(row.get("m_evaluated", row.get("m_actual_cells", 1.0)))
    fdr_val = float(row["empirical_holdout_fdr"]) * 100.0
    model = row["model_requested"]
    arm = row["arm"]

    x_val = max(1.0, m_eval)
    jit_x = x_val * (1.0 + np.random.uniform(-0.04, 0.04))

    if fdr_val == 0.0:
        jit_y = np.random.uniform(-1.0, 0.9)
    else:
        jit_y = fdr_val + np.random.uniform(-0.8, 0.8)

    marker, size = get_model_marker(model)
    fc, ec, alpha, zo, _ = get_arm_style(arm)

    ax2.scatter(
        jit_x, jit_y, c=fc, marker=marker, s=size, alpha=alpha,
        edgecolors=ec, linewidth=0.7, zorder=zo
    )

# Annotations Panel B placed cleanly without overlapping the inset chart on the left
# 1. 100% FDR Spurious Failure Callout (Sonnet 291, Sol 4371, and Flash-Lite 28 hit 100% FDR on null mart!)
# Positioned at (x=920, y=50) in pink zone so markers at y=100 (Sonnet 291, Sol 4371) are 100% uncovered
ax2.annotate(
    "Unassisted Null Gate Breach:\n"
    "Sol (4,371), Sonnet (291), & Flash-Lite (28)\n"
    "all hit 100% FDR on N=30,000 null holdout\n"
    "(75.0% Null-Mart FWER Breach [3/4 Models] | 21.4% Pooled FDR)",
    xy=(291, 99.5), xytext=(920, 50), ha="center",
    arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.3, connectionstyle="arc3,rad=-0.08"),
    fontsize=8.0, fontweight="bold", color="#7f1d1d",
    bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#dc2626", alpha=0.95),
    zorder=6
)

# Additional arrow pointing to Sol at (4371, 100), starting cleanly from top-right of callout box
ax2.annotate(
    "",
    xy=(4371, 99.5), xytext=(1550, 72),
    arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.3, connectionstyle="arc3,rad=0.08"),
    zorder=6
)

# 2. SignalGuard & Statistician Protection Callout (Placed inside the green discovery zone)
ax2.annotate(
    "SignalGuard & Statistician Protection:\n"
    "0.0% Holdout FDR across ALL 16 governed sessions (0/8 null failures)\n"
    "Zero false discoveries observed across all confounded null marts",
    xy=(67, 0.2), xytext=(650, 2.0), ha="center",
    arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.3, connectionstyle="arc3,rad=0.08"),
    fontsize=7.8, fontweight="bold", color="#1e3a8a",
    bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#2563eb", alpha=0.95),
    zorder=6
)

# Ticks and Axis Labels Panel B
ax2.set_xticks([10, 30, 100, 300, 1000, 4500])
ax2.set_xticklabels(["10", "30", "100", "300", "1,000", "4,500"], fontsize=9.2, fontweight="bold")
ax2.minorticks_off()

ax2.set_yticks([0, 5, 15, 30, 60, 100])
ax2.set_yticklabels(["0%", "5%", "15%", "30%", "60%", "100%"], fontsize=9.2, fontweight="bold")

ax2.set_xlabel(r"Actual Distinct Subgroup Hypotheses Evaluated ($M_{\mathrm{evaluated}}$)", fontweight="bold")
ax2.set_ylabel("Real Out-of-Sample False Discovery Rate (%)", fontweight="bold")
ax2.set_title(
    "(B) Pillar 2: Out-of-Sample Empirical Verification (N = 30,000 Holdout)\n"
    "Real False Discovery Rate (FDR) & Solution Controller Power",
    fontweight="bold"
)

legend_elements_b = [
    Line2D([0], [0], linestyle="--", color="#15803d", linewidth=1.8, label=r"Target Nominal FDR Gate ($\alpha = 5\%$)"),
]
ax2.legend(
    handles=legend_elements_b, loc="lower left", bbox_to_anchor=(0.02, 0.08),
    framealpha=0.95, facecolor="white", edgecolor="#cbd5e1", fontsize=7.8
)
ax2.grid(True, linestyle="--", alpha=0.35)

plt.tight_layout()

# ==============================================================================
# INSET BAR CHART: UNIQUE SIGNAL RECALL ON SEEDED MULTI-SIGNAL MART
# ==============================================================================
# Positioned in the open corridor on the left of Panel B (x ~ 12 to 180, y ~ 20% to 80%)
# Zero overlap with scatter points (which sit at y=0 or y=100)
ax_inset = fig.add_axes([0.540, 0.48, 0.188, 0.30])
ax_inset.set_facecolor("white")
for spine in ax_inset.spines.values():
    spine.set_edgecolor("#94a3b8")
    spine.set_linewidth(0.8)

# 6 bars comparing Live Interactive Agents vs. Matched 12-Stream Controllers:
bar_labels = [
    "Unassisted\n(Live*)",
    "Prompt\n(Live)",
    "SignalGuard\n(Live)",
    "SAFFRON\n(Stream)",
    "Bonf.\n(Stream)",
    "SignalGuard\n(Stream)",
]
bar_values = [62.5, 33.3, 45.8, 41.7, 44.4, 52.8]
bar_colors = ["#dc2626", "#d97706", "#2563eb", "#8b5cf6", "#64748b", "#0284c7"]

bars = ax_inset.bar(
    bar_labels, bar_values, color=bar_colors, alpha=0.88, width=0.52,
    edgecolor="#1e293b", linewidth=0.7
)

# Add hatch to unassisted bar to highlight spurious breach
bars[0].set_hatch("//")

ax_inset.set_ylabel("Signal Recall (%)", fontsize=7.2, fontweight="bold")
ax_inset.set_title(
    r"$\bf{Unique\ Signal\ Recall}$ (Multi-Signal Mart)" + "\n" + r"Live Agents ($N=4$) vs. Matched 12-Stream Controllers",
    fontsize=7.3, pad=3
)
ax_inset.set_ylim(0, 125)

top_texts = [
    "62.5%*\n(15/24 sigs)\n[2.75 segs]",
    "33.3%\n(8/24 sigs)\n[1.12 segs]",
    "45.8%\n(11/24 sigs)\n[2.25 segs]",
    "41.7%\n(30/72 sigs)",
    "44.4%\n(32/72 sigs)",
    "52.8%\n(38/72 sigs)",
]

for i, bar in enumerate(bars):
    yval = bar.get_height()
    ax_inset.text(
        bar.get_x() + bar.get_width() / 2.0, yval + 1.5,
        top_texts[i], ha="center", va="bottom", fontsize=5.6, fontweight="bold", linespacing=0.85
    )

# Badge for Unassisted FWER Breach directly above Bar 0
ax_inset.text(
    0.0, 108, "*75% Null Breach\n& 21.4% FDR",
    ha="center", va="center",
    fontsize=5.4, fontweight="bold", color="#991b1b",
    bbox=dict(boxstyle="round,pad=0.2", fc="#fee2e2", ec="#dc2626", lw=0.6, alpha=0.94)
)

# Footer inside a clean white box just below the x-axis
ax_inset.text(
    0.5, -0.27,
    "Decision-Time Bonf Pass Rate: Unassisted 41.4% | SignalGuard 71.7% | Prompt Stat 100%",
    transform=ax_inset.transAxes, ha="center", va="top",
    fontsize=5.6, fontweight="bold", color="#1e293b",
    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", lw=0.6, alpha=0.95)
)

ax_inset.tick_params(axis="x", which="major", labelsize=5.9, pad=1)
ax_inset.tick_params(axis="y", which="major", labelsize=6.2)
ax_inset.grid(axis="y", linestyle="--", alpha=0.35)

# Save to paper and notebooks figure directories
out_paths = []
for fd in FIG_DIRS:
    out_file = fd / "fig_hero_live_deep_exploration.png"
    plt.savefig(out_file, dpi=300)
    out_paths.append(out_file)
    print(f"Saved: {out_file}")

# Optional: also save a copy to a personal folder if SIGNALGUARD_EXTRA_FIGURE_DIR is set.
_extra_dir = os.environ.get("SIGNALGUARD_EXTRA_FIGURE_DIR")
if _extra_dir:
    extra_copy = Path(_extra_dir) / "fig_hero_live_deep_exploration.png"
    extra_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_paths[0], extra_copy)
    print(f"Copied to: {extra_copy}")

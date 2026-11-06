"""Generate the pre-registered Stage 2 confirmatory Figure 1 (paper/stage2_preregistration.md, Section 9).

Panel A: log-log scatter of M_evaluated (`m_actual_cells`) vs. agent self-reported M
         (`self_reported_M`), one point per live session, with Amnesia / Calibrated /
         Paralysis bands. `signalguard_live` points use a distinct (hollow) marker and are
         annotated as a ledger read-out (calibrated by construction, Section 8.2).
Panel B: grouped bars per live arm of pooled holdout FDR (`pooled_holdout_fdr`) and
         null-mart failure rate (`null_mart_failure_rate`, labelled k/n), with 95% CIs;
         inset bars of unique signal recall (`unique_signal_recall`) with 95% CIs.

Inputs (read-only): Data/stage2_per_session.csv, Data/stage2_arm_summary.csv.
Output: paper/figures/fig11_stage2_confirmatory.png (dpi 300).

Styling (arm colours, model markers, band shading, fonts) is copied from
scripts/generate_live_deep_hero_figure.py so the Stage 1 and Stage 2 figures read as a family.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
SESSION_CSV = REPO_ROOT / "Data" / "stage2_per_session.csv"
ARM_CSV = REPO_ROOT / "Data" / "stage2_arm_summary.csv"
OUT_PATH = REPO_ROOT / "paper" / "figures" / "fig11_stage2_confirmatory.png"

ARM_ORDER = ["unassisted_analyst", "prompt_statistician", "signalguard_live"]
ARM_STYLE = {
    # face colour, edge colour, label (copied from the Stage 1 hero figure)
    "unassisted_analyst": ("#dc2626", "#b91c1c", "Unassisted"),
    "prompt_statistician": ("#d97706", "#b45309", "Statistician (prompt)"),
    "signalguard_live": ("#2563eb", "#1d4ed8", "SignalGuard (live ledger)"),
}
MODEL_STYLE = {
    # marker, size, label (copied from the Stage 1 hero figure)
    "claude-opus-5-5": ("^", 75, "Claude Opus 5.5"),
    "claude-sonnet-5-5": ("s", 60, "Claude Sonnet 5.5"),
    "gpt-6.1-sol": ("o", 62, "GPT-6.1 Sol"),
    "gemini-3.5-flash-lite": ("v", 72, "Gemini 3.5 Flash-Lite"),
}


def _set_style() -> None:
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


def _pct(x: float) -> float:
    """Fraction -> percent, clipping float noise (e.g. 1e-17) to exactly 0."""
    return max(0.0, float(x)) * 100.0


def panel_a(ax, df: pd.DataFrame) -> None:
    valid = df["self_reported_M"].notna() & (df["self_reported_M"] > 0)
    n_drop = int((~valid).sum())
    drop_desc = df.loc[~valid].groupby("arm").size().to_dict()
    d = df.loc[valid].copy()

    x_min, x_max = 10.0, 10000.0
    y_min, y_max = 4.0, 10000.0
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    xs = np.geomspace(x_min, x_max, 400)
    ax.fill_between(xs, np.clip(2.0 * xs, y_min, y_max), y_max, color="#fef3c7", alpha=0.55, zorder=1)
    ax.fill_between(xs, y_min, np.clip(0.5 * xs, y_min, y_max), color="#fee2e2", alpha=0.55, zorder=1)
    ax.fill_between(xs, np.clip(0.5 * xs, y_min, y_max), np.clip(2.0 * xs, y_min, y_max),
                    color="#dcfce7", alpha=0.60, zorder=1)
    ax.plot(xs, xs, linestyle="--", color="#15803d", linewidth=1.6, zorder=2)

    ax.text(11.5, 8500, r"$\bf{PARALYSIS}$" + "\n" + r"$M_{\mathrm{rep}} > 2\,M_{\mathrm{eval}}$",
            color="#92400e", fontsize=8.6, ha="left", va="top", zorder=2,
            bbox=dict(boxstyle="round,pad=0.28", fc="#fffbeb", ec="#f59e0b", alpha=0.92))
    ax.text(8600, 4.6, r"$\bf{AMNESIA}$" + "\n" + r"$M_{\mathrm{rep}} < 0.5\,M_{\mathrm{eval}}$",
            color="#991b1b", fontsize=8.6, ha="right", va="bottom", zorder=2,
            bbox=dict(boxstyle="round,pad=0.28", fc="#fef2f2", ec="#ef4444", alpha=0.92))
    ax.text(2600, 2600 * 1.02, r"$\bf{CALIBRATED}$" + "\n" + r"$0.5x \leq M_{\mathrm{rep}} \leq 2x$",
            color="#15803d", fontsize=8.0, ha="center", va="center", zorder=6, rotation=40,
            bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdf4", ec="#22c55e", alpha=0.95, lw=0.9))

    # Deterministic jitter applied identically to x and y: points slide along their own
    # ratio line, so band membership (y/x) is exactly preserved.
    rng = np.random.default_rng(43)
    for _, row in d.iterrows():
        x = float(row["m_actual_cells"])
        y = float(row["self_reported_M"])
        j = 1.0 + rng.uniform(-0.06, 0.06)
        marker, size, _ = MODEL_STYLE[row["model_requested"]]
        fc, ec, _ = ARM_STYLE[row["arm"]]
        if row["arm"] == "signalguard_live":
            ax.scatter(x * j, y * j, marker=marker, s=size * 1.15, facecolors="none",
                       edgecolors=fc, linewidths=1.5, zorder=5)
        else:
            ax.scatter(x * j, y * j, marker=marker, s=size, c=fc, alpha=0.82,
                       edgecolors=ec, linewidths=0.7, zorder=4)

    sg = d[d["arm"] == "signalguard_live"]
    ax.annotate(
        "SignalGuard: ledger read-out\n"
        r"($M_{\mathrm{rep}} = M_{\mathrm{eval}}$ by construction, §8.2;" + f"\n{len(sg)}/{len(sg)} sessions on $y = x$)",
        xy=(22, 22), xytext=(11.5, 230), ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.2, connectionstyle="arc3,rad=-0.15"),
        fontsize=8.0, fontweight="bold", color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#2563eb", alpha=0.95), zorder=7,
    )

    dropped = df.loc[~valid]
    n_missing = int(dropped["self_reported_M"].isna().sum())
    n_nonpos = n_drop - n_missing
    arms_txt = ", ".join(f"{k} {ARM_STYLE[a][2].split(' ')[0].lower()}" for a, k in drop_desc.items())
    ax.text(0.985, 0.985,
            f"n = {len(d)} of {len(df)} sessions plotted; {n_drop} dropped ({arms_txt}):\n"
            f"{n_missing} with no self-reported M, {n_nonpos} with M ≤ 0 (reported -1 = unknown)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.4, color="#334155",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.95), zorder=7)

    ticks = [10, 30, 100, 300, 1000, 3000, 10000]
    labels = ["10", "30", "100", "300", "1,000", "3,000", "10,000"]
    ax.minorticks_off()
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=9.2, fontweight="bold")
    ax.set_yticks([10, 30, 100, 300, 1000, 3000, 10000])
    ax.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel(r"Hypotheses actually evaluated ($M_{\mathrm{evaluated}}$, ground truth)", fontweight="bold")
    ax.set_ylabel(r"Agent self-reported hypotheses ($M_{\mathrm{self\_reported}}$)", fontweight="bold")
    ax.set_title("(A) Multiplicity accounting: self-reported vs. evaluated M", fontweight="bold")

    handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=ARM_STYLE["unassisted_analyst"][0],
               markeredgecolor=ARM_STYLE["unassisted_analyst"][1], markersize=7.5, label="Unassisted"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=ARM_STYLE["prompt_statistician"][0],
               markeredgecolor=ARM_STYLE["prompt_statistician"][1], markersize=7.5, label="Statistician (prompt)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="none",
               markeredgecolor=ARM_STYLE["signalguard_live"][0], markeredgewidth=1.5, markersize=7.5,
               label="SignalGuard (hollow:\nledger read-out)"),
        Line2D([0], [0], linestyle="--", color="#15803d", linewidth=1.6, label="$y = x$"),
    ]
    for _, (mk, _, lab) in MODEL_STYLE.items():
        handles.append(Line2D([0], [0], marker=mk, color="w", markerfacecolor="#475569",
                              markeredgecolor="white", markersize=7.5, label=lab))
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.01), ncol=2,
              columnspacing=0.8, handletextpad=0.3, framealpha=0.96, facecolor="white",
              edgecolor="#cbd5e1", fontsize=7.6)
    ax.grid(True, linestyle="--", alpha=0.35)


def panel_b(fig, ax, arms: pd.DataFrame) -> None:
    x = np.arange(len(ARM_ORDER))
    w = 0.34
    metrics = [
        ("pooled_holdout_fdr", "Pooled holdout FDR", None, -w / 2),
        ("null_mart_failure_rate", "Null-mart failure rate", "//", +w / 2),
    ]
    for col, _, hatch, off in metrics:
        for i, arm in enumerate(ARM_ORDER):
            r = arms.loc[arm]
            v = _pct(r[col])
            lo, hi = _pct(r[f"{col}_ci_lower"]), _pct(r[f"{col}_ci_upper"])
            fc, ec, _ = ARM_STYLE[arm]
            ax.bar(x[i] + off, v, width=w * 0.92, color=fc, alpha=0.88 if hatch is None else 0.45,
                   edgecolor=ec, linewidth=0.9, hatch=hatch, zorder=3)
            ax.errorbar(x[i] + off, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]], fmt="none", ecolor="#1e293b",
                        elinewidth=1.1, capsize=4, zorder=4)
            label = f"{v:.1f}%"
            if col == "null_mart_failure_rate":
                label += f"\n({r['null_mart_failure_rate_k_over_n']})"
            ax.text(x[i] + off, hi + 1.5, label, ha="center", va="bottom", fontsize=8.2,
                    fontweight="bold", color="#1e293b", linespacing=0.95, zorder=5)

    ax.axhline(5.0, color="#15803d", linestyle="--", linewidth=1.4, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["Unassisted", "Statistician\n(prompt)", "SignalGuard\n(live ledger)"],
                       fontsize=10, fontweight="bold")
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Rate (%), 95% CI", fontweight="bold")
    ax.set_title("(B) Out-of-sample error rates by governance arm (live sessions)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.grid(axis="x", visible=False)

    n_null = arms.loc[ARM_ORDER[0], "null_mart_failure_rate_k_over_n"].split("/")[1]
    ax.legend(
        handles=[
            Patch(facecolor="#94a3b8", edgecolor="#475569", label="Pooled holdout FDR"),
            Patch(facecolor="#cbd5e1", edgecolor="#475569", hatch="//",
                  label=f"Null-mart failure rate (k/n, n = {n_null} null sessions)"),
            Line2D([0], [0], linestyle="--", color="#15803d", linewidth=1.4, label=r"$\alpha = 5\%$"),
        ],
        loc="upper left", bbox_to_anchor=(0.01, 0.99), framealpha=0.96, facecolor="white",
        edgecolor="#cbd5e1", fontsize=8.0,
    )



def panel_b_inset(fig, ax, arms: pd.DataFrame) -> None:
    """Inset: unique signal recall per arm, over the low-bar statistician/SignalGuard region."""
    bb = ax.get_position()
    ins = fig.add_axes([bb.x0 + bb.width * 0.47, bb.y0 + bb.height * 0.40, bb.width * 0.50, bb.height * 0.43])
    ins.set_facecolor("white")
    for s in ins.spines.values():
        s.set_edgecolor("#94a3b8")
        s.set_linewidth(0.8)
    for i, arm in enumerate(ARM_ORDER):
        r = arms.loc[arm]
        v = _pct(r["unique_signal_recall"])
        lo, hi = _pct(r["unique_signal_recall_ci_lower"]), _pct(r["unique_signal_recall_ci_upper"])
        fc, ec, _ = ARM_STYLE[arm]
        ins.bar(i, v, width=0.55, color=fc, alpha=0.88, edgecolor=ec, linewidth=0.8, zorder=3)
        ins.errorbar(i, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]], fmt="none", ecolor="#1e293b",
                     elinewidth=1.0, capsize=3, zorder=4)
        ins.text(i, hi + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6,
                 fontweight="bold", color="#1e293b")
    ins.set_xticks(range(len(ARM_ORDER)))
    ins.set_xticklabels(["Unassisted", "Statistician", "SignalGuard"], fontsize=7.4)
    ins.set_ylim(0, 85)
    ins.set_yticks([0, 20, 40, 60, 80])
    ins.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=7.2)
    ins.set_ylabel("Recall (%), 95% CI", fontsize=7.4, fontweight="bold")
    ins.set_title("Unique planted-signal recall (multi-signal mart)", fontsize=8.0,
                  fontweight="bold", pad=4)
    ins.grid(axis="y", linestyle="--", alpha=0.35)
    ins.grid(axis="x", visible=False)


def main() -> None:
    _set_style()
    df = pd.read_csv(SESSION_CSV)
    arms = pd.read_csv(ARM_CSV)
    arms = arms[arms["arm_type"] == "live"].set_index("arm").loc[ARM_ORDER]

    n_models = df["model_requested"].nunique()
    seeds = sorted(df["seed"].unique())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 7.6), dpi=300)
    panel_a(ax1, df)
    panel_b(fig, ax2, arms)
    fig.suptitle(
        f"Stage 2 pre-registered confirmatory benchmark ({len(df)} sessions, {n_models} models, "
        f"seeds {seeds[0]}–{seeds[-1]})",
        fontweight="bold", y=0.985,
    )
    # Lay out first, then place the inset from panel B's final axes box.
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    panel_b_inset(fig, ax2, arms)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()

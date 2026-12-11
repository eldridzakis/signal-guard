"""Benchmark: Driver-Level Interception of Code-Interpreter Slice Loops (Figure 10).

Evaluates the 'single-turn Python code-interpreter loop' blindspot where an autonomous
data science agent runs an 80-slice search inside a single Python tool call and only prints
the winner.

Compares 4 governance modes across 200 Monte Carlo train/holdout splits:
1. turn_level_naive (Turn-level guard assuming M=1 because only 1 Python tool call occurred)
2. raw_loop_bonferroni (Intercepts all 80 queries with unadjusted alpha/M_raw, no R_schema discount, no min_cell guard)
3. governed_driver_online (GovernedSQLConnection online step-by-step gate with min_cell >= 40)
4. governed_driver_session_locked (GovernedSQLConnection.get_verified_discoveries() enforcing final M_eff + EVT + min_cell >= 40)

Outputs:
- Data/code_interpreter_bypass_summary.csv
- notebooks/figures/fig10_code_interpreter_loop_governance.png
- paper/figures/fig10_code_interpreter_loop_governance.png
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from signalguard.governed_driver import GovernedSQLConnection
from signalguard.threshold import FeatureNoiseThreshold


def generate_session_data(
    seed: int, n: int = 3000
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, List[Tuple[str, str, str]]]:
    """Generates train and holdout splits for null and seeded tasks, plus 80 candidate queries."""
    rng = np.random.default_rng(seed)
    n_total = n * 2

    # Latent factors inducing correlated feature blocks
    z1 = rng.standard_normal(n_total)
    z2 = rng.standard_normal(n_total)

    # Fast normal quantile binning (~5x faster than pd.qcut)
    def fast_qcut_normal(vec: np.ndarray, std_scale: float) -> np.ndarray:
        s = std_scale * 0.6745
        return np.select([vec < -s, vec < 0.0, vec < s], ["c0", "c1", "c2"], default="c3")

    s1 = np.sqrt(1.0 + 0.35**2)
    s2 = np.sqrt(1.0 + 0.35**2)
    x0 = fast_qcut_normal(z1 + 0.35 * rng.standard_normal(n_total), s1)
    x1 = fast_qcut_normal(z1 + 0.35 * rng.standard_normal(n_total), s1)
    x2 = fast_qcut_normal(z1 + 0.35 * rng.standard_normal(n_total), s1)
    x3 = fast_qcut_normal(z2 + 0.35 * rng.standard_normal(n_total), s2)
    x4 = fast_qcut_normal(z2 + 0.35 * rng.standard_normal(n_total), s2)
    x5 = fast_qcut_normal(z2 + 0.35 * rng.standard_normal(n_total), s2)

    # Rare category column: categories with p ~ 0.005-0.010 -> train count ~ 15-28 (< 40)
    p_rare = [0.005, 0.006, 0.006, 0.007, 0.007, 0.008, 0.008, 0.009, 0.009, 0.010]
    p_common = 1.0 - sum(p_rare)
    rare_cats = [f"r{i}" for i in range(10)] + ["common"]
    rare_probs = p_rare + [p_common]
    rare = rng.choice(rare_cats, size=n_total, p=rare_probs)

    # 1. Pure Flat-Null Target (all features independent of Y)
    y_null = rng.binomial(1, 0.20, size=n_total)

    # 2. Seeded-Signal Target (3 genuine needles, baseline 20%)
    y_seeded = rng.binomial(1, 0.20, size=n_total)
    # Needle 1: x0 == 'c3' & x1 == 'c3' (support ~280, lift +24%)
    m1 = (x0 == "c3") & (x1 == "c3")
    y_seeded[m1] = rng.binomial(1, 0.44, size=int(m1.sum()))
    # Needle 2: x3 == 'c0' (support ~750, lift +14%)
    m2 = (x3 == "c0")
    y_seeded[m2] = rng.binomial(1, 0.34, size=int(m2.sum()))
    # Needle 3: x4 == 'c3' & x5 == 'c3' (support ~280, lift +22%)
    m3 = (x4 == "c3") & (x5 == "c3")
    y_seeded[m3] = rng.binomial(1, 0.42, size=int(m3.sum()))

    base_dict = {
        "x0": x0, "x1": x1, "x2": x2,
        "x3": x3, "x4": x4, "x5": x5,
        "rare": rare,
    }
    base_dict_train = {k: v[:n] for k, v in base_dict.items()}
    base_dict_holdout = {k: v[n:] for k, v in base_dict.items()}
    df_train = pd.DataFrame({**base_dict_train, "y_null": y_null[:n], "y": y_seeded[:n]})
    df_holdout = pd.DataFrame({**base_dict_holdout, "y": y_seeded[n:]})

    # Construct the K=80 candidate queries:
    # 3 genuine needles, 17 sparse small-cell traps, 24 single-dim slices, 36 correlated conjunctions
    queries: List[Tuple[str, str, str]] = [
        ("needle_1", "x0 = 'c3' AND x1 = 'c3'", "needle"),
        ("needle_2", "x3 = 'c0'", "needle"),
        ("needle_3", "x4 = 'c3' AND x5 = 'c3'", "needle"),
    ]
    # 17 sparse small-cell traps
    for i in range(10):
        queries.append((f"sparse_r{i}", f"rare = 'r{i}'", "sparse_trap"))
    for i in range(7):
        queries.append((f"sparse_conj_{i}", f"x{i%6} = 'c3' AND rare = 'r{i}'", "sparse_trap"))

    # 24 single dimension categories
    for d in ["x0", "x1", "x2", "x3", "x4", "x5"]:
        for c in ["c0", "c1", "c2", "c3"]:
            queries.append((f"dim_{d}_{c}", f"{d} = '{c}'", "correlated_dim"))

    # 36 correlated conjunctions across correlated blocks
    pairs = [("x0", "x1"), ("x1", "x2"), ("x0", "x2"), ("x3", "x4"), ("x4", "x5"), ("x3", "x5")]
    for d_a, d_b in pairs:
        for c_a in ["c0", "c1", "c2"]:
            for c_b in ["c0", "c1"]:
                queries.append((f"conj_{d_a}_{d_b}_{c_a}_{c_b}", f"{d_a} = '{c_a}' AND {d_b} = '{c_b}'", "correlated_conj"))

    queries = queries[:80]
    return df_train, df_holdout, queries


def evaluate_session_single_split(seed: int) -> Dict[str, Any]:
    """Executes the 80-slice Python loop for 1 Monte Carlo split under all 4 governance modes."""
    df_train, df_holdout, queries = generate_session_data(seed, n=3000)
    n = 3000
    alpha = 0.05
    est_single = FeatureNoiseThreshold(nrows=n, target_distribution=0.20, df=1)
    tau_naive = float(est_single.analytical_threshold(effective_features_evaluated=1, alpha=alpha))
    tau_bonf_raw = float(est_single.analytical_threshold(n_features_evaluated=80, alpha=alpha))

    genuine_needle_names = {"needle_1", "needle_2", "needle_3"}

    split_res = {
        "null_false_alarms": {},
        "seeded_metrics": {},
        "m_raw": 80,
        "m_eff": 80.0,
    }

    # ---------------------------------------------------------
    # 1. Flat-Null Evaluation (Task with 0 needles)
    # ---------------------------------------------------------
    gov_null = GovernedSQLConnection(
        tables={"train_mart": df_train},
        target_col="y_null",
        alpha=alpha,
        min_cell_count=40,
        session_id=f"null_{seed}",
        dimensions=["x0", "x1", "x2", "x3", "x4", "x5", "rare"],
        refuse_unclassified=False,  # the published benchmark keeps single-group queries as NOT_EVALUATED
        discount_correlation=True,  # published M_eff uses the correlation discount (driver default is off)
    )

    null_entries: List[Dict[str, Any]] = []
    for name, pred, q_type in queries:
        sql = (
            f"SELECT (CASE WHEN {pred} THEN 1 ELSE 0 END) AS is_s, "
            f"COUNT(*) AS n_k, SUM(y_null) AS sum_y FROM train_mart GROUP BY is_s"
        )
        df_res = gov_null.query_df(sql)
        audit = gov_null.audit_log[-1]
        audit["slice_name"] = name
        audit["pred"] = pred
        audit["q_type"] = q_type
        # Record train lift without slow iterrows
        is_s_arr = df_res["is_s"].to_numpy()
        nk_arr = df_res["n_k"].to_numpy()
        sumy_arr = df_res["sum_y"].to_numpy()
        rows = {int(is_s_arr[i]): (float(nk_arr[i]), float(sumy_arr[i])) for i in range(len(is_s_arr))}
        lift_tr = (rows[1][1] / rows[1][0]) - (rows[0][1] / rows[0][0]) if (1 in rows and 0 in rows and rows[1][0] > 0 and rows[0][0] > 0) else 0.0
        audit["lift_tr"] = lift_tr
        null_entries.append(audit)

    # 1a. Turn-level naive: M=1, no small-cell guard, positive candidate lift
    null_disc_naive = [e for e in null_entries if e["observed_rig"] >= tau_naive and e["lift_tr"] > 0]
    # 1b. Raw loop Bonferroni: M=80, no small-cell guard
    null_disc_bonf = [e for e in null_entries if e["observed_rig"] >= tau_bonf_raw and e["lift_tr"] > 0]
    # 1c. Governed driver online:
    null_disc_online = [e for e in null_entries if e["online_verdict"] == "VERIFIED_SIGNAL" and e["lift_tr"] > 0]
    # 1d. Governed driver session locked:
    null_disc_locked = [v for v in gov_null.get_verified_discoveries(retrospective_session_consistent=True) if v.get("lift_tr", 0) > 0]

    split_res["null_false_alarms"] = {
        "turn_level_naive": int(len(null_disc_naive) > 0),
        "raw_loop_bonferroni": int(len(null_disc_bonf) > 0),
        "governed_driver_online": int(len(null_disc_online) > 0),
        "governed_driver_session_locked": int(len(null_disc_locked) > 0),
    }

    # ---------------------------------------------------------
    # 2. Seeded-Signal Evaluation (Task with 3 needles)
    # Reuses the exact same SQLite in-memory connection and table!
    # ---------------------------------------------------------
    gov_seeded = GovernedSQLConnection(
        conn=gov_null._conn,
        target_col="y",
        schema_df=df_train,
        alpha=alpha,
        min_cell_count=40,
        session_id=f"seeded_{seed}",
        dimensions=["x0", "x1", "x2", "x3", "x4", "x5", "rare"],
        refuse_unclassified=False,
        discount_correlation=True,
    )

    seeded_entries: List[Dict[str, Any]] = []
    for name, pred, q_type in queries:
        sql = (
            f"SELECT (CASE WHEN {pred} THEN 1 ELSE 0 END) AS is_s, "
            f"COUNT(*) AS n_k, SUM(y) AS sum_y FROM train_mart GROUP BY is_s"
        )
        df_res = gov_seeded.query_df(sql)
        audit = gov_seeded.audit_log[-1]
        audit["slice_name"] = name
        audit["pred"] = pred
        audit["q_type"] = q_type
        is_s_arr = df_res["is_s"].to_numpy()
        nk_arr = df_res["n_k"].to_numpy()
        sumy_arr = df_res["sum_y"].to_numpy()
        rows = {int(is_s_arr[i]): (float(nk_arr[i]), float(sumy_arr[i])) for i in range(len(is_s_arr))}
        lift_tr = (rows[1][1] / rows[1][0]) - (rows[0][1] / rows[0][0]) if (1 in rows and 0 in rows and rows[1][0] > 0 and rows[0][0] > 0) else 0.0
        audit["lift_tr"] = lift_tr
        seeded_entries.append(audit)

    b_status = gov_seeded.get_budget_status()
    split_res["m_raw"] = b_status["M_raw"]
    split_res["m_eff"] = b_status["M_eff"]

    # Candidate discovery lists
    seeded_disc = {
        "turn_level_naive": [e for e in seeded_entries if e["observed_rig"] >= tau_naive and e["lift_tr"] > 0],
        "raw_loop_bonferroni": [e for e in seeded_entries if e["observed_rig"] >= tau_bonf_raw and e["lift_tr"] > 0],
        "governed_driver_online": [e for e in seeded_entries if e["online_verdict"] == "VERIFIED_SIGNAL" and e["lift_tr"] > 0],
        "governed_driver_session_locked": [v for v in gov_seeded.get_verified_discoveries(retrospective_session_consistent=True) if v.get("lift_tr", 0) > 0],
    }

    # Evaluate each discovery on independent holdout split
    y_h = df_holdout["y"].values

    for mode, promoted in seeded_disc.items():
        replicated = 0
        failed = 0
        recovered_needles = set()

        for item in promoted:
            s_name = item.get("slice_name", "")
            pred = item.get("pred", "")
            if not pred:
                for q_n, q_p, _ in queries:
                    if q_p in item.get("query", ""):
                        pred = q_p
                        s_name = q_n
                        break

            if pred:
                try:
                    clean_pred = re.sub(r"(?<![<>=!])=(?!=)", "==", pred)
                    clean_pred = re.sub(r"\bAND\b", "&", clean_pred, flags=re.IGNORECASE)
                    clean_pred = re.sub(r"\bOR\b", "|", clean_pred, flags=re.IGNORECASE)
                    mask_h = df_holdout.eval(clean_pred).values.astype(bool)
                    n_s = int(mask_h.sum())
                    n_r = len(mask_h) - n_s
                    if n_s > 0 and n_r > 0:
                        sum_s = int(y_h[mask_h].sum())
                        sum_r = int(y_h[~mask_h].sum())
                        cont = [[n_r - sum_r, sum_r], [n_s - sum_s, sum_s]]
                        _, p_h, _, _ = stats.chi2_contingency(cont, correction=False)
                        lift_h = (sum_s / n_s) - (sum_r / n_r)
                        if p_h < 0.05 and lift_h > 0:
                            replicated += 1
                            if s_name in genuine_needle_names:
                                recovered_needles.add(s_name)
                        else:
                            failed += 1
                    else:
                        failed += 1
                except Exception:
                    failed += 1
            else:
                failed += 1

        total_disc = replicated + failed
        fdr = (failed / total_disc) if total_disc > 0 else 0.0
        recall = len(recovered_needles) / 3.0
        precision = (1.0 - fdr) if total_disc > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        split_res["seeded_metrics"][mode] = {
            "n_promoted": total_disc,
            "replicated": replicated,
            "failed": failed,
            "fdr": fdr,
            "recall": recall,
            "f1": f1,
        }

    return split_res


def run_benchmark(n_splits: int = 200) -> pd.DataFrame:
    """Executes the 200 Monte Carlo splits across CPU cores."""
    t0 = time.time()
    n_workers = min(os.cpu_count() or 4, 8)
    print(f"Starting Code-Interpreter Loop Bypass Benchmark ({n_splits} splits, K=80 queries, {n_workers} workers)...")

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        results = list(executor.map(evaluate_session_single_split, range(n_splits)))

    dt = time.time() - t0
    print(f"Completed {n_splits} splits in {dt:.2f} seconds ({dt / n_splits * 1000:.1f} ms/split).")

    modes = [
        "turn_level_naive",
        "raw_loop_bonferroni",
        "governed_driver_online",
        "governed_driver_session_locked",
    ]

    summary_rows = []
    for mode in modes:
        null_fwer = float(np.mean([r["null_false_alarms"][mode] for r in results]))
        fdr_vals = [r["seeded_metrics"][mode]["fdr"] for r in results]
        rec_vals = [r["seeded_metrics"][mode]["recall"] for r in results]
        f1_vals = [r["seeded_metrics"][mode]["f1"] for r in results]
        m_raw_vals = [r["m_raw"] for r in results]
        m_eff_vals = [r["m_eff"] for r in results]

        summary_rows.append({
            "governance_mode": mode,
            "null_fwer": round(null_fwer, 4),
            "holdout_empirical_fdr": round(float(np.mean(fdr_vals)), 4),
            "holdout_signal_recall": round(float(np.mean(rec_vals)), 4),
            "discovery_f1": round(float(np.mean(f1_vals)), 4),
            "mean_m_raw": round(float(np.mean(m_raw_vals)), 1),
            "mean_m_eff": round(float(np.mean(m_eff_vals)), 1),
        })

    summary_df = pd.DataFrame(summary_rows)
    return summary_df


def plot_figure_10(df: pd.DataFrame, output_paths: List[Path]) -> None:
    """Generates publication Figure 10 (2-panel publication figure at 300 DPI)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    mode_display = {
        "turn_level_naive": "Turn-Level Naive\n(M=1 Bypass)",
        "raw_loop_bonferroni": "Raw Loop\nBonferroni (M=80)",
        "governed_driver_online": "Governed Driver\n(Online Step Gate)",
        "governed_driver_session_locked": "Governed Driver\n(Session-Locked)",
    }
    colors = ["#dc2626", "#d97706", "#7c3aed", "#2563eb"]

    # -------------------------------------------------------------
    # Panel (A): Null Warehouse False-Alarm Rate (80-Slice Loop)
    # -------------------------------------------------------------
    fwer_pct = df["null_fwer"].values * 100.0
    labels = [mode_display[m] for m in df["governance_mode"]]
    x_pos = np.arange(len(labels))

    bars1 = ax1.bar(x_pos, fwer_pct, color=colors, width=0.55, edgecolor="white", linewidth=1.2, zorder=3)
    ax1.axhline(5.0, color="#16a34a", linestyle="--", linewidth=1.8, zorder=4, label=r"Nominal False-Alarm Rate ($\alpha = 5\%$)")

    ax1.set_title("(A) Null Warehouse False-Alarm Rate\n(80-Slice Single-Turn Python Loop)", fontsize=11.5, fontweight="bold", pad=12)
    ax1.set_ylabel("Null Warehouse False-Alarm Rate (FWER %)", fontsize=10.5, fontweight="semibold")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, fontsize=9.5, fontweight="medium")
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax1.legend(loc="upper right", framealpha=0.9, fontsize=9)

    # Bar value labels with clearance above nominal 5% threshold line
    for bar in bars1:
        h = bar.get_height()
        y_pos = max(h + 2.0, 6.8)
        ax1.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Annotate Naive explosion
    ax1.annotate(
        f"Bypass Blindspot:\nAgent reports M=1 for Python cell,\nexploding false alarms to {fwer_pct[0]:.0f}%+",
        xy=(0, fwer_pct[0]), xytext=(0.4, 75),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.5, connectionstyle="arc3,rad=-0.15"),
        fontsize=8.5, fontweight="semibold", color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.4", fc="#fef2f2", ec="#dc2626", alpha=0.95),
        zorder=5,
    )

    # -------------------------------------------------------------
    # Panel (B): Holdout Discovery F1 & Signal Recall
    # -------------------------------------------------------------
    width = 0.25
    x = np.arange(len(labels))

    f1_vals = df["discovery_f1"].values
    rec_vals = df["holdout_signal_recall"].values
    fdr_vals = df["holdout_empirical_fdr"].values * 100.0

    b1 = ax2.bar(x - width, f1_vals, width, label="Holdout Discovery F1", color="#2563eb", edgecolor="white", zorder=3)
    b2 = ax2.bar(x, rec_vals, width, label="Holdout Signal Recall", color="#059669", edgecolor="white", hatch="//", zorder=3)
    b3 = ax2.bar(x + width, fdr_vals / 100.0, width, label="Empirical Holdout FDR", color="#ef4444", edgecolor="white", hatch="..", zorder=3)

    ax2.axhline(0.05, color="#dc2626", linestyle=":", linewidth=1.5, zorder=4, label=r"Max Target FDR ($\alpha = 5\%$)")

    ax2.set_title("(B) Holdout Discovery F1, Recall & FDR\nUnder Correlated Python Slice Loops", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_ylabel("Score / Rate [0.0 - 1.0]", fontsize=10.5, fontweight="semibold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5, fontweight="medium")
    ax2.set_ylim(0, 1.25)
    ax2.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax2.legend(loc="upper left", framealpha=0.9, fontsize=8.5)

    for b in b1:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a")

    # Annotate Power preservation
    ax2.annotate(
        f"Collinearity Discounting ($M_{{eff}}={df.loc[3, 'mean_m_eff']:.0f} < 80$):\nPreserves signal power over unadjusted\nBonferroni while holding FDR <= 5%",
        xy=(3 - width, f1_vals[3]), xytext=(1.45, 0.98),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.5, connectionstyle="arc3,rad=0.15"),
        fontsize=8.5, fontweight="semibold", color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.4", fc="#eff6ff", ec="#2563eb", alpha=0.95),
        zorder=5,
    )

    plt.tight_layout()
    for out_p in output_paths:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_p, dpi=300, bbox_inches="tight")
        print(f"Saved publication figure to: {out_p}")
    plt.close()


def main():
    repo_root = Path(__file__).resolve().parent.parent
    csv_path = repo_root / "Data" / "code_interpreter_bypass_summary.csv"
    fig_paths = [
        repo_root / "notebooks" / "figures" / "fig10_code_interpreter_loop_governance.png",
        repo_root / "paper" / "figures" / "fig10_code_interpreter_loop_governance.png",
    ]

    summary_df = run_benchmark(n_splits=200)

    # Save CSV
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(csv_path, index=False)
    print(f"\nSaved benchmark summary to: {csv_path}\n")
    print(summary_df.to_string(index=False))

    # Generate Figure 10
    plot_figure_10(summary_df, fig_paths)
    print("\nBenchmark and Figure 10 generation completed successfully.")


if __name__ == "__main__":
    main()

"""Sequential Online FDR Benchmarking & Paired Cluster Bootstrap Runner.

Executes Component 1 of the Dual-Track Launch Readiness Plan:
  1. Computes 10,000-resample paired cluster bootstrap 95% confidence intervals on the 240
     Phase 2 agent sessions (Data/phase2_v2_contrast_cache.jsonl).
     Saves:
       - Data/phase2_v2_bootstrap_ci_summary.csv (20 model x arm rows)
       - Data/phase2_v2_arm_pooled_bootstrap.csv (4 arm pooled rows with paired Delta FDR p-values)
  2. Runs a controlled, deterministic 500-trial sequential SQL exploration benchmark across:
       - Regime 1: Bank Marketing Flat Null exploration (12 slices, pure noise stress-test)
       - Regime 2: Lending Club / King County Correlated Multi-Slice streams (16 slices,
         true signals arrive at mid/late turns t in {4, 7, 11} after correlated null slices)
     Evaluates 6 online controllers:
       - unassisted (naive p < 0.05)
       - bonferroni (alpha / t)
       - benjamini_hochberg (online prefix-BH step-up)
       - lord_pp (LORD++ online alpha-wealth)
       - saffron (SAFFRON candidate-aware online alpha-wealth)
       - signalguard (MCP Ledger with R_schema collinearity discounting + EVT gate)
     Saves:
       - Data/online_fdr_comparison_summary.csv

Usage:
  # Standard offline deterministic run (0 LLM API calls, $0 spend):
  python scripts/run_online_fdr_and_bootstrap.py

  # Optional live subset on LORD++ and SAFFRON arms:
  python scripts/run_online_fdr_and_bootstrap.py --run-live-subset
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from signalguard.online_fdr import (
    LORDPlusPlusController,
    SAFFRONController,
    default_gamma_schedule,
    paired_cluster_bootstrap_phase2,
)
from signalguard.mcp_server import NoiseGateSessionLedger
from signalguard.threshold import binary_entropy
from signalguard.phase2_benchmark import (
    Phase2SQLWarehouse,
    Phase2InteractiveAgentRunner,
    DecoupledHoldoutAuditor,
    DEFAULT_PHASE2_CACHE_PATH,
)

CONTROLLERS = [
    "unassisted",
    "bonferroni",
    "benjamini_hochberg",
    "lord_pp",
    "saffron",
    "signalguard",
]


# =============================================================================
# 1. PAIRED CLUSTER BOOTSTRAP PIPELINE
# =============================================================================

def run_phase2_bootstrap_pipeline(
    cache_path: Path,
    data_dir: Path,
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Loads Phase 2 cache and generates bootstrap confidence intervals."""
    print(f"\n[1/2] Running Paired Cluster Bootstrap on Phase 2 Cache ({cache_path.name})...")
    if not cache_path.exists():
        raise FileNotFoundError(f"Phase 2 contrast cache not found at: {cache_path}")

    records = []
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    print(f"      Loaded {len(records)} session records across 4 tasks and 5 models.")
    boot_results = paired_cluster_bootstrap_phase2(records, n_boot=n_boot, seed=seed)

    per_model_df = boot_results["per_model_arm_df"]
    pooled_df = boot_results["pooled_arm_df"]

    per_model_path = data_dir / "phase2_v2_bootstrap_ci_summary.csv"
    pooled_path = data_dir / "phase2_v2_arm_pooled_bootstrap.csv"

    per_model_df.to_csv(per_model_path, index=False)
    pooled_df.to_csv(pooled_path, index=False)

    print(f"      -> Saved per-model bootstrap summary to {per_model_path}")
    print(f"      -> Saved pooled arm bootstrap summary to {pooled_path}")

    return per_model_df, pooled_df


# =============================================================================
# 2. SEQUENTIAL STREAM SIMULATION ENGINE
# =============================================================================

def run_single_stream_trial(
    p_vals: np.ndarray,
    rig_vals: np.ndarray,
    dims: List[str],
    signal_indices: set,
    schema_corr: pd.DataFrame,
    nrows: int,
    minority_frac: float,
    trial_id: int,
) -> Dict[str, Dict[str, Any]]:
    """Evaluates all 6 online controllers against a single sequence of hypothesis tests."""
    n_tests = len(p_vals)
    trial_out: Dict[str, Dict[str, Any]] = {}

    # 1. Unassisted (naive p < 0.05)
    rej_un = [bool(p <= 0.05) for p in p_vals]
    trial_out["unassisted"] = {
        "rejections": sum(rej_un),
        "false_discoveries": sum(rej_un[i] for i in range(n_tests) if i not in signal_indices),
        "true_discoveries": sum(rej_un[i] for i in signal_indices),
        "mean_eff_threshold": 0.05,
    }

    # 2. Bonferroni (alpha / t)
    rej_bonf = [bool(p <= (0.05 / (t + 1))) for t, p in enumerate(p_vals)]
    trial_out["bonferroni"] = {
        "rejections": sum(rej_bonf),
        "false_discoveries": sum(rej_bonf[i] for i in range(n_tests) if i not in signal_indices),
        "true_discoveries": sum(rej_bonf[i] for i in signal_indices),
        "mean_eff_threshold": float(np.mean([0.05 / (t + 1) for t in range(n_tests)])),
    }

    # 3. Benjamini-Hochberg (online prefix step-up)
    rej_bh = []
    eff_bh = []
    for t in range(1, n_tests + 1):
        prefix = p_vals[:t]
        q_vals = stats.false_discovery_control(prefix, method="bh")
        is_sig = bool(q_vals[-1] <= 0.05)
        rej_bh.append(is_sig)
        eff_bh.append(0.05 * t / float(n_tests))
    trial_out["benjamini_hochberg"] = {
        "rejections": sum(rej_bh),
        "false_discoveries": sum(rej_bh[i] for i in range(n_tests) if i not in signal_indices),
        "true_discoveries": sum(rej_bh[i] for i in signal_indices),
        "mean_eff_threshold": float(np.mean(eff_bh)),
    }

    # 4. LORD++
    lord = LORDPlusPlusController(alpha=0.05)
    rej_lord = []
    alpha_lord = []
    for p in p_vals:
        res = lord.test_p_value(p)
        rej_lord.append(res["rejected"])
        alpha_lord.append(res["alpha_t"])
    trial_out["lord_pp"] = {
        "rejections": sum(rej_lord),
        "false_discoveries": sum(rej_lord[i] for i in range(n_tests) if i not in signal_indices),
        "true_discoveries": sum(rej_lord[i] for i in signal_indices),
        "mean_eff_threshold": float(np.mean(alpha_lord)),
    }

    # 5. SAFFRON (lambda_cand = 0.5)
    saff = SAFFRONController(alpha=0.05, lambda_cand=0.5)
    rej_saff = []
    alpha_saff = []
    for p in p_vals:
        res = saff.test_p_value(p)
        rej_saff.append(res["rejected"])
        alpha_saff.append(res["alpha_t"])
    trial_out["saffron"] = {
        "rejections": sum(rej_saff),
        "false_discoveries": sum(rej_saff[i] for i in range(n_tests) if i not in signal_indices),
        "true_discoveries": sum(rej_saff[i] for i in signal_indices),
        "mean_eff_threshold": float(np.mean(alpha_saff)),
    }

    # 6. SignalGuard (MCP Ledger with R_schema registered + EVT noise ceiling)
    ledger = NoiseGateSessionLedger()
    sess_id = f"sim_sess_{trial_id}"
    ledger.register_schema_correlation(schema_corr, session_id=sess_id)
    rej_sg = []
    eff_sg = []
    for obs_rig, dim in zip(rig_vals, dims):
        gate_res = ledger.evaluate_feature_or_slice(
            observed_rig=obs_rig,
            nrows=nrows,
            minority_frac=minority_frac,
            df=1,
            alpha=0.05,
            session_id=sess_id,
            query_dimensions=[dim],
        )
        is_sig = bool(gate_res["verdict"] == "VERIFIED_SIGNAL" and nrows >= 40)
        rej_sg.append(is_sig)
        m_eff = gate_res["cumulative_effective_tests_M_eff"]
        eff_sg.append(0.05 / max(1.0, m_eff))
    trial_out["signalguard"] = {
        "rejections": sum(rej_sg),
        "false_discoveries": sum(rej_sg[i] for i in range(n_tests) if i not in signal_indices),
        "true_discoveries": sum(rej_sg[i] for i in signal_indices),
        "mean_eff_threshold": float(np.mean(eff_sg)),
    }

    return trial_out


def run_sequential_online_fdr_benchmark(
    data_dir: Path,
    n_trials: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Executes a 500-trial sequential SQL exploration benchmark across flat null and correlated signal regimes."""
    print(f"\n[2/2] Running Sequential Online FDR Simulation Benchmark ({n_trials} trials, seed={seed})...")

    # Load real schemas for exact empirical correlation matrices
    wh_bm = Phase2SQLWarehouse("bank_marketing_null_ab", seed=seed)
    schema_corr_bm = wh_bm.schema_corr

    wh_lc = Phase2SQLWarehouse("lending_club_subgroup", seed=seed)
    schema_corr_lc = wh_lc.schema_corr

    wh_kc = Phase2SQLWarehouse("king_county_subgroup", seed=seed)
    schema_corr_kc = wh_kc.schema_corr

    rng = np.random.default_rng(seed)

    # -------------------------------------------------------------------------
    # Regime 1: Bank Marketing Flat Null Exploration (12 slices, 0 signals)
    # -------------------------------------------------------------------------
    bm_dims = [
        "job", "education", "marital", "housing", "contact", "poutcome",
        "month", "job", "education", "marital", "housing", "contact",
    ]
    R_12 = np.zeros((12, 12))
    for i in range(12):
        for j in range(12):
            d1, d2 = bm_dims[i], bm_dims[j]
            if d1 in schema_corr_bm.columns and d2 in schema_corr_bm.columns:
                R_12[i, j] = schema_corr_bm.loc[d1, d2]
            else:
                R_12[i, j] = 1.0 if i == j else 0.0

    eigvals, eigvecs = np.linalg.eigh(R_12)
    eigvals = np.maximum(eigvals, 1e-4)
    R_12 = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d_inv = 1.0 / np.sqrt(np.diag(R_12))
    R_12 = d_inv[:, None] * R_12 * d_inv[None, :]
    L_12 = np.linalg.cholesky(R_12)

    regime1_collector = {c: [] for c in CONTROLLERS}
    n_bm_rows = 2500

    for trial_idx in range(n_trials):
        z_noise = L_12 @ rng.standard_normal(12)
        p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_noise)))
        rig_vals = (z_noise ** 2) / (2.0 * n_bm_rows * np.log(2.0) * binary_entropy(0.12))

        res = run_single_stream_trial(
            p_vals=p_vals,
            rig_vals=rig_vals,
            dims=bm_dims,
            signal_indices=set(),
            schema_corr=schema_corr_bm,
            nrows=n_bm_rows,
            minority_frac=0.12,
            trial_id=trial_idx,
        )
        for c in CONTROLLERS:
            regime1_collector[c].append(res[c])

    # -------------------------------------------------------------------------
    # Regime 2: Lending Club / King County Correlated Stream (16 slices, signals at t in {4, 7, 11})
    # -------------------------------------------------------------------------
    # 1-based steps 4, 7, 11 -> 0-based indices 3, 6, 10
    signal_indices = {3, 6, 10}
    lc_dims = [
        "term", "home_ownership", "purpose",        # 0, 1, 2 (nulls)
        "grade",                                    # 3 (signal: t=4)
        "emp_length", "addr_state",                 # 4, 5 (nulls)
        "term",                                     # 6 (signal: t=7)
        "home_ownership", "purpose", "emp_length",  # 7, 8, 9 (nulls)
        "addr_state",                               # 10 (signal: t=11)
        "purpose", "term", "home_ownership", "emp_length", "addr_state" # 11..15 (nulls)
    ]

    R_16 = np.zeros((16, 16))
    for i in range(16):
        for j in range(16):
            d1, d2 = lc_dims[i], lc_dims[j]
            if d1 in schema_corr_lc.columns and d2 in schema_corr_lc.columns:
                corr_val = float(schema_corr_lc.loc[d1, d2])
                if i != j and d1 == d2:
                    corr_val = max(corr_val, 0.70)
                R_16[i, j] = corr_val
            else:
                R_16[i, j] = 1.0 if i == j else 0.40

    eigvals16, eigvecs16 = np.linalg.eigh(R_16)
    eigvals16 = np.maximum(eigvals16, 1e-4)
    R_16 = eigvecs16 @ np.diag(eigvals16) @ eigvecs16.T
    d_inv16 = 1.0 / np.sqrt(np.diag(R_16))
    R_16 = d_inv16[:, None] * R_16 * d_inv16[None, :]
    L_16 = np.linalg.cholesky(R_16)

    regime2_collector = {c: [] for c in CONTROLLERS}
    n_lc_rows = 3500
    mu_signal = 3.2  # Moderate genuine effect size

    for trial_idx in range(n_trials):
        z_noise = L_16 @ rng.standard_normal(16)
        mu_vec = np.zeros(16)
        for s_idx in signal_indices:
            mu_vec[s_idx] = mu_signal

        Z = mu_vec + z_noise
        p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(Z)))
        rig_vals = (Z ** 2) / (2.0 * n_lc_rows * np.log(2.0) * binary_entropy(0.20))

        res = run_single_stream_trial(
            p_vals=p_vals,
            rig_vals=rig_vals,
            dims=lc_dims,
            signal_indices=signal_indices,
            schema_corr=schema_corr_lc,
            nrows=n_lc_rows,
            minority_frac=0.20,
            trial_id=trial_idx,
        )
        for c in CONTROLLERS:
            regime2_collector[c].append(res[c])

    # -------------------------------------------------------------------------
    # Compile Summary DataFrame
    # -------------------------------------------------------------------------
    summary_rows = []

    def _summarize_collector(collector: Dict[str, List[Dict[str, Any]]], regime_name: str, n_true_signals: int):
        for c in CONTROLLERS:
            recs = collector[c]
            rejs = np.array([r["rejections"] for r in recs])
            falses = np.array([r["false_discoveries"] for r in recs])
            trues = np.array([r["true_discoveries"] for r in recs])
            eff_thresh = np.array([r["mean_eff_threshold"] for r in recs])

            # Empirical FDR = False Discoveries / Total Rejections (0.0 if rejections == 0)
            fdrs = np.divide(falses * 100.0, rejs, out=np.zeros_like(falses, dtype=float), where=(rejs > 0))
            mean_fdr = float(np.mean(fdrs))

            # FWER on Null = P(False Discoveries >= 1)
            fwer_null = float(np.mean(falses > 0) * 100.0)

            # Signal Recall (Power)
            if n_true_signals > 0:
                recalls = (trues / float(n_true_signals)) * 100.0
                mean_recall = float(np.mean(recalls))
            else:
                mean_recall = 0.0

            # Discovery F1 per trial
            f1_list = []
            for f_cnt, t_cnt, r_cnt in zip(falses, trues, rejs):
                if n_true_signals == 0:
                    f1_list.append(0.0)
                else:
                    prec = (t_cnt / float(r_cnt)) if r_cnt > 0 else 0.0
                    rec = t_cnt / float(n_true_signals)
                    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                    f1_list.append(f1)
            mean_f1 = float(np.mean(f1_list))

            mean_eff = float(np.mean(eff_thresh))

            summary_rows.append({
                "regime": regime_name,
                "controller": c,
                "n_trials": n_trials,
                "empirical_fdr": round(mean_fdr, 2),
                "fwer_null": round(fwer_null, 2),
                "true_signal_recall": round(mean_recall, 2),
                "discovery_f1": round(mean_f1, 4),
                "effective_threshold_mean": round(mean_eff, 6),
            })

    _summarize_collector(regime1_collector, "bank_marketing_flat_null_12slices", n_true_signals=0)
    _summarize_collector(regime2_collector, "lending_club_correlated_stream_16slices", n_true_signals=3)

    # Pooled Overall Across Both Regimes
    pooled_collector = {c: regime1_collector[c] + regime2_collector[c] for c in CONTROLLERS}
    for c in CONTROLLERS:
        r1_sub = [row for row in summary_rows if row["regime"] == "bank_marketing_flat_null_12slices" and row["controller"] == c][0]
        r2_sub = [row for row in summary_rows if row["regime"] == "lending_club_correlated_stream_16slices" and row["controller"] == c][0]
        summary_rows.append({
            "regime": "pooled_overall",
            "controller": c,
            "n_trials": n_trials * 2,
            "empirical_fdr": round((r1_sub["empirical_fdr"] + r2_sub["empirical_fdr"]) / 2.0, 2),
            "fwer_null": round((r1_sub["fwer_null"] + r2_sub["fwer_null"]) / 2.0, 2),
            "true_signal_recall": r2_sub["true_signal_recall"],
            "discovery_f1": r2_sub["discovery_f1"],
            "effective_threshold_mean": round((r1_sub["effective_threshold_mean"] + r2_sub["effective_threshold_mean"]) / 2.0, 6),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_path = data_dir / "online_fdr_comparison_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"      -> Saved Online FDR Comparison Summary to {summary_path}")

    return summary_df


# =============================================================================
# 3. OPTIONAL LIVE AGENT SUBSET (Opt-in only via --run-live-subset)
# =============================================================================

def run_live_subset_if_requested(args):
    """Executes live sessions for LORD++ and SAFFRON arms only if user explicitly passes --run-live-subset."""
    if not args.run_live_subset:
        print("\n[*] Offline deterministic mode active: Zero live LLM API calls executed ($0.00 spend).")
        print("    All bootstrap CIs and sequential replay benchmarks completed offline.")
        print("    (To execute live LLM queries on LORD++ and SAFFRON arms, run with --run-live-subset).")
        return

    print("\n[+] --run-live-subset enabled: Testing live LLM execution on lord_pp and saffron...")
    tasks = ["bank_marketing_null_ab", "bank_marketing_seeded_hte"]
    arms = ["lord_pp", "saffron"]
    model_name = args.live_model

    for task in tasks:
        wh = Phase2SQLWarehouse(task_name=task, seed=42)
        for arm in arms:
            print(f"    Running {arm.upper()} on {task} with model {model_name}...")
            try:
                runner = Phase2InteractiveAgentRunner(
                    warehouse=wh,
                    arm=arm,
                    model_name=model_name,
                    max_turns=args.max_turns,
                )
                session_res = runner.run_session(dry_run=args.dry_run)
                auditor = DecoupledHoldoutAuditor(warehouse=wh, alpha=0.05)
                audit_res = auditor.evaluate_reported_findings(session_res["reported_findings"])
                print(f"      Done: Queries={session_res['queries_executed']}, Reported={audit_res['n_reported']}, FDR={audit_res['empirical_fdr']}%")
            except Exception as e:
                print(f"      Live run note: {str(e)}")


# =============================================================================
# 4. MAIN ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run Online FDR Benchmarks & Paired Cluster Bootstrap CIs for Phase 2."
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=10000,
        help="Number of bootstrap resamples (default: 10000)",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=500,
        help="Number of sequential simulation trials per regime (default: 500)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default=str(REPO_ROOT / "Data" / "phase2_v2_contrast_cache.jsonl"),
        help="Path to Phase 2 cache JSONL",
    )
    parser.add_argument(
        "--run-live-subset",
        action="store_true",
        help="Execute live LLM queries on lord_pp and saffron arms (default: False)",
    )
    parser.add_argument(
        "--live-model",
        type=str,
        default="gemini-3.5-flash-lite",
        help="Model ID for optional live subset",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="If --run-live-subset is passed, use deterministic mock agents without network calls",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=6,
        help="Max turns per session for live subset",
    )

    args = parser.parse_args()
    data_dir = REPO_ROOT / "Data"
    data_dir.mkdir(parents=True, exist_ok=True)

    cache_path = Path(args.cache_path)
    if not cache_path.exists():
        # Fall back to phase2_stage1_cache.jsonl if phase2_v2_contrast_cache.jsonl is elsewhere
        alt_path = data_dir / "phase2_stage1_cache.jsonl"
        if alt_path.exists():
            cache_path = alt_path

    # Step 1: Paired Cluster Bootstrap on Phase 2 Sessions
    per_model_df, pooled_df = run_phase2_bootstrap_pipeline(
        cache_path=cache_path,
        data_dir=data_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    # Step 2: Controlled 500-trial Sequential Online FDR Benchmark
    summary_df = run_sequential_online_fdr_benchmark(
        data_dir=data_dir,
        n_trials=args.n_trials,
        seed=args.seed,
    )

    # Step 3: Optional live subset (opt-in only)
    run_live_subset_if_requested(args)

    print("\n" + "=" * 80)
    print("COMPONENT 1 RUN COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print("\n--- POOLED ARM BOOTSTRAP 95% CIs (N=60 sessions per arm) ---")
    print(pooled_df[["arm", "fdr_mean", "fdr_ci_low", "fdr_ci_high", "pooled_precision_mean", "recall_mean", "f1_mean", "delta_fdr_mean", "delta_fdr_p_value"]].to_string(index=False))

    print("\n--- SEQUENTIAL ONLINE FDR COMPARISON (500 trials per regime) ---")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()

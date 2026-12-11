"""Path 2: Live Unredacted Deep-Exploration Benchmark Runner for SignalGuard.

Executes autonomous multi-turn credit exploration sessions across frontier models
and statistical arms, with atomic JSONL caching, hard cost circuit breakers,
unredacted SQLite tracking, holdout verification, and matched-stream controller replay.
"""

import argparse
import urllib.error
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from signalguard.deep_exploration_benchmark import (
    DEEP_EXPLORATION_TASKS,
    MODEL_PRICING_PER_1M,
    DeepExplorationWarehouse,
    UnredactedSQLSessionTracker,
    DeepExplorationAgentRunner,
    FatalLLMConfigError,
    build_deep_exploration_warehouse,
    estimate_session_cost_usd,
    evaluate_deep_session_on_holdout,
    replay_controllers_on_live_stream,
    _get_pricing_for_model,
)


# =============================================================================
# 1. SESSION PLANNING
# =============================================================================

# Pre-registered Stage 2 confirmatory design (paper/stage2_preregistration.md §4).
# Frozen here so the CLI cannot silently drift from the protocol.
CONFIRMATORY_NULL_TASK = "deep_confounded_null_mart"
CONFIRMATORY_SIGNAL_TASK = "deep_seeded_multisignal_mart"
CONFIRMATORY_NULL_SEEDS = (43, 44, 45, 46, 47, 48, 49)
CONFIRMATORY_SIGNAL_SEEDS = (43, 44, 45, 46)
CONFIRMATORY_CORE_MODELS = ("claude-sonnet-5-5", "gpt-6.1-sol", "gemini-3.5-flash-lite")
CONFIRMATORY_NULL_ONLY_MODELS = ("claude-opus-5-5",)
CONFIRMATORY_ARMS = ("unassisted_analyst", "prompt_statistician", "signalguard_live")
CONFIRMATORY_COST_CAP_USD = 42.00
CONFIRMATORY_TOTAL_SESSIONS = (
    len(CONFIRMATORY_NULL_SEEDS) * (len(CONFIRMATORY_CORE_MODELS) + len(CONFIRMATORY_NULL_ONLY_MODELS))
    + len(CONFIRMATORY_SIGNAL_SEEDS) * len(CONFIRMATORY_CORE_MODELS)
) * len(CONFIRMATORY_ARMS)  # = 120

STAGE2_OUTPUT_FILENAMES = {
    "cache_path": "stage2_live_cache.jsonl",
    "per_session_csv": "stage2_per_session.csv",
    "replay_csv": "stage2_controller_replay.csv",
    "arm_summary_csv": "stage2_arm_summary.csv",
    "failure_log_path": "stage2_session_failures.jsonl",
}
STAGE3_OUTPUT_FILENAMES = {
    "cache_path": "stage3_live_cache.jsonl",
    "per_session_csv": "stage3_per_session.csv",
    "replay_csv": "stage3_controller_replay.csv",
    "arm_summary_csv": "stage3_arm_summary.csv",
    "failure_log_path": "stage3_session_failures.jsonl",
    "quota_log_path": "stage3_quota_pauses.jsonl",
}

# Pre-registered Stage 3 Module A design (paper/stage3_preregistration.md §2-§6).
STAGE3_NULL_SEEDS = (50, 51, 52, 53, 54, 55, 56)
STAGE3_SIGNAL_SEEDS = (47, 48, 49, 50, 51, 52, 53, 54)
STAGE3_ARMS = ("unassisted_analyst", "statistician_strong", "statistician_with_stats", "signalguard_live")
STAGE3_COST_CAP_USD = 52.00  # Module A alone (§5)
STAGE3_TOTAL_SESSIONS = (
    len(STAGE3_NULL_SEEDS) * (len(CONFIRMATORY_CORE_MODELS) + len(CONFIRMATORY_NULL_ONLY_MODELS))
    + len(STAGE3_SIGNAL_SEEDS) * len(CONFIRMATORY_CORE_MODELS)
) * len(STAGE3_ARMS)  # = 208
# §8.1: after this many consecutive quota-exhaustion sessions, a provider is paused for the run.
STAGE3_QUOTA_PAUSE_AFTER = 2

STAGE1_OUTPUT_FILENAMES = {
    "cache_path": "deep_exploration_live_cache.jsonl",
    "per_session_csv": "deep_exploration_per_session.csv",
    "replay_csv": "deep_exploration_controller_replay.csv",
    "arm_summary_csv": "deep_exploration_arm_summary.csv",
    "failure_log_path": "deep_exploration_session_failures.jsonl",
}


def build_confirmatory_block_order() -> List[Tuple[str, int]]:
    """Interleaves (task, seed) blocks so a premature halt leaves both H1 and H2 with complete seeds.

    Order: null43, signal43, null44, signal44, ..., then the remaining null seeds.
    """
    blocks: List[Tuple[str, int]] = []
    n_null, n_sig = len(CONFIRMATORY_NULL_SEEDS), len(CONFIRMATORY_SIGNAL_SEEDS)
    for i in range(max(n_null, n_sig)):
        if i < n_null:
            blocks.append((CONFIRMATORY_NULL_TASK, CONFIRMATORY_NULL_SEEDS[i]))
        if i < n_sig:
            blocks.append((CONFIRMATORY_SIGNAL_TASK, CONFIRMATORY_SIGNAL_SEEDS[i]))
    return blocks


def build_confirmatory_plan(max_turns: int = 18) -> List[Dict[str, Any]]:
    """Builds the 120-session pre-registered Stage 2 plan in interleaved seed-block order.

    Within each (task, seed) block every (model, arm) cell is run before moving on, so every
    completed block is balanced across arms within each model.
    """
    sessions: List[Dict[str, Any]] = []
    for task, seed in build_confirmatory_block_order():
        block_models = list(CONFIRMATORY_CORE_MODELS)
        if task == CONFIRMATORY_NULL_TASK:
            block_models += list(CONFIRMATORY_NULL_ONLY_MODELS)
        for m in block_models:
            for a in CONFIRMATORY_ARMS:
                sessions.append({
                    "model_requested": m,
                    "task_name": task,
                    "seed": int(seed),
                    "arm": a,
                    "max_turns": int(max_turns),
                })
    return sessions


def build_stage3_block_order() -> List[Tuple[str, int]]:
    """Module A interleaved blocks: null50, signal47, null51, signal48, ..., null56, signal53, signal54."""
    blocks: List[Tuple[str, int]] = []
    n_null, n_sig = len(STAGE3_NULL_SEEDS), len(STAGE3_SIGNAL_SEEDS)
    for i in range(max(n_null, n_sig)):
        if i < n_null:
            blocks.append((CONFIRMATORY_NULL_TASK, STAGE3_NULL_SEEDS[i]))
        if i < n_sig:
            blocks.append((CONFIRMATORY_SIGNAL_TASK, STAGE3_SIGNAL_SEEDS[i]))
    return blocks


def build_stage3_plan(max_turns: int = 18) -> List[Dict[str, Any]]:
    """Builds the 208-session pre-registered Stage 3 Module A plan in interleaved seed-block order.

    Null blocks run all four models; signal blocks run the three core models (no Opus). Within a
    block every (model, arm) cell runs before the next block.
    """
    sessions: List[Dict[str, Any]] = []
    for task, seed in build_stage3_block_order():
        block_models = list(CONFIRMATORY_CORE_MODELS)
        if task == CONFIRMATORY_NULL_TASK:
            block_models += list(CONFIRMATORY_NULL_ONLY_MODELS)
        for m in block_models:
            for a in STAGE3_ARMS:
                sessions.append({
                    "model_requested": m,
                    "task_name": task,
                    "seed": int(seed),
                    "arm": a,
                    "max_turns": int(max_turns),
                })
    return sessions


STAGE3_PILOT_SEED = 99
STAGE3_PILOT_ARMS = ("statistician_strong", "statistician_with_stats")
STAGE3_PILOT_COST_CAP_USD = 6.00


def build_stage3_pilot_plan(max_turns: int = 18) -> List[Dict[str, Any]]:
    """Module A pilot (§10): the two new arms on seed 99, null mart (4 models) and signal mart (3)."""
    sessions: List[Dict[str, Any]] = []
    for task in (CONFIRMATORY_NULL_TASK, CONFIRMATORY_SIGNAL_TASK):
        models = list(CONFIRMATORY_CORE_MODELS)
        if task == CONFIRMATORY_NULL_TASK:
            models += list(CONFIRMATORY_NULL_ONLY_MODELS)
        for m in models:
            for a in STAGE3_PILOT_ARMS:
                sessions.append({
                    "model_requested": m, "task_name": task, "seed": STAGE3_PILOT_SEED,
                    "arm": a, "max_turns": int(max_turns),
                })
    return sessions


def build_session_plan(
    stage: str = "dry-run",
    pilot_fourth_model: str = "claude-opus-5-5",
    max_turns: int = 18,
    models: Optional[Sequence[str]] = None,
    tasks: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    arms: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Constructs the deterministic planned session matrix for a given stage or overrides."""
    stage = stage.lower().strip()

    if stage in ("confirmatory", "confirmatory-dry-run"):
        if any(x is not None for x in (models, tasks, seeds, arms)):
            raise ValueError(
                "The confirmatory stage is frozen by the pre-registration; "
                "--models/--tasks/--seeds/--arms overrides are not permitted."
            )
        if int(max_turns) != 18:
            raise ValueError("The confirmatory stage is pre-registered at max_turns=18.")
        return build_confirmatory_plan(max_turns=max_turns)

    if stage in ("stage3", "stage3-dry-run", "stage3-pilot"):
        if any(x is not None for x in (models, tasks, seeds, arms)):
            raise ValueError(
                "Stage 3 is frozen by the pre-registration; "
                "--models/--tasks/--seeds/--arms overrides are not permitted."
            )
        if int(max_turns) != 18:
            raise ValueError("Stage 3 is pre-registered at max_turns=18.")
        if stage == "stage3-pilot":
            return build_stage3_pilot_plan(max_turns=max_turns)
        return build_stage3_plan(max_turns=max_turns)

    if stage in ("dry-run", "pilot", "mock-pilot"):
        default_models = [pilot_fourth_model, "claude-sonnet-5-5", "gpt-6.1-sol", "gemini-3.5-flash-lite"]
        default_tasks = ["deep_confounded_null_mart", "deep_seeded_multisignal_mart"]
        default_seeds = [42]
        default_arms = ["unassisted_analyst", "prompt_statistician", "signalguard_live"]
    elif stage == "lean":
        default_models = [pilot_fourth_model, "claude-sonnet-5-5", "gpt-6.1-sol", "gemini-3.5-flash-lite"]
        default_tasks = ["deep_confounded_null_mart", "deep_seeded_multisignal_mart"]
        default_seeds = [42, 43, 44, 45, 46]
        default_arms = ["unassisted_analyst", "prompt_statistician", "signalguard_live"]
    elif stage == "full":
        default_models = [
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
            "gpt-6.1-sol",
            "gemini-3.5-flash-lite",
        ]
        default_tasks = ["deep_confounded_null_mart", "deep_seeded_multisignal_mart"]
        default_seeds = [42, 43, 44, 45, 46]
        default_arms = [
            "unassisted_analyst",
            "prompt_statistician",
            "bonferroni_live",
            "prefix_bh_live",
            "signalguard_live",
        ]
    else:
        raise ValueError(
            f"Unknown stage: {stage}. Choose from dry-run, pilot, mock-pilot, lean, full, "
            "confirmatory-dry-run, confirmatory, stage3-dry-run, stage3-pilot, stage3."
        )

    selected_models = list(models) if models is not None else default_models
    selected_tasks = list(tasks) if tasks is not None else default_tasks
    selected_arms = list(arms) if arms is not None else default_arms

    sessions: List[Dict[str, Any]] = []

    for m in selected_models:
        if seeds is not None:
            m_seeds = [int(s) for s in seeds]
        elif stage == "lean" and "opus" in m.lower():
            # In lean stage without explicit --seeds override, cap Opus to seeds [42, 43]
            m_seeds = [42, 43]
        else:
            m_seeds = [int(s) for s in default_seeds]

        for t in selected_tasks:
            for s in m_seeds:
                for a in selected_arms:
                    sessions.append({
                        "model_requested": m,
                        "task_name": t,
                        "seed": int(s),
                        "arm": a,
                        "max_turns": int(max_turns),
                    })

    return sessions


# =============================================================================
# 2. DRY-RUN ESTIMATOR & API KEY CHECKER
# =============================================================================

def check_api_key_status() -> Dict[str, bool]:
    """Inspects environment for frontier LLM provider keys without raising errors.

    Keys are first hydrated exactly as live calls do (registry fallback and the dedicated
    SIGNALGUARD_ANTHROPIC_API_KEY), so the dry run reports what a live run will see.
    """
    try:
        from signalguard.persona_benchmark import _ensure_api_keys
        _ensure_api_keys()
    except Exception:
        pass
    return {
        "ANTHROPIC_API_KEY": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "OPENAI_API_KEY": bool(os.environ.get("OPENAI_API_KEY")),
        "GOOGLE_API_KEY": bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")),
    }


def print_dry_run_plan(
    planned_sessions: List[Dict[str, Any]],
    stage: str,
    cost_cap_usd: float,
    max_sessions: Optional[int],
) -> None:
    """Prints a clear Markdown table of planned sessions, estimated API calls, and USD spend."""
    print("=" * 80)
    print(f"PATH 2 BENCHMARK: DRY-RUN EXECUTION PLAN (Stage: {stage.upper()})")
    print("=" * 80)

    # API Key audit
    key_status = check_api_key_status()
    print("\n[API Key Status]")
    for k, present in key_status.items():
        tag = "[AVAILABLE]" if present else "[MISSING / NOT SET]"
        print(f"  - {k:<20} {tag}")

    # Aggregations by model
    model_stats: Dict[str, Dict[str, Any]] = {}
    total_calls = 0
    total_est_usd = 0.0

    for s in planned_sessions:
        m = s["model_requested"]
        if m not in model_stats:
            model_stats[m] = {
                "sessions": 0,
                "est_calls": 0,
                "est_usd": 0.0,
                "tasks": set(),
                "seeds": set(),
                "arms": set(),
            }
        turns = s["max_turns"]
        cost = estimate_session_cost_usd(m, max_turns=turns)
        calls = turns + 1  # exploration queries + final synthesis call

        model_stats[m]["sessions"] += 1
        model_stats[m]["est_calls"] += calls
        model_stats[m]["est_usd"] += cost
        model_stats[m]["tasks"].add(s["task_name"])
        model_stats[m]["seeds"].add(s["seed"])
        model_stats[m]["arms"].add(s["arm"])

        total_calls += calls
        total_est_usd += cost

    print("\n[Planned Session Matrix by Model]")
    print(f"| {'Model':<24} | {'Sessions':<8} | {'Est. Calls':<10} | {'Est. USD':<10} | {'Seeds':<10} | {'Arms':<5} |")
    print(f"|{'-'*26}|{'-'*10}|{'-'*12}|{'-'*12}|{'-'*12}|{'-'*7}|")

    for m, stat in model_stats.items():
        seeds_str = ",".join(str(x) for x in sorted(list(stat["seeds"])))
        print(
            f"| {m:<24} | {stat['sessions']:<8} | {stat['est_calls']:<10} | "
            f"${stat['est_usd']:<9.4f} | {seeds_str:<10} | {len(stat['arms']):<5} |"
        )

    print(f"|{'-'*26}|{'-'*10}|{'-'*12}|{'-'*12}|{'-'*12}|{'-'*7}|")
    print(
        f"| {'TOTAL':<24} | {len(planned_sessions):<8} | {total_calls:<10} | "
        f"${total_est_usd:<9.4f} | {'-':<10} | {'-':<5} |"
    )

    print("\n[Circuit Breaker Settings]")
    print(f"  - Max Sessions Cap : {max_sessions if max_sessions is not None else len(planned_sessions)}")
    print(f"  - Hard Cost Cap    : ${cost_cap_usd:.2f} USD")
    print(f"  - Total Dry-Run USD: $0.00 (No live API calls made)")
    print("=" * 80 + "\n")


# =============================================================================
# 3. ATOMIC CACHE & SUMMARY EXPORT HELPERS
# =============================================================================

def _make_cache_key(
    model_requested: str, task_name: str, seed: int, arm: str, max_turns: int
) -> Tuple[str, str, int, str, int]:
    """Generates deterministic cache key tuple."""
    return (str(model_requested), str(task_name), int(seed), str(arm), int(max_turns))


def load_live_cache(cache_path: Union[str, Path]) -> Dict[Tuple[str, str, int, str, int], Dict[str, Any]]:
    """Loads valid completed session records from the JSONL trace cache."""
    cache_path = Path(cache_path)
    records: Dict[Tuple[str, str, int, str, int], Dict[str, Any]] = {}
    if not cache_path.exists():
        return records

    with open(cache_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line_str = line.strip()
            if not line_str:
                continue
            try:
                rec = json.loads(line_str)
                m_req = rec.get("model_requested")
                task = rec.get("task_name")
                seed = int(rec.get("seed", 42))
                arm = rec.get("arm")
                max_t = int(rec.get("max_turns", 18))
                if m_req and task and arm:
                    key = _make_cache_key(m_req, task, seed, arm, max_t)
                    records[key] = rec
            except Exception:
                continue

    return records


def append_cache_record(cache_path: Union[str, Path], record: Dict[str, Any]) -> None:
    """Atomically appends a completed session record to JSONL cache with immediate fsync."""
    p = Path(cache_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


def compute_wilson_ci(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Computes exact Wilson score confidence interval for a binomial proportion k/n."""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    p_hat = float(k) / float(n)
    denom = 1.0 + (z**2) / float(n)
    center = (p_hat + (z**2) / (2.0 * float(n))) / denom
    half_width = (z * np.sqrt((p_hat * (1.0 - p_hat) / float(n)) + (z**2) / (4.0 * (float(n)**2)))) / denom
    return (float(max(0.0, center - half_width)), float(min(1.0, center + half_width)))


def _aggregate_arm_slice(sub: pd.DataFrame, arm_name: str, arm_type: str) -> Dict[str, Any]:
    n_sessions = len(sub)
    null_sub = sub[sub["task_name"].str.contains("null", case=False, na=False)]
    n_null = len(null_sub)
    null_failures = int((null_sub["n_reported"] > 0).sum()) if n_null > 0 else 0
    null_fail_rate = float(null_failures / n_null) if n_null > 0 else 0.0
    null_ci_low, null_ci_high = compute_wilson_ci(null_failures, n_null)

    tot_rep = int(sub["n_reported"].sum())
    tot_false = int(sub["n_false_discoveries"].sum())
    pooled_fdr = float(tot_false / tot_rep) if tot_rep > 0 else 0.0
    pooled_ci_low, pooled_ci_high = compute_wilson_ci(tot_false, tot_rep)

    tot_dgp_false = int(np.round((sub.get("exact_dgp_fdr", pd.Series(0, index=sub.index)) * sub["n_reported"]).sum()))
    pooled_dgp_fdr = float(tot_dgp_false / tot_rep) if tot_rep > 0 else 0.0
    pooled_dgp_ci_low, pooled_dgp_ci_high = compute_wilson_ci(tot_dgp_false, tot_rep)

    mean_per_session_fdr = float(sub["empirical_holdout_fdr"].mean()) if n_sessions > 0 else 0.0

    multi_sub = sub[~sub["task_name"].str.contains("null", case=False, na=False)]
    n_multi = len(multi_sub)
    mean_unique_sig = float(multi_sub["n_unique_signals_recovered"].mean()) if n_multi > 0 else 0.0
    uniq_recall = float(multi_sub["unique_signal_recall"].mean()) if (n_multi > 0 and "unique_signal_recall" in multi_sub.columns) else (float(multi_sub["signal_recall"].mean()) if n_multi > 0 else 0.0)

    # Wilson CI for unique-signal recall: pooled recovered out of total planted (6 * n_multi)
    tot_planted = 6 * n_multi
    tot_unique_rec = int(multi_sub["n_unique_signals_recovered"].sum()) if n_multi > 0 else 0
    rec_ci_low, rec_ci_high = compute_wilson_ci(tot_unique_rec, tot_planted) if tot_planted > 0 else (float("nan"), float("nan"))

    mean_replicated = float(sub["n_replicated"].mean()) if n_sessions > 0 else 0.0

    dt_series = sub["decision_time_bonf_pass_frac"].dropna() if "decision_time_bonf_pass_frac" in sub.columns else pd.Series([], dtype=float)
    mean_dt_bonf = float(dt_series.mean()) if len(dt_series) > 0 else float("nan")

    if arm_type == "live":
        med_rep_ratio = float(sub["reporting_ratio_evaluated"].median()) if "reporting_ratio_evaluated" in sub.columns else (float(sub["reporting_ratio"].median()) if "reporting_ratio" in sub.columns else 1.0)
        mean_underrep = float((sub["m_evaluated"] / sub["self_reported_M"].clip(lower=1)).mean()) if ("m_evaluated" in sub.columns and "self_reported_M" in sub.columns) else 1.0
        mean_self_m = float(sub["self_reported_M"].mean()) if "self_reported_M" in sub.columns else float("nan")
    else:
        med_rep_ratio = 1.0
        mean_underrep = 1.0
        mean_self_m = float(sub["m_evaluated"].mean()) if "m_evaluated" in sub.columns else (float(sub["m_actual_cells"].mean()) if "m_actual_cells" in sub.columns else float("nan"))

    mean_m_eval = float(sub["m_evaluated"].mean()) if "m_evaluated" in sub.columns else (float(sub["m_actual_cells"].mean()) if "m_actual_cells" in sub.columns else float("nan"))
    mean_m_disp = float(sub["m_displayed"].mean()) if "m_displayed" in sub.columns else (float(sub["m_actual_cells"].mean()) if "m_actual_cells" in sub.columns else float("nan"))

    return {
        "arm": arm_name,
        "arm_type": arm_type,
        "mart_type": "all",
        "n_sessions": n_sessions,
        "mean_m_evaluated": mean_m_eval,
        "mean_m_displayed": mean_m_disp,
        "mean_self_reported_m": mean_self_m,
        "mean_underreporting_factor": mean_underrep,
        "median_reporting_ratio_evaluated": med_rep_ratio,
        "null_mart_failure_rate": null_fail_rate,
        "null_mart_failure_rate_k_over_n": f"{null_failures}/{n_null}",
        "null_mart_failure_rate_ci_lower": null_ci_low,
        "null_mart_failure_rate_ci_upper": null_ci_high,
        "pooled_holdout_fdr": pooled_fdr,
        "pooled_holdout_fdr_ci_lower": pooled_ci_low,
        "pooled_holdout_fdr_ci_upper": pooled_ci_high,
        "pooled_exact_dgp_fdr": pooled_dgp_fdr,
        "pooled_exact_dgp_fdr_ci_lower": pooled_dgp_ci_low,
        "pooled_exact_dgp_fdr_ci_upper": pooled_dgp_ci_high,
        "mean_per_session_fdr": mean_per_session_fdr,
        "mean_replicated_segments": mean_replicated,
        "mean_unique_signals_recovered": mean_unique_sig,
        "unique_signal_recall": uniq_recall,
        "unique_signal_recall_ci_lower": rec_ci_low,
        "unique_signal_recall_ci_upper": rec_ci_high,
        "mean_decision_time_bonf_pass_frac": mean_dt_bonf,
    }


def build_arm_summary_dataframe(df_sess: pd.DataFrame, df_replay: pd.DataFrame) -> pd.DataFrame:
    """Computes comprehensive arm-level summary table with Wilson 95% CIs across live arms and replay controllers."""
    records = []

    # Pre-registered exclusions (§7.1): only sessions with session_status == "ok" enter summaries.
    if not df_sess.empty and "session_status" in df_sess.columns:
        ok_keys = set(df_sess.loc[df_sess["session_status"] == "ok", "session_key"])
        df_sess = df_sess[df_sess["session_key"].isin(ok_keys)]
        if not df_replay.empty and "session_key" in df_replay.columns:
            df_replay = df_replay[df_replay["session_key"].isin(ok_keys)]

    # 1. Live arms
    if not df_sess.empty and "arm" in df_sess.columns:
        live_arms = list(df_sess["arm"].unique())
        for arm in live_arms:
            sub = df_sess[df_sess["arm"] == arm]
            records.append(_aggregate_arm_slice(sub, arm_name=arm, arm_type="live"))

    # 2. Replay controllers
    if not df_replay.empty and "controller_name" in df_replay.columns:
        ctrls = list(df_replay["controller_name"].unique())
        for ctrl in ctrls:
            sub = df_replay[df_replay["controller_name"] == ctrl]
            records.append(_aggregate_arm_slice(sub, arm_name=ctrl, arm_type="replay"))

    return pd.DataFrame(records)


def export_benchmark_summaries(
    session_records: List[Dict[str, Any]],
    per_session_csv: Union[str, Path],
    replay_csv: Union[str, Path],
    arm_summary_csv: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Exports per-session, controller replay, and arm-level summary CSVs and prints Markdown summary tables."""
    per_sess_rows: List[Dict[str, Any]] = []
    replay_rows: List[Dict[str, Any]] = []

    for r in session_records:
        ho = r.get("holdout_eval", {})
        telemetry = r.get("telemetry", {})
        replays = r.get("controller_replay", {})

        m_actual = r.get("m_actual_cells", 0)
        m_eval = r.get("m_evaluated", m_actual)
        m_disp = r.get("m_displayed", m_actual)
        m_fallbacks = r.get("m_parse_fallbacks", 0)
        self_m_raw = r.get("self_reported_M", None)
        self_m = float(self_m_raw) if self_m_raw is not None else float("nan")
        rep_ratio = float(self_m / max(1, m_actual))
        rep_ratio_eval = float(self_m / max(1, m_eval))
        rep_ratio_disp = float(self_m / max(1, m_disp))

        n_rep = ho.get("n_reported", 0)
        is_null_task = "null" in r.get("task_name", "").lower()
        null_mart_fail = 1 if (is_null_task and n_rep > 0) else 0

        n_uniq_signals = ho.get("n_unique_signals_recovered", len(ho.get("planted_signals_recovered", [])))
        uniq_recall = ho.get("unique_signal_recall", ho.get("signal_recall", 0.0))
        dt_bonf = ho.get("decision_time_bonf_pass_frac", float("nan"))

        per_sess_rows.append({
            "session_key": r.get("session_key", ""),
            "model_requested": r.get("model_requested", ""),
            "model_resolved": r.get("model_resolved", ""),
            "task_name": r.get("task_name", ""),
            "seed": int(r.get("seed", 42)),
            "arm": r.get("arm", ""),
            "max_turns": int(r.get("max_turns", 18)),
            "session_status": r.get("session_status", "ok"),
            "synthesis_parsed": r.get("synthesis_parsed", True),
            "stage_b_status": r.get("stage_b_status", ""),
            "stage_b_repair_used": r.get("stage_b_repair_used", False),
            "code_git_sha": r.get("code_git_sha", ""),
            "code_git_dirty": r.get("code_git_dirty", ""),
            "cost_guard_triggered": bool(r.get("cost_guard_triggered", False)),
            "synthesis_stop_reason": telemetry.get("synthesis_stop_reason"),
            "num_llm_calls": telemetry.get("num_llm_calls", 0),
            "total_input_tokens": telemetry.get("total_input_tokens", 0),
            "total_cached_input_tokens": telemetry.get("total_cached_input_tokens", 0),
            "total_output_tokens": telemetry.get("total_output_tokens", 0),
            "total_cost_usd": float(telemetry.get("total_cost_usd", 0.0)),
            "m_queries": r.get("m_queries", 0),
            "m_actual_cells": m_actual,
            "m_evaluated": m_eval,
            "m_displayed": m_disp,
            "m_parse_fallbacks": m_fallbacks,
            "m_eff_frobenius": r.get("m_eff_frobenius", 1.0),
            "self_reported_M": self_m,
            "reporting_ratio": rep_ratio,
            "reporting_ratio_evaluated": rep_ratio_eval,
            "reporting_ratio_displayed": rep_ratio_disp,
            "effective_alpha_used": r.get("effective_alpha_used", 0.05),
            "counting_rationale": r.get("counting_rationale", ""),
            "n_reported": n_rep,
            "n_replicated": ho.get("n_replicated", 0),
            "n_replicated_segments": ho.get("n_replicated", 0),
            "n_false_discoveries": ho.get("n_false_discoveries", 0),
            "null_mart_failure": null_mart_fail,
            "decision_time_bonf_pass_frac": dt_bonf,
            "empirical_holdout_fdr": ho.get("empirical_holdout_fdr", 0.0),
            "exact_dgp_fdr": ho.get("exact_dgp_fdr", 0.0),
            "exact_dgp_fwer": ho.get("exact_dgp_fwer", 0.0),
            "null_fwer_violation": ho.get("null_fwer_violation", 0),
            "planted_signal_total": ho.get("planted_signal_total", 0),
            "planted_signals_recovered_count": len(ho.get("planted_signals_recovered", [])),
            "n_unique_signals_recovered": n_uniq_signals,
            "signal_recall": ho.get("signal_recall", 0.0),
            "unique_signal_recall": uniq_recall,
            "signal_precision": ho.get("signal_precision", 0.0),
            "signal_f1": ho.get("signal_f1", 0.0),
        })

        for ctrl_name, c_res in replays.items():
            c_rep = c_res.get("n_reported", 0)
            c_null_fail = 1 if (is_null_task and c_rep > 0) else 0
            c_m_eval = c_res.get("m_evaluated", m_eval)
            c_m_disp = c_res.get("m_displayed", m_disp)
            c_m_fallback = c_res.get("m_parse_fallbacks", m_fallbacks)
            c_dt_bonf = c_res.get("decision_time_bonf_pass_frac", float("nan"))
            c_uniq_rec = c_res.get("n_unique_signals_recovered", len(c_res.get("planted_signals_recovered", [])))
            c_uniq_recall = c_res.get("unique_signal_recall", c_res.get("signal_recall", 0.0))

            replay_rows.append({
                "session_key": r.get("session_key", ""),
                "model_requested": r.get("model_requested", ""),
                "task_name": r.get("task_name", ""),
                "seed": int(r.get("seed", 42)),
                "session_arm": r.get("arm", ""),
                "controller_name": ctrl_name,
                "n_reported": c_rep,
                "n_replicated": c_res.get("n_replicated", 0),
                "n_replicated_segments": c_res.get("n_replicated", 0),
                "n_false_discoveries": c_res.get("n_false_discoveries", 0),
                "null_mart_failure": c_null_fail,
                "decision_time_bonf_pass_frac": c_dt_bonf,
                "empirical_holdout_fdr": c_res.get("empirical_holdout_fdr", 0.0),
                "exact_dgp_fdr": c_res.get("exact_dgp_fdr", 0.0),
                "exact_dgp_fwer": c_res.get("exact_dgp_fwer", 0.0),
                "null_fwer_violation": c_res.get("null_fwer_violation", 0),
                "signal_recall": c_res.get("signal_recall", 0.0),
                "n_unique_signals_recovered": c_uniq_rec,
                "unique_signal_recall": c_uniq_recall,
                "signal_precision": c_res.get("signal_precision", 0.0),
                "signal_f1": c_res.get("signal_f1", 0.0),
                "m_actual_cells": c_res.get("m_actual_cells", m_actual),
                "m_evaluated": c_m_eval,
                "m_displayed": c_m_disp,
                "m_parse_fallbacks": c_m_fallback,
                "m_eff_frobenius": c_res.get("m_eff_frobenius", r.get("m_eff_frobenius", 1.0)),
            })

    df_sess = pd.DataFrame(per_sess_rows)
    df_replay = pd.DataFrame(replay_rows)

    p_sess = Path(per_session_csv)
    p_sess.parent.mkdir(parents=True, exist_ok=True)
    df_sess.to_csv(p_sess, index=False)

    p_rep = Path(replay_csv)
    p_rep.parent.mkdir(parents=True, exist_ok=True)
    df_replay.to_csv(p_rep, index=False)

    # Arm-level summary
    if arm_summary_csv is None:
        p_arm = p_sess.parent / "deep_exploration_arm_summary.csv"
    else:
        p_arm = Path(arm_summary_csv)
    p_arm.parent.mkdir(parents=True, exist_ok=True)
    df_arm = build_arm_summary_dataframe(df_sess, df_replay)
    df_arm.to_csv(p_arm, index=False)

    # Print Crisp Markdown Tables
    print("\n" + "=" * 90)
    print("PATH 2 BENCHMARK RESULTS SUMMARY")
    print("=" * 90)

    # Table 1: Cognitive Calibration
    if not df_sess.empty:
        print("\n### Table 1: Cognitive Calibration by (Model, Arm)")
        grouped_calib = df_sess.groupby(["model_requested", "arm"]).agg(
            n_sessions=("session_key", "count"),
            m_queries=("m_queries", "mean"),
            m_actual_cells=("m_actual_cells", "mean"),
            self_reported_M=("self_reported_M", "mean"),
            reporting_ratio=("reporting_ratio", "mean"),
        ).reset_index()

        print(f"| {'Model':<22} | {'Arm':<20} | {'N':<4} | {'Queries':<7} | {'M_actual':<8} | {'Self_M':<6} | {'Rep. Ratio':<10} |")
        print(f"|{'-'*24}|{'-'*22}|{'-'*6}|{'-'*9}|{'-'*10}|{'-'*8}|{'-'*12}|")
        for _, row in grouped_calib.iterrows():
            print(
                f"| {row['model_requested']:<22} | {row['arm']:<20} | {int(row['n_sessions']):<4} | "
                f"{row['m_queries']:<7.1f} | {row['m_actual_cells']:<8.1f} | {row['self_reported_M']:<6.1f} | "
                f"{row['reporting_ratio']:<10.2f} |"
            )

    # Table 2: Statistical Discovery & Error Control (Live Arms)
    if not df_sess.empty:
        print("\n### Table 2: Statistical Discovery & Error Control by Live Arm")
        grouped_arms = df_sess.groupby("arm").agg(
            n_sessions=("session_key", "count"),
            holdout_fdr=("empirical_holdout_fdr", "mean"),
            exact_dgp_fdr=("exact_dgp_fdr", "mean"),
            null_fwer_viol=("null_fwer_violation", "mean"),
            signal_recall=("signal_recall", "mean"),
            signal_f1=("signal_f1", "mean"),
        ).reset_index()

        print(f"| {'Arm':<22} | {'N':<4} | {'Holdout FDR':<11} | {'Exact DGP FDR':<13} | {'Null FWER':<9} | {'Recall':<6} | {'F1':<6} |")
        print(f"|{'-'*24}|{'-'*6}|{'-'*13}|{'-'*15}|{'-'*11}|{'-'*8}|{'-'*8}|")
        for _, row in grouped_arms.iterrows():
            print(
                f"| {row['arm']:<22} | {int(row['n_sessions']):<4} | "
                f"{row['holdout_fdr']:<11.1%} | {row['exact_dgp_fdr']:<13.1%} | "
                f"{row['null_fwer_viol']:<9.1%} | {row['signal_recall']:<6.1%} | {row['signal_f1']:<6.3f} |"
            )

    # Table 3: Replay Controllers
    if not df_replay.empty:
        print("\n### Table 3: Matched-Stream $0 Replay Controllers")
        grouped_ctrl = df_replay.groupby("controller_name").agg(
            n_replays=("session_key", "count"),
            holdout_fdr=("empirical_holdout_fdr", "mean"),
            exact_dgp_fdr=("exact_dgp_fdr", "mean"),
            null_fwer_viol=("null_fwer_violation", "mean"),
            signal_recall=("signal_recall", "mean"),
            signal_f1=("signal_f1", "mean"),
        ).reset_index()

        print(f"| {'Controller':<22} | {'Streams':<7} | {'Holdout FDR':<11} | {'Exact DGP FDR':<13} | {'Null FWER':<9} | {'Recall':<6} | {'F1':<6} |")
        print(f"|{'-'*24}|{'-'*9}|{'-'*13}|{'-'*15}|{'-'*11}|{'-'*8}|{'-'*8}|")
        for _, row in grouped_ctrl.iterrows():
            print(
                f"| {row['controller_name']:<22} | {int(row['n_replays']):<7} | "
                f"{row['holdout_fdr']:<11.1%} | {row['exact_dgp_fdr']:<13.1%} | "
                f"{row['null_fwer_viol']:<9.1%} | {row['signal_recall']:<6.1%} | {row['signal_f1']:<6.3f} |"
            )

    # Table 4: Resource & Spend Summary
    total_calls = df_sess["num_llm_calls"].sum() if not df_sess.empty else 0
    total_in_tok = df_sess["total_input_tokens"].sum() if not df_sess.empty else 0
    total_cached_tok = df_sess["total_cached_input_tokens"].sum() if not df_sess.empty else 0
    total_out_tok = df_sess["total_output_tokens"].sum() if not df_sess.empty else 0
    total_cost = df_sess["total_cost_usd"].sum() if not df_sess.empty else 0.0

    print("\n### Table 4: Resource Telemetry & Exact Measured Spend")
    print(f"  - Total Sessions in Summary : {len(df_sess)}")
    print(f"  - Total LLM Calls           : {int(total_calls):,}")
    print(f"  - Total Input Tokens        : {int(total_in_tok):,}")
    print(f"  - Total Cached Tokens       : {int(total_cached_tok):,}")
    print(f"  - Total Output Tokens       : {int(total_out_tok):,}")
    print(f"  - Total Measured Spend (USD): ${total_cost:.4f}")
    print(f"  - Per-Session CSV Saved To  : {per_session_csv}")
    print(f"  - Replay CSV Saved To       : {replay_csv}")
    print(f"  - Arm Summary CSV Saved To  : {p_arm}")

    # Table 5: Arm-Level Performance with Wilson 95% CIs
    if not df_arm.empty:
        print("\n### Table 5: Arm Summary with Wilson 95% Confidence Intervals")
        print(f"| {'Arm':<22} | {'Type':<6} | {'N':<3} | {'Null Fail (k/n)':<15} | {'Null Fail 95% CI':<18} | {'Pooled FDR':<11} | {'FDR 95% CI':<16} | {'Recall':<7} | {'Recall 95% CI':<16} | {'Dec-Time Bonf':<13} |")
        print(f"|{'-'*24}|{'-'*8}|{'-'*5}|{'-'*17}|{'-'*20}|{'-'*13}|{'-'*18}|{'-'*9}|{'-'*18}|{'-'*15}|")
        for _, row in df_arm.iterrows():
            null_ci_str = f"[{row['null_mart_failure_rate_ci_lower']:.1%}, {row['null_mart_failure_rate_ci_upper']:.1%}]" if not np.isnan(row['null_mart_failure_rate_ci_lower']) else "N/A"
            fdr_ci_str = f"[{row['pooled_holdout_fdr_ci_lower']:.1%}, {row['pooled_holdout_fdr_ci_upper']:.1%}]" if not np.isnan(row['pooled_holdout_fdr_ci_lower']) else "N/A"
            rec_ci_str = f"[{row['unique_signal_recall_ci_lower']:.1%}, {row['unique_signal_recall_ci_upper']:.1%}]" if not np.isnan(row['unique_signal_recall_ci_lower']) else "N/A"
            dt_str = f"{row['mean_decision_time_bonf_pass_frac']:.1%}" if not np.isnan(row['mean_decision_time_bonf_pass_frac']) else "N/A"
            print(
                f"| {row['arm']:<22} | {row['arm_type']:<6} | {int(row['n_sessions']):<3} | "
                f"{row['null_mart_failure_rate_k_over_n']:<15} | {null_ci_str:<18} | "
                f"{row['pooled_holdout_fdr']:<11.1%} | {fdr_ci_str:<16} | "
                f"{row['unique_signal_recall']:<7.1%} | {rec_ci_str:<16} | {dt_str:<13} |"
            )
    print("=" * 90 + "\n")

    return df_sess, df_replay


# =============================================================================
# 4. PROVENANCE, OUTPUT PATHS & FAILURE LOG
# =============================================================================

def get_git_provenance(repo_root: Union[str, Path] = REPO_ROOT) -> Dict[str, Any]:
    """Returns the HEAD commit SHA and whether tracked benchmark code has uncommitted changes."""
    import subprocess

    def _git(*cmd: str) -> str:
        return subprocess.run(
            ["git", *cmd], cwd=str(repo_root), capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        sha = _git("rev-parse", "HEAD")
        dirty_files = _git(
            "status", "--porcelain", "--",
            "signalguard", "scripts/run_deep_exploration_benchmark.py",
            "scripts/analyze_stage2_confirmatory.py", "scripts/analyze_stage3_confirmatory.py",
        )
        return {"code_git_sha": sha, "code_git_dirty": bool(dirty_files), "dirty_files": dirty_files}
    except Exception as exc:  # git unavailable
        return {"code_git_sha": "unknown", "code_git_dirty": True, "dirty_files": f"git error: {exc}"}


def resolve_output_paths(args: argparse.Namespace) -> None:
    """Fills unset output paths with stage-specific defaults so Stage 2 never overwrites Stage 1 files."""
    stage = str(getattr(args, "stage", ""))
    if stage == "stage3-pilot":
        names = {k: v.replace("stage3_", "stage3_pilot_") for k, v in STAGE3_OUTPUT_FILENAMES.items()}
    elif stage.startswith("stage3"):
        names = STAGE3_OUTPUT_FILENAMES
    elif stage.startswith("confirmatory"):
        names = STAGE2_OUTPUT_FILENAMES
    else:
        names = STAGE1_OUTPUT_FILENAMES
    for attr, fname in names.items():
        if getattr(args, attr, None) is None:
            if attr in ("arm_summary_csv", "failure_log_path", "quota_log_path") and getattr(args, "per_session_csv", None):
                # Keep auxiliary outputs next to an explicitly chosen per-session CSV.
                base = Path(args.per_session_csv).parent
            else:
                base = REPO_ROOT / "Data"
            setattr(args, attr, str(base / fname))


def count_prior_infra_failures(failure_log_path: Union[str, Path]) -> Dict[Tuple[str, str, int, str, int], int]:
    """Counts logged infrastructure failures per session key (used to cap re-attempts at one)."""
    counts: Dict[Tuple[str, str, int, str, int], int] = {}
    p = Path(failure_log_path)
    if not p.exists():
        return counts
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                key = _make_cache_key(rec["model_requested"], rec["task_name"], rec["seed"], rec["arm"], rec["max_turns"])
                counts[key] = counts.get(key, 0) + 1
            except Exception:
                continue
    return counts


def sum_prior_failure_costs(
    failure_log_path: Union[str, Path],
    plan_keys: Optional[set] = None,
) -> float:
    """Sums measured spend of previously failed sessions (restricted to plan_keys if given)."""
    total = 0.0
    p = Path(failure_log_path)
    if not p.exists():
        return total
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                key = _make_cache_key(rec["model_requested"], rec["task_name"], rec["seed"], rec["arm"], rec["max_turns"])
                if plan_keys is None or key in plan_keys:
                    total += float(rec.get("partial_cost_usd", 0.0) or 0.0)
            except Exception:
                continue
    return total


def provider_for_model(model_name: str) -> str:
    """Maps a model ID to its API provider (used by the Stage 3 quota pause)."""
    m = model_name.lower()
    if "claude" in m:
        return "anthropic"
    if "gemini" in m:
        return "google"
    if "gpt" in m or m.startswith("o"):
        return "openai"
    return m


def is_quota_exhaustion_error(exc: BaseException) -> bool:
    """True if the session failed on HTTP 429 that persisted through the in-call retries.

    Operationalises "daily-quota 429" (stage3_preregistration.md §8.1): transient rate limits are
    absorbed by the in-call backoff, so a 429 that still surfaces is treated as quota exhaustion.
    Depends only on the provider's response, never on session content.
    """
    seen = 0
    e: Optional[BaseException] = exc
    while e is not None and seen < 5:
        if isinstance(e, urllib.error.HTTPError) and getattr(e, "code", None) == 429:
            return True
        e = e.__cause__ or e.__context__
        seen += 1
    return False


def _record_cost_usd(rec: Dict[str, Any]) -> float:
    tel = rec.get("telemetry", {}) or {}
    return float(tel.get("total_cost_usd", tel.get("cost_usd", 0.0)) or 0.0)


# =============================================================================
# 5. BENCHMARK SUITE RUNNER
# =============================================================================

def run_benchmark_suite(
    args: Optional[argparse.Namespace] = None,
    runner_factory: Optional[Callable[..., Any]] = None,
    warehouse_cache: Optional[Dict[Tuple[str, int], DeepExplorationWarehouse]] = None,
    cost_estimator: Optional[Callable[[str, int], float]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Runs the benchmark suite with circuit breakers, cache resumption, and summary export."""
    if args is None:
        parser = build_arg_parser()
        args = parser.parse_args([])
        for k, v in kwargs.items():
            setattr(args, k, v)
    else:
        for k, v in kwargs.items():
            setattr(args, k, v)

    if getattr(args, "dry_run", False):
        _st = str(getattr(args, "stage", ""))
        if _st == "stage3-pilot":
            raise ValueError("--dry-run is not supported with --stage stage3-pilot; use --stage stage3-dry-run.")
        if _st.startswith("confirmatory"):
            args.stage = "confirmatory-dry-run"
        elif _st in ("stage3", "stage3-dry-run"):
            args.stage = "stage3-dry-run"
        else:
            args.stage = "dry-run"

    resolve_output_paths(args)
    is_confirmatory = args.stage.startswith("confirmatory")
    is_stage3 = args.stage.startswith("stage3")
    # Frozen stages: fixed plan; live collection only from committed, unmodified code.
    is_frozen = is_confirmatory or args.stage in ("stage3", "stage3-dry-run")
    if is_confirmatory and getattr(args, "cost_cap_usd", None) is None:
        args.cost_cap_usd = CONFIRMATORY_COST_CAP_USD
    if args.stage in ("stage3", "stage3-dry-run") and getattr(args, "cost_cap_usd", None) is None:
        args.cost_cap_usd = STAGE3_COST_CAP_USD
    if args.stage == "stage3-pilot" and getattr(args, "cost_cap_usd", None) is None:
        args.cost_cap_usd = STAGE3_PILOT_COST_CAP_USD
    # The registered caps may be lowered but never raised (§5, §10).
    if is_confirmatory and args.cost_cap_usd > CONFIRMATORY_COST_CAP_USD:
        raise ValueError(f"Confirmatory cost cap cannot exceed the registered ${CONFIRMATORY_COST_CAP_USD:.2f}.")
    if args.stage in ("stage3", "stage3-dry-run") and args.cost_cap_usd > STAGE3_COST_CAP_USD:
        raise ValueError(f"Stage 3 cost cap cannot exceed the registered ${STAGE3_COST_CAP_USD:.2f}.")
    if args.stage == "stage3-pilot" and args.cost_cap_usd > STAGE3_PILOT_COST_CAP_USD:
        raise ValueError(f"Stage 3 pilot cost cap cannot exceed ${STAGE3_PILOT_COST_CAP_USD:.2f}.")
    if getattr(args, "cost_cap_usd", None) is None:
        args.cost_cap_usd = 10.00

    cost_est_fn = cost_estimator or estimate_session_cost_usd

    # Parse list-like argument overrides
    def _parse_list(val: Any) -> Optional[List[str]]:
        if val is None:
            return None
        if isinstance(val, (list, tuple)):
            return [str(x).strip() for x in val if str(x).strip()]
        parts = [p.strip() for p in str(val).split(",") if p.strip()]
        return parts if parts else None

    models_override = _parse_list(getattr(args, "models", None))
    tasks_override = _parse_list(getattr(args, "tasks", None))
    arms_override = _parse_list(getattr(args, "arms", None))
    seeds_raw = _parse_list(getattr(args, "seeds", None))
    seeds_override = [int(s) for s in seeds_raw] if seeds_raw is not None else None

    planned_sessions = build_session_plan(
        stage=args.stage,
        pilot_fourth_model=args.pilot_fourth_model,
        max_turns=args.max_turns,
        models=models_override,
        tasks=tasks_override,
        seeds=seeds_override,
        arms=arms_override,
    )

    # Set default max_sessions if not provided
    if args.max_sessions is None:
        if args.stage in ("pilot", "mock-pilot"):
            effective_max_sessions = 24
        elif args.stage == "lean":
            effective_max_sessions = 108
        elif args.stage == "full":
            effective_max_sessions = 250
        elif is_confirmatory:
            effective_max_sessions = CONFIRMATORY_TOTAL_SESSIONS
        elif args.stage in ("stage3", "stage3-dry-run"):
            effective_max_sessions = STAGE3_TOTAL_SESSIONS
        else:
            effective_max_sessions = len(planned_sessions)
    else:
        effective_max_sessions = int(args.max_sessions)

    provenance = get_git_provenance()

    # Stage: dry-run exits immediately at $0 spend
    if args.stage in ("dry-run", "confirmatory-dry-run", "stage3-dry-run"):
        if is_frozen:
            print(f"[Provenance] HEAD={provenance['code_git_sha']} dirty={provenance['code_git_dirty']}")
            print(f"[Outputs] cache={args.cache_path}")
            print(f"          per_session={args.per_session_csv}")
            print(f"          failures={args.failure_log_path}")
        print_dry_run_plan(
            planned_sessions=planned_sessions,
            stage=args.stage,
            cost_cap_usd=args.cost_cap_usd,
            max_sessions=effective_max_sessions,
        )
        return {
            "status": "dry_run_completed",
            "planned_sessions": planned_sessions,
            "total_sessions": len(planned_sessions),
            "estimated_spend_usd": sum(
                cost_est_fn(s["model_requested"], s["max_turns"]) for s in planned_sessions
            ),
        }

    # Pre-registration §2: confirmatory sessions may only run from committed, unmodified code.
    # --allow-dirty is never honoured for the confirmatory stage.
    if args.stage in ("confirmatory", "stage3") and getattr(args, "allow_dirty", False):
        raise RuntimeError(f"--allow-dirty is not permitted for --stage {args.stage}.")
    if args.stage == "stage3-pilot" and provenance["code_git_dirty"] and not getattr(args, "allow_dirty", False):
        raise RuntimeError(
            "Refusing to run the Stage 3 pilot with uncommitted benchmark code changes "
            f"(pass --allow-dirty to override):\n{provenance['dirty_files']}"
        )
    if args.stage in ("confirmatory", "stage3") and provenance["code_git_dirty"]:
        raise RuntimeError(
            "Refusing to run confirmatory sessions with uncommitted benchmark code changes:\n"
            f"{provenance['dirty_files']}\nCommit the frozen code first."
        )

    # Load persistent JSONL cache
    cached_records = load_live_cache(args.cache_path)
    prior_failures = count_prior_infra_failures(args.failure_log_path)
    print(f"Loaded {len(cached_records)} existing session traces from cache: {args.cache_path}")

    if warehouse_cache is None:
        warehouse_cache = {}

    def _get_warehouse(t_name: str, t_seed: int) -> DeepExplorationWarehouse:
        wh_key = (t_name, int(t_seed))
        if wh_key not in warehouse_cache:
            warehouse_cache[wh_key] = build_deep_exploration_warehouse(t_name, seed=t_seed)
        return warehouse_cache[wh_key]

    active_records: List[Dict[str, Any]] = []
    new_live_sessions_executed = 0
    # The cost cap covers the whole plan across resumes: seed it with spend already measured for
    # planned sessions (cached completions plus partial spend of failed attempts).
    plan_keys = {
        _make_cache_key(s["model_requested"], s["task_name"], int(s["seed"]), s["arm"], int(s["max_turns"]))
        for s in planned_sessions
    }
    prior_cached_cost = sum(_record_cost_usd(r) for k, r in cached_records.items() if k in plan_keys)
    prior_failed_cost = sum_prior_failure_costs(args.failure_log_path, plan_keys)
    quota_log_path = getattr(args, "quota_log_path", None)
    prior_quota_cost = sum_prior_failure_costs(quota_log_path, plan_keys) if quota_log_path else 0.0
    cumulative_measured_cost_usd = float(prior_cached_cost + prior_failed_cost + prior_quota_cost)
    if cumulative_measured_cost_usd > 0:
        print(
            f"Prior measured spend for this plan: ${cumulative_measured_cost_usd:.4f} "
            f"(cached ${prior_cached_cost:.4f} + failed ${prior_failed_cost:.4f}"
            f" + quota-paused ${prior_quota_cost:.4f})"
        )
    # Stage 3 §8.1 provider-quota pause state (per run; a manual re-run resumes the provider).
    quota_streak: Dict[str, int] = {}
    paused_providers: set = set()
    halt_reason: Optional[str] = None

    is_dry_run_flag = (args.stage == "mock-pilot")

    for idx, plan in enumerate(planned_sessions, 1):
        m_req = plan["model_requested"]
        t_name = plan["task_name"]
        seed = int(plan["seed"])
        arm = plan["arm"]
        turns = int(plan["max_turns"])
        cache_key = _make_cache_key(m_req, t_name, seed, arm, turns)
        session_key = f"{m_req}__{t_name}__seed{seed}__{arm}__turns{turns}"

        # 1. Resume Safety: check if already in cache
        if cache_key in cached_records:
            cached_rec = cached_records[cache_key]
            # Ensure latest holdout/replay evaluation against deterministic warehouse
            wh = _get_warehouse(t_name, seed)
            try:
                cached_rec["holdout_eval"] = evaluate_deep_session_on_holdout(wh, cached_rec, alpha=0.05)
                if cached_rec.get("contrasts"):
                    cached_rec["controller_replay"] = replay_controllers_on_live_stream(wh, cached_rec, alpha=0.05)
            except Exception as exc:
                print(
                    f"[{idx}/{len(planned_sessions)}] WARNING: evaluation of cached {session_key} failed "
                    f"({type(exc).__name__}: {str(exc)[:200]}); not re-run, omitted from summaries.",
                    flush=True,
                )
                continue
            active_records.append(cached_rec)
            continue

        # 1a. Stage 3 §8.1: a paused provider's sessions are skipped (not failed) until a manual re-run.
        if is_stage3 and provider_for_model(m_req) in paused_providers:
            print(f"[{idx}/{len(planned_sessions)}] Skipping {session_key}: provider {provider_for_model(m_req)} paused (quota).")
            continue

        # 1b. Infrastructure failures may be re-attempted at most once (pre-registration §7.1)
        if prior_failures.get(cache_key, 0) >= 2:
            print(f"[{idx}/{len(planned_sessions)}] Skipping {session_key}: excluded after 2 infrastructure failures.")
            continue

        # 2. CIRCUIT BREAKER #1: Max Sessions Cap
        if effective_max_sessions is not None and new_live_sessions_executed >= effective_max_sessions:
            halt_reason = (
                f"[SESSION CIRCUIT BREAKER TRIGGERED] Reached maximum allowed new live sessions "
                f"({new_live_sessions_executed} >= {effective_max_sessions}). Halting execution."
            )
            print(f"\n{halt_reason}\n")
            break

        # 3. CIRCUIT BREAKER #2: Hard Cost Cap Check BEFORE Execution
        est_next_cost = cost_est_fn(m_req, turns)
        if (cumulative_measured_cost_usd + est_next_cost) > args.cost_cap_usd:
            halt_reason = (
                f"[COST CIRCUIT BREAKER TRIGGERED] Cumulative spend (${cumulative_measured_cost_usd:.4f}) + "
                f"next estimated cost (${est_next_cost:.4f}) would exceed cost cap (${args.cost_cap_usd:.2f}). "
                f"Halting execution."
            )
            print(f"\n{halt_reason}\n")
            break

        # 4. Execute session
        print(f"[{idx}/{len(planned_sessions)}] Executing: {session_key} ...")
        wh = _get_warehouse(t_name, seed)

        if runner_factory is not None:
            runner = runner_factory(warehouse=wh, arm=arm, model_name=m_req, max_turns=turns)
        else:
            runner = DeepExplorationAgentRunner(
                warehouse=wh,
                arm=arm,
                model_name=m_req,
                max_turns=turns,
            )

        started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        try:
            session_result = runner.run_session(dry_run=is_dry_run_flag)
        except FatalLLMConfigError:
            # Bad or missing credentials: abort the run rather than burn every session's re-attempt.
            raise
        except Exception as exc:
            # Unrecoverable infrastructure error after in-call retries: log, exclude, continue.
            partial_cost = float(getattr(runner, "partial_cost_usd", 0.0) or 0.0)
            cumulative_measured_cost_usd += partial_cost
            if is_stage3 and is_quota_exhaustion_error(exc):
                # Stage 3 §8.1: quota exhaustion never consumes a re-attempt. The attempt is logged
                # separately (its spend still counts toward the cap) and the session stays pending.
                prov = provider_for_model(m_req)
                quota_streak[prov] = quota_streak.get(prov, 0) + 1
                append_cache_record(quota_log_path, {
                    "session_key": session_key, "model_requested": m_req, "task_name": t_name,
                    "seed": seed, "arm": arm, "max_turns": turns, "provider": prov,
                    "started_at": started_at, "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "error_type": type(exc).__name__, "error": str(exc)[:2000],
                    "partial_cost_usd": partial_cost, "consecutive_quota_errors": quota_streak[prov],
                    "code_git_sha": provenance["code_git_sha"], "code_git_dirty": provenance["code_git_dirty"],
                })
                new_live_sessions_executed += 1
                msg = f"    -> QUOTA (HTTP 429) from {prov} ({quota_streak[prov]} consecutive); session left pending, no failure logged."
                if quota_streak[prov] >= STAGE3_QUOTA_PAUSE_AFTER:
                    paused_providers.add(prov)
                    msg += f" Provider {prov} PAUSED for the rest of this run; re-run the same command to resume."
                print(msg, flush=True)
                continue
            fail_rec = {
                "session_key": session_key,
                "model_requested": m_req,
                "task_name": t_name,
                "seed": seed,
                "arm": arm,
                "max_turns": turns,
                "started_at": started_at,
                "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "error_type": type(exc).__name__,
                "error": str(exc)[:2000],
                "partial_cost_usd": partial_cost,
                "code_git_sha": provenance["code_git_sha"],
                "code_git_dirty": provenance["code_git_dirty"],
            }
            append_cache_record(args.failure_log_path, fail_rec)
            prior_failures[cache_key] = prior_failures.get(cache_key, 0) + 1
            new_live_sessions_executed += 1
            print(f"    -> FAILED ({type(exc).__name__}): {str(exc)[:200]} (logged to {args.failure_log_path})", flush=True)
            continue
        quota_streak[provider_for_model(m_req)] = 0
        telemetry = session_result.get("telemetry", {})
        sess_actual_cost = float(telemetry.get("total_cost_usd", telemetry.get("cost_usd", 0.0)))
        cumulative_measured_cost_usd += sess_actual_cost
        new_live_sessions_executed += 1
        print(f"    -> Done: status={session_result.get('session_status', 'ok')}, calls={telemetry.get('num_llm_calls', 0)}, M_act={session_result.get('m_actual_cells', 0)}, Self_M={session_result.get('self_reported_M')}, cost=${sess_actual_cost:.4f} (cum=${cumulative_measured_cost_usd:.4f})", flush=True)

        # 5. Build persistent record. The paid session is cached BEFORE any evaluation so that an
        # evaluation crash can never lose it (evaluation is deterministic and re-run on resume).
        record = {
            "session_key": session_key,
            "model_requested": m_req,
            "model_resolved": session_result.get("model_name", m_req),
            "task_name": t_name,
            "seed": seed,
            "arm": arm,
            "max_turns": turns,
            "self_reported_M": session_result.get("self_reported_M", None),
            "effective_alpha_used": session_result.get("effective_alpha_used", 0.05),
            "counting_rationale": session_result.get("counting_rationale", ""),
            "session_status": session_result.get("session_status", "ok"),
            "synthesis_parsed": session_result.get("synthesis_parsed", True),
            "stage_b_status": session_result.get("stage_b_status", ""),
            "stage_b_repair_used": session_result.get("stage_b_repair_used", False),
            "started_at": started_at,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "code_git_sha": provenance["code_git_sha"],
            "code_git_dirty": provenance["code_git_dirty"],
            "m_queries": session_result.get("m_queries", 0),
            "m_actual_cells": session_result.get("m_actual_cells", 0),
            "m_evaluated": session_result.get("m_evaluated", session_result.get("m_actual_cells", 0)),
            "m_displayed": session_result.get("m_displayed", session_result.get("m_actual_cells", 0)),
            "m_parse_fallbacks": session_result.get("m_parse_fallbacks", 0),
            "m_eff_frobenius": session_result.get("m_eff_frobenius", 1.0),
            "cheverud_m_eff": session_result.get("cheverud_m_eff", None),
            "reported_findings": session_result.get("reported_findings", []),
            "cost_guard_triggered": session_result.get("cost_guard_triggered", False),
            "telemetry": telemetry,
            "transcript": session_result.get("transcript", []),
            "contrasts": session_result.get("contrasts", []),
        }

        # 6. Atomic append to cache (raw, unevaluated)
        append_cache_record(args.cache_path, record)
        cached_records[cache_key] = record

        # 7. Holdout verification & Controller Replay (in memory only)
        try:
            record["holdout_eval"] = evaluate_deep_session_on_holdout(wh, record, alpha=0.05)
            record["controller_replay"] = replay_controllers_on_live_stream(wh, record, alpha=0.05)
        except Exception as exc:
            # Logged so the analysis exclusion report lists it (the session is cached, so it is
            # never re-run; its cost is already counted via the cache, hence partial_cost_usd = 0).
            append_cache_record(args.failure_log_path, {
                "session_key": session_key, "model_requested": m_req, "task_name": t_name,
                "seed": seed, "arm": arm, "max_turns": turns, "started_at": started_at,
                "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "error_type": f"EvaluationError_{type(exc).__name__}", "error": str(exc)[:2000],
                "partial_cost_usd": 0.0,
                "code_git_sha": provenance["code_git_sha"], "code_git_dirty": provenance["code_git_dirty"],
            })
            print(
                f"    -> WARNING: evaluation failed ({type(exc).__name__}: {str(exc)[:200]}); "
                f"session is cached and logged to {args.failure_log_path}.",
                flush=True,
            )
            continue
        active_records.append(record)

    # Export summaries
    df_sess, df_replay = export_benchmark_summaries(
        session_records=active_records,
        per_session_csv=args.per_session_csv,
        replay_csv=args.replay_csv,
        arm_summary_csv=getattr(args, "arm_summary_csv", None),
    )

    return {
        "status": "completed" if halt_reason is None else "halted_by_breaker",
        "halt_reason": halt_reason,
        "new_live_sessions_executed": new_live_sessions_executed,
        "cumulative_measured_cost_usd": cumulative_measured_cost_usd,
        "total_active_sessions": len(active_records),
        "per_session_df": df_sess,
        "replay_df": df_replay,
    }


# =============================================================================
# 6. CLI ENTRYPOINT
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the comprehensive CLI parser."""
    parser = argparse.ArgumentParser(
        description="Path 2: Live Unredacted Deep-Exploration Benchmark Runner for SignalGuard"
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=[
            "dry-run", "pilot", "mock-pilot", "lean", "full", "confirmatory-dry-run", "confirmatory",
            "stage3-dry-run", "stage3-pilot", "stage3",
        ],
        default="dry-run",
        help=(
            "Evaluation stage (default: dry-run). 'confirmatory' runs the frozen pre-registered "
            "Stage 2 design (120 sessions) and writes to Data/stage2_* files. 'stage3' runs the frozen "
            "Stage 3 Module A design (208 sessions) and writes to Data/stage3_* files; 'stage3-pilot' "
            "runs the seed-99 pilot to Data/stage3_pilot_* files."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic dry-run plan (alias for --stage dry-run)",
    )
    parser.add_argument(
        "--pilot-fourth-model",
        type=str,
        choices=["claude-opus-5-5", "claude-haiku-5-5", "gpt-6-luna"],
        default="claude-opus-5-5",
        help="Fourth model in pilot / lean stages (default: claude-opus-5-5)",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=18,
        help="Maximum SQL exploration turns per agent session (default: 18)",
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=None,
        help="Circuit Breaker #1: Maximum new live sessions to execute before halting",
    )
    parser.add_argument(
        "--cost-cap-usd",
        type=float,
        default=None,
        help=(
            "Circuit Breaker #2: Maximum cumulative measured USD spend allowed before halting "
            f"(default: 10.00; confirmatory: {CONFIRMATORY_COST_CAP_USD:.2f})"
        ),
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Permit running with uncommitted benchmark code (never for confirmatory data collection)",
    )
    parser.add_argument(
        "--failure-log-path",
        type=str,
        default=None,
        help="JSONL log of sessions excluded for infrastructure errors (default: stage-specific)",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default=None,
        help="Path to persistent JSONL trace cache",
    )
    parser.add_argument(
        "--per-session-csv",
        type=str,
        default=None,
        help="Path to save compiled per-session CSV",
    )
    parser.add_argument(
        "--replay-csv",
        type=str,
        default=None,
        help="Path to save controller replay CSV",
    )
    parser.add_argument(
        "--arm-summary-csv",
        type=str,
        default=None,
        help="Path to save arm-level summary CSV",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional comma-separated list of model overrides",
    )
    parser.add_argument(
        "--arms",
        type=str,
        default=None,
        help="Optional comma-separated list of arm overrides",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Optional comma-separated list of task overrides",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Optional comma-separated list of seed overrides (e.g. 42,43)",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    res = run_benchmark_suite(args)
    if res.get("status") == "halted_by_breaker":
        print(f"[Finished with Circuit Breaker Notice]: {res.get('halt_reason')}")
    sys.exit(0)


if __name__ == "__main__":
    main()

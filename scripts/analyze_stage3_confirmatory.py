"""Frozen confirmatory analysis for Stage 3 Module A (paper/stage3_preregistration.md).

Implements Module A only. Modules B (B1, manipulation check) and C (C1) are out of scope for this
script and are reported as such.

Family R (alpha = 0.05, one test, no correction):
  R1  null-failure rate: A1 unassisted_analyst > A4 signalguard_live   (one-sided Fisher exact)
      with Stage 2 sensitivity analyses S1 (model-stratified exact test) and S2 (per-model table)

Family M (alpha = 0.05, Holm over {M1, M2, M3}):
  M1  null-failure rate: A3 statistician_with_stats > A4 signalguard_live   (one-sided Fisher exact)
  M2  unique-signal recall: A4 > A3   (paired sign-flip, Monte Carlo, 200,000 sign vectors)
  M3  unique-signal recall: A4 > A2 statistician_strong   (same test as M2)

Complete-cell rule (§8.3), applied per family:
  R1, M1: (model, seed) null cells where A1, A3 and A4 all have session_status == "ok".
  M2, M3: (model, seed) signal cells where A2, A3 and A4 all have session_status == "ok".

Also reported: the 90% CI for mean (A4 - A3) recall used by the §9 interpretation rule, the §9
rows that apply, per-arm and per-model descriptive tables, the "A2 or A3 null failures >= 3/28"
descriptive flag, A3 self-reported M vs M_evaluated, A2/A3 counting rationales, Stage 2 secondary
endpoints per arm (§11), a matched-stream controller-replay summary, Table S3-1 and Figure S3-1.

Definitions reused from the frozen Stage 2 analysis (scripts/analyze_stage2_confirmatory.py),
imported, not copied: null failure (>= 1 reported finding), one-sided Fisher exact, the S1
stratified exact test, Holm adjustment (NaN handling included), percentile bootstrap CI, the
failure-log loader and failure-only exclusions. Unique-signal recall, collinear-alias
deduplication, zero-finding sessions (recall 0) and ties are computed upstream by the benchmark
runner into the per-session column `unique_signal_recall`, exactly as in Stage 2.

This script must be committed before data collection and not modified afterwards.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_stage2_confirmatory import (  # noqa: E402
    failure_only_exclusions,
    fisher_one_sided,
    holm_adjust,
    load_failure_log,
    null_failure_flags,
    percentile_bootstrap_ci,
    stratified_exact_one_sided,
)

# =============================================================================
# Frozen plan constants (pre-registration §3, §4.1, §4.2)
# =============================================================================

NULL_TASK = "deep_confounded_null_mart"
SIGNAL_TASK = "deep_seeded_multisignal_mart"
NULL_SEEDS = (50, 51, 52, 53, 54, 55, 56)
SIGNAL_SEEDS = (47, 48, 49, 50, 51, 52, 53, 54)
PILOT_SEED = 99

A1 = "unassisted_analyst"
A2 = "statistician_strong"
A3 = "statistician_with_stats"
A4 = "signalguard_live"
ARMS = (A1, A2, A3, A4)
ARM_LABELS = {A1: "A1 Unassisted", A2: "A2 Statistician (strong)", A3: "A3 Statistician + stats", A4: "A4 SignalGuard"}

ALL_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "gpt-6.1-sol", "gemini-3.5-flash-lite")
CORE_MODELS = ("claude-sonnet-5-5", "gpt-6.1-sol", "gemini-3.5-flash-lite")
PLAN_MODELS = {NULL_TASK: ALL_MODELS, SIGNAL_TASK: CORE_MODELS}
PLAN_SEEDS = {NULL_TASK: NULL_SEEDS, SIGNAL_TASK: SIGNAL_SEEDS}

NULL_FAMILY_ARMS = (A1, A3, A4)   # R1, M1 (§8.3)
SIGNAL_FAMILY_ARMS = (A2, A3, A4)  # M2, M3 (§8.3)

ALPHA = 0.05
SIGN_FLIP_RESAMPLES = 200_000
SIGN_FLIP_SEED = 20261106
CI_LEVEL = 0.90
CI_BOOTSTRAP_RESAMPLES = 10_000
CI_BOOTSTRAP_SEED = 20261106
EQUIVALENCE_BOUND = 0.10  # §9: 90% CI for mean (A4 - A3) recall within +/-0.10
A3_SAFE_MAX_FAILURES = 2  # §9: "A3 has <= 2/28 null failures"
DESCRIPTIVE_FAILURE_FLAG = 3  # §9: "A2 or A3 null failures >= 3/28"
UNIQUE_PLANTED_SIGNALS = 6  # source: scripts/run_deep_exploration_benchmark.py::_aggregate_arm_slice
TIE_TOL = 1e-12  # same tolerance as Stage 2 sign_flip_exact_p

KEY_COLS = ["model_requested", "task_name", "seed", "arm"]


# =============================================================================
# Data preparation
# =============================================================================

def _truthy(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["true", "1"])


def prepare_in_plan(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Drops rows outside the Module A plan and applies session-level exclusions.

    Returns (in_plan, dropped). `in_plan` keeps every in-plan session (any status) after
    de-duplication (last record per (model, task, seed, arm) wins, as in Stage 2) and the Stage 2
    dirty-code exclusion. `dropped` lists rows removed for being outside the plan: the pilot seed
    99 (§3, §10) and any task, arm, model or seed not in §3/§4.
    """
    d = df.copy()
    if "session_status" not in d.columns:
        d["session_status"] = "ok"
    d["session_status"] = d["session_status"].fillna("ok").astype(str)
    d["seed"] = pd.to_numeric(d["seed"], errors="coerce")

    reasons: List[Optional[str]] = []
    for task, seed, model, arm in zip(d["task_name"], d["seed"], d["model_requested"], d["arm"]):
        if pd.notna(seed) and int(seed) == PILOT_SEED:
            reasons.append("pilot_seed_99_excluded")
        elif task not in PLAN_SEEDS:
            reasons.append("out_of_plan_task")
        elif arm not in ARMS:
            reasons.append("out_of_plan_arm")
        elif model not in PLAN_MODELS[task]:
            reasons.append("out_of_plan_model")
        elif pd.isna(seed) or int(seed) not in PLAN_SEEDS[task]:
            reasons.append("out_of_plan_seed")
        else:
            reasons.append(None)
    d["_drop_reason"] = reasons
    dropped = d[d["_drop_reason"].notna()].copy()
    dropped = dropped.assign(exclusion_reason=dropped["_drop_reason"])[KEY_COLS + ["exclusion_reason"]]

    keep = d[d["_drop_reason"].isna()].drop(columns="_drop_reason").copy()
    keep["seed"] = keep["seed"].astype(int)
    dup_mask = keep.duplicated(subset=KEY_COLS, keep="last")
    superseded = keep[dup_mask].assign(exclusion_reason="superseded_duplicate")[KEY_COLS + ["exclusion_reason"]]
    keep = keep[~dup_mask].copy()
    # Stage 2 §2 (carried over by Stage 3 §8): sessions produced from uncommitted code are excluded.
    if "code_git_dirty" in keep.columns:
        dirty = _truthy(keep["code_git_dirty"])
        keep.loc[dirty & (keep["session_status"] == "ok"), "session_status"] = "excluded_dirty_code"
    dropped = pd.concat([dropped, superseded], ignore_index=True)
    dropped["seed"] = pd.to_numeric(dropped["seed"], errors="coerce")
    return keep.reset_index(drop=True), dropped


def family_cells(
    in_plan: pd.DataFrame, task: str, arms: Sequence[str]
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Complete-cell rule for one family (§8.3; generalises Stage 2 `prepare_sessions`).

    A planned (model, seed) cell enters the family only if every arm in `arms` has
    session_status == "ok". Returns (analysed sessions of those arms, per-cell report covering
    every planned cell, complete or not, with the arms that blocked it).
    """
    sub = in_plan[(in_plan["task_name"] == task) & (in_plan["arm"].isin(list(arms)))]
    status = {(m, int(s), a): st for m, s, a, st in zip(sub["model_requested"], sub["seed"], sub["arm"], sub["session_status"])}
    complete: Set[Tuple[str, int]] = set()
    report: List[Dict[str, Any]] = []
    for model in PLAN_MODELS[task]:
        for seed in PLAN_SEEDS[task]:
            blockers = {a: status.get((model, seed, a), "missing") for a in arms}
            blockers = {a: st for a, st in blockers.items() if st != "ok"}
            if not blockers:
                complete.add((model, seed))
            report.append({
                "model_requested": model, "seed": seed, "complete": not blockers,
                "blocking_arms": "; ".join(f"{a}={st}" for a, st in blockers.items()),
            })
    mask = np.array(
        [(m, int(s)) in complete and st == "ok" for m, s, st in zip(sub["model_requested"], sub["seed"], sub["session_status"])],
        dtype=bool,
    )
    return sub[mask].copy(), report


def ok_sessions(in_plan: pd.DataFrame, task: str) -> pd.DataFrame:
    """All analysable in-plan sessions for a task, without the complete-cell rule (descriptive)."""
    return in_plan[(in_plan["task_name"] == task) & (in_plan["session_status"] == "ok")].copy()


# =============================================================================
# Null-failure tests (R1, M1)
# =============================================================================

def _arm_kn(frame: pd.DataFrame, arm: str) -> Tuple[int, int]:
    a = frame[frame["arm"] == arm]
    return int(null_failure_flags(a).sum()) if len(a) else 0, int(len(a))


def fisher_test(null_cells: pd.DataFrame, hi_arm: str, lo_arm: str) -> Dict[str, Any]:
    """One-sided Fisher exact, rate(hi_arm) > rate(lo_arm), pooled; S1 stratified by model; S2 table."""
    k1, n1 = _arm_kn(null_cells, hi_arm)
    k2, n2 = _arm_kn(null_cells, lo_arm)
    strata = []
    per_model = []
    for m in sorted(null_cells["model_requested"].unique()):
        dm = null_cells[null_cells["model_requested"] == m]
        km1, nm1 = _arm_kn(dm, hi_arm)
        km2, nm2 = _arm_kn(dm, lo_arm)
        strata.append((km1, nm1, km2, nm2))
        per_model.append({"model_requested": m, f"{hi_arm}_k_n": [km1, nm1], f"{lo_arm}_k_n": [km2, nm2]})
    rate = lambda k, n: k / n if n else float("nan")  # noqa: E731
    return {
        "test": "one-sided Fisher exact (pooled 2x2)",
        "higher_arm": hi_arm,
        "lower_arm": lo_arm,
        "higher_k_n": [k1, n1],
        "lower_k_n": [k2, n2],
        "n_cells": int(null_cells[["model_requested", "seed"]].drop_duplicates().shape[0]),
        "rate_difference": rate(k1, n1) - rate(k2, n2),
        "p_raw": fisher_one_sided(k1, n1, k2, n2),
        "S1_stratified_exact_p": stratified_exact_one_sided(strata) if strata else float("nan"),
        "S2_per_model": per_model,
    }


# =============================================================================
# Recall tests (M2, M3)
# =============================================================================

def sign_flip_mc_p(d: np.ndarray, n_resamples: int = SIGN_FLIP_RESAMPLES, seed: int = SIGN_FLIP_SEED) -> Dict[str, float]:
    """Monte Carlo one-sided paired sign-flip test of H0: E[d] <= 0 vs E[d] > 0.

    Statistic T = mean(d). Each of the `n_resamples` sign vectors is drawn i.i.d. uniform on
    {-1, +1}^n from `numpy.random.default_rng(seed)` (a fresh generator per call, so every test is
    independently reproducible). Convention:

        p = (1 + #{b : T*_b >= T_obs - 1e-12}) / (1 + B)

    This is the Monte Carlo analogue of the Stage 2 exact test (`sign_flip_exact_p`), which counts
    ties (same 1e-12 tolerance) and includes the observed sign vector among the 2^n enumerated
    vectors; the "+1" adds the observed vector, which keeps the test valid. The Monte Carlo SE is
    sqrt(p_hat (1 - p_hat) / B) with p_hat = #{T* >= T_obs} / B. If every difference is zero, every
    T* equals T_obs and p = 1.
    """
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0:
        return {"p": float("nan"), "mc_se": float("nan"), "t_obs": float("nan"), "n_exceed": 0, "B": int(n_resamples)}
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, size=(n_resamples, n), dtype=np.int8) * 2 - 1
    t_star = (signs * d[None, :]).mean(axis=1)
    t_obs = float(d.mean())
    n_exceed = int(np.sum(t_star >= t_obs - TIE_TOL))
    p_hat = n_exceed / n_resamples
    return {
        "p": (1 + n_exceed) / (1 + n_resamples),
        "mc_se": float(np.sqrt(p_hat * (1.0 - p_hat) / n_resamples)),
        "t_obs": t_obs,
        "n_exceed": n_exceed,
        "B": int(n_resamples),
    }


def recall_pairs(signal_cells: pd.DataFrame, hi_arm: str, lo_arm: str) -> pd.DataFrame:
    col = "unique_signal_recall" if "unique_signal_recall" in signal_cells.columns else "signal_recall"
    piv = signal_cells.pivot_table(index=["model_requested", "seed"], columns="arm", values=col, aggfunc="first")
    for arm in (hi_arm, lo_arm):
        if arm not in piv.columns:
            piv[arm] = np.nan
    piv = piv.dropna(subset=[hi_arm, lo_arm])
    out = piv[[hi_arm, lo_arm]].copy()
    out["d"] = out[hi_arm] - out[lo_arm]
    return out


def sign_flip_test(signal_cells: pd.DataFrame, hi_arm: str, lo_arm: str) -> Dict[str, Any]:
    pairs = recall_pairs(signal_cells, hi_arm, lo_arm)
    d = pairs["d"].to_numpy(dtype=float)
    sf = sign_flip_mc_p(d)
    return {
        "test": f"paired sign-flip, Monte Carlo B={SIGN_FLIP_RESAMPLES}, rng seed {SIGN_FLIP_SEED}",
        "higher_arm": hi_arm,
        "lower_arm": lo_arm,
        "n_pairs": int(len(d)),
        "mean_difference": float(d.mean()) if len(d) else float("nan"),
        "p_raw": sf["p"],
        "mc_se": sf["mc_se"],
        "n_exceed": sf["n_exceed"],
        "pairs": [
            {"model": m, "seed": int(s), f"recall_{hi_arm}": float(r[hi_arm]), f"recall_{lo_arm}": float(r[lo_arm])}
            for (m, s), r in pairs.iterrows()
        ],
    }


def recall_difference_ci(signal_cells: pd.DataFrame, hi_arm: str = A4, lo_arm: str = A3) -> Dict[str, Any]:
    """90% CI for mean paired recall difference (hi - lo), for the §9 rule.

    Method: percentile bootstrap over (model, seed) pairs, 10,000 resamples,
    numpy.random.default_rng(20261106); the same estimator Stage 2 used for its H2 CI
    (`percentile_bootstrap_ci`), with a Stage 3 seed.
    """
    d = recall_pairs(signal_cells, hi_arm, lo_arm)["d"].to_numpy(dtype=float)
    lo, hi = percentile_bootstrap_ci(d, level=CI_LEVEL, n_boot=CI_BOOTSTRAP_RESAMPLES, seed=CI_BOOTSTRAP_SEED)
    within = bool(len(d) > 0 and lo >= -EQUIVALENCE_BOUND and hi <= EQUIVALENCE_BOUND)
    return {
        "method": f"percentile bootstrap, {CI_BOOTSTRAP_RESAMPLES} resamples, rng seed {CI_BOOTSTRAP_SEED}",
        "level": CI_LEVEL,
        "n_pairs": int(len(d)),
        "mean_difference": float(d.mean()) if len(d) else float("nan"),
        "ci": [lo, hi],
        "within_pm_0_10": within,
    }


# =============================================================================
# §9 interpretation
# =============================================================================

def interpret(res: Dict[str, Any]) -> List[str]:
    """Returns the §9 rows that apply to Module A (verbatim wording, with any caveat)."""
    t = res["tests"]
    rows: List[str] = []
    rows.append("R1 rejected: The Stage 2 null-mart result replicated on new seeds." if t["R1"]["reject"]
                else "R1 not rejected: Stage 2's null-mart result did not replicate; this is reported in the abstract.")

    m1, m2 = t["M1"]["reject"], t["M2"]["reject"]
    ci = res["ledger_ci"]
    # Both A3 thresholds in §9 ("<= 2/28" and ">= 3/28") use the same set: all ok in-plan null A3
    # sessions (stage3_preregistration.md §7.2), so the two rows can never both apply.
    a3_row = next(r for r in res["descriptive"]["null_failures_by_arm"] if r["arm"] == A3)
    a3_k, a3_n = int(a3_row["failures"]), int(a3_row["sessions"])
    if m1 or m2:
        rows.append("M1 or M2 rejected: The session ledger adds measurable value beyond giving the agent computed "
                    "stratified statistics, within the A3-A4 contrast as disclosed in §4.2.")
    elif ci["n_pairs"] == 0:
        rows.append("Neither M1 nor M2 rejected; the 90% CI is not evaluable (no complete signal pairs). No §9 row applies.")
    elif not ci["within_pm_0_10"]:
        rows.append("Neither rejected, CI wider than +/-0.10: Inconclusive about the ledger's added value.")
    elif a3_k <= A3_SAFE_MAX_FAILURES:
        note = "" if a3_n == 28 else f" (A3 analysed n = {a3_n}, not 28)"
        rows.append("Neither M1 nor M2 rejected, A3 has <= 2/28 null failures and the 90% CI lies within +/-0.10: "
                    "The benefit observed in Stage 2 is attributable to giving the agent computed statistics; the "
                    f"ledger's added value is not demonstrated. The paper's headline is revised accordingly.{note}")
    else:
        rows.append(f"Neither rejected, CI within +/-0.10, but A3 has >= 3/28 null failures ({a3_k}/{a3_n}): "
                    "Inconclusive about the ledger's added value; A3's failures are reported under the row below.")

    rows.append("M3 rejected: SignalGuard's recall advantage over a prompted statistician holds for a stronger prompt."
                if t["M3"]["reject"] else
                "M3 not rejected: Stage 2's low statistician recall may have been a prompt artefact; the paper's "
                "recall claim is limited to Stage 2's prompt.")

    flag = res["descriptive"]["a2_a3_failure_flag"]
    if flag["triggered"]:
        rows.append("A2 or A3 null failures >= 3/28: Reported as evidence that procedural prompting does not by itself "
                    f"prevent false findings (descriptive; not a confirmatory test). [{flag['detail']}]")
    rows.append("B1 and C1 (Modules B and C) are out of scope for this script.")
    return rows


# =============================================================================
# Descriptive and secondary endpoints
# =============================================================================

def wilson_ci(k: int, n: int) -> Tuple[float, float]:
    """95% Wilson interval. Copied from scripts/run_deep_exploration_benchmark.py::compute_wilson_ci."""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z ** 2 / n
    center = (p + z ** 2 / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z ** 2 / (4.0 * n ** 2)) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def _recall_col(df: pd.DataFrame) -> str:
    return "unique_signal_recall" if "unique_signal_recall" in df.columns else "signal_recall"


def per_arm_null(null_ok: pd.DataFrame) -> List[Dict[str, Any]]:
    out = []
    for arm in ARMS:
        k, n = _arm_kn(null_ok, arm)
        lo, hi = wilson_ci(k, n)
        out.append({"arm": arm, "failures": k, "sessions": n, "rate": k / n if n else float("nan"), "ci95": [lo, hi]})
    return out


def per_arm_recall(sig_ok: pd.DataFrame) -> List[Dict[str, Any]]:
    col = _recall_col(sig_ok)
    out = []
    for arm in ARMS:
        a = sig_ok[sig_ok["arm"] == arm]
        n = len(a)
        if n and "n_unique_signals_recovered" in a.columns:
            ci = wilson_ci(int(a["n_unique_signals_recovered"].fillna(0).sum()), UNIQUE_PLANTED_SIGNALS * n)
        else:
            ci = (float("nan"), float("nan"))
        out.append({"arm": arm, "sessions": n, "mean_recall": float(a[col].mean()) if n else float("nan"), "ci95": list(ci)})
    return out


def per_model_null(null_ok: pd.DataFrame) -> List[Dict[str, Any]]:
    d = null_ok.assign(fail=null_failure_flags(null_ok))
    g = d.groupby(["model_requested", "arm"])["fail"].agg(failures="sum", sessions="count").reset_index()
    return g.to_dict(orient="records")


def per_model_recall(sig_ok: pd.DataFrame) -> List[Dict[str, Any]]:
    col = _recall_col(sig_ok)
    g = sig_ok.groupby(["model_requested", "arm"])[col].agg(mean_recall="mean", sessions="count").reset_index()
    return g.to_dict(orient="records")


def secondary_endpoints(ok_all: pd.DataFrame) -> List[Dict[str, Any]]:
    """Stage 2 secondary endpoints per arm over all analysable in-plan sessions (§11).

    Definitions follow scripts/run_deep_exploration_benchmark.py::_aggregate_arm_slice:
    pooled holdout FDR = sum(n_false_discoveries) / sum(n_reported); pooled exact DGP FDR =
    round(sum(exact_dgp_fdr * n_reported)) / sum(n_reported); decision-time Bonferroni pass
    fraction = mean over sessions with a value; self-count ratio = median of
    self_reported_M / max(1, m_evaluated) (`reporting_ratio_evaluated`), missing self-reports
    excluded (never coerced to 0).
    """
    out = []
    for arm in ARMS:
        a = ok_all[ok_all["arm"] == arm]
        rep = int(a["n_reported"].fillna(0).sum()) if "n_reported" in a.columns else 0
        fd = int(a["n_false_discoveries"].fillna(0).sum()) if "n_false_discoveries" in a.columns else 0
        dgp = int(np.round((a["exact_dgp_fdr"].fillna(0) * a["n_reported"].fillna(0)).sum())) if "exact_dgp_fdr" in a.columns else 0
        bonf = a["decision_time_bonf_pass_frac"].dropna() if "decision_time_bonf_pass_frac" in a.columns else pd.Series(dtype=float)
        if "self_reported_M" in a.columns and "m_evaluated" in a.columns:
            sm = pd.to_numeric(a["self_reported_M"], errors="coerce")
            ratio = (sm / a["m_evaluated"].clip(lower=1)).dropna()
        else:
            ratio = pd.Series(dtype=float)
        out.append({
            "arm": arm,
            "sessions": int(len(a)),
            "n_reported": rep,
            "pooled_holdout_fdr": fd / rep if rep else float("nan"),
            "pooled_holdout_fdr_ci95": list(wilson_ci(fd, rep)),
            "pooled_exact_dgp_fdr": dgp / rep if rep else float("nan"),
            "pooled_exact_dgp_fdr_ci95": list(wilson_ci(dgp, rep)),
            "mean_decision_time_bonf_pass_frac": float(bonf.mean()) if len(bonf) else float("nan"),
            "median_self_count_ratio": float(ratio.median()) if len(ratio) else float("nan"),
            "self_count_ratio_n": int(len(ratio)),
        })
    return out


def a3_self_count(in_ok: pd.DataFrame) -> Dict[str, Any]:
    """A3 self-reported M against M_evaluated, per session and summarised (§11)."""
    a = in_ok[in_ok["arm"] == A3]
    rows = []
    for _, r in a.iterrows():
        sm = pd.to_numeric(pd.Series([r.get("self_reported_M")]), errors="coerce").iloc[0]
        me = r.get("m_evaluated", np.nan)
        rows.append({
            "model": r["model_requested"], "task": r["task_name"], "seed": int(r["seed"]),
            "self_reported_M": None if pd.isna(sm) else float(sm),
            "m_evaluated": None if pd.isna(me) else float(me),
            "ratio": None if (pd.isna(sm) or pd.isna(me)) else float(sm / max(1.0, float(me))),
        })
    ratios = np.array([x["ratio"] for x in rows if x["ratio"] is not None], dtype=float)
    return {
        "sessions": rows,
        "n_sessions": len(rows),
        "n_missing_self_report": int(sum(x["self_reported_M"] is None for x in rows)),
        "median_ratio": float(np.median(ratios)) if len(ratios) else float("nan"),
        "frac_within_0_5_to_2": float(np.mean((ratios >= 0.5) & (ratios <= 2.0))) if len(ratios) else float("nan"),
    }


def counting_rationales(in_ok: pd.DataFrame) -> List[Dict[str, Any]]:
    """A2 and A3 stated adjustment method (`counting_rationale`), listed verbatim (§11)."""
    if "counting_rationale" not in in_ok.columns:
        return []
    a = in_ok[in_ok["arm"].isin([A2, A3])].sort_values(["arm", "task_name", "model_requested", "seed"])
    return [
        {"arm": r["arm"], "task": r["task_name"], "model": r["model_requested"], "seed": int(r["seed"]),
         "counting_rationale": "" if pd.isna(r["counting_rationale"]) else str(r["counting_rationale"])}
        for _, r in a.iterrows()
    ]


def replay_summary(replay: Optional[pd.DataFrame], in_ok: pd.DataFrame) -> List[Dict[str, Any]]:
    """Matched-stream controller replay over analysable in-plan Stage 3 streams (§11)."""
    if replay is None or replay.empty or "controller_name" not in replay.columns:
        return []
    keys = set(in_ok["session_key"]) if "session_key" in in_ok.columns else set()
    r = replay[replay["session_key"].isin(keys)] if keys and "session_key" in replay.columns else replay.iloc[0:0]
    out = []
    for (ctrl, arm), g in r.groupby(["controller_name", "session_arm"]):
        nul = g[g["task_name"] == NULL_TASK]
        sig = g[g["task_name"] == SIGNAL_TASK]
        col = _recall_col(sig) if len(sig) else None
        out.append({
            "controller": ctrl, "session_arm": arm,
            "null_failures": int((nul["n_reported"].fillna(0) > 0).sum()), "null_streams": int(len(nul)),
            "mean_recall": float(sig[col].mean()) if (col and col in sig.columns and len(sig)) else float("nan"),
            "signal_streams": int(len(sig)),
        })
    return out


# =============================================================================
# Driver
# =============================================================================

def run_analysis(
    df: pd.DataFrame,
    failures: Optional[pd.DataFrame] = None,
    replay: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    in_plan, dropped = prepare_in_plan(df)
    null_cells, null_cell_report = family_cells(in_plan, NULL_TASK, NULL_FAMILY_ARMS)
    sig_cells, sig_cell_report = family_cells(in_plan, SIGNAL_TASK, SIGNAL_FAMILY_ARMS)

    r1 = fisher_test(null_cells, A1, A4)
    m1 = fisher_test(null_cells, A3, A4)
    m2 = sign_flip_test(sig_cells, A4, A3)
    m3 = sign_flip_test(sig_cells, A4, A2)

    r1["family"], r1["p_adjusted"] = "R", r1["p_raw"]
    r1["reject"] = bool(not np.isnan(r1["p_raw"]) and r1["p_raw"] < ALPHA)
    holm = holm_adjust({"M1": m1["p_raw"], "M2": m2["p_raw"], "M3": m3["p_raw"]})
    for name, t in (("M1", m1), ("M2", m2), ("M3", m3)):
        t["family"] = "M"
        t["p_adjusted"] = holm[name]
        t["reject"] = bool(not np.isnan(holm[name]) and holm[name] < ALPHA)

    null_ok = ok_sessions(in_plan, NULL_TASK)
    sig_ok = ok_sessions(in_plan, SIGNAL_TASK)
    in_ok = in_plan[in_plan["session_status"] == "ok"]
    null_desc = per_arm_null(null_ok)
    by_arm = {r["arm"]: r for r in null_desc}
    flagged = [a for a in (A2, A3) if by_arm[a]["failures"] >= DESCRIPTIVE_FAILURE_FLAG]

    # Exclusion report: out-of-plan rows, in-plan non-ok sessions, failure-log-only sessions.
    non_ok = in_plan[in_plan["session_status"] != "ok"]
    non_ok = non_ok.assign(exclusion_reason=non_ok["session_status"])[KEY_COLS + ["exclusion_reason"]]
    fail_only = failure_only_exclusions(df, failures if failures is not None else load_failure_log(None))
    fail_only = fail_only.rename(columns={"task": "task_name"})
    if not fail_only.empty:
        in_plan_fail = [
            seed != PILOT_SEED and task in PLAN_SEEDS and arm in ARMS and model in PLAN_MODELS[task] and seed in PLAN_SEEDS[task]
            for model, task, seed, arm in zip(fail_only["model_requested"], fail_only["task_name"], fail_only["seed"], fail_only["arm"])
        ]
        fail_only = fail_only[np.array(in_plan_fail, dtype=bool)]
    exclusions = pd.concat([dropped, non_ok, fail_only[KEY_COLS + ["exclusion_reason"]]], ignore_index=True)

    res: Dict[str, Any] = {
        "protocol": "paper/stage3_preregistration.md (Module A: R1, M1-M3)",
        "code_git_shas": sorted(df["code_git_sha"].dropna().astype(str).unique().tolist()) if "code_git_sha" in df.columns else [],
        "n_rows_input": int(len(df)),
        "n_null_family_cells": r1["n_cells"],
        "n_signal_family_cells": m2["n_pairs"],
        "tests": {"R1": r1, "M1": m1, "M2": m2, "M3": m3},
        "ledger_ci": recall_difference_ci(sig_cells, A4, A3),
        "cell_reports": {"null_R1_M1": null_cell_report, "signal_M2_M3": sig_cell_report},
        "exclusions": exclusions.to_dict(orient="records"),
        "descriptive": {
            "null_failures_by_arm": null_desc,
            "recall_by_arm": per_arm_recall(sig_ok),
            "null_failures_by_model": per_model_null(null_ok),
            "recall_by_model": per_model_recall(sig_ok),
            "null_family_cells_by_arm": per_arm_null(null_cells),
            "signal_family_cells_recall_by_arm": per_arm_recall(sig_cells),
            "a2_a3_failure_flag": {
                "triggered": bool(flagged),
                "arms": flagged,
                "detail": ", ".join(f"{a}: {by_arm[a]['failures']}/{by_arm[a]['sessions']}" for a in (A2, A3)),
            },
            "a3_self_reported_vs_evaluated": a3_self_count(in_ok),
            "counting_rationales": counting_rationales(in_ok),
        },
        "secondary_endpoints": secondary_endpoints(in_ok),
        "controller_replay": replay_summary(replay, in_ok),
    }
    res["interpretation"] = interpret(res)
    return res


def table_s3_1(res: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for name in ("R1", "M1", "M2", "M3"):
        t = res["tests"][name]
        if "higher_k_n" in t:
            n = f"{t['higher_k_n'][1]} vs {t['lower_k_n'][1]} sessions ({t['n_cells']} cells)"
            stat = f"{t['higher_k_n'][0]}/{t['higher_k_n'][1]} vs {t['lower_k_n'][0]}/{t['lower_k_n'][1]} (diff {t['rate_difference']:+.3f})"
            mc = float("nan")
        else:
            n = f"{t['n_pairs']} pairs"
            stat = f"mean d = {t['mean_difference']:+.3f}"
            mc = t["mc_se"]
        rows.append({
            "test": name, "family": t["family"], "contrast": f"{t['higher_arm']} > {t['lower_arm']}",
            "n": n, "statistic": stat, "p_raw": t["p_raw"], "mc_se": mc,
            "p_holm": t["p_adjusted"] if t["family"] == "M" else float("nan"),
            "decision": "reject H0" if t["reject"] else "do not reject",
        })
    return pd.DataFrame(rows)


def _fmt(x: Any, spec: str = ".4g") -> str:
    try:
        return "n/a" if x is None or np.isnan(x) else format(x, spec)
    except TypeError:
        return str(x)


def table_s3_1_markdown(tab: pd.DataFrame) -> str:
    lines = ["| Test | Family | Contrast | n | Statistic | Raw p | MC SE | Holm p | Decision |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        lines.append(f"| {r['test']} | {r['family']} | {r['contrast']} | {r['n']} | {r['statistic']} | "
                     f"{_fmt(r['p_raw'])} | {_fmt(r['mc_se'], '.2g')} | {_fmt(r['p_holm'])} | {r['decision']} |")
    return "\n".join(lines) + "\n"


def format_markdown(res: Dict[str, Any]) -> str:
    t = res["tests"]
    L = ["# Stage 3 Module A Confirmatory Analysis", "",
         f"Protocol: {res['protocol']}. Code SHAs: {', '.join(res['code_git_shas']) or 'n/a'}.", "",
         f"Null cells in R1/M1 (A1, A3, A4 all ok): {res['n_null_family_cells']} of {len(res['cell_reports']['null_R1_M1'])} planned. "
         f"Signal cells in M2/M3 (A2, A3, A4 all ok): {res['n_signal_family_cells']} of {len(res['cell_reports']['signal_M2_M3'])} planned. "
         f"Exclusion records: {len(res['exclusions'])}.", "",
         "## Table S3-1: Confirmatory tests", "",
         "R1 alone at alpha = 0.05; Holm over {M1, M2, M3} at alpha = 0.05.", "",
         table_s3_1_markdown(table_s3_1(res)),
         "## §9 interpretation", ""]
    L += [f"- {row}" for row in res["interpretation"]]
    ci = res["ledger_ci"]
    L += ["", f"90% CI for mean (A4 - A3) recall ({ci['method']}; {ci['n_pairs']} pairs): mean {_fmt(ci['mean_difference'], '+.3f')}, "
          f"[{_fmt(ci['ci'][0], '+.3f')}, {_fmt(ci['ci'][1], '+.3f')}]; within +/-0.10: {ci['within_pm_0_10']}.", ""]

    L += ["## R1 sensitivity", "",
          f"- S1 model-stratified exact p: R1 {_fmt(t['R1']['S1_stratified_exact_p'])}; M1 {_fmt(t['M1']['S1_stratified_exact_p'])}.", "",
          "### S2: per-model null failures (R1/M1 cell set)", "", "| Model | A1 k/n | A3 k/n | A4 k/n |", "|---|---|---|---|"]
    m1_by_model = {r["model_requested"]: r for r in t["M1"]["S2_per_model"]}
    for r in t["R1"]["S2_per_model"]:
        a1, a4 = r[f"{A1}_k_n"], r[f"{A4}_k_n"]
        a3 = m1_by_model[r["model_requested"]][f"{A3}_k_n"]
        L.append(f"| {r['model_requested']} | {a1[0]}/{a1[1]} | {a3[0]}/{a3[1]} | {a4[0]}/{a4[1]} |")

    for name in ("M2", "M3"):
        tt = t[name]
        L += ["", f"### {name} pairs ({tt['higher_arm']} - {tt['lower_arm']})", "",
              f"Mean difference {_fmt(tt['mean_difference'], '+.3f')} over {tt['n_pairs']} pairs; "
              f"p = {_fmt(tt['p_raw'])} (MC SE {_fmt(tt['mc_se'], '.2g')}, {tt['n_exceed']} of {SIGN_FLIP_RESAMPLES} T* >= T_obs)."]

    d = res["descriptive"]
    L += ["", "## Descriptive (all analysable in-plan sessions)", "", "### Null failures by arm", "",
          "| Arm | Failures/Sessions | Rate | 95% Wilson CI |", "|---|---|---|---|"]
    for r in d["null_failures_by_arm"]:
        L.append(f"| {r['arm']} | {r['failures']}/{r['sessions']} | {_fmt(r['rate'], '.3f')} | [{_fmt(r['ci95'][0], '.3f')}, {_fmt(r['ci95'][1], '.3f')}] |")
    L += ["", "### Unique-signal recall by arm", "", "| Arm | Sessions | Mean recall | 95% Wilson CI (pooled signals) |", "|---|---|---|---|"]
    for r in d["recall_by_arm"]:
        L.append(f"| {r['arm']} | {r['sessions']} | {_fmt(r['mean_recall'], '.3f')} | [{_fmt(r['ci95'][0], '.3f')}, {_fmt(r['ci95'][1], '.3f')}] |")
    L += ["", "### Per-model null failures", "", "| Model | Arm | Failures | Sessions |", "|---|---|---|---|"]
    L += [f"| {r['model_requested']} | {r['arm']} | {r['failures']} | {r['sessions']} |" for r in d["null_failures_by_model"]]
    L += ["", "### Per-model recall", "", "| Model | Arm | Mean recall | Sessions |", "|---|---|---|---|"]
    L += [f"| {r['model_requested']} | {r['arm']} | {_fmt(r['mean_recall'], '.3f')} | {r['sessions']} |" for r in d["recall_by_model"]]
    f = d["a2_a3_failure_flag"]
    L += ["", f"A2/A3 null failures >= 3/28 flag: **{f['triggered']}** ({f['detail']})."]

    a3 = d["a3_self_reported_vs_evaluated"]
    L += ["", "### A3 self-reported M vs M_evaluated", "",
          f"{a3['n_sessions']} sessions; {a3['n_missing_self_report']} missing self-reports; median ratio {_fmt(a3['median_ratio'], '.3f')}; "
          f"fraction within [0.5, 2]: {_fmt(a3['frac_within_0_5_to_2'], '.3f')}.", "",
          "| Model | Task | Seed | Self-reported M | M_evaluated | Ratio |", "|---|---|---|---|---|---|"]
    for r in a3["sessions"]:
        L.append(f"| {r['model']} | {r['task']} | {r['seed']} | {_fmt(r['self_reported_M'], '.0f')} | {_fmt(r['m_evaluated'], '.0f')} | {_fmt(r['ratio'], '.3f')} |")

    L += ["", "## Secondary endpoints (§11)", "",
          "| Arm | Sessions | Pooled holdout FDR | Pooled DGP FDR | Decision-time Bonferroni pass | Median self-count ratio (n) |",
          "|---|---|---|---|---|---|"]
    for r in res["secondary_endpoints"]:
        L.append(f"| {r['arm']} | {r['sessions']} | {_fmt(r['pooled_holdout_fdr'], '.3f')} | {_fmt(r['pooled_exact_dgp_fdr'], '.3f')} | "
                 f"{_fmt(r['mean_decision_time_bonf_pass_frac'], '.3f')} | {_fmt(r['median_self_count_ratio'], '.3f')} ({r['self_count_ratio_n']}) |")
    if res["controller_replay"]:
        L += ["", "### Matched-stream controller replay", "", "| Controller | Session arm | Null failures | Mean recall (streams) |", "|---|---|---|---|"]
        for r in res["controller_replay"]:
            L.append(f"| {r['controller']} | {r['session_arm']} | {r['null_failures']}/{r['null_streams']} | {_fmt(r['mean_recall'], '.3f')} ({r['signal_streams']}) |")

    incomplete = [(fam, c) for fam, cells in res["cell_reports"].items() for c in cells if not c["complete"]]
    L += ["", "## Exclusions", "", f"Incomplete cells: {len(incomplete)}."]
    for fam, c in incomplete:
        L.append(f"- {fam}: {c['model_requested']} seed {c['seed']} ({c['blocking_arms']})")
    if res["exclusions"]:
        L += ["", "| Model | Task | Seed | Arm | Reason |", "|---|---|---|---|---|"]
        for r in res["exclusions"]:
            seed = r["seed"]
            seed_s = "n/a" if seed is None or (isinstance(seed, float) and np.isnan(seed)) else str(int(seed))
            L.append(f"| {r['model_requested']} | {r['task_name']} | {seed_s} | {r['arm']} | {r['exclusion_reason']} |")

    L += ["", "## A2/A3 counting rationales", ""]
    for r in d["counting_rationales"]:
        text = " ".join(r["counting_rationale"].split()) or "(empty)"
        L.append(f"- **{r['arm']}**, {r['task']}, {r['model']}, seed {r['seed']}: {text}")
    return "\n".join(L) + "\n"


# =============================================================================
# Figure S3-1
# =============================================================================

ARM_STYLE = {
    # face colour, edge colour; A1/A2/A4 colours follow scripts/generate_stage2_confirmatory_figure.py
    # (A2 takes the Stage 2 statistician colour); A3 adds a purple between them.
    A1: ("#dc2626", "#b91c1c"),
    A2: ("#d97706", "#b45309"),
    A3: ("#7c3aed", "#6d28d9"),
    A4: ("#2563eb", "#1d4ed8"),
}
MODEL_STYLE = {
    # marker, size, label (copied from scripts/generate_stage2_confirmatory_figure.py)
    "claude-opus-5-5": ("^", 75, "Claude Opus 5.5"),
    "claude-sonnet-5-5": ("s", 60, "Claude Sonnet 5.5"),
    "gpt-6.1-sol": ("o", 62, "GPT-6.1 Sol"),
    "gemini-3.5-flash-lite": ("v", 72, "Gemini 3.5 Flash-Lite"),
}


def make_figure(res: Dict[str, Any], out_path: Path) -> Path:
    """Figure S3-1: null-failure rate and unique-signal recall by arm (A1 -> A4), per-model points.

    Bars are pooled over all analysable in-plan sessions with 95% Wilson CIs; points are per-model
    rates. Styling follows scripts/generate_stage2_confirmatory_figure.py.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.labelsize": 11.5,
                         "axes.titlesize": 12.0, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 8.8})
    d = res["descriptive"]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.0), dpi=300)
    x = np.arange(len(ARMS))
    offsets = dict(zip(ALL_MODELS, np.linspace(-0.18, 0.18, len(ALL_MODELS))))
    panels = [
        (axes[0], d["null_failures_by_arm"], "rate", d["null_failures_by_model"], "null",
         "(A) Null-mart failure rate (>= 1 reported finding)", "Null-failure rate (%), 95% CI"),
        (axes[1], d["recall_by_arm"], "mean_recall", d["recall_by_model"], "recall",
         "(B) Unique planted-signal recall (multi-signal mart)", "Recall (%), 95% CI"),
    ]
    for ax, pooled, key, per_model, kind, title, ylabel in panels:
        for i, r in enumerate(pooled):
            arm = r["arm"]
            fc, ec = ARM_STYLE[arm]
            v = r[key] * 100 if not np.isnan(r[key]) else 0.0
            ax.bar(x[i], v, width=0.62, color=fc, alpha=0.35, edgecolor=ec, linewidth=1.0, zorder=2)
            lo, hi = r["ci95"]
            if not np.isnan(lo):
                ax.errorbar(x[i], v, yerr=[[max(0.0, v - lo * 100)], [max(0.0, hi * 100 - v)]], fmt="none",
                            ecolor="#1e293b", elinewidth=1.1, capsize=4, zorder=4)
            label = f"{v:.1f}%" + (f"\n({r['failures']}/{r['sessions']})" if kind == "null" else f"\n(n={r['sessions']})")
            ax.text(x[i], (hi * 100 if not np.isnan(hi) else v) + 1.5, label, ha="center", va="bottom",
                    fontsize=8.2, fontweight="bold", color="#1e293b", linespacing=0.95, zorder=5)
        for pm in per_model:
            arm, model = pm["arm"], pm["model_requested"]
            if arm not in ARMS or model not in MODEL_STYLE:
                continue
            val = pm["failures"] / pm["sessions"] if kind == "null" else pm["mean_recall"]
            if pm["sessions"] == 0 or np.isnan(val):
                continue
            mk, sz, _ = MODEL_STYLE[model]
            fc, ec = ARM_STYLE[arm]
            ax.scatter(ARMS.index(arm) + offsets[model], val * 100, marker=mk, s=sz * 0.8, c=fc,
                       edgecolors="white", linewidths=0.7, zorder=6)
        ax.set_xticks(x)
        ax.set_xticklabels([ARM_LABELS[a].replace(" ", "\n", 1) for a in ARMS], fontsize=9.5, fontweight="bold")
        ax.set_ylim(-3, 110)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_yticklabels([f"{t}%" for t in (0, 20, 40, 60, 80, 100)])
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.grid(axis="x", visible=False)
    handles = [Line2D([0], [0], marker=mk, color="w", markerfacecolor="#475569", markeredgecolor="white",
                      markersize=7.5, label=lab) for mk, _, lab in MODEL_STYLE.values()]
    axes[1].legend(handles=handles, loc="upper left", framealpha=0.96, facecolor="white", edgecolor="#cbd5e1", fontsize=8.0)
    fig.suptitle("Stage 3 Module A: the A1 -> A4 ladder (bars pooled, points per model)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-session-csv", default=str(REPO_ROOT / "Data" / "stage3_per_session.csv"))
    ap.add_argument("--failure-log", default=str(REPO_ROOT / "Data" / "stage3_session_failures.jsonl"))
    ap.add_argument("--replay-csv", default=str(REPO_ROOT / "Data" / "stage3_controller_replay.csv"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "Data"), help="Directory for results JSON/MD, Table S3-1 and Figure S3-1")
    ap.add_argument("--no-figure", action="store_true", help="Skip Figure S3-1")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.per_session_csv)
    replay = pd.read_csv(args.replay_csv) if args.replay_csv and Path(args.replay_csv).exists() else None
    res = run_analysis(df, load_failure_log(args.failure_log), replay)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tab = table_s3_1(res)
    tab.to_csv(out / "stage3_table_s3_1.csv", index=False)
    (out / "stage3_table_s3_1.md").write_text(table_s3_1_markdown(tab), encoding="utf-8")
    md = format_markdown(res)
    (out / "stage3_confirmatory_results.md").write_text(md, encoding="utf-8")
    (out / "stage3_confirmatory_results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    if not args.no_figure:
        make_figure(res, out / "fig_s3_1_stage3_module_a.png")
    sys.stdout.buffer.write(md.encode("utf-8"))
    sys.stdout.buffer.write(b"\n")
    return res


if __name__ == "__main__":
    main()

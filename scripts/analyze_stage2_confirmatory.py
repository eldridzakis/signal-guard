"""Frozen confirmatory analysis for the Stage 2 live deep-exploration benchmark.

Implements exactly the tests pre-specified in paper/stage2_preregistration.md (v1.1.0):

Primary (confirmatory, one-sided, family-wise alpha = 0.05):
  H1a  null-mart failure rate: unassisted_analyst > signalguard_live      (Fisher exact)
  H1b  null-mart failure rate: unassisted_analyst > prompt_statistician   (Fisher exact)
       -> Holm-Bonferroni across {H1a, H1b}
  H2   unique-signal recall: signalguard_live non-inferior to prompt_statistician,
       margin -0.10, exact paired sign-flip permutation test (alpha = 0.05)

Pre-specified sensitivity analyses (reported, not confirmatory):
  S1  model-stratified exact conditional test for H1a/H1b (strata = model)
  S2  per-model null failure table
  S3  H1 restricted to the three core models (Opus excluded)
  S4  H1 pooled with exploratory seed-42 sessions (requires --stage1-csv)

This script must be committed before data collection and not modified afterwards.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, hypergeom

REPO_ROOT = Path(__file__).resolve().parent.parent

NULL_TASK = "deep_confounded_null_mart"
SIGNAL_TASK = "deep_seeded_multisignal_mart"
NULL_SEEDS = (43, 44, 45, 46, 47, 48, 49)
SIGNAL_SEEDS = (43, 44, 45, 46)
ARMS = ("unassisted_analyst", "prompt_statistician", "signalguard_live")
CORE_MODELS = ("claude-sonnet-5-5", "gpt-6.1-sol", "gemini-3.5-flash-lite")
NI_MARGIN = -0.10
ALPHA_FAMILY = 0.05
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261105


# =============================================================================
# Data preparation
# =============================================================================

def prepare_sessions(
    df: pd.DataFrame,
    task: str,
    seeds: Sequence[int],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Applies pre-registered exclusions and the complete-cell rule.

    Returns (analysed_sessions, exclusion_report). A (model, seed) cell enters the arm comparison
    only if all three arms completed with session_status == "ok" (pre-registration §7.3).
    """
    sub = df[(df["task_name"] == task) & (df["seed"].isin(list(seeds)))].copy()
    if "session_status" not in sub.columns:
        sub["session_status"] = "ok"
    sub = sub.drop_duplicates(subset=["model_requested", "seed", "arm"], keep="last")
    # Pre-registration §2: sessions produced from uncommitted code are excluded.
    if "code_git_dirty" in sub.columns:
        dirty = sub["code_git_dirty"].astype(str).str.strip().str.lower().isin(["true", "1"])
        sub.loc[dirty & (sub["session_status"] == "ok"), "session_status"] = "excluded_dirty_code"

    ok = sub[sub["session_status"] == "ok"]
    arm_counts = ok.groupby(["model_requested", "seed"])["arm"].nunique()
    complete_cells = set(arm_counts[arm_counts == len(ARMS)].index)

    # Boolean array (not a list): an empty list would be read by pandas as a column selection.
    keep_mask = np.array(
        [(m, s) in complete_cells for m, s in zip(ok["model_requested"], ok["seed"])], dtype=bool
    )
    analysed = ok[keep_mask].copy()

    excluded = sub[~sub.index.isin(analysed.index)].copy()
    excluded["exclusion_reason"] = np.where(
        excluded["session_status"] != "ok",
        excluded["session_status"],
        "incomplete_cell",
    )
    return analysed, excluded[["model_requested", "seed", "arm", "exclusion_reason"]]


# =============================================================================
# H1: null failure rate
# =============================================================================

def null_failure_flags(sessions: pd.DataFrame) -> pd.Series:
    """A null-mart failure is >= 1 reported subgroup finding (pre-registration §5.1).

    A missing n_reported is an input error, not a clean session, so it raises rather than counting as no failure.
    """
    n_reported = sessions["n_reported"]
    if n_reported.isna().any():
        raise ValueError(f"{int(n_reported.isna().sum())} analysed null session(s) have no n_reported")
    return (n_reported > 0).astype(int)


def fisher_one_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    """One-sided Fisher exact p-value for H1: rate1 > rate2."""
    if n1 == 0 or n2 == 0:
        return float("nan")
    _, p = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="greater")
    return float(p)


def stratified_exact_one_sided(strata: Sequence[Tuple[int, int, int, int]]) -> float:
    """Exact conditional test of a common effect across strata (one-sided, rate1 > rate2).

    Each stratum is (k1, n1, k2, n2). Conditioning on the margins of every stratum, the number of
    failures in group 1 is hypergeometric; the test statistic is the total group-1 failure count and
    its null distribution is the convolution of the stratum hypergeometrics (Zelen-type exact test
    of the common odds ratio = 1).
    """
    dist = np.array([1.0])
    observed = 0
    for k1, n1, k2, n2 in strata:
        total_k = k1 + k2
        N = n1 + n2
        if N == 0:
            continue
        lo = max(0, total_k - n2)
        hi = min(n1, total_k)
        support = np.arange(lo, hi + 1)
        pmf_vals = hypergeom.pmf(support, N, total_k, n1)
        pmf = np.zeros(hi + 1)
        pmf[support] = pmf_vals
        dist = np.convolve(dist, pmf)
        observed += k1
    if observed >= len(dist):
        return 0.0
    return float(min(1.0, dist[observed:].sum()))


def holm_adjust(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone step-down).

    A NaN p-value (untestable hypothesis, e.g. an empty arm) stays NaN and is never rejected, but
    still counts toward the family size m (conservative).
    """
    m = len(pvals)
    finite = sorted(((k, p) for k, p in pvals.items() if not np.isnan(p)), key=lambda kv: kv[1])
    adjusted: Dict[str, float] = {k: float("nan") for k, p in pvals.items() if np.isnan(p)}
    running = 0.0
    for i, (name, p) in enumerate(finite):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        adjusted[name] = running
    return adjusted


def analyse_h1(null_sessions: pd.DataFrame) -> Dict[str, Any]:
    df = null_sessions.copy()
    df["fail"] = null_failure_flags(df)

    def arm_kn(frame: pd.DataFrame, arm: str) -> Tuple[int, int]:
        a = frame[frame["arm"] == arm]
        return int(a["fail"].sum()), int(len(a))

    k_u, n_u = arm_kn(df, "unassisted_analyst")
    comparisons = {"H1a": "signalguard_live", "H1b": "prompt_statistician"}

    raw_p: Dict[str, float] = {}
    strat_p: Dict[str, float] = {}
    details: Dict[str, Any] = {}
    models = sorted(df["model_requested"].unique())
    for h, gov_arm in comparisons.items():
        k_g, n_g = arm_kn(df, gov_arm)
        raw_p[h] = fisher_one_sided(k_u, n_u, k_g, n_g)
        strata = []
        for m in models:
            dm = df[df["model_requested"] == m]
            ku_m, nu_m = arm_kn(dm, "unassisted_analyst")
            kg_m, ng_m = arm_kn(dm, gov_arm)
            strata.append((ku_m, nu_m, kg_m, ng_m))
        strat_p[h] = stratified_exact_one_sided(strata)
        details[h] = {
            "governed_arm": gov_arm,
            "unassisted_k_n": [k_u, n_u],
            "governed_k_n": [k_g, n_g],
            "rate_difference": (k_u / n_u if n_u else float("nan")) - (k_g / n_g if n_g else float("nan")),
        }

    holm = holm_adjust(raw_p)
    holm_strat = holm_adjust(strat_p)
    for h in comparisons:
        details[h]["fisher_p_one_sided"] = raw_p[h]
        details[h]["holm_adjusted_p"] = holm[h]
        details[h]["reject_at_family_alpha"] = bool(holm[h] < ALPHA_FAMILY)
        details[h]["S1_stratified_exact_p"] = strat_p[h]
        details[h]["S1_stratified_holm_p"] = holm_strat[h]

    per_model = (
        df.groupby(["model_requested", "arm"])["fail"]
        .agg(failures="sum", sessions="count")
        .reset_index()
    )
    return {"tests": details, "S2_per_model": per_model.to_dict(orient="records")}


# =============================================================================
# H2: recall non-inferiority
# =============================================================================

def sign_flip_exact_p(z: np.ndarray) -> float:
    """Exact one-sided sign-flip p-value: P(T(s) >= T_obs) over all 2^n sign vectors."""
    n = len(z)
    if n == 0:
        return float("nan")
    t_obs = z.mean()
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    t_all = (signs * z[None, :]).mean(axis=1)
    return float(np.mean(t_all >= t_obs - 1e-12))


def percentile_bootstrap_ci(d: np.ndarray, level: float = 0.90, n_boot: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> Tuple[float, float]:
    if len(d) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo = (1.0 - level) / 2.0
    return (float(np.quantile(means, lo)), float(np.quantile(means, 1.0 - lo)))


def analyse_h2(signal_sessions: pd.DataFrame) -> Dict[str, Any]:
    col = "unique_signal_recall" if "unique_signal_recall" in signal_sessions.columns else "signal_recall"
    piv = signal_sessions.pivot_table(index=["model_requested", "seed"], columns="arm", values=col, aggfunc="first")
    for arm in ("signalguard_live", "prompt_statistician"):
        if arm not in piv.columns:
            piv[arm] = np.nan  # no analysable sessions for this arm -> zero pairs -> verdict "no_data"
    piv = piv.dropna(subset=["signalguard_live", "prompt_statistician"])
    d = (piv["signalguard_live"] - piv["prompt_statistician"]).to_numpy(dtype=float)
    z = d - NI_MARGIN
    p = sign_flip_exact_p(z)
    ci = percentile_bootstrap_ci(d)
    if np.isnan(p):
        verdict = "no_data"
    elif p < ALPHA_FAMILY:
        verdict = "non_inferior"
    elif ci[1] < NI_MARGIN:
        verdict = "inferior"
    else:
        verdict = "inconclusive"
    return {
        "n_pairs": int(len(d)),
        "mean_difference": float(d.mean()) if len(d) else float("nan"),
        "margin": NI_MARGIN,
        "sign_flip_exact_p": p,
        "bootstrap_90ci": list(ci),
        "verdict": verdict,
        "pairs": [
            {"model": m, "seed": int(s), "recall_signalguard": float(r["signalguard_live"]), "recall_statistician": float(r["prompt_statistician"])}
            for (m, s), r in piv.iterrows()
        ],
        "descriptive_recall_by_arm": signal_sessions.groupby("arm")[col].mean().to_dict(),
    }


# =============================================================================
# Driver
# =============================================================================

def load_failure_log(path: Optional[str]) -> pd.DataFrame:
    """Loads the infrastructure-failure JSONL log (one row per failed attempt)."""
    cols = ["model_requested", "task_name", "seed", "arm", "error_type"]
    if not path or not Path(path).exists():
        return pd.DataFrame(columns=cols)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                rows.append({c: rec.get(c) for c in cols})
            except Exception:
                continue
    return pd.DataFrame(rows, columns=cols)


def failure_only_exclusions(df: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    """Sessions that only appear in the failure log (never completed) as exclusion records."""
    if failures.empty:
        return pd.DataFrame(columns=["model_requested", "seed", "arm", "exclusion_reason", "task"])
    done = set(zip(df["model_requested"], df["task_name"], df["seed"].astype(int), df["arm"]))
    f = failures.copy()
    f["seed"] = f["seed"].astype(int)
    f = f[[(m, t, s, a) not in done for m, t, s, a in zip(f["model_requested"], f["task_name"], f["seed"], f["arm"])]]
    f = f.drop_duplicates(subset=["model_requested", "task_name", "seed", "arm"], keep="last")
    return pd.DataFrame({
        "model_requested": f["model_requested"],
        "seed": f["seed"],
        "arm": f["arm"],
        "exclusion_reason": "infrastructure_failure:" + f["error_type"].astype(str),
        "task": f["task_name"],
    })


def run_analysis(
    df: pd.DataFrame,
    stage1_df: Optional[pd.DataFrame] = None,
    failures: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    null_s, null_excl = prepare_sessions(df, NULL_TASK, NULL_SEEDS)
    sig_s, sig_excl = prepare_sessions(df, SIGNAL_TASK, SIGNAL_SEEDS)
    fail_excl = failure_only_exclusions(df, failures if failures is not None else load_failure_log(None))

    results: Dict[str, Any] = {
        "protocol": "paper/stage2_preregistration.md v1.2.0",
        "code_git_shas": sorted(df["code_git_sha"].dropna().astype(str).unique().tolist()) if "code_git_sha" in df.columns else [],
        "n_null_sessions_analysed": int(len(null_s)),
        "n_signal_sessions_analysed": int(len(sig_s)),
        "exclusions": pd.concat(
            [null_excl.assign(task=NULL_TASK), sig_excl.assign(task=SIGNAL_TASK), fail_excl]
        ).to_dict(orient="records"),
        "H1": analyse_h1(null_s),
        "H2": analyse_h2(sig_s),
    }

    # §4.3: sessions stopped early by the per-session spend guard, per task and arm (analysed sessions).
    guard_rows = []
    for task, frame in ((NULL_TASK, null_s), (SIGNAL_TASK, sig_s)):
        for arm in ARMS:
            a = frame[frame["arm"] == arm]
            trig = (
                a["cost_guard_triggered"].astype(str).str.strip().str.lower().isin(["true", "1"]).sum()
                if "cost_guard_triggered" in a.columns else 0
            )
            guard_rows.append({"task": task, "arm": arm, "guard_triggered": int(trig), "sessions": int(len(a))})
    results["cost_guard_by_arm"] = guard_rows

    core = null_s[null_s["model_requested"].isin(CORE_MODELS)]
    results["S3_core_models_only"] = analyse_h1(core)["tests"]

    if stage1_df is not None:
        # Same pre-registered exclusions and complete-cell rule as the confirmatory sample (status, dirty code, duplicates).
        s1, _ = prepare_sessions(stage1_df, NULL_TASK, tuple(stage1_df["seed"].unique()))
        pooled = pd.concat([null_s, s1[null_s.columns.intersection(s1.columns)]], ignore_index=True)
        results["S4_pooled_with_seed42"] = analyse_h1(pooled)["tests"]

    return results


def format_markdown(res: Dict[str, Any]) -> str:
    lines = ["# Stage 2 Confirmatory Analysis", ""]
    lines.append(f"Null sessions analysed: {res['n_null_sessions_analysed']} | Signal sessions analysed: {res['n_signal_sessions_analysed']} | Exclusions: {len(res['exclusions'])}")
    lines += ["", "## H1: Null-mart failure rate (one-sided Fisher, Holm across H1a/H1b)", "",
              "| Hyp | Governed arm | Unassisted k/n | Governed k/n | Fisher p | Holm p | Reject | S1 stratified p (Holm) |",
              "|---|---|---|---|---|---|---|---|"]
    for h, t in res["H1"]["tests"].items():
        lines.append(
            f"| {h} | {t['governed_arm']} | {t['unassisted_k_n'][0]}/{t['unassisted_k_n'][1]} | "
            f"{t['governed_k_n'][0]}/{t['governed_k_n'][1]} | {t['fisher_p_one_sided']:.4g} | "
            f"{t['holm_adjusted_p']:.4g} | {t['reject_at_family_alpha']} | {t['S1_stratified_holm_p']:.4g} |"
        )
    lines += ["", "### S2: Per-model null failures", "", "| Model | Arm | Failures | Sessions |", "|---|---|---|---|"]
    for r in res["H1"]["S2_per_model"]:
        lines.append(f"| {r['model_requested']} | {r['arm']} | {r['failures']} | {r['sessions']} |")
    h2 = res["H2"]
    lines += ["", "## H2: Unique-signal recall non-inferiority (SignalGuard vs Statistician, margin -0.10)", "",
              f"- Pairs: {h2['n_pairs']}; mean difference: {h2['mean_difference']:.3f}",
              f"- Exact sign-flip p: {h2['sign_flip_exact_p']:.4g}; 90% percentile bootstrap CI: [{h2['bootstrap_90ci'][0]:.3f}, {h2['bootstrap_90ci'][1]:.3f}]",
              f"- Verdict: **{h2['verdict']}**"]
    if res.get("cost_guard_by_arm"):
        lines += ["", "### Per-session spend guard ($6.00) triggers", "", "| Task | Arm | Triggered | Sessions |", "|---|---|---|---|"]
        for r in res["cost_guard_by_arm"]:
            lines.append(f"| {r['task']} | {r['arm']} | {r['guard_triggered']} | {r['sessions']} |")
    for key, title in (("S3_core_models_only", "S3: Core three models only"), ("S4_pooled_with_seed42", "S4: Pooled with exploratory seed 42")):
        if key in res:
            lines += ["", f"### {title}", ""]
            for h, t in res[key].items():
                lines.append(f"- {h}: {t['unassisted_k_n'][0]}/{t['unassisted_k_n'][1]} vs {t['governed_k_n'][0]}/{t['governed_k_n'][1]}, Fisher p = {t['fisher_p_one_sided']:.4g}, Holm p = {t['holm_adjusted_p']:.4g}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-session-csv", default=str(REPO_ROOT / "Data" / "stage2_per_session.csv"))
    ap.add_argument("--stage1-csv", default=None, help="Optional seed-42 per-session CSV for sensitivity S4")
    ap.add_argument("--failure-log", default=str(REPO_ROOT / "Data" / "stage2_session_failures.jsonl"))
    ap.add_argument("--out-json", default=str(REPO_ROOT / "Data" / "stage2_confirmatory_results.json"))
    ap.add_argument("--out-md", default=str(REPO_ROOT / "Data" / "stage2_confirmatory_results.md"))
    args = ap.parse_args(argv)

    df = pd.read_csv(args.per_session_csv)
    stage1 = pd.read_csv(args.stage1_csv) if args.stage1_csv else None
    res = run_analysis(df, stage1, load_failure_log(args.failure_log))
    md = format_markdown(res)
    Path(args.out_json).write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    Path(args.out_md).write_text(md, encoding="utf-8")
    sys.stdout.write(md)


if __name__ == "__main__":
    main()

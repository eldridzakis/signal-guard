"""M2 power check (plan step 1): analytic expected Thresholdout recall per planted textbook cell vs dev BH recall.

Rule (plan step 1): 4k holdout / 4k training split of the 8k explore rows; a cell is certified if its holdout estimate
minus its accuracy bound is > 0; the accuracy bound is z * sigma with sigma from the holdout sample size (noise scaled to
1/n_k); z is the one-sided normal quantile at level alpha/K, with K the expected number of certifications (Bonferroni).

For planted cell i the holdout lift estimate is N(Delta_i, sigma_i^2), where Delta_i is the planted lift (the centred DGP
makes the in-cell minus out-cell default-rate difference exactly that lift). With n1 = share_i * 4000 holdout rows in the
cell, sigma_i = sqrt(pbar (1 - pbar) (1/n1 + 1/(4000 - n1))), pbar the warehouse default rate, so

    P(certify_i) = Phi((Delta_i - z sigma_i) / sigma_i),   expected recall = mean_i P(certify_i) over the six cells.

Dev BH recall per cell is measured on the dev cache: the fraction of textbook dev replicates in which BH at the frozen
level selects a subgroup whose signal id is cell i and is DGP-true. This is a single-cell comparison, not the full
Thresholdout procedure: the adaptive train/holdout check and the noise on the threshold are not simulated.

Usage: python scripts/thresholdout_power.py   (needs Data/guardrail_frozen_config.json and the dev cache)
Output: Data/guardrail_thresholdout_power.md
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
warnings.filterwarnings("ignore")

import replay_guardrails as R  # noqa: E402
from signalguard.deep_exploration_benchmark import (  # noqa: E402
    DEEP_EXPLORATION_TASKS, _signal_mask, build_deep_exploration_warehouse,
)

HOLDOUT_N = 4000
ALPHA = 0.05
SEEDS = range(2000, 2010)
OUT = REPO / "Data/guardrail_thresholdout_power.md"
OUT_JSON = REPO / "Data/guardrail_thresholdout_power.json"


def cell_shares_and_rate():
    sigs = DEEP_EXPLORATION_TASKS[R.TEXTBOOK]["signals"]
    shares = {s["signal_id"]: [] for s in sigs}
    unstrat = {s["signal_id"]: [] for s in sigs}
    rates = []
    for seed in SEEDS:
        wh = build_deep_exploration_warehouse(R.TEXTBOOK, seed=seed)
        try:
            df = wh.train_df
            rates.append(float(df[wh.target_col].mean()))
            for s in sigs:
                m = _signal_mask(df, s["clauses"])
                shares[s["signal_id"]].append(float(m.mean()))
                # expected unstratified difference of default probabilities (what an unstratified holdout estimates)
                unstrat[s["signal_id"]].append(float(wh.train_true_p[m].mean() - wh.train_true_p[~m].mean()))
        finally:
            wh.close()
    return (sigs, {k: float(np.mean(v)) for k, v in shares.items()}, float(np.mean(rates)),
            {k: float(np.mean(v)) for k, v in unstrat.items()})


def bh_cell_recall(cfg):
    """BH at the frozen level on textbook dev replicates, per planted cell.

    Returns (unconditional rate, conditional rate, evaluated rate) per cell. The conditional rate is
    P(BH certifies cell | the replicate evaluated the cell's canonical filter), so it removes the effect of the
    recorded agents not querying the cell. S6 has no single-predicate canonical filter, so it is not conditioned.
    """
    R._set_globals(False)
    groups, idx = R.load_cache("cache_dev", "index_dev")
    level = cfg["methods"]["bh"]["level"]
    sigs = {s["signal_id"]: s["canonical_filter"] for s in DEEP_EXPLORATION_TASKS[R.TEXTBOOK]["signals"]}
    found = {sid: 0 for sid in sigs}
    evaluated = {sid: 0 for sid in sigs}
    found_when_eval = {sid: 0 for sid in sigs}
    n = 0
    for meta, a, m_eval in R._jobs_for(groups, idx, "rep"):
        if meta["task"] != R.TEXTBOOK:
            continue
        n += 1
        g = groups.get((meta["task"], meta["session_key"], meta["pass"]))
        filters = set(g.sql_filter) if g is not None else set()
        sel = R._method_selections(a, level, m_eval)["bh"]
        hit = set(a["sig"][sel][a["dgp"][sel]]) - {""}
        for sid, canon in sigs.items():
            got = sid in hit
            found[sid] += got
            if canon in filters:
                evaluated[sid] += 1
                found_when_eval[sid] += got
    unc = {k: v / n for k, v in found.items()}
    ev = {k: v / n for k, v in evaluated.items()}
    cond = {k: (found_when_eval[k] / evaluated[k] if evaluated[k] else float("nan")) for k in sigs}
    return unc, cond, ev, n


def main() -> None:
    cfg = json.loads((REPO / "Data/guardrail_frozen_config.json").read_text(encoding="utf-8"))
    sigs, shares, pbar, unstrat = cell_shares_and_rate()
    bh_level = cfg["methods"]["bh"]["level"]
    k_expected = float(pd.read_csv(REPO / "Data/guardrail_dev_curve.csv").query(
        "method == 'bh' and task == @R.TEXTBOOK and abs(level - @bh_level) < 1e-12").mean_n_selected.iloc[0])
    k_expected = max(1.0, k_expected)
    bh_cells, bh_cond, bh_eval, n_bh = bh_cell_recall(cfg)
    idx_dev = pd.read_csv(REPO / "Data/guardrail_cache_dev_index.csv")
    k_queries = float(idx_dev[(idx_dev.task == R.TEXTBOOK) & (idx_dev.kind == "rep")].n_contrasts.mean())

    rows = []
    for s in sigs:
        sid, delta = s["signal_id"], float(s["lift"])
        n1 = shares[sid] * HOLDOUT_N
        n0 = HOLDOUT_N - n1
        sigma = float(np.sqrt(pbar * (1 - pbar) * (1 / n1 + 1 / n0)))
        rows.append({"sid": sid, "cell": f"{sid} {s['canonical_filter']}", "lift": delta, "share": shares[sid],
                     "sigma_holdout": sigma, "bh_unc": bh_cells[sid], "bh_eval": bh_eval[sid],
                     "bh_cond": bh_cond[sid], "delta_unstrat": unstrat[sid]})
    df_all = pd.DataFrame(rows)
    # One set of cells for every number: the single-predicate cells on which BH's conditional rate is defined (S1-S5)
    df = df_all[df_all.bh_cond.notna()].reset_index(drop=True)
    cells = [c.split()[0] for c in df.cell]

    def expected(k, delta_col):
        z = norm.ppf(1 - ALPHA / k)
        p_cert = norm.cdf((df[delta_col] - z * df.sigma_holdout) / df.sigma_holdout)
        return float(p_cert.mean()), p_cert.tolist(), float(z)

    rec_plan, p_plan, z_plan = expected(k_expected, "lift")
    rec_k1, p_k1, z_k1 = expected(1.0, "lift")
    rec_plan_u, p_plan_u, _ = expected(k_expected, "delta_unstrat")
    rec_k1_u, p_k1_u, _ = expected(1.0, "delta_unstrat")
    rec_strict, _, z_strict = expected(k_queries, "lift")
    rec_strict_u, p_strict_u, _ = expected(k_queries, "delta_unstrat")
    df["p_plan"], df["p_strict_unstrat"] = p_plan, p_strict_u
    bh_unc = float(df.bh_unc.mean())
    bh_cond_recall = float(df.bh_cond.mean())

    readings = {
        "plan rule (Bonferroni over expected certifications), planted lift": rec_plan,
        "plan rule, unstratified expectation": rec_plan_u,
        "K = 1, planted lift": rec_k1,
        "K = 1, unstratified expectation": rec_k1_u,
        "strict (Bonferroni over every query), planted lift": rec_strict,
        "strict, unstratified expectation": rec_strict_u,
    }
    above = [name for name, v in readings.items() if v > bh_cond_recall]
    below = [name for name, v in readings.items() if v <= bh_cond_recall]
    if not below:
        verdict = (f"Thresholdout exceeds BH's conditional recall ({bh_cond_recall:.3f}) under every reading on these cells.")
    elif not above:
        verdict = (f"Thresholdout is at or below BH's conditional recall ({bh_cond_recall:.3f}) under every reading on these cells.")
    else:
        verdict = (f"Readings above BH's conditional recall ({bh_cond_recall:.3f}): {'; '.join(above)}. "
                   f"Readings at or below it: {'; '.join(below)}. The verdict depends on the multiplicity accounting, "
                   "so the analytic check does not decide M2 alone.")

    lines = ["# M2 power check: Thresholdout vs BH on the single-predicate textbook cells (analytic)", "",
             "Rule: 4k/4k split; certify if holdout estimate minus z*sigma > 0; sigma from the holdout cell size "
             f"(4000 holdout rows); z = Phi^-1(1 - alpha/K) with alpha = {ALPHA}. K = {k_expected:.2f} expected certifications "
             f"per textbook replicate (dev BH mean selections, z = {z_plan:.3f}); K = 1 (z = {z_k1:.3f}); strict: K = "
             f"{k_queries:.0f} contrasts per replicate (z = {z_strict:.3f}).", "",
             f"All numbers use the same {len(cells)} cells ({', '.join(cells)}). S6 has no single-predicate canonical filter, "
             "so BH's conditional rate is not defined for it and it is excluded everywhere.", "",
             f"Warehouse default rate pbar = {pbar:.3f} (mean of seeds 2000-2009). BH at its frozen level {bh_level:.3g} on "
             f"{n_bh} dev textbook replicates.", "",
             "| planted cell | lift | cell share | holdout sigma | P(certify), plan | P(certify), K=1 | P(certify), strict, unstrat. | BH certify rate, unconditional | BH evaluated rate | BH certify rate given evaluated |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in df.iterrows():
        lines.append(f"| {r.cell} | {r.lift:.3f} | {r.share:.3f} | {r.sigma_holdout:.4f} | {p_plan[i]:.3f} | "
                     f"{p_k1[i]:.3f} | {p_strict_u[i]:.3f} | {r.bh_unc:.3f} | {r.bh_eval:.3f} | {r.bh_cond:.3f} |")
    lines += ["", "Expected Thresholdout recall over these cells, by reading:", "",
              "| reading | expected recall |", "|---|---|"]
    lines += [f"| {name} | {v:.3f} |" for name, v in readings.items()]
    lines += ["", f"BH on the same cells: unconditional {bh_unc:.3f}; conditional on the cell being evaluated {bh_cond_recall:.3f}.", "",
              "Verdict: " + verdict]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Machine-readable numbers: the frozen config's M2 decision text is built from these, never typed in
    thr = {"bh_level": float(bh_level), "pbar": float(pbar), "dev_textbook_replicates": int(n_bh),
           "k_expected": float(k_expected), "k_queries": float(k_queries), "z_plan": float(z_plan),
           "z_strict": float(z_strict), "cells": cells,
           "readings": {"plan_lift": rec_plan, "plan_unstrat": rec_plan_u, "k1_lift": rec_k1, "k1_unstrat": rec_k1_u,
                        "strict_lift": rec_strict, "strict_unstrat": rec_strict_u},
           "bh_unconditional": bh_unc, "bh_conditional": bh_cond_recall, "verdict": verdict}
    OUT_JSON.write_text(json.dumps(thr, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

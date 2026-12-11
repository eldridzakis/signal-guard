"""Estimator evaluation, Phase 1b: equal-safety comparison of gates ($0 API cost).

EXPLORATORY (paper/estimator_replay_results.md, Section 5). Phase 1 compared gates at their nominal level
(alpha = 0.05). A more conservative test looks safer at a fixed level, so this script compares gates at EQUAL
SAFETY: each gate's BH level is swept, and recall and FDR are compared where the gates reach the same null-stream
failure rate. The floors (n >= 35, positive lift, shrunk lift >= 0.012) are unchanged; only the level varies.

Pass 1 (slow, cached): re-execute every recorded stream, compute each candidate subgroup's statistic under every
gate, and score each candidate once on the holdout and exact DGP (replication is judged per finding at a fixed
alpha, so scores do not depend on which other findings are reported). Written to
Data/estimator_equal_safety_candidates.csv.gz.
Pass 2 (fast): sweep levels and summarise.

Usage:
    python scripts/replay_equal_safety.py            # both passes (pass 1 reused if its output exists)
    python scripts/replay_equal_safety.py --rebuild  # force pass 1
Outputs: Data/estimator_equal_safety_curve.csv, Data/estimator_equal_safety_summary.md
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
warnings.filterwarnings("ignore")

import replay_estimator_gates as R  # noqa: E402
from signalguard.deep_exploration_benchmark import (  # noqa: E402
    UnredactedSQLSessionTracker, build_deep_exploration_warehouse, evaluate_deep_session_on_holdout,
)

GATES = {  # gate -> (q column, floor column)
    "G1_final": ("q_g1_final", "floor_strat"),
    "G1_online": ("q_g1_online", "floor_strat"),
    "G5a_online": ("q_g5a_online", "floor_strat"),
    "G2_final": ("q_g2_final", "floor_unstrat"),
    "G4_final": ("q_g4_final", "floor_strat"),
}
CAND = REPO / "Data/estimator_equal_safety_candidates.csv.gz"


def session_candidates(wh, rec, sid):
    """(candidate frame, number of SQL executions that raised). A raising query records nothing, as in the live tracker."""
    tr = UnredactedSQLSessionTracker(wh, arm="unassisted_analyst")
    turn = 0
    n_failed = 0
    for msg in rec.get("transcript", []):
        if msg.get("role") != "assistant":
            continue
        sql = R.extract_sql(msg.get("content", ""))
        if sql:
            turn += 1
            try:
                tr.execute_query(sql, turn=turn)
            except Exception:
                n_failed += 1
    C, masks = tr.contrasts, tr.mask_matrix
    if not C:
        return pd.DataFrame(), n_failed
    y = wh.train_df[wh.target_col].values.astype(int)
    strata = wh.train_df[wh.primary_control].values
    n = len(C)
    p_s = np.array([c["stratified_p_value"] for c in C]); lift = np.array([c["stratified_lift"] for c in C])
    sl = np.array([c["sure_shrunk_lift"] for c in C]); nk = np.array([c["n_k"] for c in C])
    turns = np.array([c["turn"] for c in C])
    Rf = R.corr_matrix(masks) if n > 1 else np.ones((1, 1))
    meff = R.li_ji_from_R(Rf)
    q1 = R.bh_q(p_s, meff)
    q_on, q5_on = np.ones(n), np.ones(n)
    for t in np.unique(turns):  # online: the smallest q a subgroup reached at any turn
        idx = np.where(turns <= t)[0]
        mt = R.li_ji_from_R(Rf[np.ix_(idx, idx)])
        q_on[idx] = np.minimum(q_on[idx], R.bh_q(p_s[idx], mt))
        q5_on[idx] = np.minimum(q5_on[idx], R.bh_q(p_s[idx], max(mt, float(R.SCHEMA_LEVELS))))
    p_u, lift_u, sl_u = np.ones(n), np.zeros(n), np.zeros(n)
    for i, mk in enumerate(masks):
        n1, n0 = mk.sum(), (~mk).sum(); pp = y.mean()
        se = np.sqrt(max(pp * (1 - pp) * (1 / n1 + 1 / n0), 1e-12))
        lift_u[i] = y[mk].mean() - y[~mk].mean(); p_u[i] = 2 * stats.norm.sf(abs(lift_u[i]) / se); sl_u[i] = R.shrunk(lift_u[i], se)
    p_g = np.array([R.stratified_g_test(mk, y, strata) for mk in masks])
    df = pd.DataFrame({
        "session": sid, "study": rec["_study"], "arm": rec["arm"], "model": rec["model_requested"],
        "task_name": rec["task_name"], "seed": rec["seed"], "sql_filter": [c["sql_filter"] for c in C],
        "dimension": [c["dimension"] for c in C], "n_k": nk, "lift": lift, "lift_u": lift_u,
        "q_g1_final": q1, "q_g1_online": q_on, "q_g5a_online": q5_on, "q_g2_final": R.bh_q(p_u, meff),
        "q_g4_final": R.bh_q(p_g, meff),
        "floor_strat": (nk >= 35) & (lift > 0) & (sl >= 0.012),
        "floor_unstrat": (nk >= 35) & (lift_u > 0) & (sl_u >= 0.012),
    })
    df = df[df.floor_strat | df.floor_unstrat].reset_index(drop=True)
    if df.empty:
        return df, n_failed
    findings = [{"subgroup_filter": f, "dimension": d, "direction": "higher_default", "estimated_lift": 0.0,
                 "p_value": 0.0, "justification": "candidate"} for f, d in zip(df.sql_filter, df.dimension)]
    ev = evaluate_deep_session_on_holdout(wh, {"arm": "candidates", "reported_findings": findings, "m_evaluated": n,
                                               "m_actual_cells": n, "m_displayed": n, "effective_alpha_used": 0.05}, alpha=0.05)
    by_f = {e["subgroup_filter"]: e for e in ev["evaluated_findings"]}
    df["replicated"] = [bool(by_f.get(f, {}).get("replicated", False)) for f in df.sql_filter]
    df["dgp_true"] = [bool(by_f.get(f, {}).get("is_dgp_true", False)) for f in df.sql_filter]
    df["signal_id"] = [by_f.get(f, {}).get("matched_signal_id") for f in df.sql_filter]
    return df, n_failed


def pass1():
    jobs = []
    for study, path in R.STUDIES.items():
        for r in R.load(path):
            r["_study"] = study; jobs.append(r)
    jobs.sort(key=lambda r: (r["task_name"], r["seed"]))
    parts, wh, key, t0 = [], None, None, time.time()
    failed_by_session = {}
    for k, rec in enumerate(jobs, 1):
        kk = (rec["task_name"], rec["seed"])
        if kk != key:
            if wh is not None:
                wh.close()
            wh, key = build_deep_exploration_warehouse(*kk), kk
        sid = f"{rec['_study']}|{rec['model_requested']}|{rec['task_name']}|{rec['seed']}|{rec['arm']}"
        df_s, failed_by_session[sid] = session_candidates(wh, rec, sid)
        parts.append(df_s.assign(session=sid, study=rec["_study"], arm=rec["arm"], task_name=rec["task_name"]))
        if k % 20 == 0 or k == len(jobs):
            print(f"[pass 1 {k}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    if wh is not None:
        wh.close()
    n_failed = sum(failed_by_session.values())
    print(f"SQL executions that raised (not recorded, as in the live tracker): {n_failed} "
          f"in {sum(v > 0 for v in failed_by_session.values())} sessions", flush=True)
    sessions = pd.DataFrame([{"session": f"{r['_study']}|{r['model_requested']}|{r['task_name']}|{r['seed']}|{r['arm']}",
                              "study": r["_study"], "arm": r["arm"], "task_name": r["task_name"]} for r in jobs])
    sessions["sql_failures"] = sessions["session"].map(failed_by_session)
    sessions.to_csv(CAND.with_name("estimator_equal_safety_sessions.csv"), index=False)
    pd.concat(parts, ignore_index=True).to_csv(CAND, index=False, compression="gzip")


def metrics(cand, sessions, qcol, fcol, level):
    sel = cand[(cand[qcol] <= level) & cand[fcol]]
    null_s = sessions[sessions.task_name.str.contains("null")]
    sig_s = sessions[sessions.task_name.str.contains("multisignal")]
    failed = set(sel[sel.task_name.str.contains("null")].session)
    rec = sel[sel.task_name.str.contains("multisignal")].groupby("session").signal_id.apply(lambda s: s.dropna().nunique())
    recall = sig_s.session.map(rec).fillna(0).div(6).mean()
    n = len(sel)
    return {"level": level, "null_failure_rate": len(failed) / len(null_s), "mean_recall": recall, "n_certified": n,
            "holdout_fdr": (1 - sel.replicated.mean()) if n else np.nan, "dgp_fdr": (1 - sel.dgp_true.mean()) if n else np.nan}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rebuild", action="store_true"); a = ap.parse_args()
    if a.rebuild or not CAND.exists():
        pass1()
    cand = pd.read_csv(CAND)
    sessions = pd.read_csv(CAND.with_name("estimator_equal_safety_sessions.csv"))
    levels = np.unique(np.concatenate([np.logspace(-6, np.log10(0.5), 120), [0.05]]))
    curve = pd.DataFrame([metrics(cand, sessions, q, f, lv) | {"gate": g} for g, (q, f) in GATES.items() for lv in levels])
    curve.to_csv(REPO / "Data/estimator_equal_safety_curve.csv", index=False)

    nominal = curve[np.isclose(curve.level, 0.05)][["gate", "null_failure_rate", "mean_recall", "holdout_fdr", "dgp_fdr"]]
    rows = []
    for target in (0.02, 0.05, 0.10):
        for g in GATES:
            c = curve[(curve.gate == g) & (curve.null_failure_rate <= target + 1e-12)]
            if c.empty:
                rows.append({"target_null_failure": target, "gate": g}); continue
            b = c.sort_values(["mean_recall", "level"]).iloc[-1]
            rows.append({"target_null_failure": target, "gate": g, "level": b.level, "null_failure_rate": b.null_failure_rate,
                         "mean_recall": b.mean_recall, "holdout_fdr": b.holdout_fdr, "dgp_fdr": b.dgp_fdr})
    eq = pd.DataFrame(rows)
    md = ["# Equal-Safety Comparison of Gates (exploratory)", "",
          f"Candidates scored: {len(cand)} across {len(sessions)} sessions. Each gate's BH level was swept over {len(levels)} values; floors unchanged.", "",
          "## At the nominal level (alpha = 0.05; should match Phase 1)", "", nominal.to_markdown(index=False, floatfmt=".3f"), "",
          "## At equal safety (best recall with null-stream failure rate at or below the target)", "", eq.to_markdown(index=False, floatfmt=".4g"), ""]
    (REPO / "Data/estimator_equal_safety_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

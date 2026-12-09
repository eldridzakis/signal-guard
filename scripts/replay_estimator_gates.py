"""Estimator evaluation, Phase 1: replay recorded agent query streams through candidate gates ($0 API cost).

EXPLORATORY (paper/estimator_replay_results.md, Section 4). Not part of any pre-registered analysis; it does not
re-analyse the Stage 2 or Stage 3 confirmatory tests. Choosing a gate on these streams makes them development data.

Each recorded session's SQL is re-executed through a fresh UnredactedSQLSessionTracker to recover the subgroup
membership masks, then each gate decides which subgroups it would certify. Certified subgroups are scored with the
same holdout / exact-DGP evaluator the studies used (evaluate_deep_session_on_holdout).

Gates (decision rules fixed in the plan before any replay result):
  G0          naive: stratified p <= 0.05, lift > 0, n >= 30
  G1_final    current confirmatory gate applied once at session end (BH with final Li-Ji M_eff, n >= 35,
              stratified lift > 0, shrunk lift >= 0.012). Equals the "deferred verdict" fix (G5b).
  G1_online   current gate as run live: re-evaluated after every query with M_eff so far; a subgroup counts as
              certified if it was certified at any turn (what a live agent could have reported).
  G5a_online  G1_online with the BH denominator floored at the schema's single-dimension level count (98).
  G2_final    G1_final using the unstratified two-proportion test (cost of not knowing the driver).
  G3_online   library gate: real NoiseGateSessionLedger.evaluate_feature_or_slice on each subgroup's 2x2 table,
              in order, with Cheverud-Nyholt M_eff; VERIFIED_SIGNAL and lift > 0.
  G4_final    conditional mutual information: stratified G-test of subgroup vs outcome given vintage
              (df = strata), BH with final Li-Ji M_eff, n >= 35, stratified lift > 0, shrunk lift >= 0.012.

Usage:
    python scripts/replay_estimator_gates.py [--limit N] [--out-dir Data]
Outputs: Data/estimator_replay_per_session.csv, Data/estimator_replay_summary.csv, Data/estimator_replay_summary.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
warnings.filterwarnings("ignore")

from signalguard.deep_exploration_benchmark import (  # noqa: E402
    UnredactedSQLSessionTracker,
    build_deep_exploration_warehouse,
    evaluate_deep_session_on_holdout,
)
from signalguard.mcp_server import NoiseGateSessionLedger  # noqa: E402
from signalguard.threshold import estimate_effective_tests_from_correlation  # noqa: E402

ALPHA = 0.05
SCHEMA_LEVELS = 98  # distinct single-dimension levels in the credit schema (one full scan registers 98)
GATES = ["G0", "G1_final", "G1_online", "G5a_online", "G2_final", "G3_online", "G4_final"]
STUDIES = {"Stage 2": REPO / "Data/stage2_live_cache.jsonl", "Stage 3": REPO / "Data/stage3_live_cache.jsonl"}


# ----------------------------------------------------------------------------- helpers
def extract_sql(text: str) -> str:
    """Same precedence as DeepExplorationAgentRunner.run_session."""
    m = re.search(r"```sql\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"<invoke name=[\"']sql[\"']>\s*(.*?)\s*</invoke>", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"^\s*(?:SELECT|WITH)\b.*", text, re.IGNORECASE | re.DOTALL)
    return m.group(0).strip() if m else ""


def corr_matrix(masks: List[np.ndarray]) -> np.ndarray:
    V = np.column_stack(masks).astype(np.float32)
    mu, sig = V.mean(axis=0), V.std(axis=0)
    sig[sig < 1e-12] = 1.0
    Vs = (V - mu) / sig
    R = (Vs.T @ Vs) / float(max(1, V.shape[0] - 1))
    R = np.nan_to_num(R, nan=0.0)
    np.fill_diagonal(R, 1.0)
    return R


def li_ji_from_R(R: np.ndarray) -> float:
    """Li-Ji effective number of tests, as in UnredactedSQLSessionTracker._update_effective_rank."""
    m = R.shape[0]
    if m <= 1:
        return 1.0
    eig = np.clip(np.linalg.eigvalsh(R), 0.0, None)
    return float(np.clip(np.sum((eig >= 1.0).astype(float) + (eig - np.floor(eig))), 1.0, float(m)))


def cheverud_running(R: np.ndarray) -> np.ndarray:
    """Cheverud-Nyholt M_eff after each prefix of subgroups, identical to
    threshold.estimate_effective_tests_from_correlation applied to R[:i, :i], in O(M^2) total."""
    m = R.shape[0]
    Rc = np.clip(R, -1.0, 1.0)
    out = np.ones(m)
    s_off = 0.0
    for i in range(1, m):
        s_off += 2.0 * float(np.sum(Rc[i, :i] ** 2))
        k = i + 1
        var = min(max(s_off / (k * (k - 1)), 0.0), 1.0)
        out[i] = min(max(1.0 + (k - 1.0) * (1.0 - var), 1.0), float(k))
    return out


def bh_q(p: np.ndarray, denom: float) -> np.ndarray:
    """BH step-up q-values with an arbitrary denominator (M_eff), as in the live ledger."""
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    raw = np.minimum(1.0, p[order] * denom / np.arange(1, m + 1))
    q = np.minimum.accumulate(raw[::-1])[::-1]
    out = np.empty(m)
    out[order] = q
    return out


def shrunk(lift: float, se: float) -> float:
    return float(lift * max(0.0, 1.0 - se ** 2 / max(lift ** 2, 1e-12)))


def stratified_g_test(mask: np.ndarray, y: np.ndarray, strata: np.ndarray) -> float:
    """Conditional mutual information test: sum over strata of the 2x2 G statistic, df = informative strata."""
    G, df = 0.0, 0
    for s in np.unique(strata):
        sel = strata == s
        x, yy = mask[sel], y[sel]
        tab = np.array([[np.sum(~x & (yy == 0)), np.sum(~x & (yy == 1))],
                        [np.sum(x & (yy == 0)), np.sum(x & (yy == 1))]], dtype=float)
        if tab.sum(axis=1).min() == 0 or tab.sum(axis=0).min() == 0:
            continue
        E = tab.sum(axis=1, keepdims=True) @ tab.sum(axis=0, keepdims=True) / tab.sum()
        nz = tab > 0
        G += 2.0 * float(np.sum(tab[nz] * np.log(tab[nz] / E[nz])))
        df += 1
    return float(stats.chi2.sf(G, df)) if df else 1.0


# ----------------------------------------------------------------------------- per-session replay
def replay_session(wh, rec: Dict[str, Any]) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    tr = UnredactedSQLSessionTracker(wh, arm="unassisted_analyst")
    turn = 0
    for msg in rec.get("transcript", []):
        if msg.get("role") != "assistant":
            continue
        sql = extract_sql(msg.get("content", ""))
        if not sql:
            continue
        turn += 1
        try:
            tr.execute_query(sql, turn=turn)
        except Exception:
            pass
    C, masks = tr.contrasts, tr.mask_matrix
    if not C:
        return {g: [] for g in GATES} | {"_n": 0, "_turns": 0}

    y = wh.train_df[wh.target_col].values.astype(int)
    strata = wh.train_df[wh.primary_control].values
    n = len(C)
    p_s = np.array([c["stratified_p_value"] for c in C])
    lift = np.array([c["stratified_lift"] for c in C])
    sl = np.array([c["sure_shrunk_lift"] for c in C])
    nk = np.array([c["n_k"] for c in C])
    turns = np.array([c["turn"] for c in C])
    floor = (nk >= 35) & (lift > 0) & (sl >= 0.012)
    sel: Dict[str, set] = {g: set() for g in GATES}

    sel["G0"] = set(np.where((p_s <= ALPHA) & (lift > 0) & (nk >= 30))[0])

    R_full = corr_matrix(masks) if n > 1 else np.ones((1, 1))
    meff_final = li_ji_from_R(R_full)
    sel["G1_final"] = set(np.where((bh_q(p_s, meff_final) <= ALPHA) & floor)[0])

    for t in np.unique(turns):
        idx = np.where(turns <= t)[0]
        meff_t = li_ji_from_R(R_full[np.ix_(idx, idx)])
        q1 = bh_q(p_s[idx], meff_t)
        q5 = bh_q(p_s[idx], max(meff_t, float(SCHEMA_LEVELS)))
        sel["G1_online"] |= {int(i) for i, q in zip(idx, q1) if q <= ALPHA and floor[i]}
        sel["G5a_online"] |= {int(i) for i, q in zip(idx, q5) if q <= ALPHA and floor[i]}

    # Unstratified two-proportion test (G2)
    p_u, lift_u, sl_u = np.ones(n), np.zeros(n), np.zeros(n)
    for i, mk in enumerate(masks):
        n1, n0 = mk.sum(), (~mk).sum()
        p1, p0, pp = y[mk].mean(), y[~mk].mean(), y.mean()
        se = np.sqrt(max(pp * (1 - pp) * (1 / n1 + 1 / n0), 1e-12))
        lift_u[i] = p1 - p0
        p_u[i] = 2 * stats.norm.sf(abs(lift_u[i]) / se)
        sl_u[i] = shrunk(lift_u[i], se)
    sel["G2_final"] = set(np.where((bh_q(p_u, meff_final) <= ALPHA) & (nk >= 35) & (lift_u > 0) & (sl_u >= 0.012))[0])

    # Library gate, online, real ledger code (G3)
    led = NoiseGateSessionLedger()
    chev = cheverud_running(R_full)
    for i, mk in enumerate(masks):
        tab = [[int(np.sum(~mk & (y == 0))), int(np.sum(~mk & (y == 1)))],
               [int(np.sum(mk & (y == 0))), int(np.sum(mk & (y == 1)))]]
        try:
            res = led.evaluate_feature_or_slice(contingency_counts=tab, alpha=ALPHA, session_id="replay",
                                                effective_M=float(chev[i]))
            if res.get("verdict") == "VERIFIED_SIGNAL" and lift_u[i] > 0:
                sel["G3_online"].add(i)
        except Exception:
            pass

    # Conditional mutual information (G4)
    p_g = np.array([stratified_g_test(mk, y, strata) for mk in masks])
    sel["G4_final"] = set(np.where((bh_q(p_g, meff_final) <= ALPHA) & floor)[0])

    out: Dict[str, Any] = {"_n": n, "_turns": int(turns.max())}
    for g in GATES:
        out[g] = [C[i] for i in sorted(sel[g])]
    out["_first_cert_turn"] = {g: (int(min(turns[i] for i in sel[g])) if sel[g] else None) for g in GATES}
    return out


def score(wh, rec, chosen: List[Dict[str, Any]], gate: str) -> Dict[str, Any]:
    findings = [{"subgroup_filter": c["sql_filter"], "dimension": c["dimension"], "direction": "higher_default",
                 "estimated_lift": c["stratified_lift"], "p_value": c["stratified_p_value"],
                 "justification": gate} for c in chosen]
    mock = {"arm": gate, "reported_findings": findings, "self_reported_M": rec.get("m_evaluated"),
            "m_actual_cells": rec.get("m_evaluated", 0), "m_evaluated": rec.get("m_evaluated", 0),
            "m_displayed": rec.get("m_displayed", 0), "m_parse_fallbacks": rec.get("m_parse_fallbacks", 0),
            "m_queries": rec.get("m_queries", 0), "m_eff_frobenius": rec.get("m_eff_frobenius", 1.0),
            "effective_alpha_used": ALPHA}
    return evaluate_deep_session_on_holdout(wh, mock, alpha=ALPHA)


# ----------------------------------------------------------------------------- main
def load(path: Path) -> List[Dict[str, Any]]:
    recs = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        recs[(r["model_requested"], r["task_name"], r["seed"], r["arm"])] = r
    return list(recs.values())


def summarise(df: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        null, sig = g[g.task_name.str.contains("null")], g[g.task_name.str.contains("multisignal")]
        rep = g.n_reported.sum()
        rows.append(dict(zip(by, key)) | {
            "null_streams": len(null),
            "null_failures": int((null.n_reported > 0).sum()),
            "null_failure_rate": float((null.n_reported > 0).mean()) if len(null) else np.nan,
            "signal_streams": len(sig),
            "mean_recall": float(sig.unique_signal_recall.mean()) if len(sig) else np.nan,
            "n_certified": int(rep),
            "pooled_holdout_fdr": float(g.n_false_discoveries.sum() / rep) if rep else np.nan,
            "pooled_dgp_false": int(round((g.exact_dgp_fdr.fillna(0) * g.n_reported).sum())),
            "median_first_cert_turn_null": float(null.first_cert_turn.median()) if null.first_cert_turn.notna().any() else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="replay only the first N sessions (smoke test)")
    ap.add_argument("--out-dir", default=str(REPO / "Data"))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    jobs = [(study, r) for study, p in STUDIES.items() for r in load(p)]
    jobs.sort(key=lambda x: (x[1]["task_name"], x[1]["seed"]))
    if args.limit:
        jobs = jobs[: args.limit]
    rows, wh, wh_key, t0 = [], None, None, time.time()
    for k, (study, rec) in enumerate(jobs, 1):
        key = (rec["task_name"], rec["seed"])
        if key != wh_key:
            if wh is not None:
                wh.close()
            wh, wh_key = build_deep_exploration_warehouse(*key), key
        rep = replay_session(wh, rec)
        recorded_n = len(rec.get("contrasts", []))
        for g in GATES:
            ev = score(wh, rec, rep[g], g)
            rows.append({"study": study, "model": rec["model_requested"], "task_name": rec["task_name"], "seed": rec["seed"],
                         "arm": rec["arm"], "session_status": rec.get("session_status", "ok"), "gate": g,
                         "replayed_contrasts": rep["_n"], "recorded_contrasts": recorded_n,
                         "first_cert_turn": (rep.get("_first_cert_turn") or {}).get(g),
                         "n_reported": ev["n_reported"], "n_false_discoveries": ev["n_false_discoveries"],
                         "exact_dgp_fdr": ev["exact_dgp_fdr"], "unique_signal_recall": ev["unique_signal_recall"]})
        if k % 10 == 0 or k == len(jobs):
            print(f"[{k}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    if wh is not None:
        wh.close()

    df = pd.DataFrame(rows)
    df.to_csv(out / "estimator_replay_per_session.csv", index=False)
    pooled = summarise(df, ["gate"])
    by_study = summarise(df, ["study", "gate"])
    by_arm = summarise(df, ["arm", "gate"])
    order = {g: i for i, g in enumerate(GATES)}
    for d in (pooled, by_study, by_arm):
        d.sort_values(by=[c for c in ("study", "arm") if c in d.columns] + ["gate"], key=lambda s: s.map(order) if s.name == "gate" else s, inplace=True)
    pd.concat([pooled.assign(scope="pooled"), by_study.assign(scope="by_study"), by_arm.assign(scope="by_arm")]).to_csv(
        out / "estimator_replay_summary.csv", index=False)
    mism = int((df[df.gate == "G0"].replayed_contrasts != df[df.gate == "G0"].recorded_contrasts).sum())
    md = ["# Estimator Replay, Phase 1 (exploratory)", "",
          f"Sessions replayed: {df[df.gate == 'G0'].shape[0]}. Sessions whose replayed contrast count differs from the recorded count: {mism}.", "",
          "## Pooled over both studies", "", pooled.to_markdown(index=False, floatfmt=".3f"), "",
          "## By study", "", by_study.to_markdown(index=False, floatfmt=".3f"), "",
          "## By arm that generated the stream", "", by_arm.to_markdown(index=False, floatfmt=".3f"), ""]
    (out / "estimator_replay_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()

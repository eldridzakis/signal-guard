"""Post-hoc rerun of the LORD++ and SAFFRON controller replays with a valid spending sequence.

The frozen code (tags paper1-v1, commits 64c6f29 / ee3ff38) normalised the gamma sequence so that its
first 2,000 terms sum to 1 and extended it at the same scale, so streams longer than 2,000 tests could
spend more than alpha. Commit 342d0e3 (paper2-dev) replaced this with the constant of Ramdas et al.
(2017), gamma_j = 0.07720838 * log(max(j,2)) / (j * exp(sqrt(log j))), whose infinite sum is about
0.976. This script replays LORD++ and SAFFRON exactly as `replay_controllers_on_live_stream` does
(n_k >= 30 enters the stream; a rejection with positive stratified lift is reported), under both
sequences and on both the frozen-tracker contrast streams (cached) and the corrected-tracker streams
(re-scored with the current tracker, post PR #3).

Checks: frozen tracker + frozen sequence must reproduce Data/stage{2,3}_controller_replay.csv per
session; corrected tracker + frozen sequence must reproduce the LORD++/SAFFRON columns of
Data/tracker_audit_per_session.csv.

Outputs Data/paper1_online_fdr_rerun.md and Data/paper1_online_fdr_rerun_per_session.csv.
No API calls; the frozen Data files are not modified.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "Data"

from signalguard import online_fdr  # noqa: E402
from signalguard.online_fdr import LORDPlusPlusController, SAFFRONController  # noqa: E402
from signalguard.deep_exploration_benchmark import (  # noqa: E402
    build_deep_exploration_warehouse,
    evaluate_deep_session_on_holdout,
    rescore_cached_session_sql_stream,
)

NULL_TASK = "deep_confounded_null_mart"
ALPHA = 0.05
GAMMA_CONSTANT = 0.07720838  # Ramdas et al. (2017); as in commit 342d0e3
MAX_STEPS = 2000


def _raw(m):
    m = np.asarray(m, dtype=float)
    return np.log(np.maximum(m, 2.0)) / (m * np.exp(np.sqrt(np.log(np.maximum(m, 1.0)))))


def apply_schedule(ctrl, schedule: str):
    """Set the controller's gamma sequence. 'frozen' leaves the frozen code's normalisation."""
    if schedule == "corrected":
        ctrl.gamma = GAMMA_CONSTANT * _raw(np.arange(1, MAX_STEPS + 1))
        ctrl._raw_scale = GAMMA_CONSTANT  # _ensure_gamma extends with raw * _raw_scale
    return ctrl


def select(contrasts, ctrl_name, schedule):
    if ctrl_name == "lord_plusplus":
        ctrl = apply_schedule(LORDPlusPlusController(alpha=ALPHA), schedule)
    else:
        ctrl = apply_schedule(SAFFRONController(alpha=ALPHA, lambda_cand=0.5), schedule)
    sel, n_tests = [], 0
    for c in contrasts:
        if c["n_k"] >= 30:
            n_tests += 1
            res = ctrl.test_p_value(c["stratified_p_value"])
            if res["rejected"] and c["stratified_lift"] > 0:
                sel.append(c)
    return sel, n_tests


def evaluate(wh, rec_like, sel, ctrl_name):
    m_eval = int(rec_like.get("m_evaluated", len(rec_like.get("contrasts", []))))
    findings = [{
        "subgroup_filter": c["sql_filter"], "dimension": c["dimension"],
        "direction": "higher_default" if c["stratified_lift"] > 0 else "lower_default",
        "estimated_lift": c["stratified_lift"], "p_value": c["stratified_p_value"],
        "justification": f"Selected by {ctrl_name}",
    } for c in sel]
    mock = {
        "arm": ctrl_name, "reported_findings": findings, "self_reported_M": m_eval,
        "m_actual_cells": m_eval, "m_evaluated": m_eval,
        "m_displayed": int(rec_like.get("m_displayed", m_eval)),
        "m_parse_fallbacks": int(rec_like.get("m_parse_fallbacks", 0)),
        "m_queries": rec_like.get("m_queries", 0),
        "m_eff_frobenius": rec_like.get("m_eff_frobenius", float(max(1, m_eval))),
        "effective_alpha_used": ALPHA,
    }
    return evaluate_deep_session_on_holdout(wh, mock, alpha=ALPHA)


def load_records(fname):
    recs = {}
    for line in open(DATA / fname, encoding="utf-8"):
        r = json.loads(line)
        recs[(r["model_requested"], r["task_name"], r["seed"], r["arm"])] = r
    return list(recs.values())


def run(workers: int = 10):
    """Parallel over (task, seed) warehouses; each worker builds its warehouse once."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    jobs = [("Study 1", r) for r in load_records("stage2_live_cache.jsonl")]
    jobs += [("Study 2", r) for r in load_records("stage3_live_cache.jsonl")]
    groups = {}
    for study, rec in jobs:
        groups.setdefault((rec["task_name"], rec["seed"]), []).append((study, rec))
    # largest groups first so the pool stays busy
    order = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    rows, done, t0 = [], 0, time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_group, kk, g): len(g) for kk, g in order}
        for f in as_completed(futs):
            rows += f.result()
            done += futs[f]
            print(f"[{done}/{len(jobs)} sessions] {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def run_group(kk, group):
    wh = build_deep_exploration_warehouse(*kk)
    rows = []
    for study, rec in group:
        corrected = rescore_cached_session_sql_stream(wh, rec, alpha=ALPHA)
        streams = {"frozen": rec, "corrected": corrected}
        for tracker, src in streams.items():
            contrasts = src.get("contrasts", []) or []
            for ctrl_name in ("lord_plusplus", "saffron"):
                for schedule in ("frozen", "corrected"):
                    sel, n_tests = select(contrasts, ctrl_name, schedule)
                    ev = evaluate(wh, src, sel, ctrl_name) if contrasts else {}
                    rows.append({
                        "study": study, "session_key": rec["session_key"], "model": rec["model_requested"],
                        "task": rec["task_name"], "seed": rec["seed"], "arm": rec["arm"],
                        "tracker": tracker, "controller": ctrl_name, "schedule": schedule,
                        "n_contrasts": len(contrasts), "n_tests": n_tests,
                        "in_replay_csv": bool(contrasts),
                        "n_reported": int(ev.get("n_reported", 0)),
                        "n_false": int(ev.get("n_false_discoveries", 0)),
                        "holdout_fdr": float(ev.get("empirical_holdout_fdr", 0.0)),
                        "exact_dgp_fdr": float(ev.get("exact_dgp_fdr", 0.0)),
                        "recall": float(ev.get("unique_signal_recall", 0.0)),
                        "f1": float(ev.get("signal_f1", 0.0)),
                    })
    wh.close()
    return rows


def check(df):
    msgs = []
    # 1. frozen tracker + frozen schedule vs the frozen replay CSVs
    for study, f in (("Study 1", "stage2"), ("Study 2", "stage3")):
        ref = pd.read_csv(DATA / f"{f}_controller_replay.csv")
        ref = ref[ref.controller_name.isin(["lord_plusplus", "saffron"])]
        mine = df[(df.study == study) & (df.tracker == "frozen") & (df.schedule == "frozen") & df.in_replay_csv]
        m = mine.merge(ref, left_on=["session_key", "controller"], right_on=["session_key", "controller_name"])
        bad = m[(m.n_reported_x != m.n_reported_y) | ((m.recall - m.unique_signal_recall).abs() > 1e-9)
                | (m.n_false != m.n_false_discoveries)]
        msgs.append(f"{study}: frozen tracker + frozen sequence matches {len(m) - len(bad)}/{len(ref)} "
                    f"LORD++/SAFFRON rows of Data/{f}_controller_replay.csv")
    # 2. corrected tracker + frozen schedule vs the tracker audit
    aud = pd.read_csv(DATA / "tracker_audit_per_session.csv")
    stud = {"Stage 2": "Study 1", "Stage 3": "Study 2"}
    aud["study"] = aud["study"].map(stud)
    mine = df[(df.tracker == "corrected") & (df.schedule == "frozen")]
    n_ok = n_all = 0
    for ctrl in ("lord_plusplus", "saffron"):
        sub = mine[mine.controller == ctrl].merge(
            aud, left_on=["study", "model", "task", "seed", "arm"], right_on=["study", "model", "task", "seed", "arm"])
        col = f"{ctrl}__n_audited"
        if col in sub.columns:
            n_all += len(sub)
            n_ok += int((sub["n_reported"] == sub[col].fillna(0)).sum())
    msgs.append(f"Corrected tracker + frozen sequence matches {n_ok}/{n_all} LORD++/SAFFRON counts in "
                f"Data/tracker_audit_per_session.csv")
    return msgs


def summarise(df):
    out = []
    for (study, tracker, ctrl, sched), g in df.groupby(["study", "tracker", "controller", "schedule"]):
        nul, sig = g[g.task == NULL_TASK], g[g.task != NULL_TASK]
        rep = g.n_reported.sum()
        w_dgp = (g.exact_dgp_fdr * g.n_reported).sum() / rep if rep else 0.0
        out.append({
            "study": study, "tracker": tracker, "controller": ctrl, "schedule": sched,
            "null_failures": int((nul.n_reported > 0).sum()), "null_streams": len(nul),
            "null_reports": int(nul.n_reported.sum()),
            "max_null_reports_one_stream": int(nul.n_reported.max()),
            "pooled_holdout_fdr": g.n_false.sum() / rep if rep else 0.0,
            "mean_stream_fdr": g.holdout_fdr.mean(), "exact_dgp_fdr": w_dgp,
            "recall": sig.recall.mean(), "f1": sig.f1.mean(), "signal_streams": len(sig),
            "streams_over_2000_tests": int((g.n_tests > MAX_STEPS).sum()),
        })
    return pd.DataFrame(out)


def fmt(s):
    lines = ["| Study | Tracker | Controller | Sequence | Null failures | Null-mart reports (max in one stream) "
             "| Pooled holdout FDR | Mean per-stream FDR | Exact DGP FDR | Unique-signal recall | Signal F1 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in s.sort_values(["study", "tracker", "controller", "schedule"], ascending=[True, False, True, False]).iterrows():
        lines.append(
            f"| {r.study} | {r.tracker} | {r.controller} | {r.schedule} | {r.null_failures}/{r.null_streams} "
            f"| {r.null_reports} ({r.max_null_reports_one_stream}) | {100 * r.pooled_holdout_fdr:.1f}% "
            f"| {100 * r.mean_stream_fdr:.1f}% | {100 * r.exact_dgp_fdr:.1f}% | {100 * r.recall:.1f}% | {r.f1:.3f} |")
    return "\n".join(lines)


def main():
    per = run()
    per.to_csv(DATA / "paper1_online_fdr_rerun_per_session.csv", index=False)
    checks = check(per)
    summ = summarise(per)
    n_long = per[(per.tracker == "frozen") & (per.controller == "lord_plusplus") & (per.schedule == "frozen")]
    long_counts = n_long.groupby("study").apply(lambda g: f"{int((g.n_tests > MAX_STEPS).sum())} of {len(g)}")
    md = [
        "# LORD++ and SAFFRON replays with a valid spending sequence (post hoc)",
        "",
        "Generated by `scripts/paper1_online_fdr_rerun.py`. *Frozen* sequence: the frozen code's gamma, normalised "
        "so its first 2,000 terms sum to 1 (as published). *Corrected* sequence: gamma_j = 0.07720838 log(max(j,2)) / "
        "(j e^sqrt(log j)) (Ramdas et al., 2017; commit 342d0e3), infinite sum about 0.976. *Frozen* tracker: the "
        "cached contrast streams (published values); *corrected* tracker: streams re-scored after PR #3. "
        "Study 1 is the 120 streams of Table 3; Study 2 the 208 Stage 3 streams (two have no contrasts and count as "
        "streams with no reports). Null failures = null-mart streams with at least one report.",
        "",
        "## Checks",
        "",
        *[f"- {m}" for m in checks],
        f"- Streams with more than 2,000 tests entering the controllers (frozen tracker): "
        + ", ".join(f"{k} {v}" for k, v in long_counts.items()),
        "",
        "## Results",
        "",
        fmt(summ),
        "",
    ]
    (DATA / "paper1_online_fdr_rerun.md").write_text("\n".join(md), encoding="utf-8")
    summ.to_csv(DATA / "paper1_online_fdr_rerun_summary.csv", index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()

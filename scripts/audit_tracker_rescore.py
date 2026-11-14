"""Post-hoc audit of the hypothesis counter: re-score every Stage 2/3 session under two tracker versions.

Replays each recorded session's SQL with `rescore_cached_session_sql_stream` from the benchmark code in a given
checkout and writes per-session accounting (M, parse fallbacks, decision-time Bonferroni pass fraction, holdout
endpoints, controller-replay results). Run it once per code version, then merge the two outputs with --compare.

The frozen Data/stage2_* and Data/stage3_* files are never modified.

Usage:
    python scripts/audit_tracker_rescore.py run <repo_checkout> <out.csv>
    python scripts/audit_tracker_rescore.py compare <old.csv> <new.csv> <merged_out.csv>
"""
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
DATA = Path(__file__).resolve().parents[1] / "Data"
KEY = ["study", "model", "task", "seed", "arm"]


def run(repo: str, out: str) -> None:
    sys.path.insert(0, repo)
    import pandas as pd
    from signalguard.deep_exploration_benchmark import build_deep_exploration_warehouse, rescore_cached_session_sql_stream

    jobs = []
    for study, fname in (("Stage 2", "stage2_live_cache.jsonl"), ("Stage 3", "stage3_live_cache.jsonl")):
        recs = {}
        for line in open(DATA / fname, encoding="utf-8"):
            r = json.loads(line)
            recs[(r["model_requested"], r["task_name"], r["seed"], r["arm"])] = r
        jobs += [(study, r) for r in recs.values()]
    jobs.sort(key=lambda x: (x[1]["task_name"], x[1]["seed"]))
    rows, wh, key, t0 = [], None, None, time.time()
    for k, (study, rec) in enumerate(jobs, 1):
        kk = (rec["task_name"], rec["seed"])
        if kk != key:
            if wh is not None:
                wh.close()
            wh, key = build_deep_exploration_warehouse(*kk), kk
        rs = rescore_cached_session_sql_stream(wh, rec, alpha=0.05)
        ho, cr = rs.get("holdout_eval", {}) or {}, rs.get("controller_replay", {}) or {}
        row = {"study": study, "model": rec["model_requested"], "task": rec["task_name"], "seed": rec["seed"],
               "arm": rec["arm"], "cached_m_eval": rec.get("m_evaluated"), "m_eval": rs.get("m_evaluated"),
               "m_disp": rs.get("m_displayed"), "fallbacks": rs.get("m_parse_fallbacks"),
               "n_contrasts": len(rs.get("contrasts", [])), "n_reported": ho.get("n_reported"),
               "null_fail": ho.get("null_fwer_violation"), "recall": ho.get("unique_signal_recall"),
               "bonf_pass": ho.get("decision_time_bonf_pass_frac")}
        for c, ev in cr.items():
            row[f"{c}__n"], row[f"{c}__recall"] = ev.get("n_reported"), ev.get("unique_signal_recall")
        rows.append(row)
        if k % 25 == 0 or k == len(jobs):
            print(f"[{k}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def compare(old: str, new: str, out: str) -> None:
    import pandas as pd
    m = pd.read_csv(old).merge(pd.read_csv(new), on=KEY, suffixes=("_frozen", "_audited"))
    m.to_csv(out, index=False)
    print(f"wrote {out} ({len(m)} sessions)")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)

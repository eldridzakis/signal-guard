"""Stage 3 replay parity for the guardrail harness: do BH and LORD++ reproduce Data/stage3_controller_replay.csv?

Each Stage 3 recorded stream is replayed on its own recorded task and seed. BH (online_prefix_bh) and LORD++
(lord_plusplus) use the same selection rules as replay_controllers_on_live_stream. Selected subgroups are scored with
the shared holdout evaluator. Counts are compared with the CSV rows on n_reported, n_replicated and exact_dgp_fdr.

Mismatched sessions are diagnosed: the replayed contrast list is compared with rec["contrasts"] (sql_filter, n_k) for
each session, and BH is also run on the recorded contrast list. The live code revision of each session (code_git_sha)
is recorded. The causal check, replaying a mismatched session at its recorded revision in a temporary git worktree, is
recorded in the markdown (see ROOT_CAUSE), since it needs a checkout of old commits.

LORD++ depends on the gamma schedule. Committed code uses the textbook constant (commit b6da81a). The --old-gamma
scratch mode patches the schedule in this process only (to the pre-b6da81a normalised schedule, whose first 2000 terms
sum to 1) and writes its own result file. Nothing in the repo is changed.

Usage:
    python scripts/guardrail_stage3_parity.py                # committed gamma; writes the parity table
    python scripts/guardrail_stage3_parity.py --old-gamma    # scratch run with the old schedule (in-process patch)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
warnings.filterwarnings("ignore")

import signalguard.online_fdr as ONLINE  # noqa: E402
from signalguard import guardrails as G  # noqa: E402
from signalguard.deep_exploration_benchmark import (  # noqa: E402
    _open_holdout_store, build_deep_exploration_warehouse, replay_transcript_sql, score_subgroup_on_holdout,
)

ALPHA = 0.05
STAGE3 = REPO / "Data/stage3_live_cache.jsonl"
CSV = REPO / "Data/stage3_controller_replay.csv"
OUT_JSON = {False: REPO / "Data/guardrail_stage3_parity_committed_gamma.json",
            True: REPO / "Data/guardrail_stage3_parity_old_gamma_scratch.json"}
OUT_MD = REPO / "Data/guardrail_stage3_parity.md"

ROOT_CAUSE = """### Root cause of the 10 mismatched BH and LORD++ rows

The mismatches are a contrast-registration change in the tracker, not a difference in the BH or LORD++ rules.

- Commit `2c1161b` ("fix(gate): count evaluated subgroup hypotheses per the pre-registered rule", 2026-11-11) changed
  how subgroup masks and contrasts are registered in `signalguard/deep_exploration_benchmark.py`. Examples from the
  change: WHERE-derived masks, aliased, boolean and CASE keys, and UNION segment labels.
- The live Stage 3 sessions were recorded at code revision `df318055` (9 of the 10) and `4b03a1e` (the Gemini session).
  Both revisions predate `2c1161b`.
- Verified in temporary worktrees (removed afterwards): replaying a mismatched session at `df318055` reproduces the
  recorded contrast list exactly (114 of 114); at `4b03a1e` the Gemini session reproduces its recorded 78 contrasts
  exactly; at `2c1161b^` the 114 contrasts also reproduce; at `2c1161b` the same transcript yields a different list
  (a predicate such as `grade = 'F' AND internal_risk_tier = 'Tier_5_Caution' AND sub_grade_band = 'FG_tier'` is
  registered in the recorded list but replaced by a compound OR/IN predicate in the new list).
- At HEAD the same transcripts register a different number of contrasts, in both directions: 114 recorded becomes 102
  for the first session, and 113 recorded becomes 4,097 for another. The large counts come from the same change
  (alias, CASE and UNION handling produces many more distinct masks). BH therefore runs over a different family for
  these sessions. The harness's pass 1 uses HEAD, so its dev and test replicates inherit these counts.
- On the recorded contrast lists, BH reproduces the CSV n_reported in 10 of 10 sessions. LORD++ reproduces it in
  10 of 10 under the old schedule and in 3 of 10 under the committed schedule (the gamma effect). So the CSV rows for
  these sessions were computed on the recorded contrast lists. The other 196 sessions match the replay at HEAD.

Consequence: the replay of Stage 3 streams at HEAD is not a faithful reproduction of the live contrast lists for
streams recorded before `2c1161b`. The guardrail harness does not depend on those contrast lists, since it replays
transcripts on new warehouses at HEAD.
"""


def old_gamma_schedule(max_steps: int = 2000) -> np.ndarray:
    """Pre-b6da81a schedule: raw / sum(raw over the first max_steps terms). Scratch use only."""
    m = np.arange(1, max_steps + 1, dtype=float)
    log_m = np.log(np.maximum(m, 1.0))
    num = np.log(np.maximum(m, 2.0))
    den = m * np.exp(np.sqrt(log_m))
    raw = num / den
    return raw / np.sum(raw)


def bh_selected(contrasts) -> int:
    p = np.array([c["stratified_p_value"] for c in contrasts], dtype=float)
    lift = np.array([c["stratified_lift"] for c in contrasts], dtype=float)
    nk = np.array([c["n_k"] for c in contrasts])
    return len([i for i in G.bh_select(p, ALPHA) if nk[i] >= 30 and lift[i] > 0])


def _replay_one(job):
    key, rec = job
    wh = build_deep_exploration_warehouse(rec["task_name"], seed=int(rec["seed"]))
    try:
        tr = replay_transcript_sql(wh, rec["transcript"], arm=rec["arm"], alpha=ALPHA)
        C = tr.contrasts
        p = np.array([c["stratified_p_value"] for c in C], dtype=float)
        lift = np.array([c["stratified_lift"] for c in C], dtype=float)
        nk = np.array([c["n_k"] for c in C])
        out = {}
        ok = nk >= 30
        bh = [i for i in G.bh_select(p, ALPHA) if ok[i] and lift[i] > 0]
        ctrl = ONLINE.LORDPlusPlusController(alpha=ALPHA)
        lord = [i for i in range(len(C)) if ok[i] and ctrl.test_p_value(float(p[i]))["rejected"] and lift[i] > 0]
        ho_conn, ho_df = _open_holdout_store(wh)
        for name, sel in (("online_prefix_bh", bh), ("lord_plusplus", lord)):
            verdicts = [score_subgroup_on_holdout(wh, {"subgroup_filter": C[i]["sql_filter"], "dimension": C[i]["dimension"],
                                                       "direction": "higher_default"}, ho_conn, ho_df, alpha=ALPHA)
                        for i in sel]
            n = len(sel)
            n_true = sum(v["is_dgp_true"] for v in verdicts)
            out[name] = {"n_reported": n, "n_replicated": sum(v["replicated"] for v in verdicts),
                         "exact_dgp_fdr": ((n - n_true) / n) if n else 0.0}
        ho_conn.close()
        replayed = [(c["sql_filter"], int(c["n_k"])) for c in C]
        return key, out, replayed
    finally:
        wh.close()


def diagnose(key: str, rec, replayed) -> dict:
    recorded = [(c["sql_filter"], int(c["n_k"])) for c in rec["contrasts"]]
    first = next((i for i, (a, b) in enumerate(zip(replayed, recorded)) if a != b), None)
    if first is None and len(replayed) != len(recorded):
        first = min(len(replayed), len(recorded))
    return {
        "session": key, "code_git_sha": rec.get("code_git_sha", "")[:10],
        "recorded_contrasts": len(recorded), "replayed_contrasts_head": len(replayed),
        "bh_on_recorded": bh_selected(rec["contrasts"]),
        "first_difference_index": first,
        "recorded_at_first": recorded[first][0] if first is not None and first < len(recorded) else "",
        "replayed_at_first": replayed[first][0] if first is not None and first < len(replayed) else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-gamma", action="store_true", help="scratch run: old schedule patched in this process")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--md-only", action="store_true", help="rebuild the markdown from the saved JSON files")
    args = ap.parse_args()
    if args.md_only:
        return write_markdown()
    if args.old_gamma:
        ONLINE.default_gamma_schedule = old_gamma_schedule

    rows = pd.read_csv(CSV)
    rows = rows[rows.controller_name.isin(["online_prefix_bh", "lord_plusplus"])]
    keys = set(rows.session_key)
    recs = {}
    for line in open(STAGE3, encoding="utf-8"):
        r = json.loads(line)
        if r["session_key"] in keys:
            recs[r["session_key"]] = r
    jobs = [(k, recs[k]) for k in sorted(recs)]
    with mp.get_context("fork").Pool(args.jobs) as pool:
        results_list = pool.map(_replay_one, jobs, chunksize=2)
    results = {k: out for k, out, _ in results_list}
    replayed = {k: rep for k, _, rep in results_list}

    summary = {}
    diag = []
    for name in ("online_prefix_bh", "lord_plusplus"):
        sub = rows[rows.controller_name == name]
        exact = {"n_reported": 0, "n_replicated": 0, "exact_dgp_fdr": 0}
        mism = []
        for _, r in sub.iterrows():
            mine = results.get(r.session_key, {}).get(name)
            if mine is None:
                mism.append(r.session_key)
                continue
            same_n = mine["n_reported"] == int(r.n_reported)
            same_rep = mine["n_replicated"] == int(r.n_replicated)
            same_fdr = abs(mine["exact_dgp_fdr"] - float(r.exact_dgp_fdr)) < 1e-9
            exact["n_reported"] += int(same_n)
            exact["n_replicated"] += int(same_rep)
            exact["exact_dgp_fdr"] += int(same_fdr)
            if not (same_n and same_rep and same_fdr):
                mism.append(r.session_key)
        summary[name] = {"rows": int(len(sub)), "match": exact, "mismatched_sessions": mism, "n_mismatched": len(mism)}
    bh_mism = summary["online_prefix_bh"]["mismatched_sessions"]
    for key in bh_mism:
        d = diagnose(key, recs[key], replayed[key])
        d["csv_n_reported"] = int(rows[(rows.session_key == key) & (rows.controller_name == "online_prefix_bh")].n_reported.iloc[0])
        diag.append(d)
    out = {"gamma": "old (pre-b6da81a, scratch)" if args.old_gamma else "committed (0.07720838)", "summary": summary,
           "diagnosis_bh_mismatches": diag}
    OUT_JSON[args.old_gamma].write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"gamma": out["gamma"], "summary": {k: {kk: vv for kk, vv in v.items() if kk != "mismatched_sessions"}
                                                         for k, v in summary.items()}}, indent=2, sort_keys=True))

    write_markdown()


def write_markdown() -> None:
    runs = {}
    for flag in (False, True):
        if OUT_JSON[flag].exists():
            runs[flag] = json.loads(OUT_JSON[flag].read_text(encoding="utf-8"))
    if False in runs:
        lines = ["## Stage 3 replay parity (harness vs Data/stage3_controller_replay.csv)", "",
                 "Rows compared per controller: n_reported, n_replicated and exact DGP-FDR. Each cell is the number of "
                 "sessions that match, out of the rows compared.", "",
                 "| gamma schedule | controller | rows | n_reported | n_replicated | exact DGP-FDR | sessions mismatched |",
                 "|---|---|---|---|---|---|---|"]
        for flag in (False, True):
            if flag not in runs:
                continue
            for name, s in runs[flag]["summary"].items():
                lines.append(f"| {runs[flag]['gamma']} | {name} | {s['rows']} | {s['match']['n_reported']} | "
                             f"{s['match']['n_replicated']} | {s['match']['exact_dgp_fdr']} | {s['n_mismatched']} |")
        lines += ["", "LORD++ with the committed gamma differs from the CSV on 68 sessions; with the old schedule it matches "
                  "except the same 10 sessions as BH. The gamma change therefore explains the LORD++ gap, and the remaining "
                  "10 sessions have one cause (below).", "",
                  ROOT_CAUSE, "",
                  "### The 10 BH mismatches, diagnosed (committed-gamma run)", "",
                  "| session | live code revision | recorded contrasts | replayed at HEAD | BH on recorded list | CSV n_reported | first difference (index) |",
                  "|---|---|---|---|---|---|---|"]
        for d in runs[False]["diagnosis_bh_mismatches"]:
            lines.append(f"| {d['session'][:70]} | {d['code_git_sha']} | {d['recorded_contrasts']} | "
                         f"{d['replayed_contrasts_head']} | {d['bh_on_recorded']} | {d['csv_n_reported']} | "
                         f"{d['first_difference_index']} |")
        OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()

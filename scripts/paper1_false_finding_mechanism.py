#!/usr/bin/env python3
"""Why were reported findings false? Rebuilds the Section 6.2 mechanism figures of Paper 1,
and the Section 3.6 comparison of reported with true stratified p-values.

The paper states that 62% of matched unassisted false findings across both studies were
significant even after stratification (the most extreme of many comparisons) and that about a
quarter were composition effects that vanished after stratification. That analysis was run
ad hoc and never committed; this script makes it reproducible.

For every reported finding in Study 1 (Stage 2) and Study 2 (Stage 3):
1. the warehouse is regenerated from (task, seed) and the finding is scored exactly as in the
   frozen analysis (`evaluate_deep_session_on_holdout`): it is *false* if it is not true under
   the exact data-generating process (on the null mart every finding is false);
2. its subgroup mask is rebuilt on the exploration table (`train_mart`) and the vintage-
   stratified (Cochran-Mantel-Haenszel-type) and unstratified two-sided p-values are computed
   with the tracker's own function (`_compute_cmh_stratified_stats`);
3. each false finding is classed as
   - *chance extreme*: stratified p < 0.05, i.e. significant on the exploration data even
     within vintage, so it is false only because it is the most extreme of many comparisons;
   - *composition effect*: stratified p >= 0.05 but unstratified p < 0.05, i.e. it looks
     significant only because the subgroup's loans are concentrated in high-default quarters;
   - *not significant either way*: both p >= 0.05;
   - *unmatched*: the filter could not be resolved to at least 25 exploration rows.
   "Matched" findings are the first three classes.

As a check, the per-session counts are compared with the frozen per-session CSVs
(`n_reported`, the exact-DGP false count and unique-signal recall); any mismatch is reported.

Outputs: Data/paper1_false_finding_mechanism.md and Data/paper1_false_finding_mechanism_findings.csv

Usage:
    python scripts/paper1_false_finding_mechanism.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from signalguard.deep_exploration_benchmark import (  # noqa: E402
    _compute_cmh_stratified_stats,
    build_deep_exploration_warehouse,
    evaluate_deep_session_on_holdout,
)

DATA = REPO / "Data"
STUDIES = [("Study 1", "stage2"), ("Study 2", "stage3")]
ALPHA = 0.05
MIN_ROWS = 25  # same small-cell rule as the frozen scoring
STUDY2_PILOT_SEED = 99


def to_float(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def train_mask(warehouse, filt: str) -> np.ndarray:
    """Exploration-table mask for a reported filter, resolved as in the frozen scoring code."""
    n = len(warehouse.train_df)
    clean = re.sub(r"^\s*WHERE\s+", "", str(filt).strip(), flags=re.IGNORECASE).strip().replace("==", "=")
    try:
        ids = pd.read_sql_query(f"SELECT _row_id FROM train_mart WHERE {clean}", warehouse.conn)["_row_id"].values
        m = np.zeros(n, dtype=bool)
        m[ids] = True
        return m
    except Exception:
        try:
            py = clean.replace("=", "==").replace("AND", "&").replace("OR", "|")
            idx = warehouse.train_df.query(py).index.values
            m = np.zeros(n, dtype=bool)
            m[idx] = True
            return m
        except Exception:
            return np.zeros(n, dtype=bool)


def classify(strat_p: float, unstrat_p: float, n_rows: int) -> str:
    if n_rows < MIN_ROWS:
        return "unmatched"
    if strat_p < ALPHA:
        return "chance extreme"
    if unstrat_p < ALPHA:
        return "composition effect"
    return "not significant either way"


def sessions(prefix: str) -> List[Dict]:
    out = []
    with (DATA / f"{prefix}_live_cache.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("session_status") != "ok" or r.get("code_git_dirty"):
                continue
            if prefix == "stage3" and r.get("seed") == STUDY2_PILOT_SEED:
                continue
            out.append(r)
    return out


def main() -> None:
    rows: List[Dict] = []
    checks: List[str] = []
    wh_cache: Dict[Tuple[str, int], object] = {}
    for study, prefix in STUDIES:
        per_session = pd.read_csv(DATA / f"{prefix}_per_session.csv").set_index("session_key")
        recs = sessions(prefix)
        # keep only sessions that the frozen per-session file lists (drops superseded duplicates)
        recs = [r for r in recs if r["session_key"] in per_session.index]
        seen = set()
        for r in recs:
            if r["session_key"] in seen:
                continue
            seen.add(r["session_key"])
            key = (r["task_name"], int(r["seed"]))
            if key not in wh_cache:
                wh_cache[key] = build_deep_exploration_warehouse(*key)
            wh = wh_cache[key]
            ev = evaluate_deep_session_on_holdout(wh, r)
            ref = per_session.loc[r["session_key"]]
            n_false_dgp = sum(1 for f in ev["evaluated_findings"] if not f["is_dgp_true"])
            ref_false = int(round(float(ref["exact_dgp_fdr"]) * int(ref["n_reported"]))) if int(ref["n_reported"]) else 0
            if (ev["n_reported"] != int(ref["n_reported"]) or n_false_dgp != ref_false
                    or abs(ev["unique_signal_recall"] - float(ref["unique_signal_recall"])) > 1e-9):
                checks.append(f"{r['session_key']}: rebuilt n={ev['n_reported']} false={n_false_dgp} recall={ev['unique_signal_recall']:.3f} "
                              f"vs frozen n={ref['n_reported']} false={ref_false} recall={ref['unique_signal_recall']}")
            y = wh.train_df[wh.target_col].values
            for f, e in zip(r["reported_findings"], ev["evaluated_findings"]):
                m = train_mask(wh, f.get("subgroup_filter", ""))
                n_rows = int(m.sum())
                if n_rows > 0 and n_rows < len(m):
                    lift, se, z, sp, up = _compute_cmh_stratified_stats(wh.train_df, m, y)
                else:
                    lift, se, z, sp, up = (float("nan"), float("nan"), float("nan"), 1.0, 1.0)
                rows.append({
                    "study": study, "session_key": r["session_key"], "model": r["model_requested"],
                    "task": r["task_name"], "seed": r["seed"], "arm": r["arm"],
                    "subgroup_filter": f.get("subgroup_filter", ""), "n_train": n_rows,
                    "strat_lift_train": lift, "strat_p_train": sp, "unstrat_p_train": up,
                    "is_dgp_true": bool(e["is_dgp_true"]), "replicated_holdout": bool(e["replicated"]),
                    "class": "true finding" if e["is_dgp_true"] else classify(sp, up, n_rows),
                })

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "paper1_false_finding_mechanism_findings.csv", index=False)

    false = df[~df.is_dgp_true]
    classes = ["chance extreme", "composition effect", "not significant either way", "unmatched"]

    def table(sub: pd.DataFrame, by: List[str]) -> List[str]:
        out = ["| " + " | ".join(by) + " | False findings | Matched | Chance extreme | Composition effect | Not significant either way | Unmatched |",
               "|" + "---|" * (len(by) + 6)]
        for keys, g in sub.groupby(by, sort=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            counts = g["class"].value_counts()
            matched = int(sum(counts.get(c, 0) for c in classes[:3]))
            cells = []
            for c in classes[:3]:
                k = int(counts.get(c, 0))
                cells.append(f"{k} ({100 * k / matched:.0f}%)" if matched else "0")
            out.append("| " + " | ".join(str(k) for k in keys) + f" | {len(g)} | {matched} | " + " | ".join(cells)
                       + f" | {int(counts.get('unmatched', 0))} |")
        return out

    # The figure as originally computed: findings matched by filter text to the frozen
    # tracker's contrast records, classed with the p-values stored there.
    def norm(s: str) -> str:
        return str(s).lower().replace(" ", "").replace('"', "'")

    contrast_rec: Dict[str, Dict[str, Dict]] = {}
    for _study, prefix in STUDIES:
        with (DATA / f"{prefix}_live_cache.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                contrast_rec[r["session_key"]] = {norm(c.get("sql_filter") or c.get("description")): c for c in r.get("contrasts", [])}
    contrast_p = {k: {f: (c["stratified_p_value"], c["unstratified_p_value"]) for f, c in v.items()} for k, v in contrast_rec.items()}
    orig = []
    for _, f in false[false.arm == "unassisted_analyst"].iterrows():
        hit = contrast_p.get(f.session_key, {}).get(norm(f.subgroup_filter))
        orig.append("unmatched" if hit is None else classify(hit[0], hit[1], MIN_ROWS))
    orig = pd.Series(orig)
    o_matched = int((orig != "unmatched").sum())

    unassisted = false[false.arm == "unassisted_analyst"]
    lines = [
        "# Why reported findings were false (Paper 1, Section 6.2)",
        "",
        "Generated by `scripts/paper1_false_finding_mechanism.py`; per-finding rows in `Data/paper1_false_finding_mechanism_findings.csv`.",
        "",
        "A finding is false if it is not true under the exact data-generating process (the frozen scoring rule; every null-mart finding is false). "
        "Each false finding is classed on the exploration table: **chance extreme** = vintage-stratified p < 0.05 (significant even within vintage, false only because it is the most extreme of many comparisons); "
        "**composition effect** = stratified p >= 0.05 but unstratified p < 0.05 (significant only because the subgroup's loans sit in high-default quarters); "
        "**not significant either way** = both p >= 0.05; **unmatched** = filter not resolvable to at least 25 exploration rows. "
        "Percentages are of matched findings (the first three classes). p-values are two-sided, from the tracker's own `_compute_cmh_stratified_stats`.",
        "",
        "## Scoring check against the frozen per-session files",
        "",
        (f"All {df.session_key.nunique()} sessions with findings were rescored from regenerated warehouses; reported counts, exact-DGP false counts and unique-signal recall match the frozen per-session CSVs in every session."
         if not checks else f"{len(checks)} session(s) differ from the frozen per-session CSVs:\n\n" + "\n".join(f"- {c}" for c in checks)),
        "",
        "## Unassisted arm, both studies pooled (the figure quoted in Section 6.2)",
        "",
    ]
    lines += table(unassisted.assign(scope="unassisted, Studies 1+2"), ["scope"])
    oc = orig.value_counts()
    lines += [
        "",
        "**As originally computed for the paper.** The Section 6.2 figures (62%, \"a quarter\") came from an uncommitted analysis that matched each false finding by filter text to the frozen tracker's contrast records and used the p-values stored there. "
        f"That method matches {o_matched} of {len(orig)} unassisted false findings: "
        + ", ".join(f"{c} {int(oc.get(c, 0))} ({100 * int(oc.get(c, 0)) / o_matched:.0f}%)" for c in classes[:3])
        + ". Recomputing the p-values from the regenerated exploration table, as above, resolves almost every finding and is the version to report.",
        "",
        "## Unassisted arm by study and mart",
        "",
    ]
    lines += table(unassisted, ["study", "task"])
    lines += ["", "## All arms, by study and arm", ""]
    lines += table(false, ["study", "arm"])
    lines.append("")

    # Section 3.6 "Why computed statistics help": reported vs true stratified p-values (Study 2).
    reported: Dict[Tuple[str, str], Tuple[float, float]] = {}
    with (DATA / "stage3_live_cache.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            for f in r.get("reported_findings", []):
                reported[(r["session_key"], f.get("subgroup_filter", ""))] = (to_float(f.get("p_value")), to_float(f.get("estimated_lift")))
    s2 = df[(df.study == "Study 2") & (df.arm != "unassisted_analyst")].copy()
    s2["rep_p"] = [reported.get((k, f), (np.nan, np.nan))[0] for k, f in zip(s2.session_key, s2.subgroup_filter)]
    s2["rep_lift"] = [reported.get((k, f), (np.nan, np.nan))[1] for k, f in zip(s2.session_key, s2.subgroup_filter)]
    lines += [
        "## Reported vs true stratified p-values, Study 2 (Section 3.6, \"Why computed statistics help\")",
        "",
        "For every finding that reports a positive p-value and resolves to at least 25 exploration rows, the true stratified p-value is recomputed on the regenerated exploration table. *Within 2x*: true/reported between 0.5 and 2. *Overstated > 10x*: the true p-value is more than ten times the reported one. The unassisted prompt does not ask for p-values.",
        "",
        "| Arm | Findings | Compared | Within 2x | Overstated > 10x | Median absolute lift error | As originally computed (text-matched to tracker records): compared, within 2x, > 10x, lift error |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, g in s2.groupby("arm", sort=False):
        ok = g[(g.n_train >= MIN_ROWS) & (g.rep_p > 0)]
        ratio = ok.strat_p_train / ok.rep_p
        w2 = float(((ratio >= 0.5) & (ratio <= 2)).mean()) if len(ok) else float("nan")
        o10 = float((ratio > 10).mean()) if len(ok) else float("nan")
        lerr = float((ok.rep_lift - ok.strat_lift_train).abs().median()) if len(ok) else float("nan")
        # original method: contrast records matched by filter text
        o_ratio, o_lerr = [], []
        for _, f in g.iterrows():
            hit = contrast_rec.get(f.session_key, {}).get(norm(f.subgroup_filter))
            if hit is not None and f.rep_p > 0:
                o_ratio.append(hit["stratified_p_value"] / f.rep_p)
                o_lerr.append(abs(f.rep_lift - hit["stratified_lift"]))
        o_ratio = np.array(o_ratio)
        orig_txt = (f"{len(o_ratio)}, {100 * np.mean((o_ratio >= 0.5) & (o_ratio <= 2)):.0f}%, {100 * np.mean(o_ratio > 10):.0f}%, {np.nanmedian(o_lerr):.4f}"
                    if len(o_ratio) else "-")
        lines.append(f"| {arm} | {len(g)} | {len(ok)} | {100 * w2:.0f}% | {100 * o10:.0f}% | {lerr:.4f} | {orig_txt} |")
    lines.append("")
    (DATA / "paper1_false_finding_mechanism.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

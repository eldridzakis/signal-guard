"""Checks whether the frozen LLM priors carry real information about Lending Club default risk.

The synthetic warehouses plant textbook signals, so agreement there is circular. This compares the
priors with each level's REAL default lift (real `bad_loans`, stratified by real issue year) on all
raw Lending Club rows, with the same 17 dimensions built without the within-quarter permutation.

    PYTHONPATH=. python scripts/check_priors_real_lc.py
writes Data/guardrail_priors_real_lc_check.md.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from signalguard.deep_exploration_benchmark import _build_18_dimensions

ROOT = Path(__file__).resolve().parents[1]


class _NoPermutationRNG:
    """Wraps a Generator but leaves rows in place, so dimensions keep their real link to bad_loans."""

    def __init__(self, seed: int):
        self._rng = np.random.default_rng(seed)

    def permutation(self, n):
        return np.arange(n)

    def __getattr__(self, name):
        return getattr(self._rng, name)


def stratified_lift(mask: np.ndarray, y: np.ndarray, strata: np.ndarray):
    """Inverse-variance weighted within-stratum difference (in - out), as in the CMH helper."""
    num = den = 0.0
    for s in np.unique(strata):
        q = strata == s
        a, b = mask & q, ~mask & q
        if a.sum() == 0 or b.sum() == 0:
            continue
        pool = y[q].mean()
        var = max(pool * (1 - pool) * (1 / a.sum() + 1 / b.sum()), 1e-9)
        num += (y[a].mean() - y[b].mean()) / var
        den += 1 / var
    if den == 0:
        return np.nan, np.nan
    return num / den, (num / den) * np.sqrt(den)


def main() -> None:
    raw = pd.read_csv(ROOT / "Data/LC_defaults_loanStats_with_random_parition.csv.gz")
    dims_df, _ = _build_18_dimensions(raw, _NoPermutationRNG(0))
    y = raw["bad_loans"].to_numpy(dtype=float)
    year = pd.to_datetime(raw["issue_d"], errors="coerce").dt.year.fillna(-1).to_numpy()

    priors = {k: json.loads((ROOT / f"Data/guardrail_priors_{k}.json").read_text())["priors"] for k in "AB"}
    rows = []
    for dim, levels in priors["A"].items():
        col = dims_df[dim].astype(str).to_numpy()
        for lvl in levels:
            lift, z = stratified_lift(col == lvl, y, year)
            rows.append({"dimension": dim, "level": lvl, "n": int((col == lvl).sum()),
                         "prior_A": priors["A"][dim][lvl], "prior_B": priors["B"][dim][lvl],
                         "real_lift": lift, "real_z": z})
    df = pd.DataFrame(rows).dropna(subset=["real_lift"])
    df["prior_mean"] = (df["prior_A"] + df["prior_B"]) / 2

    lines = ["# Do the LLM priors predict real Lending Club default risk?", "",
             f"{len(df)} dimension levels; real outcome `bad_loans` on all {len(raw):,} raw rows, "
             "lift stratified by real issue year. Spearman rank correlation of each prior with the real lift:", "",
             "| Prior | rho | p | Sign agreement (prior>0.5 vs lift>0, |z|>2 levels) |", "|---|---|---|---|"]
    strong = df[df["real_z"].abs() > 2]
    for col in ["prior_A", "prior_B", "prior_mean"]:
        rho, p = stats.spearmanr(df[col], df["real_lift"])
        agree = ((strong[col] > 0.5) == (strong["real_lift"] > 0)).mean()
        lines.append(f"| {col} | {rho:.3f} | {p:.2g} | {agree:.0%} of {len(strong)} |")
    rho_ab, _ = stats.spearmanr(df["prior_A"], df["prior_B"])
    lines += ["", f"Agreement between elicitors A and B: Spearman rho = {rho_ab:.3f}.", "",
              "Per level (sorted by real z):", "", "| Dimension | Level | n | Prior A | Prior B | Real lift | Real z |",
              "|---|---|---|---|---|---|---|"]
    for r in df.sort_values("real_z", ascending=False).itertuples():
        lines.append(f"| {r.dimension} | {r.level} | {r.n} | {r.prior_A:.2f} | {r.prior_B:.2f} | "
                     f"{r.real_lift:+.3f} | {r.real_z:+.1f} |")
    out = ROOT / "Data/guardrail_priors_real_lc_check.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()

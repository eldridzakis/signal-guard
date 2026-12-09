# Scripts for figures and tables

Python scripts that reproduce every figure and table value that can be derived
from the numbers printed in the paper. Each script prints its results next to
the values in the manuscript and reports `OK` or `MISMATCH`.

Requirements: Python 3 with `numpy`, `scipy` and `matplotlib`.
Run from any folder, for example `python3 scripts/table1_study1_outcomes.py`.

## Reproduced

| Script | Reproduces | Status |
|---|---|---|
| `figure3_safety_recall_tradeoff.py` | Figure 3 (writes `figures/fig3_safety_recall_tradeoff.png`) | Pixel-identical to the figure in the paper |
| `table1_study1_outcomes.py` | Table 1: rates and 95% Wilson intervals (null failures, pooled holdout FDR, recall), Fisher p-values and Holm adjustment; Section 3.3 sensitivity tests S3 and S4 | All values match |
| `table3_study2_outcomes.py` | Table 3: rates and 95% Wilson intervals (null failures, recall) | All values match |
| `table4_study2_tests.py` | Table 4: R1 and M1 Fisher p-values; Holm adjustment over M1 to M3 | All values match |
| `section3_6_m1_power.py` | Section 3.6: post-hoc power of M1 (about 48%, 54% and 9%) | All values match |
| `table9_power.py` | Table 9: exact power of R1 with 36 sessions per arm | All values match |

Some counts are not printed in the paper and were recovered from the reported
percentages. Examples are recall as signals recovered out of 72 (Study 1) or
144 (Study 2), and pooled holdout FDR as 55 of 105 unassisted findings. Every
Wilson interval computed from these counts matches the paper to one decimal,
which confirms them.

## Not reproducible from the paper alone

These need the session-level data and code in the SignalGuard repository
(Peter S. Eldridge):

| Item | Why |
|---|---|
| Figure 1 (Study 1) | Needs each session's self-reported hypothesis count and evaluated count |
| Figure 2 (Study 2) | Needs the per-model results behind each bar |
| Figure 4 (scripted benchmark) | Needs the full replication matrix across models and datasets |
| Table 1: exact DGP FDR, decision-time Bonferroni pass, S1 | Need per-finding and per-model data |
| Table 2 (controller replay) | Needs the 120 recorded SQL streams |
| Table 3: pooled holdout FDR, findings | Need per-finding data |
| Table 4: M2, M3 raw p-values | Need per-pair recall differences (paired sign-flip tests); the reported values are used as inputs to the Holm step |
| Tables 5 and 6 (exploratory benchmarks) | Need the Phase 1 and Phase 2 results |
| Table 7 (API cost) | Needs per-session cost and token logs |
| Table 8 (model endpoints) | Configuration, not a computation |

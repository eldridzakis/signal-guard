# Post-Hoc Audit of the Hypothesis Counter (November 2026)

After both pre-registered studies were complete, PR #3 (merged November 11, 2026) corrected four defects in how `UnredactedSQLSessionTracker` counts evaluated subgroup hypotheses ($M$):
1. Pairwise unpivot queries were recognised only by exact column names, so some were not counted.
2. Subgroup masks for a single-branch `GROUP BY` ignored a top-level `WHERE` filter and aliased, boolean, `CASE` or concatenated keys.
3. `UNION` segment labels were not resolved through their branch's `WHERE`.
4. When a `WHERE` could not be honoured, masks covered the wrong rows. Such subgroups now count toward $M$ with no $p$-value and are logged as parse fallbacks.

The audit also counts `CASE`, boolean and `OR`-defined groups as hypotheses. That is broader than the frozen definition's "conjunction of categorical dimension=level equalities".

**Method.** Every recorded Stage 2 and Stage 3 session (328) was re-scored with `scripts/audit_tracker_rescore.py` under the frozen tracker (code at tag `paper1-v1`) and under the corrected tracker (main after PR #3). Per-session results for both are in `Data/tracker_audit_per_session.csv`. The frozen files `Data/stage2_*` and `Data/stage3_*` are unchanged.

## Results

- **Reproduction.** The frozen tracker reproduces the cached $M_{\text{evaluated}}$ in 328/328 sessions.
- **Pre-registered endpoints are unchanged.** Reported findings, null-mart failures and unique-signal recall are identical in all 328 sessions, so H1, H2, R1 and M1–M3 are unaffected.
- **$M_{\text{evaluated}}$ changes in 44 sessions.** It rises in 36, mostly by about 4,200 hypotheses from previously uncounted pairwise unpivots, and falls by 2–6 in 8.
- **Parse fallbacks** go from 0 to 476, in 30 sessions.

| Quantity | Frozen tracker | Corrected tracker |
|---|---|---|
| Stage 2 unassisted $M_{\text{evaluated}}$, median (mean) | 154 (1,324) | 2,211 (2,243) |
| Stage 3 unassisted $M_{\text{evaluated}}$, median (mean) | 125 (938) | 142 (1,606) |
| Unassisted findings surviving Bonferroni at the agent's own $M_{\text{evaluated}}$: Stage 2 / Stage 3 | 26% / 43% | 23.5% / 36% |
| Stage 2 replay null-stream failures: SignalGuard / LORD++ / SAFFRON / naive (of 84) | 4 / 3 / 2 / 67 | 6 / 5 / 3 / 69 |
| Stage 3 replay null-stream failures: SignalGuard / LORD++ / SAFFRON / prefix-BH / Bonferroni (of 112) | 16 / 8 / 8 / 13 / 13 | 19 / 9 / 9 / 14 / 14 |

Mean unique-signal recall in the controller replays changes by at most 0.015.

**What agents saw.** Because the frozen tracker ignored a top-level `WHERE` when building `GROUP BY` masks, the per-subgroup statistics shown live to the two arms that received them described unfiltered subgroups for filtered queries:
- `signalguard_live`: 7 queries in 1 Stage 2 session, and 8 queries in 3 Stage 3 sessions;
- `statistician_with_stats`: 5 queries in 3 Stage 3 sessions.

That is about 1–3% of those arms' `GROUP BY` queries.

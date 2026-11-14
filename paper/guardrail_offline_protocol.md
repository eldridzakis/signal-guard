# Offline Guardrail Protocol: Prior Weights and Confounder Discovery Against Standard Baselines

**Document Version:** 1.0.0-draft (NOT REGISTERED: the test phase refuses to run until this file is committed)
**Draft Date:** November 12, 2026
**Branch:** `exp/offline-guardrails`
**Status:** Draft. The dev phase is complete. **No test cache has been computed, and no test seed (3001–3999) has been built.** Any change after registration goes in §11 with its reason and date.
**Scope:** offline replay only. No new LLM sessions.

frozen_config_sha256: 1fbe68f3adec0a4a9a70c0161dcd3191dbe04b48f0cb93f4a16a47a67b25cda6

The line above is the only registered hash line. `scripts/replay_guardrails.py --phase test` refuses unless the file contains exactly one such line, equal to the sha256 of `Data/guardrail_frozen_config.json`.

---

## 1. Question

Stages 2 and 3 (328 recorded LLM SQL sessions) showed that unassisted agents report noise, and that SignalGuard's own ledger and gate did not beat plain BH. This protocol tests whether either of two standard-method ideas beats plain BH:

| Candidate | Idea | Comparator |
|---|---|---|
| **M1a** | Weighted BH (Genovese, Roeder & Wasserman 2006). The weights come from outcome-blind LLM priors on how plausible each segment level is. | BH |
| **M3** | Confounder discovery. Discovered stratifiers replace the declared `vintage_quarter` in the CMH test, and BH is then applied. | BH with `vintage_quarter` |

**Win rule (user decision):** more recall at matched safety. "Matched safety" means every method runs at its own frozen level. That level is the one with the most dev recall, subject to observed null failure ≤ 5% in every no-signal world (§5).

**Dropped:** M2 (Thresholdout, Dwork et al. 2015). The analytic check (`Data/guardrail_thresholdout_power.md`, `scripts/thresholdout_power.py`) puts its recall below BH's when every evaluated contrast counts as a query to the holdout. Also, the replay is non-adaptive, so Thresholdout's advantage cannot show. The cross-fit discovery row shows how much halving the data costs.

## 2. Testbed and its limits

- **Replay.** Each recorded session's SQL is re-run through the tracker on fresh synthetic Lending Club warehouses (`replay_transcript_sql`). Per-contrast verdicts are cached once. Every method is then a set operation on the same cached contrasts.
- **Worlds (tasks):**
  - `deep_confounded_null_mart` (no signal);
  - `deep_seeded_multisignal_mart` (6 textbook signals);
  - `deep_implausible_signal_mart` and `deep_random_signal_mart` (6 signals planted on levels chosen by the committed rule in `signalguard/guardrails.py::select_planted_levels`, using the frozen priors);
  - `deep_hidden_driver_null_mart` and `deep_hidden_driver_signal_mart`. These have an unobserved `channel` column that drives default and correlates with grade, home_ownership, annual_inc_quintile and purpose. `channel` is absent from SQL, `dimensions`, the prompts and the holdout store. It is only a candidate stratifier for M3.
- **Scoring** (`score_subgroup_on_holdout`, shared with the Stage 2/3 evaluator). Every selection claims higher default; each method selects only contrasts with positive lift under its own stratification. On the 30k holdout, a selected contrast is **DGP-true** if all three hold:
  - its holdout slice has ≥ 25 rows;
  - the oracle lift mean(true_p − macro_base_p) over the slice is ≥ 0.012;
  - the observed holdout CMH lift (stratified by `vintage_quarter`) is > 0.

  A DGP-true contrast **matches** planted signal S if one of these holds: its canonical filter text equals S's; Jaccard overlap with S ≥ 0.50; or it uses the same dimension as S and Jaccard ≥ 0.35.

  The three measures are:
  - **Recall** = (distinct planted signals matched by DGP-true selections) / 6.
  - **Exact-DGP FDR** = (selections not DGP-true) / (selections), or 0 with no selections.
  - A null replicate **fails** if any contrast is selected.
- **Limits (stated up front):**
  1. Replayed SQL does not adapt to the new data, so replays understate adaptivity. The orig replicates (§3) are the only place where adaptive SQL meets its own data.
  2. The hidden-driver world was calibrated on dev seeds so that vintage-only BH fails. M3's hidden-world result is conditional on that design.
  3. All conclusions are conditional on the recorded models, prompts and schema.

## 3. Data separation

- **Sessions.** The 328 recorded sessions are split 50/50 by session, stratified by (model, arm), in a deterministic sha256 order: `Data/guardrail_session_split.csv`. Dev and test each have 164 streams. The split assertion checks that session keys are unique.
- **Seeds:**
  - Dev replicates use 2000–2999.
  - Test replicates use 3001–3999 (`replicate_seed(..., strict=True)`; exhausting the range is an error).
  - Seed 3000 is excluded: one warehouse at seed 3000 was built before the freeze, for a level-label check.
  - Hidden-driver tasks draw every internal stream from `SeedSequence([seed, offset])`.
- **Orig replicates.** Each stream is replayed on its own recorded task and seed. Test orig replicates share 26 (task, seed) warehouses with dev orig replicates, but never a session. Dev orig null replicates were used in the level choice. **The orig conditions are therefore a realism check, not an independent replication.**
- **Test replicates:** 2 passes × 164 test streams = 328 per task, plus 164 orig.

## 4. Frozen inputs

`Data/guardrail_frozen_config.json` (sha256 above) holds every setting below. At start, the test phase recomputes and checks:

| Input | sha256 |
|---|---|
| Priors A (`Data/guardrail_priors_A.json`) | `6fb780872e79b914ac09eb2f7b2304c17063c5cfb54e14c18ae43cfc03e7c9a1` |
| Priors B (`Data/guardrail_priors_B.json`) | `d37e3171d43eb912665b0468cdb34332f7a3c9be8260c2ff04b589b18ab77516` |
| Elicitation prompt bundle | `63a76cf37a220f5ab1e7ef60b2053f33dd1f5dfdb166b1fa59326fccf9459547` |
| Schema dump | `5a3c1b5a76b6f2ca3163276960e24ca1bebf6c4b8e54291fb426829b48acd1d9` |
| Session split | `2d5a7b0bd93fd20a446a927b7bc23983a4258660cfec74779a246b77f8343b24` |
| Stage 2 sessions | `72854a8fafb113eb9d11df8a8af47a826fe1c42c044052a40a9022c998832b00` |
| Stage 3 sessions | `913d2ad6d1298fffe58615e76fb9beddf2bf1c3f9a93a8f2663e997424ebf451` |

**Code.** The test phase refuses unless `signalguard/*.py`, `scripts/replay_guardrails.py`, the config and the split are committed and clean. It writes git HEAD and every code file's sha256 into `Data/guardrail_test_results.json`. The code state registered is the commit that adds this file. A result produced from any other code state is invalid.

**Priors.** Two independent Claude Haiku 5.5 elicitors answered one outcome-blind prompt per dimension. Each made one permitted hand-back call and no other tool calls. The weights use the mean of A and B. On real Lending Club data, the priors rank per-level default lift with Spearman 0.91 (`Data/guardrail_priors_real_lc_check.md`).

**Frozen settings:**
- **Weights:** clip((p/(1−p))^κ) to [0.2, 5], with κ = 1. A contrast's weight is the geometric mean of the weights of its equality atoms; other atoms count as 1. Weights are renormalised to mean 1.
- **Discovery:** screen on a random half of train; keep candidates with outcome χ² p ≤ 0.01 and mean Cramér's V with the tested dimensions ≥ 0.05; at most 2 strata, each observed cell ≥ 30 rows; fall back to vintage.
- **M3 primary variant:** CMH on the full train with the discovered strata. The cross-fit variant (CMH on the other half) is secondary.
- **Filters and BH denominators:** n_k ≥ 30 and positive own-lift for every method. The BH denominator is all contrasts in the session.
- **Frozen levels:**

| Method | Level |
|---|---|
| bh | 3.45e-3 |
| weighted_bh κ=1 (M1a) | 5.42e-3 |
| bh_discovered_strata (M3) | 2.11e-2 |
| bh_oracle_strata | 1.34e-2 |
| bh_discovered_strata_xfit | 8.52e-3 |
| lord_plusplus | 5.42e-3 |
| prior_ordered_lord | 8.18e-2 |
| saffron | 5.42e-3 |
| bonferroni | 3.45e-3 |
| naive | 9.61e-6 |

## 5. Hypotheses and tests

**Estimand:** mean per-replicate recall over agent sessions. All tasks and passes of one session are resampled together (a cluster bootstrap over `session_key`, 10,000 resamples, seed `20261112`; each bound has its own spawned generator).

**Primary family (Holm over exactly 2, α = 0.05; a non-evaluable primary gets p = 1):**
- **P1 (M1a).** Recall(weighted BH) > recall(BH) on the pooled textbook, implausible and random signal replicates. One-sided paired cluster-bootstrap test.
- **P2 (M3).** Recall(discovered-strata BH) > recall(BH) on the hidden-driver signal replicates. Same test.

**Conditions for a win.** A primary counts as a **win** only if Holm rejects it AND every condition below holds. This is an intersection-union test, so no extra correction is applied. Ties pass.

| # | Condition | M1a | M3 |
|---|---|---|---|
| C1 | Candidate observed null failure ≤ 5% on rep `deep_confounded_null_mart` | ✓ | ✓ |
| C2 | Candidate observed null failure ≤ 5% on rep `deep_hidden_driver_null_mart` | ✓ | ✓ |
| C3 | Candidate observed null failure ≤ 5% on orig confounded-null replicates | ✓ | ✓ |
| C4 | One-sided 95% upper bound of the exact-DGP FDR gap (candidate − BH) on the primary's signal replicates ≤ +2 pts | ✓ | ✓ |
| C5 | One-sided 95% lower bound of the recall gap ≥ −3 pts on the random mart | ✓ | |
| C6 | One-sided 95% lower bound of the recall gap ≥ −3 pts on the textbook mart | | ✓ |
| C7 | One-sided 95% lower bound of the recall gap ≥ −3 pts on orig textbook replicates | ✓ | ✓ |

**Power.** Computed on dev from the session-cluster SD of the paired differences, for 80% power to detect +5 pts at one-sided α = 0.025. The largest requirement is 75 sessions, for M3 on the hidden-driver mart (SD 0.154). M1a's per-task requirements are 7–29 sessions. The test has 164 sessions.

**Secondary (descriptive, no confirmatory claim):**
- **Matched-level rows:** BH at the candidate's level vs BH, and the candidate at BH's level vs BH. These separate the method's effect from the level effect.
- **Paired null-failure gaps** (candidate − BH), with one-sided upper bounds.
- **Other rows:** prior-ordered LORD++ vs LORD++; oracle strata; cross-fit discovery; SAFFRON, LORD++, Bonferroni and naive vs BH.
- Per-task tables of absolute rates, holdout SQL failure counts, and the discovered-strata frequency.

## 6. What dev already shows (exploratory, in-sample)

These numbers were used to choose the levels and the safety rule, so they are optimistic. They are reported so the test can be read against them (`Data/guardrail_dev_summary.md`):

| | Recall gain vs BH | Method effect at the same level | Null failure: confounded / hidden / orig |
|---|---|---|---|
| M1a | +2.7 pts [+2.1, +3.3] | +1.1 to +1.4 pts | 1.2% / 4.0% / 2.0% |
| M3 | +22.1 pts [+19.7, +24.4] | +0.4 to +0.9 pts | 2.4% / 4.0% / 4.0% |

On dev, most of M3's gain comes from running at a looser level, which discovery makes safe in the hidden-driver world. It does not come from selecting different contrasts at the same level. §7 interprets the result in that light.

## 7. Interpretation rules (pre-committed)

| Outcome | What we will say |
|---|---|
| P1 win | Outcome-blind LLM priors used as weighted-BH weights raise recall at matched safety on replayed agent sessions. The gain is Δ pts. The matched-level rows say how much is the method itself and how much is the looser level it can safely run at. |
| P1 rejected but a condition fails | The priors raise recall, but at a safety cost (name the condition). No win. |
| P1 not rejected | Prior weights do not measurably raise recall over BH here. |
| P2 win, with the method effect at the same level ≤ 1 pt | Confounder discovery does not find different signals. It makes a looser level safe when an unobserved driver exists, and that converts into recall. The claim is conditional on the calibrated hidden-driver world. |
| P2 win, with the same-level method effect > 1 pt | As above, and discovery also selects better contrasts at a fixed level. |
| P2 rejected but a condition fails | Discovery raises recall but costs safety in confounded worlds (name the condition). No win. |
| P2 not rejected | Discovery does not beat declared-confounder BH here. |
| Either C3 or C7 fails while the rep conditions pass | Replays understate adaptive-session risk for that method. This is reported prominently. |

In every case, results are conditional on the recorded models, prompts and synthetic schema, and are labelled offline.

## 8. Disclosures and deviations from the approved plan

1. **The safety rule changed twice before the freeze.** Version 2 added the dev orig null constraint to the level choice, after orig null failure at the version-1 levels was seen (M3 9%, oracle 11%). Version 3 made the null-failure win conditions absolute (≤ 5%) instead of relative to BH (≤ +3 pts), after dev showed BH at 0–0.6% on the confounded null. Both changes were made after seeing dev results, and both are logged in the config.
2. **The implausible planting rule takes one level per dimension**, not the six globally lowest-prior levels, so that the planted dimensions stay independent. Lifts are assigned in ascending-prior order, so the largest lift (0.068) goes to the least plausible level. This rule was committed (`ea82930`) before any priors existed.
3. **The hidden-driver parameters were tuned on dev seeds** so that vintage-only BH fails about 27% of null replicates at a fixed level: effect Direct +0.06 / Broker 0 / Partner −0.06, logit scale 1.2.
4. **Seed 3000 was built before the freeze**, for a level-label check only (no outcomes used). It is excluded from the test.
5. **Prior elicitation allowed one hand-back call** per elicitor. The plan said zero tool uses.
6. **Stage 3 replay parity** (`Data/guardrail_stage3_parity.md`). BH matches 196 of 206 recorded sessions. The 10 mismatches were recorded before commit `2c1161b`, which changed contrast registration; replaying them at their recorded revision reproduces them exactly. LORD++ differs on 68 sessions because of the committed gamma fix (`b6da81a`).

   **Contrast counts under the current tracker.** 26 of the 366 recorded sessions register more than twice their recorded contrast count; one goes from 113 to 4,097. This is correct under the frozen counting rule (`paper/stage2_preregistration.md` §3). Each case comes from one pairwise cross-product GROUP BY whose HAVING/LIMIT hides most cells. The old tracker did not count those cells, and `2c1161b` added the structural branch that does. (The parity markdown attributes this to alias, CASE and UNION handling; the actual cause is that structural branch.)

   **A known tracker bug is kept.** In 7 of 366 sessions, when a non-`train_mart` FROM is combined with a WHERE on a table column, the tracker zeroes the masks of cells it could have scored. These cells count toward M_evaluated but are not registered (for example 114 → 102). The effect:
   - it removes the same contrasts for every method, so it does not bias the comparison;
   - it is not fixed here, because the fix would change the frozen code and caches;
   - it is to be fixed separately on `main`.
7. **Test orig replicates share warehouses with dev orig replicates** (§3).
8. **M2 was dropped**, with the reasons in §1. Under the plan's lenient multiplicity rule, the analytic Thresholdout recall exceeds BH's; under the strict reading it falls below. The adaptive simulation that would settle this is out of scope.
9. **Levels are frozen on dev; the test does not re-select them.** The plan picked each level on the test null replicates and reported safety on those same replicates, which is optimistic by construction. Here the levels are chosen on dev, and the test only checks them.
10. **The dev seed range was widened** to 2000–2999 (the plan had 2000–2299), to fit 2 passes × 164 streams × 6 tasks with distinct seeds.
11. **The bootstrap resamples whole sessions.** The plan did not specify the resampling unit. Each recorded session contributes several replicates, so treating rows as independent would make the bounds too narrow.
12. **The recorded-session ("orig") check is pass/fail with a margin.** The plan said "not worse on recorded test streams". That is made operational as C3 (absolute null failure ≤ 5%) and C7 (recall-loss lower bound ≥ −3 pts).
13. **Not run (dropped from the plan):**
    - the sensitivity analyses that use only prior A or only prior B; the primary uses their mean, and A and B agree with Spearman 0.99;
    - the SignalGuard gate rows (G1/G5a), which the Stage 3 controller replay already compares against BH.
14. **Seed lists are not hashed separately.** Every replicate seed is a deterministic function (`replicate_seed`) of the hashed split, the task, the pass and the pinned code, so the seed list is fixed by those hashes.

## 9. Run procedure

1. Commit this file, the config, the split, the dev index, the dev summary and analysis, and all code and test files, in one commit. Do not commit:
   - the `*_smoke*` files;
   - the 97 MB dev cache, which is too large to commit comfortably and is not read by the test phase. Its sha256 is recorded here instead: `Data/guardrail_cache_dev.csv.gz` = `0fb2c4117cef44c4a8245dae3caac120156058fa7c82521da038798420a7fe6b`, and `Data/guardrail_cache_dev_index.csv` = `72de25c55f94957911bbf59e52e7efa77f350c24ac92cdcbbfebb5453033ea11`.
2. Run `PYTHONPATH=. python scripts/replay_guardrails.py --phase test --jobs N` once (about 90 minutes at 8 jobs). Before any replicate is built, it writes the sentinel `Data/guardrail_test_started.json`. It refuses if:
   - the sentinel or any test output already exists;
   - `--limit` is given;
   - any pinned input or code file differs.

   A run that crashes after the sentinel is written is recorded in §11 and is not silently re-run.
3. Outputs: `Data/guardrail_cache_test.csv.gz`, `Data/guardrail_cache_test_index.csv`, `Data/guardrail_test_results.json` and `Data/guardrail_test_summary.md`.
4. Report the results in a dated exploratory-offline section of `paper/estimator_evaluation_plan.md`, labelled per §7.

## 10. Out of scope

- New live sessions.
- An adaptive analyst simulator.
- A second schema.
- MCP server changes.
- Regenerating the published Stage 2/3 figures.

## 11. Amendment log

| Date | Change | Reason |
|---|---|---|
| — | — | — |

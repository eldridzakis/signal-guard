# Exploratory Estimator Replay: Results

**Status:** exploratory, not pre-registered. None of this re-analyses the Stage 2 or Stage 3 confirmatory tests.
**Date:** November 8, 2026 (Sections 4–5); November 12, 2026 (Section 6)
**Builds on:** `paper/stage2_preregistration.md` (Stage 2) and `paper/stage3_preregistration.md` (Stage 3 Module A, results in `Data/stage3_confirmatory_results.md`)

This document reports the replays of the 328 recorded agent query streams through alternative certification gates, and a post hoc decomposition of why unassisted findings fail. It is the source of the replay figures quoted in the README and REPORT (for example, the library gate's 74% null-stream failure rate).

---

## 1. Why the estimator was examined

Stage 3 replicated multiplicity amnesia but changed what the paper can claim about the fix:

- **Statistics, not the ledger, did most of the work.** A strong statistician given the same per-subgroup stratified statistics as SignalGuard, without the ledger, was about as safe (6/28 vs. 4/28 null failures) and recovered more planted signals (recall 0.69 vs. 0.57; 90% CI for the difference excludes zero in its favour).
- **The gate certified noise early.** All four SignalGuard null failures were certified by the gate. Three were the same seed-52 cell (`dti_decile = 'DTI_D5'`, p = 0.0018), certified after only 25–88 hypotheses, when Benjamini–Hochberg with $M_{\text{eff}}$ is lenient.
- **The confirmatory gate is narrow.** It handles one binary outcome with one known stratifier named in the prompt. The library gate (relative information gain, RIG) handles multi-class and continuous outcomes, but tests partitions rather than subgroups, does not stratify, and uses a strict family-wise ceiling.
- **The tested gate is not the shipped gate.** The MCP server and driver wrapper ship the library gate; the confirmatory gate exists only in the benchmark tracker.

Questions addressed here:

| # | Question |
|---|---|
| Q1 | Which gate gives the best balance of null-stream failures and recall on the recorded agent query streams? |
| Q2 | How much does not knowing the stratifier cost? |
| Q3 | Can early certification be fixed without losing recall? |

## 2. Candidate gates

All candidates plug into the same ledger: hypothesis registry, $M_{\text{evaluated}}$ counting, de-duplication by row mask, and $M_{\text{eff}}$. Only the per-subgroup test and the decision rule change.

| ID | Gate | Test per subgroup | Decision rule |
|---|---|---|---|
| G0 | Naive | stratified $p$ | $p \le 0.05$ (reference only) |
| G1 | Current confirmatory gate | inverse-variance stratified risk difference | BH with $M_{\text{eff}}$ (Li–Ji), $n \ge 35$, shrunk lift $\ge 0.012$ |
| G2 | G1 without stratification | two-proportion test | as G1 |
| G3 | Library gate | RIG of the query's partition | Bonferroni-type $\chi^2$ ceiling with Cheverud–Nyholt $M_{\text{eff}}$ |
| G4 | Conditional mutual information | one-vs-rest $I(X; Y \mid S)$, stratified G-test; reduces to RIG with no stratifier | BH with $M_{\text{eff}}$, minimum $n$, effect floor |
| G5 | G1 or G4 with an early-certification fix | as base gate | see below |

**Early-certification fixes (G5 variants):**
- **Schema-aware starting $M$ (G5a).** Start $M$ at the number of single-dimension levels in the catalogue (98 in the credit schema) rather than at the number evaluated so far, so the first query is judged against the realistic search space.
- **Deferred verdicts.** Report statistics immediately but issue certifications only at the end of the session ("G1 final").

## 3. Method and decision rules

**Data.** The 328 recorded query streams: 120 from Stage 2 and 208 from Stage 3, on null and multi-signal marts with exact ground truth and holdout vaults.

**Procedure.** Re-execute each stream's SQL through a fresh tracker with each gate, reusing the existing `replay_controllers_on_live_stream` machinery. Score each gate's certified set.

**Metrics.** Null-stream failures; pooled and per-stream holdout FDR; exact DGP FDR; unique-signal recall; signal F1; certification turn (to measure early certification); latency per query.

**Decision rules for choosing the gate (fixed before the replay was run).**
1. Exclude any gate with more than 5% null-stream failures on the replay.
2. Among the rest, prefer the highest unique-signal recall; break near-ties (within 0.03) by lower exact DGP FDR, then by generality (G4 over G1).
3. A G5 fix is adopted only if it removes most early certifications on null streams (at least 3 of the 4 Stage 3 cases) and costs less than 0.03 recall.
4. Report every gate's results, not only the chosen one.

**Caveats.**
- Replay cannot capture how the gate's feedback changes what the agent explores next.
- Streams were generated under different arms. Results are reported by arm of origin, as well as pooled.
- Choosing a gate on these streams makes them development data. Any choice must be validated on new seeds and, ideally, new schemas.

## 4. Replay results (November 8, 2026)

Script: `scripts/replay_estimator_gates.py`. Outputs: `Data/estimator_replay_summary.md`, `Data/estimator_replay_per_session.csv`. All 328 recorded streams replayed; replayed subgroup counts match the recorded counts in every session. Replaying the current gate online reproduces exactly the four Stage 3 SignalGuard null failures (Opus seed 52, Flash-Lite 52, Sol 52 and 55).

| Gate | Null-stream failures (of 196) | Mean recall (132 signal streams) | Pooled holdout FDR |
|---|---|---|---|
| G0 naive | 175 (89%) | 0.79 | 61% |
| G1 final (deferred verdicts) | 20 (10.2%) | 0.60 | 9.0% |
| G1 online (as run live) | 26 (13.3%) | 0.61 | 9.4% |
| G5a online (schema-floor M) | 19 (9.7%) | 0.58 | 8.5% |
| G2 unstratified | 108 (55%) | 0.73 | 46% |
| G3 library gate | 145 (74%) | 0.62 | 37% |
| G4 conditional MI | 4 (2.0%) | 0.36 | 7.8% |

**Decision rules, applied as written.**
1. Only G4 has null-stream failures at or below 5%; every other gate is excluded.
2. G4 is therefore selected by default.
3. No early-certification fix is adopted: G5a removes 2 of the 4 Stage 3 cases (rule requires 3), and G1 final removes 1. G5a's recall cost (0.027) is within the 0.03 limit.

**Caveats on the selection.** G4's safety comes with much lower recall (0.36 vs. about 0.60), because its test (a stratified G-test with one degree of freedom per stratum) is less powerful than the current one-degree-of-freedom stratified test. Rule 1's 5% threshold was set before it was known that streams from unassisted agents, with up to thousands of hypotheses, are much harder than streams from SignalGuard sessions. Without changing the rules, a follow-up analysis was run before acting on the selection: an equal-safety comparison that tunes each gate's level to the same null-failure rate and compares recall (Section 5).

**Findings that do not depend on the selection.**
- **Stratification is essential.** Without the stratifier, null-stream failures rise from 10% to 55% (G2 vs. G1 final): the cost of not knowing the driver is large on confounded data.
- **The library gate is not safe on confounded data.** The gate the MCP server and driver currently ship certified noise in 74% of null streams.
- **Early certification is real but modest.** Deciding after every query (G1 online) instead of once at the end (G1 final) adds 6 null-stream failures (26 vs. 20) for a recall gain of 0.012.

## 5. Equal-safety comparison (November 8, 2026)

Script: `scripts/replay_equal_safety.py`. Outputs: `Data/estimator_equal_safety_summary.md`, `Data/estimator_equal_safety_curve.csv`. Each gate's BH level was swept over 121 values with the floors unchanged; 17,831 candidate subgroups were scored once on the holdout and exact DGP. At alpha = 0.05 the results match Section 4 exactly.

Best recall with the null-stream failure rate at or below each target (132 signal streams, 196 null streams):

| Gate | Recall at ≤ 2% | Recall at ≤ 5% | Recall at ≤ 10% |
|---|---|---|---|
| G1 final | 0.42 | 0.49 | 0.57 |
| G1 online | 0.40 | 0.51 | 0.56 |
| **G5a online (schema floor)** | **0.46** | 0.50 | 0.59 |
| G2 unstratified | 0.15 | 0.21 | 0.37 |
| G4 conditional MI | 0.33 | 0.39 | 0.60 |

**Interpretation.**
- **G4's advantage in Section 4 was conservatism, not a better test.** Tuned to the same null-failure rate, the current stratified test recovers more signal than G4 at 2% and 5%, and about the same at 10%. G4 remains useful for its generality (multi-class outcomes; reduces to RIG without a stratifier), not for safety.
- **Stratification matters at every safety level.** The unstratified test recovers far less at any matched rate (0.15 at 2%).
- **The schema floor (G5a) gives the best recall at strict safety** (0.46 at 1.5% null-stream failures). At a level near 0.015, the current gate with the schema floor is the strongest candidate found so far.
- **Caveat.** These levels were chosen on the recorded streams, which are now development data. Any chosen level must be validated prospectively on new seeds and warehouses, and the selection rule of Section 3 is not re-applied post hoc.

## 6. Why unassisted findings fail: decomposition (November 12, 2026; post hoc)

Question: is amnesia mainly caused by agents not knowing how many candidates a query tested (for example, hidden rows under `LIMIT`, `HAVING` or display caps)? Method: unassisted-arm sessions with status `ok` only. Each reported finding was matched to its logged contrast by normalised filter text (Stage 2: 73 of 105 findings matched; Stage 3: 131 of 168), and its stratified exploration $p$-value was tested against Bonferroni at three counts. Ad hoc script, not committed; rerun from `Data/stage{2,3}_live_cache.jsonl`.

| Unassisted findings passing | Stage 2 | Stage 3 |
|---|---|---|
| uncorrected $p < 0.05$ | 57/73 | 116/131 |
| Bonferroni at $M_{\text{displayed}}$ | 30/73 | 71/131 |
| Bonferroni at self-reported $M$ | 20/73 | 54/131 |
| Bonferroni at $M_{\text{evaluated}}$ (paper's measure) | 27/73 | 55/131 |

Findings:
1. **Agents roughly know their search breadth.** Median self-reported $M$ was 137 against a median $M_{\text{evaluated}}$ of 153 and $M_{\text{displayed}}$ of 110 (Stage 2); 142 against 125 and 117 (Stage 3).
2. **They do not apply it when deciding.** Fewer findings pass at the agent's own count than at $M_{\text{evaluated}}$ in Stage 2.
3. **Hidden rows explain a minority.** Of findings failing at $M_{\text{evaluated}}$, counting only displayed cells rescues 3/46 (Stage 2) and 16/76 (Stage 3); on null marts, 0/32 and 7/44. `LIMIT` appears in 71/373 (Stage 2) and 78/511 (Stage 3) assistant query turns.
4. **Confounding is a second cause.** Null-mart findings that fail even uncorrected $p < 0.05$ (stratified): 16/32 (Stage 2), 13/45 (Stage 3). Of these, 8 and 11 pass when the stratifier is ignored.

Ranking of causes: (1) no correction applied at decision time, despite a roughly correct count; (2) confounding, from not stratifying; (3) hidden cells, a smaller contribution, mostly in Stage 3.

Caveats: post hoc; about a quarter of findings unmatched; self-reported $M$ is stated at synthesis and may be a rationalisation rather than a count held while deciding.

# SignalGuard: Stateful Multiplicity Guardrails for Autonomous SQL Agents

**Technical Report**
*Primary evidence: two pre-registered confirmatory studies of 328 live agent sessions on synthetic warehouses with a known data-generating process (Phase 3, Stages 2 and 3). Supporting evidence: exploratory benchmarks on three real-world datasets (Phases 1 and 2), a contrast-aware ablation, and controlled simulations. A separate AutoML feature-discovery benchmark, not part of the paper, is reported in Section 7.*

This report follows the framing of the accompanying paper ([arXiv:2612.15333](https://arxiv.org/abs/2612.15333); source [`paper/main.tex`](paper/main.tex)). Where the two differ, the paper is authoritative.

> **Scope (December 2026).** This report covers Studies 1 and 2 (Stages 2 and 3) and the exploratory work. The paper adds a third pre-registered study that repeated both protocols with two open-weight models run locally (656 sessions): unassisted agents reported noise in 111 of 112 null sessions, and for the primary model, Gemma 4 31B, SignalGuard was safer than a statistician given the same statistics (5 vs. 15 of 28; the arms also differ in prompt). The paper's overall conclusion is that, for the frontier models, most of the protection came from a procedural prompt with correctly stratified statistics. Results for Study 3 are in [`Data/local_ollama/`](Data/local_ollama/) and the [README](README.md#study-3-open-weight-models-run-locally-pre-registered-656-sessions).

---

## 1. Executive Summary

LLM data agents that explore warehouses through SQL test many subgroup hypotheses before reporting the few that look most striking. Each `GROUP BY` or filtered query tests many conditional subgroups at once, and the final report is a selection from all of them. We study two failure modes:

1. **Multiplicity amnesia.** Left unassisted, agents lose track of how many hypotheses they have tested and report subgroups that are significant only by chance.
2. **Multiplicity paralysis.** Prompted to be statistically careful, but with no way to track their search, agents over-correct: they guess large hypothesis budgets, apply Bonferroni penalties to highly correlated tests, or decline to report anything.

**Confirmatory results.** In two pre-registered studies (328 live sessions, four frontier models), agents explored synthetic credit warehouses with an exactly known data-generating process through unredacted SQL. In the first (Stage 2, 120 sessions), unassisted agents reported spurious subgroups on a warehouse with no real effects in **18 of 28 sessions, against 0 of 28** for both SignalGuard and a prompted statistician (one-sided Fisher *p* = 6.2 × 10⁻⁸), and the statistician recovered only 13.9% of planted signals against SignalGuard's 55.6%. The second (Stage 3, 208 sessions on new seeds) **replicated the safety result** (21 of 28 unassisted failures vs. 4 of 28 with SignalGuard; *p* = 4.6 × 10⁻⁶) and tested the mechanism. A statistician given an explicit Benjamini–Hochberg procedure and the same per-subgroup stratified statistics as SignalGuard, but no session ledger, was about as safe (6 of 28) and recovered **more** planted signals (69.4% vs. 57.2%). None of the three pre-registered mechanism and robustness tests rejected. With the procedural prompt but no statistics, the statistician's recall matched or exceeded SignalGuard's for two of three models and was zero for the smallest.

**What this means.** Multiplicity amnesia is robust: unassisted agents report noise on a warehouse with nothing to find, and only 26% (Stage 2) and 43% (Stage 3) of their findings (23.5% and 36% after the post-hoc counter audit in `Data/tracker_audit_summary.md`) survive a Bonferroni threshold at their own search breadth. Most of the protection comes from giving agents correctly stratified statistics for every subgroup they evaluate. The added value of the session ledger's multiplicity accounting is not demonstrated, and its gate certified noise early in a few sessions. Paralysis was largely a property of the Stage 2 statistician's prompt and of the smallest model.

**What the real-data phases do and don't show.** Earlier benchmarks on Lending Club, King County housing, and UCI Bank Marketing data are exploratory. Phase 1 (216 live model evaluations) used scripted exploration transcripts, and its holdout audit shares a small-cell criterion with the gate, so SignalGuard's 0% FDR there is partly by construction. It illustrates the two failure modes but does not estimate error rates. In Phase 2 (240 sessions), agents wrote their own SQL, and the arms **did not separate**: the cluster-bootstrap intervals overlap, unassisted agents had a higher Discovery F1 than SignalGuard for four of the five models, and false findings on the null task were rare in every arm. Unassisted Phase 2 agents examined far fewer groups per session than unassisted confirmatory agents. This suggests that the cost of amnesia grows with search breadth. That hypothesis is untested (Section 4).

### What SignalGuard Is

SignalGuard is a stateful ledger that sits between an agent and the warehouse. It is exposed as a Model Context Protocol (MCP) server and as a database-driver wrapper. For each query, it:

* registers each subgroup the database actually evaluated, including cells the agent never sees because of `HAVING`, `ORDER BY ... LIMIT`, or display caps;
* computes a test for each new subgroup and estimates an effective number of independent tests (*M*<sub>eff</sub>), so that correlated slices are not over-penalized; and
* certifies findings against the accumulated search breadth, and returns running counts and verdicts to the agent so that it can adapt its exploration.

SignalGuard has two gates (Section 3). The confirmatory gate, used in the pre-registered studies and implemented in the benchmark tracker, adds a median of 88 ms per query; the library gate, which the MCP server and driver wrapper currently ship, adds under a millisecond (Section 5.1). Both are small next to a model call. The error control is heuristic. Both gates use *M*<sub>eff</sub> as a plug-in, and there is no formal FDR or FWER guarantee for adaptively chosen, dependent hypotheses (Section 6).

---

## 2. Headline Results: Two Pre-Registered Confirmatory Studies (328 Live Sessions)

Phases 1 and 2 used real-world warehouses, where ground truth is approximate, agents saw truncated previews, and (in Phase 1) the exploration path was scripted. The confirmatory study (Phase 3, "Stage 2") removes these limitations. Agents explore a **synthetic credit warehouse with an exactly known data-generating process (DGP)** through unredacted SQL, for up to 18 turns. Hypotheses, analysis code, exclusion rules, and the figure mapping were frozen in a public pre-registration ([`paper/stage2_preregistration.md`](paper/stage2_preregistration.md), v1.2.0) before any confirmatory data were collected.

* **Two marts.** In `deep_confounded_null_mart`, default risk varies only with the macro stratifier `vintage_quarter`, and all 17 borrower dimensions have exactly zero conditional lift. `deep_seeded_multisignal_mart` has six planted signals (S1–S6, +3.5% to +7.1% lift). Each session gets a freshly generated `train_mart` of 8,000 loans. Each reported subgroup is checked on an untouched 30,000-loan holdout vault and against the exact DGP.
* **Three live arms on identical warehouses.** `unassisted_analyst` uses a senior-analyst prompt with no statistical instructions. Its findings are elicited in a plain stakeholder framing, and the hypothesis count is asked for only in a separate post-hoc debrief after the findings are frozen. `prompt_statistician` uses a Ph.D.-statistician prompt that instructs FWER/FDR control. `signalguard_live` is the same analyst with the real-time SignalGuard ledger.
* **Operational definition of *M*.** *M*<sub>evaluated</sub> counts the distinct non-stratifier dimension=level conjunctions that the database evaluates, including cells hidden by `HAVING`, `LIMIT`, or display caps. The frozen tracker did not implement this completely; a post-hoc audit found counting defects (see the counter audit after Table P3-2).
* **Design.** 120 sessions on unused seeds, all run from frozen commit `64c6f29`. The null mart used seeds 43–49 × 4 models (`claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`) × 3 arms. The multi-signal mart used seeds 43–46 × the 3 non-Opus models × 3 arms. Opus was included on the null mart because it was the only pilot model whose unassisted session did not fail. Total spend was $23.59 against a $42 cap, and there were 0 exclusions. A 24-session seed-42 pilot was used for protocol development and is reported as exploratory only.
* **Pre-registered hypotheses.** **H1:** the unassisted arm fails the null mart (reports ≥ 1 finding) more often than each governed arm (one-sided Fisher exact tests, Holm-adjusted across the two comparisons). **H2:** SignalGuard's unique-signal recall is non-inferior to the statistician's (margin −0.10, exact paired sign-flip test over 12 model-seed pairs).

#### Table P3-1: Confirmatory Outcomes by Live Arm (28 Null-Mart + 12 Multi-Signal Sessions per Arm, 0 Exclusions)

| Arm | Null failures [95% CI] | Fisher *p* vs. unassisted (Holm) | Pooled holdout FDR | Exact DGP FDR | Unique-signal recall [95% CI] | Decision-time Bonferroni pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `unassisted_analyst` | 18/28 (64.3%) [45.8, 79.3] | — | 52.4% | 53.3% | 50.0% [38.7, 61.3] | 0.26 |
| `prompt_statistician` | 0/28 (0.0%) [0.0, 12.1] | 6.2 × 10⁻⁸ (1.2 × 10⁻⁷) | 0.0% | 0.0% | 13.9% [7.7, 23.7] | 1.00 |
| `signalguard_live` | 0/28 (0.0%) [0.0, 12.1] | 6.2 × 10⁻⁸ (1.2 × 10⁻⁷) | 3.9% | 0.0% | 55.6% [44.1, 66.5] | 0.65 |

Brackets give 95% Wilson intervals. Pooled FDRs divide all false discoveries by all reported findings in the arm.

![Figure 1: Phase 3 Pre-Registered Confirmatory Study](paper/figures/fig11_stage2_confirmatory.png)
*Figure 1: Phase 3 pre-registered confirmatory study (120 live sessions). (A) Self-reported vs. ground-truth evaluated hypothesis count (log–log), with Amnesia, Calibrated, and Paralysis bands. SignalGuard points are a read-out of the ledger and are calibrated by construction. (B) Pooled holdout FDR and null-mart failure rate by arm; inset: unique-signal recall on the multi-signal mart.*

### 2.1 Stage 2 Key Findings (120 Live Sessions)

1. **H1 is supported: unassisted agents reported noise and governed agents did not.** 18 of 28 unassisted sessions reported at least one spurious subgroup on pure noise, against 0 of 28 for both SignalGuard and the statistician (one-sided Fisher *p* = 6.2 × 10⁻⁸; Holm *p* = 1.2 × 10⁻⁷). 53 of the 54 subgroups that unassisted agents reported on the null mart failed holdout replication. The pre-specified sensitivity analyses agree: the model-stratified exact test (S1, Holm *p* = 2.4 × 10⁻⁸), the analysis without Opus (S3, 17/21 vs. 0/21), and pooling with the pilot (S4, 21/32 vs. 0/32). Failures cluster by model (S2): unassisted Flash-Lite failed 7/7, Sonnet 6/7, Sol 4/7, and Opus 1/7. Because S1 is also significant, the pooled effect is not driven only by the weakest models. It is still a property of these four models, not of LLM agents in general.
2. **H2 is supported: SignalGuard's recall is non-inferior to the prompted statistician's.** The mean paired recall difference was +0.417 (90% CI [0.319, 0.514], exact *p* = 2.4 × 10⁻⁴ against the −0.10 margin). The test is for non-inferiority only, so superiority is not a confirmatory claim. Descriptively, the gap is large. The statistician reached zero null failures by reporting almost nothing (12 findings across 12 signal sessions, 13.9% recall), which is multiplicity paralysis. SignalGuard reached the same zero failure rate while recovering 55.6% of planted signals, more than the unassisted arm (50.0%), and 74 of its 77 reports replicated. Stage 3 later showed that this gap was largely a property of the Stage 2 prompt (Section 2.2).
3. **Amnesia happens at decision time.** Only 26% of unassisted findings survive a Bonferroni threshold at the agent's own accumulated *M*<sub>evaluated</sub>. That is far below the pre-committed 0.80 level that would have indicated implicit search-breadth accounting. SignalGuard's lower pass fraction than the statistician's (0.65 vs. 1.00) is expected, because it certifies with correlation-aware BH over *M*<sub>eff</sub> rather than Bonferroni over *M*<sub>evaluated</sub>.
4. **Self-reported search breadth is unreliable in both directions.** In the post-hoc debriefs, the median ratio of self-reported to evaluated hypotheses was 0.11 for `gpt-6.1-sol` and 0.13 for `gemini-3.5-flash-lite` (undercounting). `claude-sonnet-5-5` overcounted by about 30×, claiming thousands of hypotheses against about 100 evaluated. `claude-opus-5-5` was near-calibrated at 0.82. As pre-registered, these counts are treated as retrospective perceptions, not as the causal mechanism.

#### Table P3-2: Matched-Stream Controller Replay (Same 120 Exploratory SQL Streams)

To separate the statistical rule from the agent's exploration, six controllers were replayed chronologically over every exploratory SQL stream (84 null, 36 multi-signal) at zero marginal API cost.

| Controller | Null failures | Pooled holdout FDR | Mean per-stream FDR | Unique-signal recall | Signal F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `naive_unadjusted` | 67/84 | 63.0% | 60.4% | 67.6% | 0.714 |
| `raw_bonferroni` | 1/84 | 4.8% | 2.1% | 36.6% | 0.504 |
| `online_prefix_bh` | 1/84 | 8.4% | 2.5% | 48.6% | 0.602 |
| `lord_plusplus` | 3/84 | 30.5% | 4.5% | 45.4% | 0.557 |
| `saffron` | 2/84 | 69.1% | 4.7% | 48.6% | 0.559 |
| `signalguard_replay` | 4/84 | 10.1% | 5.0% | 51.4% | 0.623 |

Under the frozen counts, the SignalGuard replay had the highest recall (51.4%) and F1 (0.623) among controllers that keep null-stream failures at or below 5%. Raw Bonferroni and prefix-BH are more conservative on the null streams (1/84 vs. 4/84) but recover fewer signals (36.6% and 48.6%). Under the corrected counts (below), the SignalGuard replay fails 6 of 84 null streams, above that line, so this ranking does not hold. LORD++ and SAFFRON keep per-stream error low but fail in cascades: once they make an early rejection, the recovered wealth funds many more, and 1,067 SAFFRON null-mart reports came from just 2 streams. The live SignalGuard arm did better than its own offline replay (0/28 null failures, 55.6% recall), presumably because the ledger changes what the agent explores next, which a replay of fixed streams cannot capture.

**Disclosures.** SignalGuard agents read *M* directly from the ledger, so their self-report calibration reflects transparency, not arithmetic. Results apply to these four models only. Collection was resumed from cache twice after host memory-pressure stops; no completed session was re-run. Seven Gemini sessions hit the provider's daily rate limit and were re-attempted once each under the pre-registered retry rule. All seven completed, so there were no exclusions. Full details are in the paper's Phase 3 section and [`notes/stage2_handoff/HANDOFF.md`](notes/stage2_handoff/HANDOFF.md).

**Counter audit (dated correction, 2026-11-30).** After both studies were complete, a post-hoc audit re-scored all 328 recorded sessions under the frozen tracker and under the corrected one (`Data/tracker_audit_summary.md`). The frozen tracker had four counting defects. Pairwise unpivot queries were recognised only by exact column names, so some went uncounted. Subgroup masks for single-branch `GROUP BY` queries ignored a top-level `WHERE`, which also affected aliased, boolean, `CASE` and concatenated keys. `UNION` segment labels were not resolved through their branch's `WHERE`. When a `WHERE` could not be honoured, the masks covered the wrong rows. PR #3 (merged November 11, 2026) fixed these, so the corrected tracker counts such subgroups and logs unresolved ones as parse fallbacks. The corrected counter also counts `CASE`, boolean and `OR`-defined groups, which is broader than the frozen definition (a conjunction of dimension=level equalities). Its effects are:
* *M*<sub>evaluated</sub> changes in 44 of 328 sessions: 36 rise, mostly by about 4,200 hypotheses from previously uncounted pairwise unpivots, and 8 fall by 2–6. Stage 2 unassisted median (mean) goes from 154 (1,324) to 2,211 (2,243). Stage 3 unassisted goes from 125 (938) to 142 (1,606).
* Unassisted findings that survive Bonferroni at the agent's own *M*<sub>evaluated</sub> fall from 26% to 23.5% (Stage 2) and from 43% to 36% (Stage 3). Section 1 gives the corrected figures.
* Null-mart failures, unique-signal recall and every pre-registered test are identical in all 328 sessions. Mean unique-signal recall in the controller replays changes by at most 0.015.
* Controller replays change. Under the corrected counts, Stage 2 null-stream failures are SignalGuard 6/84 (4/84 frozen), LORD++ 5/84 (3/84), SAFFRON 3/84 (2/84) and naive 69/84 (67/84). Stage 3 (of 112): SignalGuard 19 (16), LORD++ 9 (8), SAFFRON 9 (8), prefix-BH 14 (13), Bonferroni 14 (13). The audit did not re-report the Bonferroni and prefix-BH rows of Table P3-2.
* Parse fallbacks rise from 0 to 476, in 30 sessions.
* **What agents saw.** The frozen tracker ignored a top-level `WHERE` when it built `GROUP BY` masks. So the per-subgroup statistics shown live to two arms described unfiltered subgroups for some filtered queries: 7 queries in one Stage 2 SignalGuard session, 8 queries in three Stage 3 SignalGuard sessions, and 5 queries in three Stage 3 `statistician_with_stats` sessions. That is about 1–3% of those arms' `GROUP BY` queries, across seven sessions.

Both sets of counts are reported. The frozen counts remain the pre-registered record. The corrected counts better reflect the search the agents performed, although they are broader than the frozen definition.

### 2.2 Stage 3: Replication and Mechanism (208 Live Sessions)

Stage 2 left a tool confound open: the SignalGuard arm received computed stratified *p*-values, while the statistician had to compute them in SQL. Stage 3 was pre-registered to address it ([`paper/stage3_preregistration.md`](paper/stage3_preregistration.md), v1.0.0; frozen commit `ee3ff38`) on new seeds: the null mart with seeds 50–56 × 4 models and the multi-signal mart with seeds 47–54 × 3 models.

* **Arms (a ladder, each step adding one component).** A1 unassisted and A4 SignalGuard, byte-identical to Stage 2. A2, a statistician prompt that prescribes a procedure (stratify by vintage, number every hypothesis, apply Benjamini–Hochberg at *q* = 0.05 over all of them, report every survivor, treat missed signals as errors). A3, the same prompt plus a per-query table of the stratified statistics A4's ledger itemises, with no hypothesis count, *q*-values or verdicts.
* **Hypotheses.** R1: A1 null failures > A4. Family M (Holm over three): M1, A3 null failures > A4; M2, A4 recall > A3; M3, A4 recall > A2.
* **Disclosure.** A3 and A4 differ in prompt as well as ledger, because A4 was kept identical to Stage 2.

#### Table P3-3: Stage 3 Outcomes by Arm (207 Analysable Sessions)

| Arm | Null failures [95% CI] | Pooled holdout FDR | Unique-signal recall [95% CI] | Findings |
| :--- | :---: | :---: | :---: | :---: |
| A1 `unassisted_analyst` | 21/28 (75.0%) [56.6, 87.3] | 39.3% | 57.6% [49.5, 65.4] | 168 |
| A2 `statistician_strong` | 3/28 (10.7%) [3.7, 27.2] | 15.9% | 43.1% [35.3, 51.2] | 151 |
| A3 `statistician_with_stats` | 6/28 (21.4%) [10.2, 39.5] | 8.7% | **69.4% [61.5, 76.4]** | 150 |
| A4 `signalguard_live` | 4/28 (14.3%) [5.7, 31.5] | **3.0%** | 57.2% [48.9, 65.2] | 99 |

| Test | Contrast | Result | *p* (Holm) | Decision |
| :--- | :--- | :---: | :---: | :---: |
| R1 | A1 > A4, null failures | 21/28 vs. 4/28 | 4.6 × 10⁻⁶ | **Reject** |
| M1 | A3 > A4, null failures | 6/28 vs. 4/28 | 0.36 (0.73) | Not rejected |
| M2 | A4 > A3, recall | mean difference −0.109 | 0.99 (0.99) | Not rejected |
| M3 | A4 > A2, recall | mean difference +0.167 | 0.056 (0.17) | Not rejected |

![Stage 3 pre-registered figure](paper/figures/fig12_stage3_module_a.png)
*Figure 2: Stage 3 (208 live sessions). (A) Null-mart failure rate and (B) unique planted-signal recall for the A1–A4 ladder; bars pooled with 95% intervals, points per model.*

1. **Amnesia replicated.** Unassisted Sonnet and Flash-Lite failed 7 of 7 null sessions, Sol 5 of 7 and Opus 2 of 7; the model-stratified test agrees (*p* = 2.9 × 10⁻⁶). Across both studies, 62% of the unassisted false findings that matched a tracker subgroup were chance extremes (significant even after stratification, but only as the most striking of many comparisons) and 25% were composition effects that vanished after stratification.
2. **The ledger's added value is not demonstrated.** A3 was close to SignalGuard on safety and higher on recall; the 90% interval for the mean paired recall difference (A4 − A3) is [−0.19, −0.04]. That direction was not a pre-registered test, so it is descriptive; the pre-registered reading is "inconclusive about the ledger's added value". SignalGuard remained the most precise arm per finding (holdout FDR 3.0% vs. 8.7%) but reported fewer findings.
3. **Why computed statistics help.** Agents reading statistics from a table or ledger reported *p*-values within a factor of 2 of the true stratified value in 99–100% of findings. The A2 statistician, computing its own in SQL, got the lift close but the *p*-value within a factor of 2 for only 39% of matched findings, and overstated significance by more than 10× for 5%. Flash-Lite reported nothing in all 16 of its A2 sessions.
4. **Paralysis depended on the prompt and the model.** With the procedural prompt, the statistician's recall on Sonnet and Sol (0.65 each) matched or exceeded SignalGuard's (0.64 and 0.40); on Flash-Lite it was zero.
5. **SignalGuard's null failures came from the gate.** All four were certified by the ledger. Three were the same seed-52 cell (`dti_decile = 'DTI_D5'`, *p* = 0.0018), certified after only 25–88 hypotheses, when BH with *M*<sub>eff</sub> is still lenient.
6. **Prompting alone does not prevent false findings.** A2 and A3 failed 3 and 6 of 28 null sessions.

**Stage 3 disclosures.** One SignalGuard signal session was excluded for a truncated final answer (recall tests use 23 of 24 pairs). Sessions record documentation-only descendant commits of `ee3ff38` (`df31805`, `4b03a1e`) with identical code. Four Flash-Lite attempts were paused on the provider's daily quota under the pre-registered rule, not counted as failures. API cost was $42.88 (Stage 2: $23.59); SignalGuard sessions cost slightly less than unassisted ones in both studies. Full results: [`Data/stage3_confirmatory_results.md`](Data/stage3_confirmatory_results.md).

### 2.3 Implications for Governed Data Access

A motivating concern for this work is that semantic layers, by giving internal stakeholders agent-mediated access to clean, governed metrics, will multiply false discoveries of "drivers". The confirmatory warehouse approximates the surface such a layer provides, and the results support the concern: the failure arises after query correctness is solved, agents cannot audit their own search, and caution in the prompt either leaks or turns into paralysis. Five practices follow. The first is tested here, the last is observed, and the others are untested proposals:

1. **Return stratified comparisons, not raw group averages,** when an agent slices a metric. Instructions plus supplied statistics (A3) gave the lowest per-finding error of the arms without a ledger (holdout FDR 9%, against 16% for instructions alone and 39% unassisted) and the highest recall.
2. **Declare known drivers in the metric definition,** for example "default rate: adjust for origination quarter".
3. **Count comparisons centrally,** across sessions and users, not only within one conversation.
4. **Label agent findings as exploratory** until they are checked on a holdout or later data. Replication shows an association is not noise; it does not make it causal.
5. **Treat model choice as a governance decision.** Unassisted null failures ranged from 2 of 7 (Opus) to 7 of 7 (Sonnet, Flash-Lite).

---

## 3. How SignalGuard Decides: Statistical Design

SignalGuard has two certification gates. Both use the same ledger design but different estimators and decision rules, so **their numbers are not interchangeable**. Section 3.1 describes the gate evaluated in the confirmatory studies, implemented in the benchmark tracker (`signalguard/deep_exploration_benchmark.py`). Sections 3.2–3.3 describe the general-purpose library gate used in Phases 1–2, which the MCP server (`signalguard/mcp_server.py`) and governed driver (`signalguard/governed_driver.py`) currently ship. An exploratory replay comparing them is in [`paper/estimator_replay_results.md`](paper/estimator_replay_results.md). The standard statistical results behind both are not claimed as new theory.

### 3.1 The Certification Gate Used in the Confirmatory Study

* **Test.** Each subgroup is compared with the rest of the table on the binary outcome, using a test stratified by the macro driver (`vintage_quarter`). This gives a stratified lift and *p*-value.
* **Effective number of tests.** Candidate subgroups overlap heavily, so a Bonferroni penalty over the raw count *M* is conservative. The ledger computes the Li–Ji estimator from the eigenvalues λ<sub>i</sub> of the correlation matrix of the binary membership vectors of all evaluated subgroups:
$$M_{\text{eff}} = \sum_{i=1}^{M} \left[\mathbf{1}(\lambda_i \ge 1) + (\lambda_i - \lfloor \lambda_i \rfloor)\right]$$
* **Certification.** A subgroup is certified when all four conditions hold:
  * its Benjamini–Hochberg step-up value, with *M*<sub>eff</sub> in place of the number of tests, $q_{(i)} = \min_{j \ge i} p_{(j)} M_{\text{eff}} / j$, is at most α = 0.05;
  * its stratified lift is positive;
  * it contains *n* ≥ 35 rows; and
  * its shrunk lift, lift × max(0, 1 − 1/*z*²), is at least 0.012: a positive-part James–Stein-type factor applied to each subgroup separately, used as a heuristic filter requiring at least 1.2 points of excess default after discounting for noise (the ledger labels it "SURE Shrunk Lift").

This rule uses *M*<sub>eff</sub> as a plug-in. It has no formal FDR guarantee for adaptively chosen, dependent hypotheses.

### 3.2 The Library Gate: Closed-Form Noise Ceilings

*This is the gate used in Phases 1–2 (Sections 4 and 8) and in the default library and MCP server.*

It scores a query by Relative Information Gain, $\text{RIG}(X, Y) = I(X; Y) / H(Y)$. By Wilks' theorem, under independence $H_0: X \perp Y$, the sample mutual information (in bits) between a $K$-category feature and a $C$-class target over $N$ rows satisfies
$$2N \ln(2) \cdot \hat{I}(X; Y) \xrightarrow{d} \chi^2_k, \qquad k = (K-1)(C-1)$$

so the expected spurious RIG under pure noise is approximately $k / (2N \ln(2) \cdot H(Y))$. This shrinks as $O(1/N)$, which is why a fixed rule of thumb ("promote any segment with RIG > 2%") is too loose for small samples and too strict for large ones.

When an agent searches across $M$ candidates, the maximum spurious score grows with $M$ (Gumbel extreme-value behaviour). The library gate ratchets its threshold upward with the cumulative search budget:
$$\tau_{\text{sig}}(N, k, M, \alpha) = \frac{F_{\chi^2_k}^{-1}\left(1 - \alpha / M\right)}{2N \ln(2) \cdot H(Y)}$$

The Šidák form, with $(1-\alpha)^{1/M}$ in place of $1 - \alpha/M$, is also supported and is asymptotically equivalent. For continuous outcomes, the same ceiling is applied to a one-way ANOVA statistic computed from `COUNT`, `AVG`, and `STDDEV`, with $\text{RIG}_{\text{ANOVA}} = -\tfrac{1}{2}\log_2(1 - \eta^2)$.

![Figure 2: Scaling of Spurious Information Gain](notebooks/figures/fig1_scaling_laws.png)
*Figure 2: Scaling of spurious RIG. The null noise floor shrinks as O(1/N). As the candidate search budget M grows from 1 to 1,000, the expected maximum spurious RIG rises, and the library gate raises its threshold to match.*

### 3.3 Collinear Multiplicity Adjustment (*M*<sub>eff</sub>)

Real-world mart features (such as `sqft_living`, `grade`, and `bathrooms` in housing data) are highly correlated. A Bonferroni penalty over the raw count assumes *M* orthogonal tests and loses power. The library gate replaces *M* in $\tau_{\text{sig}}$ with the Cheverud–Nyholt estimator, computed through the squared Frobenius norm $\|R\|_F^2 = \sum \lambda_i^2$:
$$M_{\text{eff}} = 1 + (M - 1)\left(1 - \frac{\|R\|_F^2 - M}{M(M - 1)}\right)$$

Evaluating $\|R\|_F^2$ directly avoids an eigendecomposition. Perfectly collinear slices give *M*<sub>eff</sub> = 1, and orthogonal slices give *M*<sub>eff</sub> = *M*. This reduces over-penalization of correlated slices, but it is a plug-in correction, not an exact family-wise guarantee under arbitrary dependence. In SQL warehouse mode, the correlation matrix is built from a schema association matrix (Tschuprow's *T*) computed at session start, so no row-level scans are needed.

---

## 4. Exploratory Evidence on Real-World Data (Phase 2, 240 Live Runs)

Phase 2 preceded the confirmatory design and used the library gate (Sections 3.2–3.3). Five models (`claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`, `gpt-6-luna`, `claude-haiku-5-5`) wrote and ran their own SQL against an in-memory SQLite warehouse for up to 8 turns. There were four tasks on three datasets (King County housing, Lending Club loans, a Bank Marketing seeded treatment effect, and a Bank Marketing flat null A/B test), across three seeds (42, 59, 76). There were four arms: unassisted, sequential Bonferroni, online prefix Benjamini–Hochberg, and SignalGuard. All sessions ran under a contrast-aware protocol (two-group target-vs-rest contrasts) with 4,096-token synthesis caps. A finding replicated if and only if *p*<sub>holdout</sub> < 0.05 with a matching sign. The audit shared no small-cell rule with the gate.

**Phase 2 does not separate the arms.** The results below are exploratory, and the differences between arms are numerical, not statistical.

![Figure 3: Phase 2 Cross-Model Matrix](notebooks/figures/fig8_phase2_model_matrix.png)
*Figure 3: Phase 2 across 240 live SQL sessions, four statistical arms. (A) Out-of-sample Discovery F1. (B) Replicated signal volume on untouched holdout vaults. SignalGuard had the numerically lowest mean FDR (10.4%) and the highest single F1 (0.570, `claude-sonnet-5-5`); cross-arm confidence intervals overlap.*

### Table 1: Phase 2 Cross-Model Matrix (240 Live Sessions, Exploratory)

| Model Tier | Model ID | Statistical Arm | Avg Queries / Session | Total Reported | Replicated on Holdout | Empirical FDR ($\downarrow$) | Precision ($\uparrow$) | Signal Recall ($\uparrow$) | Discovery F1 ($\uparrow$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Flagship | `claude-sonnet-5-5` | `signalguard` | 6.00 | 24 | 23 | 2.8% | 95.8% | 48.6% | 0.570 |
| | | `unassisted` | 6.17 | 22 | 20 | 3.8% | 90.9% | 44.4% | 0.538 |
| | | `bonferroni` | 6.58 | 21 | 21 | 0.0% | 100.0% | 37.5% | 0.491 |
| | | `benjamini_hochberg` | 6.50 | 24 | 23 | 2.8% | 95.8% | 46.5% | 0.558 |
| Flagship | `gpt-6.1-sol` | `signalguard` | 6.08 | 30 | 25 | 15.8% | 83.3% | 40.3% | 0.469 |
| | | `unassisted` | 6.08 | 26 | 22 | 12.5% | 84.6% | 47.2% | 0.525 |
| | | `bonferroni` | 6.08 | 28 | 22 | 8.6% | 78.6% | 45.1% | 0.530 |
| | | `benjamini_hochberg` | 5.92 | 26 | 23 | 15.3% | 88.5% | 46.5% | 0.502 |
| Everyday | `gemini-3.5-flash-lite` | `signalguard` | 6.50 | 28 | 26 | 12.5% | 92.9% | 29.2% | 0.400 |
| | | `unassisted` | 7.17 | 31 | 25 | 20.8% | 80.6% | 31.2% | 0.425 |
| | | `bonferroni` | 5.83 | 29 | 21 | 29.2% | 72.4% | 29.9% | 0.380 |
| | | `benjamini_hochberg` | 5.58 | 28 | 25 | 25.0% | 89.3% | 29.9% | 0.419 |
| Everyday | `gpt-6-luna` | `signalguard` | 4.83 | 14 | 11 | 20.8% | 78.6% | 17.4% | 0.253 |
| | | `unassisted` | 6.17 | 23 | 20 | 25.0% | 87.0% | 25.0% | 0.333 |
| | | `bonferroni` | 6.17 | 20 | 16 | 25.0% | 80.0% | 20.8% | 0.278 |
| | | `benjamini_hochberg` | 5.42 | 19 | 17 | 16.7% | 89.5% | 20.8% | 0.289 |
| Everyday | `claude-haiku-5-5` | `signalguard` | 3.92 | 18 | 18 | 0.0% | 100.0% | 28.5% | 0.373 |
| | | `unassisted` | 3.42 | 12 | 11 | 8.3% | 91.7% | 36.8% | 0.450 |
| | | `bonferroni` | 3.75 | 17 | 13 | 11.8% | 76.5% | 25.7% | 0.360 |
| | | `benjamini_hochberg` | 3.92 | 17 | 17 | 0.0% | 100.0% | 32.6% | 0.418 |

### 4.1 Phase 2 Observations

1. **Numerically lowest mean FDR, with overlapping intervals.** Mean session FDR was 10.4% for SignalGuard, 11.9% for online prefix-BH, 14.1% unassisted, and 14.9% for sequential Bonferroni. SignalGuard verified 103 of 114 reported signals (90.4% pooled precision), and prefix-BH verified 105 of 114 (92.1%). The cluster-bootstrap intervals below overlap.
2. **Few false alarms on pure noise, in every arm.** On the flat null A/B test (`bank_marketing_null_ab`, 15 sessions per arm), false findings numbered 4 unassisted (11.1% mean FDR), 4 Bonferroni (13.3%), 3 prefix-BH (20.0%), and 1 SignalGuard (6.7%). These counts are too small to support a rate comparison. The confirmatory null-mart test is in Section 2.
3. **Per-model results are mixed.** For four of the five models, unassisted agents had a higher Discovery F1 than SignalGuard. `claude-sonnet-5-5` under SignalGuard had the highest single F1 (0.570; 23 of 24 verified, 14 of 14 on King County). `gpt-6.1-sol` under SignalGuard verified the most signals among flagship configurations (25 of 30), but with a higher mean FDR (15.8% vs. 12.5%) and a lower F1 than unassisted Sol. `gemini-3.5-flash-lite` under SignalGuard verified 26 of 28, with a mean FDR of 12.5%, against 29.2% under Bonferroni and 25.0% under prefix-BH. `claude-haiku-5-5` under SignalGuard verified all 18 of its findings.
4. **Harness changes rescued `gpt-6-luna`.** Under the archived omnibus prompt, Luna's multi-column queries overflowed the preview buffer (*F*<sub>1</sub> = 0.090). Under contrast syntax and unfenced JSON recovery, Luna under SignalGuard reached *F*<sub>1</sub> = 0.253 with 11 verified signals. Its FDR (20.8%) was lower than under Bonferroni and unassisted (25.0% each). The improvement comes from the harness, not the governance arm.
5. **Shallow exploration may mask amnesia.** Unassisted `claude-haiku-5-5` reached a competitive F1 of 0.450. Its traces show that it stopped after an average of 3.42 queries per session (vs. 6.0–7.2 for other models) and reported the first macro-level dimensions it tested (`grade` in King County, `poutcome` in Bank Marketing). It never reached the sparse multi-slice interactions (*N* < 40) where uncorrected variance produces spurious findings.
6. **Why the effect is smaller here: the search-breadth hypothesis (not proven).** Phase 2 did not reproduce the confirmatory null-mart failure rate (18 of 28 unassisted sessions). The designs differ in ways that limit how many hypotheses an unassisted agent evaluates:
   * **Search space.** The confirmatory mart offers 17 searchable dimensions and up to 18 turns, against 8 turns in Phase 2.
   * **Query form and breadth.** Phase 2's contrast-aware protocol steered agents toward two-group contrasts, while confirmatory agents were free to run wide multi-dimension scans. Unassisted Phase 2 sessions examined a median of 26 groups (mean 34). Unassisted confirmatory sessions ran a similar number of queries (median 8) but evaluated a median of 154 subgroup hypotheses (mean 1,324, driven by wide scans; 2,211 and 2,243 after the post-hoc counter audit in `Data/tracker_audit_summary.md`). The two counts are defined slightly differently, but the gap is large.
   * **Shallow exploration.** Within Phase 2, the shallowest explorer (unassisted Haiku, observation 5) kept a low FDR (8.3%).

   Together, these observations are consistent with multiplicity amnesia mattering more as an agent's search broadens. They do not test that. The comparison rests on three seeds (42, 59, 76) per cell and is uncontrolled: the datasets, models, gates, and prompts also differ. A follow-up study that manipulates search breadth directly would be needed to test it.
7. **Paired cluster-bootstrap 95% CIs** ($n_{\text{boot}} = 10{,}000$ over 12 task-seed clusters; [`Data/phase2_v2_arm_pooled_bootstrap.csv`](Data/phase2_v2_arm_pooled_bootstrap.csv)):
   * **`signalguard`** (60 sessions): FDR = `10.39%` [`2.89%`, `19.94%`] (SE `4.36%`), Pooled Precision = `90.35%` [`78.67%`, `97.62%`], Recall = `32.78%` [`20.69%`, `43.89%`], Discovery F1 = `0.4129` [`0.2602`, `0.5525`].
   * **`benjamini_hochberg`** (60 sessions): FDR = `11.94%` [`6.11%`, `18.06%`] (SE `3.01%`), Pooled Precision = `92.11%` [`80.88%`, `96.93%`], Recall = `35.28%` [`22.36%`, `46.81%`], Discovery F1 = `0.4372` [`0.2781`, `0.5811`], Paired ΔFDR vs. SignalGuard = `+1.56%` [`-7.17%`, `+9.33%`].
   * **`unassisted`** (60 sessions): FDR = `14.08%` [`7.08%`, `22.39%`] (SE `3.94%`), Pooled Precision = `85.96%` [`73.86%`, `93.41%`], Recall = `36.94%` [`22.92%`, `50.14%`], Discovery F1 = `0.4543` [`0.2853`, `0.6073`], Paired ΔFDR vs. SignalGuard = `+3.69%` [`-6.83%`, `+15.06%`].
   * **`bonferroni`** (60 sessions): FDR = `14.92%` [`9.67%`, `19.78%`] (SE `2.61%`), Pooled Precision = `80.87%` [`69.84%`, `88.54%`], Recall = `31.81%` [`20.56%`, `41.81%`], Discovery F1 = `0.4078` [`0.2642`, `0.5340`], Paired ΔFDR vs. SignalGuard = `+4.53%` [`-6.58%`, `+13.92%`].
   * Per-model bootstrap CIs are in [`Data/phase2_v2_bootstrap_ci_summary.csv`](Data/phase2_v2_bootstrap_ci_summary.csv). For example, `claude-sonnet-5-5 + signalguard` has FDR `2.78%` [`0.00%`, `8.33%`], Recall `48.61%` [`29.86%`, `67.36%`], and F1 `0.5699` [`0.3596`, `0.7661`].
   * With only 12 independent (task, seed) clusters, every cross-arm interval overlaps, and every paired ΔFDR interval includes zero.

---

## 5. Architectural Discussion & Production Overhead

### 5.1 Overhead

* **Confirmatory gate:** replaying 191 recorded queries from 16 Stage 3 SignalGuard sessions, the ledger added a median of 88 ms per query (95th percentile 313 ms), including re-running each query without `HAVING`/`LIMIT` to count hidden cells and recomputing *M*<sub>eff</sub>.
* **Library gate (closed form from `COUNT(*)`, `AVG(y)`, `STDDEV(y)`):** 0.17 ms per discrete query and 0.32 ms per continuous query on a single core; under 0.25% of query runtime on a 100,000-row table and 0.04% on 500,000 rows.
* Both are small next to model inference, which takes seconds per turn.

### 5.2 Grammar-Constrained Decoding vs. Statistical Query Hygiene

Can schema-constrained grammar decoders, such as PICARD (Scholak et al., EMNLP 2021), Synchromesh (Poesia et al., ICLR 2022), or Outlines (Willard & Louf, 2023), prevent these failure modes? Grammar-constrained generation ensures that output parses into valid SQL against the schema, but it cannot enforce statistical query hygiene. During unconstrained exploration, `gpt-6-luna` issued a 6-way cross-tab (`GROUP BY grade, purpose, term, addr_state, home_ownership, emp_length`) with 13,106 cells. That query is valid SQL. Statistically, it is a problem: it produces thousands of ultra-sparse buckets that flood the agent's context, exhaust preview caps, and inflate the implicit hypothesis count. Grammar decoding works at the syntactic token layer. Statistical governance needs different boundaries: contrast isolation (target vs. rest), bounded exploratory cardinality, and stateful accounting of how many hypotheses have been tested.

### 5.3 Ablation Study: Contrast-Aware Query Formulation (24 Live Runs)

This ablation (Phase 2B) asked whether Sonnet's paralysis and Luna's Cartesian truncation in the original omnibus harness came from model behaviour or from the harness, which offered only omnibus `GROUP BY dim_col` templates. It ran 24 live sessions across `claude-sonnet-5-5` and `gpt-6-luna` on King County and Lending Club, seeds 42, 59, and 76. The harness provided an explicit two-group contrast primitive:
```sql
SELECT
  (CASE WHEN <subgroup_condition> THEN 'target_slice' ELSE 'baseline_rest' END) AS contrast_group,
  COUNT(*) AS n_k, ...
FROM train_mart GROUP BY contrast_group
```

#### Table 2: Contrast-Aware Ablation Summary (24 Live Sessions, `Data/contrast_ablation_summary.csv`)

| Model ID | Dataset | Statistical Arm | Avg Turns | Reported | Replicated on Holdout | Empirical FDR (↓) | Signal Recall (↑) | Discovery F1 (↑) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-5-5` | Lending Club | `signalguard` | 8.0 | 4 | 3 | 11.1% | 25.0% | 0.324 |
| | | `unassisted` | 8.0 | 5 | 5 | 0.0% | 33.3% | 0.444 |
| | King County | `signalguard` | 8.0 | 0 | 0 | 0.0% | 0.0% | 0.000 |
| | | `unassisted` | 8.0 | 0 | 0 | 0.0% | 0.0% | 0.000 |
| `gpt-6-luna` | King County | `signalguard` | 6.3 | 10 | 10 | 0.0% | 33.3% | 0.484 |
| | | `unassisted` | 7.3 | 15 | 15 | 0.0% | 44.4% | 0.611 |
| | Lending Club | `signalguard` | 7.3 | 3 | 2 | 16.7% | 25.0% | 0.333 |
| | | `unassisted` | 7.3 | 8 | 4 | 50.0% | 25.0% | 0.328 |

All three observations come from 24 runs and are descriptive:
1. **Contrast syntax reduced paralysis.** Under the archived omnibus harness ([`Data/phase2_stage1_cache.jsonl`](Data/phase2_stage1_cache.jsonl)), `claude-sonnet-5-5` reported nothing on Lending Club (F1 = 0.000). Its traces show that it judged selecting individual cells from an omnibus table without correction to be post-hoc *p*-hacking. With two-group contrast syntax, Sonnet under SignalGuard reported 3 verified signals (11.1% FDR, F1 = 0.324). Unassisted Sonnet under the same syntax reported 5 of 5 verified signals. The change is therefore due to the harness, not the governance arm.
2. **Contrast syntax reduced Cartesian truncation.** `gpt-6-luna` stopped issuing 6-way cross-tabs that overflowed the preview buffer. On King County, Luna under SignalGuard verified 10 of 10 findings (F1 = 0.484); unassisted Luna verified 15 of 15 (F1 = 0.611). On Lending Club, Luna's FDR was 16.7% under SignalGuard against 50.0% unassisted.
3. **Synthesis token headroom matters.** In this ablation (`max_tokens = 1500`), Sonnet's long reasoning on King County truncated its final JSON block, so no findings were parsed. Raising the cap to `max_tokens = 4096` for the full Phase 2 suite (Table 1) removed the truncation, after which Sonnet under SignalGuard verified 14 of 14 findings on that task.

### 5.4 Online α-Wealth Controllers & Driver-Level Loop Governance

#### 1. Controlled Sequential Online FDR Simulation (500 Trials per Regime, 1,000 Pooled)

Hypotheses in a multi-turn session arrive in sequence, *t* = 1, …, *T*. We compared step-by-step SignalGuard decisions against formal online FDR algorithms, `LORD++` (Javanmard & Montanari 2018) and `SAFFRON` (Ramdas et al. 2018), as well as online Bonferroni and prefix-BH. Each regime ran 500 Monte Carlo trials ([`Data/online_fdr_comparison_summary.csv`](Data/online_fdr_comparison_summary.csv)):
* **Regime 1, flat null (Bank Marketing, 12 slices, pure noise):** false-discovery control when every slice is null.
* **Regime 2, correlated stream (Lending Club, 16 slices):** true signals arrive at turns *t* ∈ {4, 7, 11} among correlated noise slices.

##### Table 3: Controlled Sequential Online FDR Simulation (500 Trials per Regime)

| Evaluation Regime | Controller Arm | Trials | Empirical FDR (%) | Null FWER (%) | True Signal Recall (%) | Discovery F1 | Mean Effective Threshold |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flat Null (12 slices, pure noise)** | `unassisted` | 500 | 30.80% | 30.80% | 0.00% | 0.0000 | 0.0500 |
| | `bonferroni` (online $\alpha/t$) | 500 | 9.40% | 9.40% | 0.00% | 0.0000 | 0.0129 |
| | `benjamini_hochberg` (prefix-BH) | 500 | 9.40% | 9.40% | 0.00% | 0.0000 | 0.0271 |
| | `signalguard` (step-by-step) | 500 | 9.80% | 9.80% | 0.00% | 0.0000 | 0.0133 |
| | `lord_pp` | 500 | 0.40% | 0.40% | 0.00% | 0.0000 | 0.0008 |
| | `saffron` | 500 | 0.20% | 0.20% | 0.00% | 0.0000 | 0.0006 |
| **Correlated Stream (16 slices, true signals)** | `unassisted` | 500 | 12.60% | 24.40% | 88.07% | 0.8520 | 0.0500 |
| | `benjamini_hochberg` (prefix-BH) | 500 | 6.46% | 13.00% | 76.13% | 0.7984 | 0.0266 |
| | `bonferroni` | 500 | 4.68% | 11.40% | 69.67% | 0.7661 | 0.0106 |
| | `signalguard` | 500 | 4.71% | 11.40% | 70.13% | 0.7695 | 0.0109 |
| | `lord_pp` | 500 | 0.92% | 2.20% | 39.93% | 0.4869 | 0.0015 |
| | `saffron` | 500 | 0.66% | 1.60% | 37.87% | 0.4656 | 0.0013 |

* **This simulation does not show SignalGuard leading.** In the correlated regime, SignalGuard's recall, FDR, and F1 (70.1%, 4.7%, 0.7695) are about equal to Bonferroni's (69.7%, 4.7%, 0.7661). Prefix-BH reaches higher recall (76.1%) and F1 (0.7984) at 6.5% FDR. SignalGuard's advantage here is only over the alpha-wealth controllers. On real agent streams the ordering differs (Table P3-2): the SignalGuard replay recovers more planted signals than prefix-BH and Bonferroni, at the cost of slightly more null-stream failures (4 vs. 1 of 84).
* **Why step-by-step gates exceed 5% null FWER on finite streams.** Testing at α<sub>t</sub> = α / *t* at each turn gives a divergent harmonic series, $\sum_{t=1}^{12} 0.05 / t \approx 0.155$. By Boole's inequality, the union bound across 12 turns allows up to 15.5% family-wise error. This explains the 9.4%–9.8% null FWER of the Bonferroni, prefix-BH, and SignalGuard step gates under pure step-by-step decisions. Session-locking the decision at final synthesis is the intended mode for SignalGuard. It is evaluated in the driver simulation below, not in this table.
* **Alpha-wealth starvation.** `LORD++` and `SAFFRON` spend error wealth along a convergent series γ<sub>t</sub> with $\sum_{t=1}^\infty \gamma_t = 1$. That suits infinite streams, but in finite agent sessions (*T* = 12–16), early null slices consume the initial wealth. By the time true signals arrive at turns 4, 7, and 11, available wealth has fallen to α<sub>t</sub> ≈ 0.0006–0.0015, and recall drops to 37.9%–39.9%.

#### 2. Driver-Level Interception for Single-Turn Code-Interpreter Loops (`GovernedSQLConnection`)

Turn-level middleware sees only what the agent sends as a tool call. An agent with a Python interpreter or a raw SQLite/DuckDB connection can instead loop over dozens of slices inside a single cell and print only the best one, so the ledger sees *M* = 1. `GovernedSQLConnection` closes this gap by intercepting execution at the database cursor and registering every query the loop issues. `GovernedDataFrameSandbox` registers each slice it is asked to test, but it does not police how the caller builds the mask: a mask derived from the target passes.

To isolate the driver from LLM variability, we ran a deterministic Monte Carlo simulation with no LLM calls. It covered 200 synthetic train/holdout splits ($N_{\text{train}} = N_{\text{holdout}} = 3{,}000$; [`scripts/benchmark_code_interpreter_bypass.py`](scripts/benchmark_code_interpreter_bypass.py)). Each split runs *K* = 80 scripted `CASE WHEN` slice queries in one Python `for`-loop: 3 planted needles, 17 sparse *N* < 40 traps, 24 marginal slices, and 36 correlated conjunctions ([`Data/code_interpreter_bypass_summary.csv`](Data/code_interpreter_bypass_summary.csv)).

![Figure 4: Single-Turn Code-Interpreter Loop Governance](notebooks/figures/fig10_code_interpreter_loop_governance.png)
*Figure 4: Driver-level code-interpreter loop governance (simulation; 200 synthetic splits, K = 80 scripted queries in one Python cell, no LLM calls). (A) Null-warehouse false-alarm rate: 78.5% with turn-level execution, 1.5% with session-locked `GovernedSQLConnection`. (B) Under correlated slice loops, session-locked governance retains 72.50% recall (F1 0.8192) at 3.68% holdout FDR, using M<sub>eff</sub> = 59.0 vs. M<sub>raw</sub> = 80.0.*

##### Table 4: Driver-Level Code-Interpreter Governance (Simulation, 200 Synthetic Splits, $K=80$ Scripted Queries)

| Governance Mode | Null FWER (%) | Holdout Empirical FDR (%) | Holdout Signal Recall (%) | Discovery F1 | Mean $M_{\text{raw}}$ | Mean $M_{\text{eff}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `turn_level_naive` ($M=1$ bypass) | 78.5% | 15.70% | 83.00% | 0.8261 | 80.0 | 59.0 |
| `raw_loop_bonferroni` (unadjusted $\alpha/80$, no $R_{\text{schema}}$) | 2.0% | 2.63% | 68.67% | 0.7994 | 80.0 | 59.0 |
| `governed_driver_online` (driver online step gate) | 6.0% | 5.42% | 82.17% | 0.8701 | 80.0 | 59.0 |
| `governed_driver_session_locked` (`get_verified_discoveries()`) | 1.5% | 3.68% | 72.50% | 0.8192 | 80.0 | 59.0 |

In this simulation, driver-level interception reduces null FWER from 78.5% to 1.5% and holds holdout FDR at 3.68%. It retains 72.50% recall, about 3.8 points more than raw loop Bonferroni (68.67%), which has a similar FDR (2.63%). The queries are scripted, so this shows that interception closes the *M* = 1 bypass. It does not measure how live agents behave.

---

## 6. Limitations

* **The ledger and its prompt were tested together.** Stage 3's A3–A4 contrast changes the system prompt as well as the ledger, because A4 was kept identical to Stage 2. A ledger attached to the strong statistician prompt was not tested.
* **Recall superiority is not supported.** Neither Stage 3 recall test rejected, and a statistician given the same statistics recovered more signals than SignalGuard. Stage 2's recall advantage over the statistician holds only for Stage 2's prompt.
* **SQL-only environment.** Agents could run SQL but not code. With a Python interpreter, an agent can compute exact *p*-values, so part of the measured benefit of supplied statistics may be specific to SQL-only agents.
* **Few prompts.** Stage 3 added one stronger statistician prompt; it recovered nothing on the smallest model.
* **One synthetic schema, four models.** The confirmatory warehouses share a single credit schema designed by the authors, who also built the tracker. The results are conditional on four models, two of them from one model family.
* **Real-data evidence is exploratory and weaker.** The real-data studies used a different gate (the library gate), did not separate the arms (Phase 2), and used scripted exploration (Phase 1). The search-breadth explanation for the difference is an uncontrolled comparison.
* **No semantic-layer interface.** Agents queried a single clean table in raw SQL; a governed semantic layer was not tested as the query interface.
* **Binary outcomes and one known stratifier.** The confirmatory gate handles only a binary outcome stratified by a single known driver (`vintage_quarter`), which was also named in every arm's prompt. Other outcome types, and unknown or mis-specified drivers, are untested. The library gate's ANOVA path handles continuous outcomes, but without stratification.
* **Heuristic error control.** Both gates use *M*<sub>eff</sub> as a plug-in, with no formal FWER or FDR guarantee, and Stage 3 shows the confirmatory gate can certify noise early in a session.
* **Hypothesis counter.** The frozen counter had the four defects described in Section 2.1. The corrected counts change *M* in 44 of 328 sessions, and the agents' live views described unfiltered subgroups for some filtered queries. Any result that depends on *M*, including the controller replays, should be read against both sets of counts.

**Next steps.** The Stage 3 pre-registration's other two modules (a search-breadth manipulation and a second schema) were not run. An exploratory replay of the 328 recorded streams through alternative gates, at no API cost, is reported in [`paper/estimator_replay_results.md`](paper/estimator_replay_results.md). Extending the gate to other outcome types and unknown drivers, and testing it in a new pre-registered live study, is future work.

---

## 7. Separate Benchmark: Automated Feature Discovery (Not Part of the Paper)

*This benchmark is not part of the paper. It is kept in the repository because it exercises the library gate outside the LLM setting.*

To check whether multiple-testing selection bias also affects non-LLM automated exploration, we benchmarked greedy feature synthesis (*K* = 15 selected from *M* = 1,000 generated candidates) with and without SignalGuard governance on all three datasets.

![Figure 5: AutoML Downstream Classifier Generalization Gap](notebooks/figures/fig6_agentune_downstream_overfitting_gap.png)
*Figure 5: Downstream classifier generalization gap. Top-15 H(Y)-normalized RIG feature selection and full-pool candidate filtering across 1,000 synthesized interaction candidates.*

### Table 5: AutoML Feature Engineering Benchmark (*M* = 1,000 Candidates → Top-15 Selected, $N_{\text{train}}=5{,}000$)

| Dataset | Selection Pipeline | Holdout Replication Rate | Real FDR (%) | Mean Train RIG | Mean Holdout RIG | Out-of-Sample Decay (%) | Downstream Holdout ROC AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lending Club** | Baseline Raw Features (119 cols) | — | — | — | — | — | 0.7010 (Gap: 0.0282) |
| **Lending Club** | Unassisted Greedy Top-15 (`RIG(X, Y)`) | 100.0% (15/15) | 0.0% | 0.0270 | 0.0233 | 22.5% | 0.7022 (Gap: 0.0272) |
| **Lending Club** | SignalGuard-Governed Top-15 | 100.0% (15/15) | 0.0% | 0.0270 | 0.0233 | 22.5% | 0.7022 (Gap: 0.0272) |
| **King County** | Unassisted Greedy Top-15 (`RIG(X, Y)`) | 100.0% (15/15) | 0.0% | 0.2114 | 0.2027 | 5.1% | 0.9100 (Gap: 0.0057) |
| **King County** | SignalGuard-Governed Top-15 | 100.0% (15/15) | 0.0% | 0.2114 | 0.2027 | 5.1% | 0.9100 (Gap: 0.0057) |
| **Bank Marketing** | Unassisted Greedy Top-15 (`RIG(X, Y)`) | 100.0% (15/15) | 0.0% | 0.0711 | 0.0748 | 1.7% | 0.7554 (Lift: +0.0464) |
| **Bank Marketing** | SignalGuard-Governed Top-15 | 100.0% (15/15) | 0.0% | 0.0711 | 0.0748 | 1.7% | 0.7554 (Lift: +0.0464) |

* **Top-K selection: no difference.** With RIG normalized by target entropy, Top-15 greedy selection at $N_{\text{train}} = 5{,}000$ picks high-support macro signals. Their RIG (0.027–0.211) is an order of magnitude above the *M* = 1,000 noise ceiling ($\tau_{\text{sig}} \approx 0.003$). Both pipelines therefore select the same features, and all achieve 100% Top-15 holdout replication.
* **Full-pool filtering: where the gate differs.** Across the 1,000 generated candidates, a minimum-cell-size rule ($\min N_k \ge 25$) removes 41–103 sparse interactions and leaves 897–959 dense candidates. SignalGuard's $\tau_{\text{sig}}$ gate rejects an additional 423–592 dense, low-RIG candidates, and admits 0 of 250 injected pure-noise controls.

---

## 8. Supplementary Materials & Phase 1 Foundation Archive

Phase 1 (216 live model evaluations across tabular data and SQLite warehouses, four models: `claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`) used **scripted** exploration transcripts with planted small-cell traps; the models chose what to report from those fixed transcripts. Models chose what to report, not what to query. The holdout audit treats very small cells as non-replicating, a criterion that overlaps with the library gate's own small-sample rule. SignalGuard's 0% FDR here is therefore partly by construction. Phase 1 demonstrates the two failure modes; it does not estimate error rates.

Prompted to apply Bonferroni, Opus overestimated its hypothesis count ($M_{\text{rep}} = 200$–$700$ vs. actual *M* = 46). Other configurations underestimated it ($M_{\text{rep}} = 3$–$9$). Business-analyst personas reported findings that failed holdout replication at rates up to 38.1%.

![Figure 6: Phase 1 Illustration of Both Failure Modes](notebooks/figures/fig_hero_dual_mechanism.png)
*Figure 6: Phase 1 illustration of both failure modes (216 scripted evaluations; exploratory). (A) Self-reported vs. actual hypothesis counts. Bonferroni prompting led Opus to overestimate its denominator (M<sub>rep</sub> = 200–700 vs. actual M = 46), while Sol, Flash-Lite, and the business-analyst persona underestimated it (M<sub>rep</sub> = 3–9). SignalGuard's ledger reports the tracked count. (B) Out-of-sample FDR on untouched holdout data (M = 30, 46). Unassisted business analysts reached up to 29% FDR. Unassisted statisticians avoided false discoveries but discarded genuine signals. SignalGuard reported no non-replicating findings, a figure that partly reflects the small-cell criterion it shares with the holdout audit, while recovering more verified signals than the unassisted statistician (74.9% vs. 54.9% recall). The confirmatory test of both failure modes is in Section 2.*

* **Detailed Phase 1 summaries:**
  * Tabular evaluations (108 runs): [`Data/real_world_eval_all_models_summary.csv`](Data/real_world_eval_all_models_summary.csv)
  * SQLite warehouse evaluations (108 runs): [`Data/sql_semantic_eval_all_models_summary.csv`](Data/sql_semantic_eval_all_models_summary.csv)
  * Rescored decoupled plain holdout: [`Data/rescored_plain_holdout_summary.csv`](Data/rescored_plain_holdout_summary.csv)
* **Supplementary figures:**
  * Figure S1 (Multi-Turn Dynamic Escalation): [`notebooks/figures/fig2_agentic_trajectory.png`](notebooks/figures/fig2_agentic_trajectory.png)
  * Figure S2 (Phase 1 Real-World Tabular Audit): [`notebooks/figures/fig4_real_world_frontier_replication.png`](notebooks/figures/fig4_real_world_frontier_replication.png)
  * Figure S3 (AutoML Holdout Decay, separate benchmark): [`notebooks/figures/fig5_agentune_holdout_decay.png`](notebooks/figures/fig5_agentune_holdout_decay.png)
  * Figure S4 (SQL Warehouse Architecture): [`notebooks/figures/fig7_sql_semantic_layer_benchmark.png`](notebooks/figures/fig7_sql_semantic_layer_benchmark.png)
  * Figure S5 (Warehouse Latency Profile): [`notebooks/figures/fig9_latency_profile.png`](notebooks/figures/fig9_latency_profile.png)

---

## 9. Reproducibility & Repository Navigation

All code, unit tests, datasets, cached transcripts, and figure scripts are in this repository. The paper source is [`paper/main.tex`](paper/main.tex).

* **Phase 3 pre-registered confirmatory studies (primary evidence):**
  * [`paper/stage2_preregistration.md`](paper/stage2_preregistration.md) and [`paper/stage3_preregistration.md`](paper/stage3_preregistration.md): pre-registration protocols (Stage 2 v1.2.0; Stage 3 Module A v1.0.0), covering hypotheses, power analyses, exclusion/retry rules, and figure mappings.
  * [`signalguard/deep_exploration_benchmark.py`](signalguard/deep_exploration_benchmark.py): synthetic warehouse generator, unredacted SQL session tracker (`UnredactedSQLSessionTracker`), live agent runner, holdout/DGP evaluator, and controller replay.
  * [`scripts/run_deep_exploration_benchmark.py`](scripts/run_deep_exploration_benchmark.py): CLI runner with cost circuit breakers and cache resume (`--stage confirmatory` and `--stage stage3`).
  * [`scripts/analyze_stage2_confirmatory.py`](scripts/analyze_stage2_confirmatory.py) and [`scripts/analyze_stage3_confirmatory.py`](scripts/analyze_stage3_confirmatory.py): frozen confirmatory analysis scripts (Stage 2 H1/H2 and sensitivity analyses S1–S4; Stage 3 R1, M1–M3, and figure generation).
  * [`Data/stage2_live_cache.jsonl`](Data/stage2_live_cache.jsonl) (120 Stage 2 transcripts, frozen commit `64c6f29`) and [`Data/stage3_live_cache.jsonl`](Data/stage3_live_cache.jsonl) (208 Stage 3 transcripts, frozen commit `ee3ff38`). Summaries are in `Data/stage2_per_session.csv`, `Data/stage2_arm_summary.csv`, `Data/stage2_controller_replay.csv`, `Data/stage3_per_session.csv`, `Data/stage3_arm_summary.csv`, and `Data/stage3_controller_replay.csv`; full reports are in [`Data/stage2_confirmatory_results.md`](Data/stage2_confirmatory_results.md) and [`Data/stage3_confirmatory_results.md`](Data/stage3_confirmatory_results.md).
  * [`scripts/generate_stage2_confirmatory_figure.py`](scripts/generate_stage2_confirmatory_figure.py): generates Figure 1 (`paper/figures/fig11_stage2_confirmatory.png`); [`scripts/analyze_stage3_confirmatory.py`](scripts/analyze_stage3_confirmatory.py) generates Figure 2 as `Data/fig_s3_1_stage3_module_a.png` (copied to `paper/figures/fig12_stage3_module_a.png`).
  * [`notes/stage2_handoff/HANDOFF.md`](notes/stage2_handoff/HANDOFF.md): Stage 2 run log, interruptions, and protocol deviations.
  * [`paper/estimator_replay_results.md`](paper/estimator_replay_results.md), [`scripts/replay_estimator_gates.py`](scripts/replay_estimator_gates.py), and [`scripts/replay_equal_safety.py`](scripts/replay_equal_safety.py): exploratory follow-on estimator replay across all 328 recorded streams (`Data/estimator_replay_summary.md`, `Data/estimator_equal_safety_summary.md`).
* **Phase 2 exploratory benchmark and live traces:**
  * [`signalguard/phase2_benchmark.py`](signalguard/phase2_benchmark.py): interactive multi-turn SQL agent runner, statistical arms (`unassisted`, `bonferroni`, `benjamini_hochberg`, `signalguard`), in-memory SQLite warehouse, and decoupled holdout evaluator.
  * [`scripts/run_phase2_stage1.py`](scripts/run_phase2_stage1.py): CLI runner for Google, Anthropic, and OpenAI models, with prompt caching and a persistent JSONL disk cache.
  * [`Data/phase2_v2_contrast_cache.jsonl`](Data/phase2_v2_contrast_cache.jsonl): trace cache for all 240 contrast-aware sessions, SQL histories, and holdout audits. Archived v1 omnibus traces are in [`Data/phase2_stage1_cache.jsonl`](Data/phase2_stage1_cache.jsonl).
  * [`Data/phase2_v2_master_summary.csv`](Data/phase2_v2_master_summary.csv), [`Data/phase2_v2_contrast_sonnet_summary.csv`](Data/phase2_v2_contrast_sonnet_summary.csv), [`Data/phase2_v2_contrast_sol_summary.csv`](Data/phase2_v2_contrast_sol_summary.csv), [`Data/phase2_v2_contrast_gemini_summary.csv`](Data/phase2_v2_contrast_gemini_summary.csv), [`Data/phase2_v2_contrast_luna_summary.csv`](Data/phase2_v2_contrast_luna_summary.csv), [`Data/phase2_v2_contrast_haiku_summary.csv`](Data/phase2_v2_contrast_haiku_summary.csv): per-model summary CSVs.
  * [`Data/phase2_v2_arm_pooled_bootstrap.csv`](Data/phase2_v2_arm_pooled_bootstrap.csv): 10,000-iteration paired cluster-bootstrap 95% CIs across 12 task-seed clusters. Model-specific CIs are in [`Data/phase2_v2_bootstrap_ci_summary.csv`](Data/phase2_v2_bootstrap_ci_summary.csv).
* **Core statistical, driver, and ledger engine:**
  * [`signalguard/threshold.py`](signalguard/threshold.py): closed-form Wilks χ²<sub>k</sub> and EVT RIG thresholds (`FeatureNoiseThreshold`), effective number of tests (`estimate_effective_tests`, and `estimate_effective_tests_from_correlation` for a correlation matrix), and the closed-form continuous ANOVA gate (`anova_rig_from_group_stats`).
  * [`signalguard/online_fdr.py`](signalguard/online_fdr.py): online FDR controllers (`LORDPlusPlusController`, `SAFFRONController`, `default_gamma_schedule`) and the paired cluster-bootstrap evaluator (`paired_cluster_bootstrap_phase2`).
  * [`signalguard/governed_driver.py`](signalguard/governed_driver.py): thread-safe driver-level interceptor (`GovernedSQLConnection`, `GovernedDataFrameSandbox`) for single-turn code-interpreter loops.
  * [`signalguard/mcp_server.py`](signalguard/mcp_server.py): stateful session ledger (`NoiseGateSessionLedger`) for discrete contingency tables and continuous SQL `GROUP BY` sufficient statistics.
* **Controlled simulation scripts:**
  * [`scripts/run_online_fdr_and_bootstrap.py`](scripts/run_online_fdr_and_bootstrap.py): streaming simulation with 500 trials per regime (1,000 pooled) comparing SignalGuard with `LORD++`, `SAFFRON`, Bonferroni, and prefix-BH (Table 3), plus the Phase 2 paired cluster bootstrap. Output: [`Data/online_fdr_comparison_summary.csv`](Data/online_fdr_comparison_summary.csv).
  * [`scripts/benchmark_code_interpreter_bypass.py`](scripts/benchmark_code_interpreter_bypass.py): 200-split Monte Carlo of single-turn code-interpreter governance (*K* = 80 queries in one Python cell; Table 4 and Figure 4). Output: [`Data/code_interpreter_bypass_summary.csv`](Data/code_interpreter_bypass_summary.csv).
* **Figure generation scripts:**
  * [`scripts/generate_stage2_confirmatory_figure.py`](scripts/generate_stage2_confirmatory_figure.py): Figure 1 (confirmatory study).
  * [`scripts/generate_fig8_phase2_matrix.py`](scripts/generate_fig8_phase2_matrix.py): Figure 3 (Phase 2 cross-model matrix).
  * [`scripts/benchmark_code_interpreter_bypass.py`](scripts/benchmark_code_interpreter_bypass.py): Figure 4 (code-interpreter loop governance).
  * [`scripts/generate_hero_figure.py`](scripts/generate_hero_figure.py): Figure 6 (Phase 1 illustration of both failure modes).
  * [`scripts/generate_notebook_06_figures.py`](scripts/generate_notebook_06_figures.py): Figure 2 and the supplementary figures.

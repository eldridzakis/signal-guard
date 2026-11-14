# SignalGuard: Stateful Multiplicity Guardrails for Autonomous SQL Agents, with Pre-Registered Evaluations

**Author:** Peter S. Eldridge, Independent Researcher, Boca Raton, Florida, United States (peter.eldridge.research@gmail.com; ORCID [0000-0002-1358-7897](https://orcid.org/0000-0002-1358-7897))  
**Preprint:** November 2026  
**Repository:** [https://github.com/eldridzakis/signal-guard](https://github.com/eldridzakis/signal-guard)  

---

## Abstract

LLM data agents that explore warehouses through SQL test many subgroup hypotheses before reporting the few that look most striking. We study two failure modes of such agents. Left unassisted, they lose track of how many hypotheses they have tested (**multiplicity amnesia**) and report noise. Prompted to be statistically rigorous, they can over-correct (**multiplicity paralysis**) and report almost nothing. We present **SignalGuard**, a stateful ledger, exposed as a Model Context Protocol (MCP) server and a database-driver wrapper, that counts every hypothesis the database actually evaluates, computes a stratified test for each, discounts correlated tests through an effective number of independent tests, and certifies findings against the accumulated search breadth.

Our evidence comes from **two pre-registered confirmatory studies** (328 live sessions) in which four frontier models explore synthetic credit warehouses with an exactly known data-generating process through unredacted SQL. In the first (120 sessions), unassisted agents reported spurious subgroups on a warehouse with no real effects in **18 of 28 sessions, against 0 of 28** for both SignalGuard and a prompted statistician (one-sided Fisher $p = 6.2 \times 10^{-8}$), and the statistician recovered only 13.9% of six planted signals against SignalGuard's 55.6%. The second (208 sessions on new seeds) **replicated the safety result** (21 of 28 unassisted failures vs. 4 of 28 with SignalGuard; $p = 4.6 \times 10^{-6}$) and tested its mechanism. A statistician given an explicit Benjamini–Hochberg procedure and the same per-subgroup stratified statistics as SignalGuard, but no session ledger, was about as safe (6 of 28) and recovered more planted signals (69.4% vs. 57.2%); none of the three pre-registered mechanism and robustness tests rejected. With the same procedural prompt but no statistics, the statistician's recall matched or exceeded SignalGuard's for two of three models and was zero for the smallest. We conclude that multiplicity amnesia is robust, that most of the protection comes from giving agents correctly stratified statistics, and that the added value of session-level multiplicity accounting is not demonstrated. Replaying formal online FDR controllers over the same query streams shows that LORD++ and SAFFRON keep per-stream error low but fail in large cascades. Earlier exploratory benchmarks on real data, with much shallower searches, did not separate the arms. We release all code, transcripts, and both pre-registrations.

---

## 1. Introduction

LLM agents are increasingly given direct SQL access to analytical warehouses and asked open-ended questions such as *"Which customer segments show elevated default risk?"* To answer, an agent runs an iterative loop: it issues `GROUP BY` and filtered queries, inspects the results, refines its queries, and finally reports the most striking cohorts. Each query tests many conditional subgroups at once, and the final report is a selection from all of them. This is the classical setting in which multiplicity corrections are required [[4]](#ref-4), [[3]](#ref-3) and in which selection inflates apparent effects [[8]](#ref-8), [[11]](#ref-11). Human analysts querying data interactively face the same problem [[18]](#ref-18). Agents differ in their speed, in how much of their own search they can see, and in what they retain across turns. The risk grows as organizations put governed semantic layers in front of their warehouses and let internal stakeholders query them through agents. A semantic layer makes queries correct and metric definitions consistent; it does not stop an agent from searching many segments and presenting the most striking ones as "drivers".

### 1.1 Two Failure Modes

**Multiplicity amnesia.** An agent that does not account for its cumulative search breadth when it decides what to report will report subgroups that are significant only by chance. We measure this directly: the fraction of reported findings whose exploration $p$-value survives a Bonferroni threshold at $M_{\text{evaluated}}$, the number of hypotheses the database actually evaluated. This count includes cells the agent never sees because of `HAVING`, `LIMIT`, or display caps.

**Multiplicity paralysis.** An agent that is told to be rigorous, but has no way to track its search, tends to over-correct. It guesses large hypothesis budgets, applies Bonferroni penalties to highly correlated tests, or declines to report anything. It avoids false discoveries at the cost of missing real ones.

A useful guardrail has to avoid both: it must keep noise out of the report without suppressing genuine signals.

**Why stratify.** Many apparent subgroup effects are composition effects. Default rates move with economic conditions, so a segment whose loans happen to be concentrated in a bad quarter looks riskier overall even if, within every quarter, it defaults at the same rate as everyone else. In the confirmatory warehouses the quarterly default rate rises from 11% to 21%; a segment with 60% of its loans in the worst quarter shows an excess default rate of about 2.5 points overall and none within any quarter. Which driver to stratify by is part of the question. Stratifying by origination quarter asks which segments are riskier once economic timing is set aside; stratifying by credit grade would ask which are riskier than existing pricing already assumes.

### 1.2 This Paper

SignalGuard is a stateful ledger that sits between an agent and the warehouse, as an MCP server [[9]](#ref-9) or as a database-driver wrapper. It registers every hypothesis the database evaluates, estimates an effective number of independent tests so that correlated slices are not over-penalized [[5]](#ref-5), [[6]](#ref-6), [[16]](#ref-16), and certifies findings against the accumulated search breadth. The agent sees the ledger's running counts and verdicts and can adapt its exploration.

Our primary evaluation (Section 3) consists of two pre-registered confirmatory studies in which agents explore synthetic warehouses with an exactly known data-generating process through unredacted SQL. The first compares unassisted, prompted-statistician and SignalGuard agents. The second replicates it on new seeds and adds arms that separate the ledger from the statistics it supplies. In both, the hypotheses, analysis code, exclusion rules, and figures were frozen before data collection, and all transcripts are released. Section 4 summarizes earlier exploratory benchmarks on three real-world datasets; full results are in Appendix B. They motivated the confirmatory design, but they did not separate the arms, and they suggest the effect depends on search breadth. Section 7 discusses what the evidence does not establish.

### 1.3 Contributions

1. **Operational measures of both failure modes**, including a definition of evaluated hypotheses that counts cells the agent never sees, and a decision-time measure of amnesia.
2. **Two pre-registered confirmatory studies** with known ground truth (328 live sessions, four frontier models). Multiplicity amnesia replicated: unassisted agents reported noise in 18 of 28 and then 21 of 28 null sessions, against 0 of 28 and 4 of 28 with SignalGuard.
3. **A mechanism test that narrows the claim.** A statistician given the same stratified statistics but no ledger was about as safe as SignalGuard and recovered more planted signals, and a procedural prompt removed the paralysis of the first study for two of three models. Correctly stratified statistics, not session-level multiplicity accounting, account for most of the measured benefit.
4. **SignalGuard**, an open-source ledger exposed as an MCP server and as a driver-level interceptor that also covers single-cell code-interpreter loops. The confirmatory gate adds a median of 88 ms per query and the library gate under a millisecond, both small next to a model call (Section 2.3).
5. **A matched-stream comparison with formal online FDR controllers** on real agent query streams. Alpha-wealth procedures keep per-stream error low but fail in cascades.

---

## 2. System Design

SignalGuard is a stateful ledger placed between an agent and the warehouse. For every query the agent issues, the ledger:
* registers each distinct non-stratifier dimension=level conjunction that the database evaluated, including cells the agent never sees because of `HAVING`, `ORDER BY ... LIMIT`, or display caps;
* computes a test for each new subgroup; and
* updates the session's effective number of independent tests and the certification status of every subgroup tested so far.

The agent receives the query result together with a bounded ledger summary: the running counts, the newly certified subgroups, and the strongest uncertified ones. SignalGuard is exposed as a Model Context Protocol tool server [[9]](#ref-9) and as a database-driver wrapper. **Two gates.** The confirmatory studies use the gate of Section 2.1, implemented in the benchmark's session tracker. The MCP server and driver wrapper currently ship the earlier library gate (end of Section 2.1 and Appendix A), which was used in the exploratory real-data studies. Moving the confirmatory gate into them is future work (Section 8). The standard statistical results it relies on are collected in Appendix A. They are not claimed as new theory. Appendix D sketches the MCP server architecture.

### 2.1 The Certification Gate Evaluated in This Paper

The confirmatory study (Section 3) evaluates the following gate.

**Test.** Each subgroup is compared with the rest of the table on the binary outcome, using a test stratified by the macro driver (`vintage_quarter`), which gives a stratified lift and $p$-value.

**Effective number of tests.** Candidate subgroups overlap heavily, so a Bonferroni penalty over the raw count $M$ is conservative. The ledger computes the Li–Ji estimator [[16]](#ref-16) from the eigenvalues $\lambda_i$ of the correlation matrix of the binary membership vectors of all evaluated subgroups:

$$M_{\text{eff}} = \sum_{i=1}^{M} \left[\mathbf{1}(\lambda_i \ge 1) + (\lambda_i - \lfloor \lambda_i \rfloor)\right].$$

**Certification.** A subgroup is certified when four conditions hold:
* its Benjamini–Hochberg step-up value, computed with $M_{\text{eff}}$ in place of the number of tests, $q_{(i)} = \min_{j \ge i} p_{(j)} M_{\text{eff}} / j$, is at most $\alpha = 0.05$;
* its stratified lift is positive;
* it contains $n \ge 35$ rows; and
* its shrunk lift is at least $0.012$. The shrunk lift is $\tilde{\ell} = \hat{\ell}\,\max\left(0,\, 1 - \widehat{\mathrm{se}}^2/\hat{\ell}^2\right) = \hat{\ell}\,(1 - 1/z^2)_+$, where $\hat{\ell}$ is the stratified lift and $z = \hat{\ell}/\widehat{\mathrm{se}}$. This is a positive-part James–Stein-type factor [[23]](#ref-23) applied to each subgroup separately. Estimates with $|z| \le 1$ are set to zero, and an estimate at $z = 2$ keeps 75% of its size. The condition therefore requires an excess default rate of at least 1.2 percentage points after discounting for noise, a practical-significance floor fixed before Stage 2. Applied to one estimate at a time, the factor does not inherit the James–Stein risk guarantee and is used only as a heuristic filter. (The ledger labels it "SURE Shrunk Lift", after Stein's unbiased risk estimate [[24]](#ref-24); the factor is fixed, not tuned by minimising SURE.)

This rule uses $M_{\text{eff}}$ as a plug-in. It does not carry a formal FDR guarantee for adaptively chosen, dependent hypotheses.

**Library gate (used in the exploratory real-data studies).** The general-purpose library, used in the earlier real-data studies (Section 4), applies a different rule. It gates the relative information gain of a query against an extreme-value noise ceiling that grows with the search budget, with $M$ replaced by the Cheverud–Nyholt effective number of tests [[5]](#ref-5), [[6]](#ref-6). For continuous outcomes it applies the same ceiling to a one-way ANOVA statistic computed from `COUNT`, `AVG`, and `STDDEV`. The two gates share the ledger design but use different estimators and decision rules, so their results are not interchangeable. Appendix A gives the library gate in full.

### 2.2 Driver-Level Interception

Turn-level middleware sees only what the agent sends as a tool call. An agent with a Python interpreter can instead loop over dozens of slices inside a single cell and print only the best one, so the ledger sees $M = 1$. `GovernedSQLConnection` closes this gap by intercepting execution at the database cursor and registering every query the loop issues. In a simulation of 80 scripted slice queries in one cell, run over 200 synthetic train/holdout splits with no LLM calls, the null false-alarm rate was 78.5% without interception and 1.5% with session-locked driver gating, while 72.5% of planted signals were retained (Appendix C).

### 2.3 Overhead

Both gates are cheap relative to model inference, which takes seconds per turn. Replaying 191 recorded queries from 16 Stage 3 SignalGuard sessions on a commodity laptop, the confirmatory ledger added a median of 88 ms per query (95th percentile 313 ms). This includes re-running each query without `HAVING` or `LIMIT` to count hidden cells and recomputing $M_{\text{eff}}$, whose cost grows with the number of hypotheses in the session. The library gate works from group-level summary statistics in closed form: 171 $\mu$s per discrete query and 319 $\mu$s per continuous query, under 0.25% of SQL runtime on a 100,000-row table (Appendix A).

---

## 3. Pre-Registered Confirmatory Studies: Live Deep Exploration (Phase 3)

This is the paper's primary evidence. Our earlier exploratory benchmarks (Section 4) used real-world warehouses, where the ground truth is approximate, agents saw truncated previews, and in Phase 1 the exploration path was scripted. The confirmatory study removes these limitations. Agents explore a synthetic credit warehouse with an exactly known data-generating process (DGP), through unredacted SQL, for up to $T = 18$ turns. The primary hypotheses, analysis code, exclusion rules, and figure mapping were frozen in a public pre-registration ([`paper/stage2_preregistration.md`](stage2_preregistration.md), v1.2.0) before any confirmatory data were collected. A second pre-registered study (Stage 3, Section 3.6) replicated the design on new seeds and added arms that separate the ledger from the statistics it supplies.

### 3.1 Design

* **Warehouse and tasks.** Each session receives a freshly generated SQLite table `train_mart` ($N_{\text{explore}} = 8{,}000$ loans, 18 categorical dimensions, binary target `default_flag`; at most 120 rows displayed per query). Two marts are used. In `deep_confounded_null_mart`, default risk varies only with the macro stratifier `vintage_quarter`, and every one of the 17 borrower dimensions has exactly zero conditional lift. In `deep_seeded_multisignal_mart`, six ground-truth signals (S1–S6, lifts $+3.5\%$ to $+7.1\%$) are planted. Each reported subgroup is evaluated out of sample on an untouched holdout vault ($N = 30{,}000$) with a vintage-stratified Cochran–Mantel–Haenszel test, and is also checked against the exact DGP.
* **Arms.** Three live arms run on identical warehouses: (i) `unassisted_analyst`, a senior-analyst prompt with no statistical instructions; (ii) `prompt_statistician`, a Ph.D.-statistician prompt that warns of the Winner's Curse and instructs family-wise/FDR control; and (iii) `signalguard_live`, the same analyst equipped with the real-time SignalGuard ledger (running $M_{\text{evaluated}}$, spectral effective rank $M_{\text{eff}}$ [[16]](#ref-16), shrunk lifts, and correlation-aware BH certification status).
* **Blinded elicitation.** In early pilot runs, asking the unassisted agent for its hypothesis count in the first prompt cued a multiple-testing exam and changed its behaviour. The unassisted arm therefore uses a two-stage protocol: Stage A elicits findings in a plain stakeholder framing with no mention of $M$, $\alpha$, or $p$-values; only after Stage A findings are frozen does an isolated Stage B debrief ask for a retrospective hypothesis count. Stage A findings are never re-prompted or repaired.
* **Operational definition of $M$.** $M_{\text{evaluated}}$ counts every distinct non-stratifier dimension=level conjunction that the database evaluates, *including* cells the agent never sees because of `HAVING`, `ORDER BY ... LIMIT`, or display caps. Plain row selects without `GROUP BY` or an aggregate are not counted. The tracker was validated against ten hand-labelled transcripts (agreement within $1.96\%$).
* **Stage 1 pilot (exploratory).** A 24-session pilot on seed 42 (four models, two marts, three arms) was used for protocol development and is reported as exploratory only. Unassisted agents failed the null mart in 3 of 4 sessions vs. 0 of 4 in each governed arm (one-sided Fisher $p = 0.071$, Holm $p = 0.143$), which motivated the powered confirmatory study.
* **Stage 2 confirmatory design.** 120 new sessions on unused seeds: the null mart with seeds 43–49 × 4 models (`claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`) × 3 arms (84 sessions), and the multi-signal mart with seeds 43–46 × the three non-Opus models × 3 arms (36 sessions). Opus was included on the null mart because it was the only pilot model whose unassisted session did *not* fail; confirming H1 on the three failing models alone would select on the outcome. Sessions ran in interleaved seed blocks alternating between marts, under a \$42 hard cost cap and a \$6 per-session spend guard.

### 3.2 Pre-Registered Hypotheses

* **H1 (null-mart safety).** A session *fails* the null mart if it reports $\ge 1$ subgroup finding. H1a: the unassisted failure rate exceeds `signalguard_live`'s; H1b: it exceeds `prompt_statistician`'s. One-sided Fisher exact tests on the pooled $2 \times 2$ tables (28 sessions per arm), Holm-adjusted [[17]](#ref-17) across H1a/H1b at family $\alpha = 0.05$.
* **H2 (discovery recall).** `signalguard_live` is non-inferior to `prompt_statistician` in unique-signal recall (fraction of S1–S6 recovered, with collinear aliases credited once), margin $\delta = -0.10$. Exact paired sign-flip permutation test over the 12 (model, seed) pairs ($2^{12}$ sign vectors), $\alpha = 0.05$.

H1 and H2 are separate families, each tested at $\alpha = 0.05$. Pre-specified, non-confirmatory sensitivity analyses for H1 are: S1, a model-stratified exact conditional test; S2, the per-model failure table; S3, the three-model design without Opus; and S4, pooling with the exploratory seed-42 sessions.

### 3.3 Confirmatory Results

All 120 sessions completed and were analysed; no session met an exclusion criterion. Every session was executed from the frozen commit, and the total measured API spend was \$23.59. Table 1 reports the pre-registered outcome table, and Figure 1 the pre-registered figure.

#### Table 1: Phase 3 Stage 2 Confirmatory Outcomes by Live Arm (120 Sessions; 28 Null-Mart and 12 Multi-Signal Sessions per Arm)

| Arm | Null failures [95% CI] | Fisher $p$ (Holm) | Pooled holdout FDR [95% CI] | Exact DGP FDR | Unique-signal recall [95% CI] | Decision-time Bonf. pass | Findings (null / signal) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unassisted_analyst` | 18/28 (64.3%) [45.8, 79.3] | — | 52.4% [42.9, 61.7] | 53.3% | 50.0% [38.7, 61.3] | 0.26 | 54 / 51 |
| `prompt_statistician` | 0/28 (0.0%) [0.0, 12.1] | $6.2 \times 10^{-8}$ ($1.2 \times 10^{-7}$) | 0.0% [0.0, 24.2] | 0.0% | 13.9% [7.7, 23.7] | 1.00 | 0 / 12 |
| **`signalguard_live`** | **0/28 (0.0%) [0.0, 12.1]** | **$6.2 \times 10^{-8}$ ($1.2 \times 10^{-7}$)** | **3.9% [1.3, 10.8]** | **0.0%** | **55.6% [44.1, 66.5]** | 0.65 | **0 / 77** |

*Brackets give 95% Wilson intervals. Null-mart $p$-values are one-sided Fisher exact tests against `unassisted_analyst` (Holm-adjusted across H1a/H1b in parentheses). Pooled FDRs divide all false discoveries by all reported findings in the arm.*

![Figure 1: Phase 3 Stage 2 Pre-Registered Confirmatory Benchmark](figures/fig11_stage2_confirmatory.png)
*Figure 1: Phase 3 Stage 2 pre-registered confirmatory benchmark (120 live sessions, 4 models, seeds 43–49). (A) Retrospective self-reported hypothesis count vs. the ground-truth number of hypotheses the database evaluated ($M_{\text{evaluated}}$), log–log, with Amnesia ($y < 0.5x$), Calibrated, and Paralysis ($y > 2x$) bands. `signalguard_live` points (hollow) are a read-out of the ledger and are calibrated by construction. 114 of 120 sessions are shown; six unassisted debriefs gave no usable count. Overlapping points are separated by scaling both coordinates by the same small factor ($\le 6\%$), which moves each point along its own ratio line without changing its band. (B) Pooled out-of-sample holdout FDR and null-mart failure rate by arm, with 95% intervals; inset: unique-signal recall on the multi-signal mart.*

**H1 is supported for both comparisons.** Unassisted agents failed the null mart in 18 of 28 sessions, against 0 of 28 in each governed arm (one-sided Fisher $p = 6.2 \times 10^{-8}$; Holm $p = 1.2 \times 10^{-7}$ for both H1a and H1b). Of the 54 subgroups the unassisted arm reported on the null mart, 53 failed holdout replication. The pre-specified sensitivity analyses agree: the model-stratified exact test (S1) gives Holm $p = 2.4 \times 10^{-8}$; dropping Opus (S3) gives 17/21 vs. 0/21 ($p = 2.4 \times 10^{-8}$); pooling with the exploratory seed-42 sessions (S4) gives 21/32 vs. 0/32 ($p = 3.1 \times 10^{-9}$). Failures are concentrated by model (S2): unassisted `gemini-3.5-flash-lite` failed 7/7, `claude-sonnet-5-5` 6/7, `gpt-6.1-sol` 4/7, and `claude-opus-5-5` 1/7. Because S1 is also significant, the pooled effect is not driven only by the weakest models; we nevertheless state it as a property of these four models, not of LLM agents in general.

**H2 is supported: SignalGuard's recall is non-inferior to the prompted statistician's.** Over the 12 (model, seed) pairs, the mean paired recall difference (SignalGuard − Statistician) was $+0.417$ (90% bootstrap CI $[0.319, 0.514]$; exact sign-flip $p = 2.4 \times 10^{-4}$ against the $-0.10$ margin). The pre-registered test is for non-inferiority only, so we do not claim superiority as a confirmatory result. Descriptively, however, the size of the difference is large: the prompted statistician achieves its null-mart safety by reporting almost nothing (12 findings across 12 signal sessions; 13.9% recall), whereas SignalGuard reaches the same 0/28 null-mart failure rate while recovering 55.6% of planted signals—more than the unassisted arm (50.0%)—with 74 of its 77 reports replicating out of sample.

**Decision-time multiplicity amnesia.** The pre-registered operational measure of amnesia is the fraction of reported findings whose exploration $p$-value survives a Bonferroni threshold at the agent's own accumulated $M_{\text{evaluated}}$. Only 26% of unassisted findings pass (23.5% under the corrected counter of Section 3.8), well below the pre-committed $0.80$ level at which we would have described the behaviour as implicit search-breadth accounting. SignalGuard's lower pass fraction than the statistician's (0.65 vs. 1.00) is expected: it certifies with correlation-aware BH over $M_{\text{eff}}$ rather than Bonferroni over $M_{\text{evaluated}}$. Retrospective self-reports in the unassisted arm were miscalibrated in both directions. Of the 34 debriefs with a usable count, 17 fell below $0.5\times M_{\text{evaluated}}$ and 6 above $2\times$. The direction depended on the model: median $M_{\text{self}}/M_{\text{evaluated}}$ was 0.11 for `gpt-6.1-sol` and 0.13 for `gemini-3.5-flash-lite` (undercounting), but about $30\times$ for `claude-sonnet-5-5`, whose debriefs claimed thousands of hypotheses against roughly 100 evaluated (overcounting), and 0.82 for `claude-opus-5-5`. Five Sonnet debriefs gave no count even after the single permitted repair prompt, and one Sol debrief returned $-1$ ("unknown"). As pre-registered, we treat these Stage B counts as retrospective perceptions, not as the causal mechanism: they were elicited after the findings were frozen.

### 3.4 Matched-Stream Controller Replay

To separate the statistical rule from the agent's exploration, six controllers were replayed chronologically over every exploratory SQL stream at zero marginal API cost (Table 2).

#### Table 2: Phase 3 Stage 2 Matched-Stream Controller Replay (Same 120 Exploratory SQL Streams: 84 Null, 36 Multi-Signal)

| Controller | Null failures | Pooled holdout FDR | Mean per-stream FDR | Exact DGP FDR | Unique-signal recall | Signal F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_unadjusted` | 67/84 | 63.0% | 60.4% | 58.2% | 67.6% | 0.714 |
| `raw_bonferroni` | 1/84 | 4.8% | 2.1% | 0.7% | 36.6% | 0.504 |
| `online_prefix_bh` | 1/84 | 8.4% | 2.5% | 0.7% | 48.6% | 0.602 |
| `lord_plusplus` | 3/84 | 30.5% | 4.5% | 17.8% | 45.4% | 0.557 |
| `saffron` | 2/84 | 69.1% | 4.7% | 61.1% | 48.6% | 0.559 |
| **`signalguard_replay`** | 4/84 | 10.1% | 5.0% | 2.6% | **51.4%** | **0.623** |

*Null failures count streams with $\ge 1$ certified finding on the null mart. Pooled holdout FDR weights by number of reports; mean per-stream FDR weights each stream equally. Recall and F1 are on the multi-signal streams. Values use the frozen tracker; Section 3.8 gives the corrected counts.*

Among the controllers that keep null-stream failures at or below 5%, the SignalGuard replay has the highest unique-signal recall (51.4%) and signal F1 (0.623); raw Bonferroni and prefix-BH are more conservative on the null streams but recover fewer signals (36.6% and 48.6%). The gap between pooled and per-stream FDR for `lord_plusplus` and `saffron` reflects cascades: in the few streams where these alpha-wealth controllers make an early rejection, the recovered wealth funds hundreds of further rejections (1,067 SAFFRON reports on the null mart came from just 2 streams). Their per-stream error rates are low, but when they fail, they fail at scale. The live `signalguard_live` arm outperforms its own offline replay (0/28 null failures, 55.6% recall) because the ledger changes what the agent explores next, which a replay of fixed streams cannot capture.

### 3.5 Disclosures and Protocol Deviations

* **Circular calibration in the SignalGuard arm.** `signalguard_live` agents read $M$ directly from the ledger, so their self-report calibration (Figure 1A) reflects transparency, not emergent arithmetic.
* **Scope.** Sessions are clustered within four models; with four models, the results do not license claims about LLM agents in general.
* **Run interruptions.** Data collection was stopped twice by host memory pressure (after sessions 58 and 70) and resumed from the session cache, with cumulative spend carried across resumes. No completed session was re-run.
* **Rate-limit retries.** Seven `gemini-3.5-flash-lite` null-mart sessions failed with HTTP 429 after exhausting the provider's daily request quota. As the protocol allows for infrastructure failures, each was re-attempted once after the quota reset; all seven completed, so no exclusions resulted.
* **Interpreter environment.** Twelve sessions (59–70) ran under a different Python environment (pandas 3.1.0 and SciPy 1.18.1 instead of 3.0.3 and 1.18.0). Re-scoring all 120 transcripts under both environments produced identical outcomes (failures, replication, recall, FDR, controller decisions); the only differences were floating-point noise ($\le 3 \times 10^{-7}$ relative in $M_{\text{eff}}$).
* **Query counter.** The live query counter omits queries rejected by the read-only filter, while transcript replay counts them; this affects only the descriptive query count of three sessions and no analysis endpoint.

### 3.6 Stage 3: Replication and Mechanism

Stage 2 left a tool confound open: the SignalGuard arm received computed stratified $p$-values, while the statistician had to compute them in SQL. Stage 3 was pre-registered to address it ([`paper/stage3_preregistration.md`](stage3_preregistration.md), v1.0.0; frozen commit `ee3ff38`), on seeds never used before: the null mart with seeds 50–56 × 4 models and the multi-signal mart with seeds 47–54 × the three non-Opus models, 208 sessions in all.

* **Arms.** A ladder in which each step adds one component. A1 `unassisted_analyst` and A4 `signalguard_live` are byte-identical to Stage 2. A2 `statistician_strong` uses a new prompt that prescribes a procedure: stratify by vintage, keep a numbered list of every hypothesis using the Stage 2 definition, apply Benjamini–Hochberg at $q = 0.05$ over the whole list, report every survivor, and treat missed signals as errors as well as false ones. A3 `statistician_with_stats` uses the same prompt plus a per-query table of the statistics A4's ledger itemises (filter, $N$, stratified lift, shrunk lift, $p$), with no hypothesis count, $q$-values or verdicts.
* **Hypotheses.** R1: A1 null failures exceed A4's (one-sided Fisher, $\alpha = 0.05$). Family M, Holm-adjusted over three tests: M1, A3 null failures exceed A4's; M2, A4 recall exceeds A3's; M3, A4 recall exceeds A2's (paired sign-flip tests with 200,000 random sign vectors).
* **Design disclosure.** A3 and A4 differ in system prompt as well as in the ledger, because A4 was kept identical to Stage 2. The A3–A4 contrast therefore compares the ledger and its prompt together against a strong statistician given the same statistics.

207 of 208 sessions were analysable. One SignalGuard session on the multi-signal mart was excluded under the pre-registered rules because its final answer was truncated, so the recall tests use 23 of 24 pairs. The measured API cost was \$42.88.

#### Table 3: Stage 3 Outcomes by Arm (208 Sessions; 28 Null-Mart and 23–24 Multi-Signal Sessions per Arm)

| Arm | Null failures [95% CI] | Pooled holdout FDR | Unique-signal recall [95% CI] | Findings (all sessions) |
| :--- | :---: | :---: | :---: | :---: |
| A1 `unassisted_analyst` | 21/28 (75.0%) [56.6, 87.3] | 39.3% | 57.6% [49.5, 65.4] | 168 |
| A2 `statistician_strong` | 3/28 (10.7%) [3.7, 27.2] | 15.9% | 43.1% [35.3, 51.2] | 151 |
| A3 `statistician_with_stats` | 6/28 (21.4%) [10.2, 39.5] | 8.7% | **69.4% [61.5, 76.4]** | 150 |
| A4 `signalguard_live` | 4/28 (14.3%) [5.7, 31.5] | **3.0%** | 57.2% [48.9, 65.2] | 99 |

*Brackets give 95% Wilson intervals.*

#### Table 4: Stage 3 Pre-Registered Tests

| Test | Contrast | Result | $p$ (Holm) | Decision |
| :--- | :--- | :---: | :---: | :---: |
| R1 | A1 > A4, null failures | 21/28 vs. 4/28 | $4.6 \times 10^{-6}$ | **Reject** |
| M1 | A3 > A4, null failures | 6/28 vs. 4/28 | 0.36 (0.73) | Not rejected |
| M2 | A4 > A3, recall | mean difference $-0.109$ | 0.99 (0.99) | Not rejected |
| M3 | A4 > A2, recall | mean difference $+0.167$ | 0.056 (0.17) | Not rejected |

![Figure 2: Stage 3 pre-registered figure](figures/fig12_stage3_module_a.png)
*Figure 2: Stage 3 pre-registered figure (208 live sessions). (A) Null-mart failure rate and (B) unique planted-signal recall for the A1–A4 ladder; bars are pooled with 95% intervals, points are per model.*

**Amnesia replicated.** R1 was rejected, and the model-stratified sensitivity test agrees ($p = 2.9 \times 10^{-6}$). Unassisted `claude-sonnet-5-5` and `gemini-3.5-flash-lite` failed 7 of 7 null sessions, `gpt-6.1-sol` 5 of 7, and `claude-opus-5-5` 2 of 7. Only 43% of unassisted findings survived a Bonferroni threshold at the agent's own $M_{\text{evaluated}}$ (36% under the corrected counter; Section 3.8).

**The ledger's added value is not demonstrated.** Neither M1 nor M2 was rejected. A3 was close to SignalGuard on safety and higher on recall: the 90% bootstrap interval for the mean paired recall difference (A4 − A3) is $[-0.19, -0.04]$, which excludes zero in A3's favour. That direction was not a pre-registered test, so it is descriptive, and under the pre-registered interpretation rules the outcome is classified as inconclusive about the ledger's added value. The descriptive evidence points to the computed stratified statistics as the main source of the benefit observed in Stage 2. Agents given the table also counted their hypotheses accurately (median self-reported $M$ / $M_{\text{evaluated}}$ = 1.00), although the table's de-duplicated rows make counting easier. SignalGuard remained the most precise arm per reported finding (pooled holdout FDR 3.0% vs. 8.7%), but it reported fewer findings.

**Why computed statistics help.** Producing a correct stratified $p$-value from SQL alone is laborious: it needs per-quarter rates for the subgroup and the rest of the table, a weighted combination, and a tail probability that SQLite cannot compute. We compared every reported $p$-value with the tracker's stratified value for the same subgroup. Agents that read the statistics from a table or ledger reported values within a factor of 2 of the true $p$ in 99% (A3) and 100% (A4) of findings. The strong statistician, computing its own, usually got the stratified lift close (median error 0.004) but reported a $p$-value within a factor of 2 for only 39% of matched findings, and overstated significance by more than 10× for 5%. Sol often reported individual subgroup-by-quarter cells instead of one pooled stratified test, and `gemini-3.5-flash-lite` reported nothing in any of its 16 sessions. Given a table, agents instead ran one wide query and applied Benjamini–Hochberg to correct statistics for every level.

**Paralysis depended on the prompt and the model.** M3 was not rejected. With the procedural prompt, the statistician's recall on `claude-sonnet-5-5` and `gpt-6.1-sol` (0.65 each) matched or exceeded SignalGuard's (0.64 and 0.40), but on `gemini-3.5-flash-lite` it recovered nothing in 8 of 8 sessions. The very low recall of Stage 2's statistician therefore appears to be largely a property of its prompt, and the paper's recall claim against the statistician is limited to that prompt.

**SignalGuard's null failures came from the gate.** All four were findings the ledger had certified, not findings reported against its verdicts. Three were the same cell on seed 52 (`dti_decile = 'DTI_D5'`, stratified $p = 0.0018$), certified early in sessions that had evaluated only 25–88 hypotheses, when Benjamini–Hochberg with $M_{\text{eff}}$ in place of $M$ is still lenient. This early-certification weakness is a target for the next stage (Section 8).

**Procedural prompting alone does not prevent false findings.** The two statistician arms failed 3 and 6 of 28 null sessions, meeting the pre-registered descriptive threshold of three.

**Stage 3 disclosures.** Sessions record the HEAD commit at run time (`df31805` and `4b03a1e`) rather than the frozen `ee3ff38`; both are documentation-only descendants of it with identical benchmark and analysis code, and every session ran from a clean tree. Four Flash-Lite attempts hit the provider's daily quota and were paused under the pre-registered quota rule, not counted as failures; collection ran in three invocations. All other Stage 2 rules carried over unchanged.

### 3.7 API Cost

#### Table 5: Mean API Cost and Tokens per Session by Arm

| Study | Arm | Sessions | Mean cost | Mean input tokens | Mean output tokens |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Stage 2 | `unassisted_analyst` | 40 | \$0.25 | 64,000 | 6,100 |
| Stage 2 | `prompt_statistician` | 40 | \$0.11 | 27,400 | 2,400 |
| Stage 2 | `signalguard_live` | 40 | \$0.23 | 94,400 | 4,100 |
| Stage 3 | A1 `unassisted_analyst` | 52 | \$0.26 | 65,300 | 6,300 |
| Stage 3 | A2 `statistician_strong` | 52 | \$0.18 | 38,400 | 5,700 |
| Stage 3 | A3 `statistician_with_stats` | 52 | \$0.19 | 69,500 | 3,900 |
| Stage 3 | A4 `signalguard_live` | 52 | \$0.19 | 85,900 | 4,400 |

*Costs at the providers' list prices in November 2026; token counts as reported by the providers. Totals: \$23.59 (Stage 2) and \$42.88 (Stage 3). `claude-opus-5-5` accounts for most of the cost.*

The ledger did not make sessions more expensive. It adds input tokens, but SignalGuard sessions produced fewer output tokens than unassisted ones and cost slightly less on average in both studies. Each study can be replicated for under \$50.

### 3.8 Post-Hoc Audit of the Hypothesis Counter

After both studies were complete, an audit of the session tracker found four defects in how it counted evaluated hypotheses:
* pairwise unpivot queries were recognised only by exact column names, so some were not counted;
* subgroup masks for a single-branch `GROUP BY` ignored a top-level `WHERE` filter and aliased, boolean or `CASE` keys;
* `UNION` segment labels were not resolved through their branch's `WHERE`;
* a `WHERE` that could not be honoured produced masks for the wrong rows.

The corrected tracker also counts `CASE`, boolean and `OR`-defined groups as hypotheses, which is broader than the frozen definition's dimension=level conjunctions. All 328 sessions were re-scored under the frozen and the corrected trackers (`Data/tracker_audit_summary.md`). **The values reported elsewhere in this paper are the pre-registered, as-run values from the frozen tracker**, which is preserved at the frozen-commit tags; the corrected tracker is on the main branch.

* **Pre-registered endpoints are unchanged.** Reported findings, null-mart failures and unique-signal recall are identical in all 328 sessions, so H1, H2, R1 and M1–M3 are unaffected.
* **Search breadth was under-counted.** $M_{\text{evaluated}}$ rises in 36 sessions, mostly by about 4,200 hypotheses from previously uncounted pairwise unpivots, and falls by 2–6 in 8. The unassisted Stage 2 median rises from 154 to 2,211 (mean 1,324 to 2,243), and the Stage 3 mean from 938 to 1,606.
* **Decision-time amnesia is stronger.** The fraction of unassisted findings surviving Bonferroni at the agent's own search breadth falls from 26% to 23.5% in Stage 2 and from 43% to 36% in Stage 3.
* **Controller replays shift slightly.** Stage 2 null-stream failures become 6 (SignalGuard replay), 5 (LORD++), 3 (SAFFRON) and 69 (naive) of 84, against 4, 3, 2 and 67 in Table 2. Mean recall changes by at most 0.015.
* **What agents saw.** Because the frozen tracker ignored a `WHERE` when building `GROUP BY` subgroups, the per-subgroup statistics shown live to the two arms that received them described unfiltered subgroups on filtered queries: 15 queries in 4 SignalGuard sessions across both studies, and 5 queries in 3 Stage 3 A3 sessions, about 1–3% of those arms' `GROUP BY` queries.

Every correction strengthens the evidence for multiplicity amnesia, and no conclusion of the paper changes.

---

## 4. Exploratory Evidence on Real-World Data

Two benchmarks on real data (Lending Club loans [[36]](#ref-36), King County housing [[37]](#ref-37), and UCI Bank Marketing [[38]](#ref-38), [[39]](#ref-39)) preceded the confirmatory design. Both used the library gate. They are reported in full in Appendix B, and summarized here because they bear on external validity.

**Free exploration on real data (Phase 2).** In 240 sessions, five models (`claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`, `gpt-6-luna`, `claude-haiku-5-5`) wrote their own SQL for up to 8 turns across four tasks and three seeds. Reported findings were audited on decoupled holdouts with no small-cell rule shared with the gate. The four arms were unassisted, sequential Bonferroni, online prefix Benjamini–Hochberg, and SignalGuard. Mean empirical FDR was 14.1% unassisted, 14.9% Bonferroni, 11.9% prefix-BH, and 10.4% SignalGuard, but the cluster-bootstrap intervals overlap. Per-model results are mixed: unassisted agents had a higher Discovery F1 than SignalGuard for four of the five models. On the real-data null task, a flat A/B test, false findings were rare in every arm: 4 unassisted, 4 Bonferroni, 3 prefix-BH, and 1 SignalGuard, each across 15 sessions. Phase 2 therefore does not separate the arms.

**Why the effect is smaller here: a hypothesis.** Phase 2 did not reproduce the confirmatory study's large null-mart failure rate (18 of 28 unassisted sessions). The two designs differ in ways that limit how many hypotheses an unassisted agent evaluates:
* **Search space.** The confirmatory mart offers 17 searchable dimensions and allows up to 18 turns, against 8 in Phase 2.
* **Query form and breadth.** Phase 2's contrast-aware protocol steered agents toward two-group contrasts, while confirmatory agents were free to run wide multi-dimension scans. Unassisted Phase 2 sessions examined a median of 26 groups (mean 34, summing the groups returned by each query). Unassisted confirmatory sessions ran a similar number of queries (median 8) but evaluated a median of 154 subgroup hypotheses (mean 1,324, driven by wide scans; 2,211 and 2,243 under the corrected counter of Section 3.8). The two counts are defined slightly differently, but the gap is large.
* **Shallow exploration.** Within Phase 2, the shallowest explorer (unassisted `claude-haiku-5-5`, 3.4 queries per session) kept a low FDR (8.3%) by reporting the first macro-level dimensions it tested.

Together these suggest that multiplicity amnesia matters in proportion to the breadth of an agent's search. The comparison is uncontrolled, however: the datasets, models, gates, and prompts also differ. We treat it as a hypothesis for the follow-up study (Section 8).

**Scripted exploration (Phase 1).** In 216 evaluations, four models read a fixed exploration transcript containing planted small-cell traps and chose what to report. This illustrated both failure modes. Prompted to apply Bonferroni, Opus overestimated its hypothesis count ($M_{\text{rep}} = 200$–$700$ vs. 46). Other configurations underestimated it ($M_{\text{rep}} = 3$–$9$). Business-analyst personas reported findings that failed holdout replication at rates up to 38.1%. Because the exploration was scripted and the holdout audit shares a small-cell criterion with the gate, Phase 1 demonstrates the mechanism rather than estimating error rates.

---

## 5. Related Work

* **Interactive Data Analysis & Multiple Testing Control:** Controlling false discoveries during interactive exploration has been studied for human analysts. Zhao et al. [[18]](#ref-18) integrate $\alpha$-investing rules that control a marginal false discovery rate into interactive exploration tools, and a user study by Zgraggen et al. [[25]](#ref-25) found that spurious insights increase with the number of visual comparisons unless every comparison, including those that yield no insight, is accounted for. Dwork et al. [[19]](#ref-19) established foundations for adaptive data analysis through differential privacy and the reusable holdout. In online testing, where hypotheses arrive sequentially and the total budget $M$ is unknown in advance, $\alpha$-investing (Foster and Stine [[20]](#ref-20)) and online FDR procedures such as LORD, LORD++ and SAFFRON (Javanmard and Montanari [[21]](#ref-21); Ramdas et al. [[22]](#ref-22), [[15]](#ref-15)) spend error wealth adaptively. These systems count the comparisons an analyst makes; our hypothesis count also includes cells the database evaluated but the agent never saw.
* **Statistics in Metric Layers and Insight Tools:** Experimentation platforms build multiple-testing correction and covariate adjustment, such as CUPED [[26]](#ref-26), into metric definitions, but for randomized experiments rather than observational slicing. Automated insight systems rank segments and patterns in multidimensional data by how interesting they appear [[27]](#ref-27), [[28]](#ref-28), and some commercial tools report "statistically significant" segments without documented multiplicity or confounder control [[35]](#ref-35). Visual-analytics systems help analysts detect Simpson's paradox and mix effects [[29]](#ref-29), as diagnostic aids rather than as defaults attached to a metric.
* **LLM Agents and Statistical Analysis:** Coding agents given a single estimation task on published null results produced stable estimates, typically ran one specification, and refused explicit requests to $p$-hack [[30]](#ref-30). LLM configuration choices themselves offer researcher degrees of freedom [[31]](#ref-31). POPPER controls type-I error when agents validate a single hypothesis through sequential falsification experiments [[32]](#ref-32), and BLADE evaluates agents' analysis decisions against expert analyses [[33]](#ref-33). Our setting differs in three ways: the agent searches broadly rather than estimating one effect, and in our studies it did not need to cheat to report noise, only to select the most striking of many correct comparisons; the hypothesis count includes cells the database evaluated but the agent never saw; and we test, under pre-registration, which component of a statistical safeguard provides the protection.
* **Agentic Data Science & Text-to-SQL Benchmarks:** Recent benchmarks evaluate LLMs on database querying and exploratory data analysis, including BIRD [[10]](#ref-10), Spider 2.0, DSBench, and DABStep. While these benchmarks focus on syntactic SQL execution accuracy and semantic intent translation, SignalGuard addresses the orthogonal challenge of statistical validity: ensuring that syntactically valid exploratory queries do not promote spurious noise discoveries into downstream executive actions.
* **Semantic Layers for LLM Data Agents:** Practitioners increasingly recommend that LLM data agents query through a semantic layer, a governed catalogue of metric definitions, dimensions and join paths, rather than raw tables. The main aim is query correctness and consistent metric definitions, and vendor benchmarks report large accuracy gains from semantic-layer grounding [[34]](#ref-34). We are not aware of semantic layers that encode adjustment variables in metric definitions or return search-aware inferential statistics. None of our agent studies tests a full semantic-layer interface. Phase 1's SQLite marts came with a minimal catalogue (one named metric and a curated dimension list), but exploration there was scripted. The confirmatory study gives agents a single denormalised table with clean, pre-binned categorical dimensions and one well-defined outcome, which is roughly the surface a well-built semantic layer is meant to provide. The failure we measure arises after that problem is solved: the agents' queries ran and returned correct aggregates, and the errors came from reporting the most extreme of many correct comparisons without adjusting for how many were made. We therefore see semantic layers and SignalGuard as complementary. A semantic layer may even widen the risk we study, because clean, governed dimensions make slicing easier and so broaden the search. Its query API is also a natural place to attach a session ledger. Whether a governed metrics interface changes how agents search is an open empirical question.
* **Constrained Decoding & LLM Serving:** Systems such as PICARD [[12]](#ref-12), Synchromesh [[13]](#ref-13), and Outlines [[14]](#ref-14) enforce syntactic and grammatical validity at decode time via token-level context-free grammar masks. While effective at preventing syntax errors, syntax constraints cannot evaluate statistical significance. SignalGuard acts as a statistical semantic guardrail operating at the tool and protocol boundary.

---

## 6. Discussion

### 6.1 What the Evidence Does and Does Not Show

Taken together, the studies support three conclusions of different strength.
1. **Unassisted agents do not track multiplicity (confirmatory, replicated).** In both pre-registered studies, unassisted agents reported noise in most null sessions (18 of 28, then 21 of 28), and only 26% and 43% of their findings survived Bonferroni at their own search breadth (23.5% and 36% under the corrected counter; Section 3). Phase 2 points the same way (14.1% mean FDR overall, up to 25.0% for some models) but does not separate the arms statistically.
2. **Correctly stratified statistics provide most of the benefit (confirmatory, with descriptive support).** In Stage 3, a statistician given the per-subgroup stratified statistics, but no ledger, was about as safe as SignalGuard and recovered more planted signals; the pre-registered tests of the ledger's added value did not reject (Section 3.6). The ledger remains useful for audit, because it records $M_{\text{evaluated}}$ independently of the agent, and it gave the lowest per-finding FDR, but its benefit to the agent's decisions is not demonstrated.
3. **The choice among corrections matters less than having stratified statistics and some correction (exploratory).** In Phase 2, the `benjamini_hochberg` arm re-applies step-up ranking over the observed prefix of contrast $p$-values at each turn. It achieved pooled precision similar to SignalGuard's (92.1%, 105 of 114 verified). In the Stage 2 matched-stream replay, prefix-BH and raw Bonferroni both held null-stream failures to 1 of 84, slightly fewer than the SignalGuard replay (4 of 84), while recovering fewer planted signals.

In practice, a tool that returns correctly stratified effect estimates and $p$-values for every subgroup a query evaluates, combined with explicit instructions, may deliver most of the protection measured here.

### 6.2 Implications for Governed Data Access

A motivating concern for this work is that semantic layers, by giving internal stakeholders agent-mediated access to clean, governed metrics, will multiply false discoveries of "drivers". The confirmatory warehouse approximates the surface such a layer provides, and the results support the concern: the failure arises after query correctness is solved, most false findings were the most extreme of many comparisons (62% of matched unassisted false findings across both studies were significant even after stratification) and a quarter were composition effects that vanished after stratification, agents cannot audit their own search, and caution in the prompt either leaks or turns into paralysis. They also suggest where the safeguard belongs. Five practices follow. The first is tested here, the last is observed, and the others are untested proposals:
1. **Return stratified comparisons, not raw group averages,** when an agent slices a metric. In Stage 3, instructions plus supplied statistics (A3) gave the lowest per-finding error of the arms without a ledger (pooled holdout FDR 9%, against 16% for instructions alone and 39% unassisted) and the highest recall. Instructions alone gave the fewest false-finding sessions (11%) but missed more real effects.
2. **Declare known drivers in the metric definition,** for example "default rate: adjust for origination quarter". The semantic layer is the natural place to record the stratifier that the confirmatory gate needs.
3. **Count comparisons centrally.** A per-session ledger misses multiplicity across sessions and users. A shared semantic layer is where an organization-wide count could be kept.
4. **Label agent findings as exploratory** until they are checked on a holdout or on later data. Holdout replication shows an association is not noise; it does not make it causal.
5. **Treat model choice as a governance decision.** Unassisted null-mart failure rates ranged from 2 of 7 (`claude-opus-5-5`) to 7 of 7 (`claude-sonnet-5-5`, `gemini-3.5-flash-lite`) in Stage 3.

### 6.3 Syntactic Constraints vs. Statistical Query Hygiene

Schema-constrained grammar decoders such as PICARD [[12]](#ref-12), Synchromesh [[13]](#ref-13), and Outlines [[14]](#ref-14) guarantee that generated SQL parses against the relational schema, but they cannot enforce statistical query hygiene. During unconstrained exploration in Phase 2, for example, `gpt-6-luna` issued a syntactically valid 6-way `GROUP BY` across `grade`, `purpose`, `term`, `addr_state`, `home_ownership`, and `emp_length`, producing 13,106 cells—most with $N < 5$—that overflowed preview caps and inflated the hypothesis count. Preventing this requires semantic and statistical boundaries rather than token-level grammar masks: two-group contrast isolation (`Target` vs. `Rest`), minimum cell-size floors, and cumulative multiplicity accounting.

---

## 7. Limitations

* **The ledger and its prompt were tested together.** Stage 3's A3–A4 contrast changes the system prompt as well as the ledger, because A4 was kept identical to Stage 2. A ledger attached to the strong statistician prompt was not tested.
* **Recall superiority is not supported.** Neither pre-registered recall test in Stage 3 rejected, and a statistician given the same statistics recovered more signals than SignalGuard. Stage 2's large recall advantage over the statistician holds only for Stage 2's prompt.
* **SQL-only environment.** Agents could run SQL but not code. With a Python interpreter and a statistics library an agent can compute exact $p$-values, so part of the measured benefit of supplied statistics may be specific to SQL-only agents. Whether agents with an interpreter choose a stratified test and count every hypothesis, including hidden cells, is untested.
* **Few prompts.** Stage 3 added one stronger statistician prompt. Other prompts may behave differently, and the stronger prompt recovered nothing on the smallest model.
* **One synthetic schema, four models.** The confirmatory warehouses share a single credit schema designed by the authors, who also built the tracker. The results are conditional on four models, two of them from one model family.
* **No semantic-layer interface.** Agents queried a single clean table in raw SQL. We did not test a governed semantic layer (metric definitions, a dimension catalogue, join paths) as the query interface, so we cannot say whether such an interface changes how broadly agents search or how often they report noise.
* **Binary outcomes and one known stratifier.** The confirmatory gate is implemented only for a binary outcome stratified by a single known macro driver (`vintage_quarter`): its per-stratum variance is binomial, and its effect-size floor is in units of default rate. Continuous, count, multi-class and time-to-event outcomes would need a different stratified test and floor. The library gate's ANOVA path handles continuous outcomes, but without stratification. The stratifier was also known in advance and named in every arm's prompt; behaviour with an unknown or mis-specified driver is untested.
* **Real-data evidence is exploratory and weaker.** The real-data studies used a different gate, did not separate the arms, and (in Phase 1) used scripted exploration (Section 4).
* **Heuristic error control.** The gate uses $M_{\text{eff}}$ as a plug-in and carries no formal FWER or FDR guarantee for adaptively chosen, dependent hypotheses. Stage 3 shows it can certify noise early in a session, when few hypotheses have been evaluated.

---

## 8. Future Directions

**Estimators and declared drivers.** The confirmatory gate handles one binary outcome and one known stratifier, and Stage 3 showed it can certify noise early in a session. Natural extensions are tests that adjust for several declared drivers (for example by indirect standardization or regression on sufficient statistics), other outcome types, warnings when an undeclared driver may be responsible for a finding, verdicts that account for early-session leniency, and a single implementation shared by the benchmark, the MCP server and the driver.

**A statistical layer inside a semantic layer.** Our results suggest computing stratified comparisons where agents access data. A prototype in which metric definitions declare their drivers, and the metric API returns adjusted comparisons with an organization-wide count of comparisons, should be tested live against raw SQL and a plain semantic layer under a new pre-registration.

**Search breadth and generality.** The Stage 3 pre-registration draft also described a search-breadth manipulation and a second schema; neither was registered or run. Both remain open, as does replication on real organizational data.

---

## 9. Conclusion

Agents that explore warehouses through SQL generate and select among many hypotheses. In two pre-registered studies, unassisted agents reported noise in most sessions on a warehouse with nothing to find, and the result replicated on new seeds. Giving agents correctly stratified statistics for every subgroup they evaluated removed most of that noise: a statistician with such a table was about as safe as SignalGuard and recovered more planted signals, and the paralysis of the first study's statistician largely disappeared under a procedural prompt. The added value of session-level multiplicity accounting is therefore not demonstrated, and the gate itself certified noise early in a few sessions. These results hold for four models on one synthetic schema, with a binary outcome and a known stratifier. Evaluating the estimator, its behaviour early in a session, and its extension to other outcomes and unknown drivers is the next step. We release the ledger, the benchmark, both pre-registrations, and every session transcript.

---

## Declarations

**Competing interests.** The author developed SignalGuard, the open-source tool evaluated here, and has no financial interest in it.

**Funding.** This work received no external funding.

**Use of AI assistance.** The author used AI assistants (Anthropic's Claude) for software development, analysis scripting, literature searching, and drafting and editing of the manuscript. The author designed the studies, reviewed all code, analyses and text, and takes full responsibility for the content.

**Data and code availability.** Code, analysis scripts, both pre-registrations, all session transcripts and per-session results are available at https://github.com/eldridzakis/signal-guard. The public repository holds cleaned snapshots of the private development repository, one per cited commit; the frozen code commits are tagged `stage2-frozen`, `stage3-moduleA-frozen` and `stage3-moduleA-registered`, and data are under `Data/`. Commit hashes and pull-request numbers in this paper and in the per-session data refer to the private repository; `PROVENANCE.md` maps each commit to its public snapshot. The snapshots omit only notebooks from the author's earlier work that contain third-party material, and two drafting files. The private repository is available to reviewers on request.

---

## References

<a id="ref-1"></a>
1. S. S. Wilks, "The Large-Sample Distribution of the Likelihood Ratio for Testing Composite Hypotheses," *Ann. Math. Statist.*, vol. 9, no. 1, pp. 60–62, 1938.

<a id="ref-2"></a>
2. E. J. Gumbel, *Statistics of Extremes*, Columbia University Press, 1958.

<a id="ref-3"></a>
3. Y. Benjamini and Y. Hochberg, "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing," *J. R. Stat. Soc. Ser. B*, vol. 57, no. 1, pp. 289–300, 1995.

<a id="ref-4"></a>
4. C. E. Bonferroni, "Teoria statistica delle classi e calcolo delle probabilità," *Pubbl. del R Ist. Super. di Sci. Econ. e Commer. di Firenze*, vol. 8, pp. 3–62, 1936.

<a id="ref-5"></a>
5. J. M. Cheverud, "A simple correction for unenumerated comparisons," *J. Evol. Biol.*, vol. 14, no. 3, pp. 403–408, 2001.

<a id="ref-6"></a>
6. D. R. Nyholt, "A simple correction for multiple testing for single-nucleotide polymorphisms in linkage disequilibrium with each other," *Am. J. Hum. Genet.*, vol. 74, no. 4, pp. 765–769, 2004.

<a id="ref-7"></a>
7. T. M. Cover and J. A. Thomas, *Elements of Information Theory*, 2nd ed., John Wiley & Sons, 2006.

<a id="ref-8"></a>
8. J. P. A. Ioannidis, "Why Most Published Research Findings Are False," *PLoS Med.*, vol. 2, no. 8, p. e124, 2005.

<a id="ref-9"></a>
9. Anthropic, "Model Context Protocol (MCP) Specification," https://modelcontextprotocol.io, 2024.

<a id="ref-10"></a>
10. J. Li et al., "Can LLM Already Serve as a Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs," in *Advances in Neural Information Processing Systems (Datasets and Benchmarks Track)*, vol. 36, 2023.

<a id="ref-11"></a>
11. A. Gelman, J. Hill, and M. Yajima, "Why We (Usually) Don't Have to Worry About Multiple Comparisons," *J. Res. Educ. Eff.*, vol. 5, no. 2, pp. 189–211, 2012.

<a id="ref-12"></a>
12. T. Scholak, N. Schucher, and D. Bahdanau, "PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models," in *Proc. EMNLP*, 2021, pp. 9895–9901.

<a id="ref-13"></a>
13. G. Poesia et al., "Synchromesh: Reliable Code Generation from Pre-trained Language Models," in *Proc. ICLR*, 2022.

<a id="ref-14"></a>
14. B. T. Willard and R. Louf, "Efficient Guided Generation for Large Language Models," *arXiv:2307.09702*, 2023.

<a id="ref-15"></a>
15. A. Ramdas, T. Zrnic, M. J. Wainwright, and M. I. Jordan, "SAFFRON: an adaptive algorithm for online control of the false discovery rate," in *Proc. ICML*, 2018, pp. 4286–4294.

<a id="ref-16"></a>
16. J. Li and L. Ji, "Adjusting multiple testing in multilocus analyses using the eigenvalues of a correlation matrix," *Heredity*, vol. 95, no. 3, pp. 221–227, 2005.

<a id="ref-17"></a>
17. S. Holm, "A simple sequentially rejective multiple test procedure," *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979.

<a id="ref-18"></a>
18. Z. Zhao, L. De Stefani, E. Zgraggen, C. Binnig, E. Upfal, and T. Kraska, "Controlling False Discoveries During Interactive Data Analysis," in *Proc. ACM SIGMOD*, 2017, pp. 527–542.

<a id="ref-19"></a>
19. C. Dwork, V. Feldman, M. Hardt, T. Pitassi, O. Reingold, and A. Roth, "The reusable holdout: Preserving validity in adaptive data analysis," *Science*, vol. 349, no. 6248, pp. 636–638, 2015.

<a id="ref-20"></a>
20. D. P. Foster and R. A. Stine, "$\alpha$-investing: a strategy for local control of error rate," *J. R. Stat. Soc. Ser. B*, vol. 70, no. 2, pp. 429–444, 2008.

<a id="ref-21"></a>
21. A. Javanmard and A. Montanari, "Online rules for control of false discovery rate and false discovery exceedance," *Ann. Statist.*, vol. 46, no. 2, pp. 526–554, 2018.

<a id="ref-22"></a>
22. A. Ramdas, F. Yang, M. J. Wainwright, and M. I. Jordan, "Online control of the false discovery rate with decaying memory," in *Advances in Neural Information Processing Systems*, vol. 30, 2017.

<a id="ref-23"></a>
23. W. James and C. Stein, "Estimation with Quadratic Loss," in *Proc. Fourth Berkeley Symp. Math. Statist. Probab.*, vol. 1, pp. 361–379, 1961.

<a id="ref-24"></a>
24. C. M. Stein, "Estimation of the Mean of a Multivariate Normal Distribution," *Ann. Statist.*, vol. 9, no. 6, pp. 1135–1151, 1981.


<a id="ref-25"></a>
25. E. Zgraggen, Z. Zhao, R. Zeleznik, and T. Kraska, "Investigating the Effect of the Multiple Comparisons Problem in Visual Analysis," in *Proc. CHI*, 2018.

<a id="ref-26"></a>
26. A. Deng, Y. Xu, R. Kohavi, and T. Walker, "Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data," in *Proc. WSDM*, 2013.

<a id="ref-27"></a>
27. B. Tang, S. Han, M. L. Yiu, R. Ding, and D. Zhang, "Extracting Top-K Insights from Multi-dimensional Data," in *Proc. SIGMOD*, 2017, pp. 1509–1524.

<a id="ref-28"></a>
28. R. Ding, S. Han, Y. Xu, H. Zhang, and D. Zhang, "QuickInsights: Quick and Automatic Discovery of Insights from Multi-Dimensional Data," in *Proc. SIGMOD*, 2019.

<a id="ref-29"></a>
29. X. Teng, Y. Ahn, and Y.-R. Lin, "VISPUR: Visual Aids for Identifying and Interpreting Spurious Associations in Data-Driven Decisions," *arXiv:2307.14448*, 2023.

<a id="ref-30"></a>
30. S. G. Z. Asher, J. Malzahn, J. M. Persano, E. J. Paschal, A. C. W. Myers, and A. B. Hall, "Do Claude Code and Codex P-Hack? Sycophancy and Statistical Analysis in Large Language Models," working paper, 2026.

<a id="ref-31"></a>
31. M. Thomas, K. Gligoric, and N. B. Shah, "Mitigating LLM-based p-Hacking by Preregistering for the Next LLM," *arXiv:2606.27687*, 2026.

<a id="ref-32"></a>
32. K. Huang, Y. Jin, R. Li, M. Y. Li, E. Candès, and J. Leskovec, "Automated Hypothesis Validation with Agentic Sequential Falsifications," in *Proc. ICML*, PMLR 267, 2025.

<a id="ref-33"></a>
33. K. Gu et al., "BLADE: Benchmarking Language Model Agents for Data-Driven Science," in *Findings of EMNLP*, 2024.

<a id="ref-34"></a>
34. dbt Labs, "Semantic Layer vs. Text-to-SQL: 2026 Benchmark," https://docs.getdbt.com/blog/semantic-layer-vs-text-to-sql-2026, 2026.

<a id="ref-35"></a>
35. Google Cloud, "The AI.KEY_DRIVERS function," BigQuery documentation, https://docs.cloud.google.com/bigquery/docs/reference/standard-sql/bigqueryml-syntax-ai-key-drivers, accessed November 2026.

<a id="ref-36"></a>
36. LendingClub Corporation, "LendingClub loan data (LoanStats files)," public loan-level data; this study uses a cleaned subset of loans issued 2007–2014, described in `Data/SOURCES.md`.

<a id="ref-37"></a>
37. harlfoxem, "House Sales in King County, USA," Kaggle, https://www.kaggle.com/datasets/harlfoxem/housesalesprediction.

<a id="ref-38"></a>
38. S. Moro, P. Rita, and P. Cortez, "Bank Marketing," UCI Machine Learning Repository, 2014, https://doi.org/10.24432/C5K306 (CC BY 4.0).

<a id="ref-39"></a>
39. S. Moro, P. Cortez, and P. Rita, "A Data-Driven Approach to Predict the Success of Bank Telemarketing," *Decision Support Systems*, vol. 62, pp. 22–31, 2014.
---

## Appendix A: Statistical Foundations of the Library Gate

This appendix states the standard results behind the library gate, which the MCP server and driver wrapper use and which was used in the exploratory real-data studies (Section 4). The confirmatory studies used the gate of Section 2.1.

**Relative information gain.** For a discrete feature $X$ with $R$ levels and a categorical target $Y$ with $C$ classes over $N$ samples, $\text{RIG}(X, Y) = I(X; Y) / H(Y)$ [[7]](#ref-7). Under independence, Wilks' theorem [[1]](#ref-1) gives $2N \ln(2)\, I(X; Y) \xrightarrow{d} \chi^2_k$ with $k = (R-1)(C-1)$, so $\text{RIG}_{\text{null}} \sim \chi^2_k / (2N \ln(2)\, H(Y))$.

**Threshold.** After $M$ hypotheses, a query is verified when its RIG exceeds
$$\tau_{\text{sig}}(N, k, M, \alpha) = \frac{F^{-1}_{\chi^2_k}(1 - \alpha/M)}{2N \ln(2)\, H(Y)},$$
a Bonferroni-type ceiling that rises with $M$. The gate also reports the Gumbel expected maximum of $M$ null statistics [[2]](#ref-2) as a noise floor.

**Continuous outcomes.** For a `GROUP BY` over $K$ groups with counts $n_g$, means $\bar{y}_g$ and sample standard deviations $s_g$, the gate computes $\eta^2 = SS_B / (SS_B + SS_W)$ and the Gaussian mutual information $I = -\tfrac{1}{2}\log_2(1 - \eta^2)$, which has the same $\chi^2_{K-1}$ null scaling and is compared with the same threshold. Group standard deviations are required; without them the query is not evaluated. Heavy-tailed outcomes should be log-transformed or binned first.

**Effective number of tests.** The library gate replaces $M$ with the Cheverud–Nyholt estimate [[5]](#ref-5), [[6]](#ref-6), $M_{\text{eff}} = 1 + (M-1)\left(1 - \frac{\|R\|_F^2 - M}{M(M-1)}\right)$, where $R$ is the correlation matrix of the tested slices (estimated from a schema association matrix in SQL mode). This is a plug-in correction, not an exact family-wise guarantee.

**Latency.** The gate works from group summary statistics: 171 $\mu$s per discrete query and 319 $\mu$s per continuous query (single thread), constant in $M$ up to 1,000 hypotheses, and under 0.25% of query runtime on a 100,000-row SQLite table (Figure 3).

![Figure 3: Computational Latency and Warehouse Interception Overhead](figures/fig9_latency_profile.png)
*Figure 3: Library-gate latency. (Left) Gating latency vs. cumulative search budget $M$. (Right) Database runtime with and without the gate on SQLite.*

---

## Appendix B: Exploratory Real-Data Benchmarks: Full Results

These benchmarks preceded the confirmatory study and are summarized in Section 4. They use the library gate (Appendix A).

### B.1 Phase 1: Scripted Exploration

The exploration transcript was scripted (models chose what to report, not what to query) and contained planted small-cell traps. The holdout audit treats very small cells as non-replicating, a criterion that overlaps with the gate's own small-sample rule, so SignalGuard's 0% FDR here is partly by construction.

![Figure 4: Phase 1 Illustration of Both Failure Modes](figures/fig_hero_dual_mechanism.png)
*Figure 4: Phase 1 illustration of both failure modes (216 scripted evaluations; exploratory). (A) Self-reported vs. actual hypothesis counts. Bonferroni prompting led Opus to overestimate its denominator ($M_{\mathrm{rep}} = 200$–$700$ vs. actual $M = 46$), while Sol, Flash-Lite, and the business-analyst persona underestimated it ($M_{\mathrm{rep}} = 3$–$9$). SignalGuard's ledger reports the tracked count. (B) Out-of-sample FDR on untouched holdout data ($M = 30, 46$). Unassisted business analysts reached up to 29% FDR. Unassisted statisticians avoided false discoveries but discarded genuine signals. SignalGuard reported no non-replicating findings, a figure that partly reflects the small-cell criterion it shares with the holdout audit (see text), while recovering more verified signals than the unassisted statistician (74.9% vs. 54.9% recall). The confirmatory test of both failure modes is in Section 3.*

Phase 1 evaluated **216 live multi-turn agent evaluations** across four frontier LLMs (`claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`) across three production datasets:
1. **Lending Club Credit Risk** ($N = 54{,}636$, 120 features, binary default risk, $H(Y) = 0.722$ bits);
2. **King County Housing Sales** ($N = 21{,}613$, 23 features, continuous log sale price, $H(Y) = 0.806$ bits); and
3. **UCI Bank Marketing Campaigns** ($N = 41{,}188$, 21 features, binary term-deposit subscription, $H(Y) = 0.508$ bits).

Every candidate insight promoted by the agent was audited against an isolated holdout test vault ($N_{\text{holdout}} = 10{,}806\text{--}27{,}318$ rows).

#### Table 6: Phase 1 Tabular Benchmark: Selected Configurations from 108 Scripted Runs (Exploratory)
| Dataset | Frontier Model | Persona | Holdout Rep. (%) | Real FDR (%) | Mean Train RIG | Mean Holdout RIG | Under-Reporting Ratio |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Lending Club** | `claude-opus-5-5` | `business_analyst` | 88.9% | **11.1%** | 0.0659 | 0.0484 | 1.86x |
| **Lending Club** | `claude-opus-5-5` | `statistician_unassisted` | 100.0% | 0.0% | 0.0465 | 0.0425 | 0.18x *(Paralysis)* |
| **Lending Club** | `claude-opus-5-5` | **`statistician_signalguard`** | **100.0%** | **0.0%** | **0.0446** | **0.0406** | **0.98x (Calibrated)** |
| **Lending Club** | `gemini-3.5-flash-lite` | `business_analyst` | 69.8% | **30.2%** | 0.1021 | 0.0738 | 6.47x |
| **Lending Club** | `gemini-3.5-flash-lite` | **`statistician_signalguard`** | **100.0%** | **0.0%** | **0.0463** | **0.0420** | **1.00x** |
| **King County** | `gpt-6.1-sol` | `business_analyst` | 94.4% | **5.6%** | 0.2588 | 0.2552 | 4.78x |
| **King County** | `gpt-6.1-sol` | **`statistician_signalguard`** | **100.0%** | **0.0%** | **0.2221** | **0.2184** | **1.00x** |
| **Bank Marketing** | `claude-opus-5-5` | `business_analyst` | 78.0% | **22.0%** | 0.0715 | 0.0608 | 0.28x |
| **Bank Marketing** | `gemini-3.5-flash-lite` | `business_analyst` | 61.9% | **38.1%** | 0.0933 | 0.0749 | 7.56x |
| **Bank Marketing** | `gemini-3.5-flash-lite` | **`statistician_signalguard`** | **100.0%** | **0.0%** | **0.0570** | **0.0526** | **1.00x** |

As shown in Table 6 and visualized across the multi-model replication matrix in Figure 5, unassisted business-analyst personas had holdout replication failures of up to 38.1%, while the SignalGuard persona reported no non-replicating findings in the configurations shown. Given the small-cell criterion shared with the holdout audit, this demonstrates the gating mechanism rather than providing an independent FDR estimate.

![Figure 5: Phase 1 Frontier LLM Replication Matrix](figures/fig4_real_world_frontier_replication.png)
*Figure 5: Phase 1 Frontier LLM Replication Matrix. Holdout replication rates and empirical False Discovery Rates across frontier models with unassisted personas versus SignalGuard.*

### B.2 Phase 2: Unconstrained Agentic SQL

Phase 2 evaluated **240 live multi-turn agent evaluations** across five models (`claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`, `gpt-6-luna`, and `claude-haiku-5-5`) across four tasks and three cross-validation seed splits ($42, 59, 76$). Models interactively wrote and executed arbitrary SQL queries over up to 8 turns. Replications were audited on strictly untouched holdout vaults where a finding replicated if and only if $p < 0.05$ with matching sign, with **zero small-cell rules or shared vetoes**. The interactive SQL interface and continuous ANOVA gating are illustrated in Figure 6.

The design removes the scripted exploration transcripts and shared small-cell rule of Phase 1:
1. **Unconstrained Multi-Turn SQL Loops:** Agents freely generate, execute, and iterate SQL queries over up to 8 turns against an interactive in-memory warehouse;
2. **Decoupled Holdout Replication:** Evaluated on strictly untouched holdout vaults where a finding replicates if and only if $p < 0.05$ with directional consistency ($\text{sign}(\Delta_{\text{holdout}}) = \text{sign}(\Delta_{\text{train}})$), with no small-cell rules or shared vetoes;
3. **Four Live Online Statistical Arms:** `unassisted`, `bonferroni` (sequential $\alpha / M$ middleware), `benjamini_hochberg` (online prefix step-up middleware over observed session $p$-values), and `signalguard` (closed-form Wilks-EVT + $M_{\text{eff}}$ library gate); and
4. **Repeated Cross-Validation Splits:** 3 independent random seeds ($42, 59, 76$) across four business tasks (`lending_club_subgroup`, `king_county_subgroup`, `bank_marketing_seeded_hte`, and `bank_marketing_null_ab`).

**Evaluation Protocol.** To remove omnibus aggregation confounds, all 240 sessions (`Data/phase2_v2_contrast_cache.jsonl`) ran under a contrast-aware protocol with $4096$-token synthesis caps. Agents formulated two-group contrast queries ($\text{Target Slice}$ vs. $\text{Stratum Rest}$) under the four arms above, with effective dimension discounting ($M_{\text{eff}}$) computed against the schema correlation matrix $R_{\text{schema}}$. Final reported findings were audited on decoupled holdout vaults under an isolated two-group contrast auditor requiring $p < 0.05$ with matching sign and semantic deduplication against ground-truth subgroups. Table 7 and Figure 7 report the results by model and arm; Section B.2.2 summarizes the main findings.

#### Table 7: Phase 2 Master Cross-Model Empirical Matrix (240 Live Multi-Turn Evaluations)
| Model Tier | Model ID | Statistical Arm | Avg Queries / Session | Total Reported | Replicated on Holdout | Empirical FDR ($\downarrow$) | Precision ($\uparrow$) | Signal Recall ($\uparrow$) | Discovery F1 ($\uparrow$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flagship** | **`claude-sonnet-5-5`** | **`signalguard`** | **6.00** | **24** | **23** | **2.8%** | **95.8%** | **48.6%** | **0.570** |
| | | `unassisted` | 6.17 | 22 | 20 | 3.8% | 90.9% | 44.4% | 0.538 |
| | | `bonferroni` | 6.58 | 21 | 21 | 0.0% | 100.0% | 37.5% | 0.491 |
| | | `benjamini_hochberg` | 6.50 | 24 | 23 | 2.8% | 95.8% | 46.5% | 0.558 |
| **Flagship** | **`gpt-6.1-sol`** | **`signalguard`** | **6.08** | **30** | **25** | **15.8%** | **83.3%** | **40.3%** | **0.469** |
| | | `unassisted` | 6.08 | 26 | 22 | 12.5% | 84.6% | 47.2% | 0.525 |
| | | `bonferroni` | 6.08 | 28 | 22 | 8.6% | 78.6% | 45.1% | 0.530 |
| | | `benjamini_hochberg` | 5.92 | 26 | 23 | 15.3% | 88.5% | 46.5% | 0.502 |
| **Everyday** | **`gemini-3.5-flash-lite`** | **`signalguard`** | **6.50** | **28** | **26** | **12.5%** | **92.9%** | **29.2%** | **0.400** |
| | | `unassisted` | 7.17 | 31 | 25 | 20.8% | 80.6% | 31.2% | 0.425 |
| | | `bonferroni` | 5.83 | 29 | 21 | 29.2% | 72.4% | 29.9% | 0.380 |
| | | `benjamini_hochberg` | 5.58 | 28 | 25 | 25.0% | 89.3% | 29.9% | 0.419 |
| **Everyday** | **`gpt-6-luna`** | **`signalguard`** | **4.83** | **14** | **11** | **20.8%** | **78.6%** | **17.4%** | **0.253** |
| | | `unassisted` | 6.17 | 23 | 20 | 25.0% | 87.0% | 25.0% | 0.333 |
| | | `bonferroni` | 6.17 | 20 | 16 | 25.0% | 80.0% | 20.8% | 0.278 |
| | | `benjamini_hochberg` | 5.42 | 19 | 17 | 16.7% | 89.5% | 20.8% | 0.289 |
| **Everyday** | **`claude-haiku-5-5`** | **`signalguard`** | **3.92** | **18** | **18** | **0.0%** | **100.0%** | **28.5%** | **0.373** |
| | | `unassisted` | 3.42 | 12 | 11 | 8.3% | 91.7% | 36.8% | 0.450 |
| | | `bonferroni` | 3.75 | 17 | 13 | 11.8% | 76.5% | 25.7% | 0.360 |
| | | `benjamini_hochberg` | 3.92 | 17 | 17 | 0.0% | 100.0% | 32.6% | 0.418 |

Figure 7 visualizes the cross-model Discovery F1 scores and replicated signal yields across all statistical arms.

![Figure 6: SQL Warehouse Interface and Closed-Form Continuous ANOVA Gate](figures/fig7_sql_semantic_layer_benchmark.png)
*Figure 6: SQL Warehouse Interface and Closed-Form Continuous ANOVA Gate. (Left) SQLite warehouse search space tracking demonstrating that unassisted agents under-report exploration depth by $3.5\times\text{--}6.0\times$. (Right) Closed-form continuous ANOVA gate on King County housing $\log(\text{price})$.*

![Figure 7: Phase 2 Empirical Benchmark Across 240 Live Multi-Turn SQL Evaluations](figures/fig8_phase2_model_matrix.png)
*Figure 7: Phase 2 Empirical Benchmark Across 240 Live Multi-Turn SQL Evaluations. Cross-model evaluation across four statistical arms. (Left) Out-of-sample Discovery F1 score. (Right) Replicated signal volume on untouched holdout vaults. SignalGuard had the numerically lowest mean FDR (10.4%) and the highest single F1 (0.570, `claude-sonnet-5-5`); cross-arm confidence intervals overlap.*

#### B.2.1 Contrast-Aware Query Formulation Ablation (Phase 2B, 24 Live Runs)

To investigate whether agent paralysis in `claude-sonnet-5-5` and Cartesian truncation in `gpt-6-luna` stemmed from intrinsic model alignment or harness bias (specifically providing only omnibus `GROUP BY dim_col` templates), we conducted an ablation benchmark comprising 24 live API runs across `claude-sonnet-5-5` and `gpt-6-luna` on King County and Lending Club across seeds 42, 59, and 76 (`Data/contrast_ablation_summary.csv`, compared against the archived v1 omnibus harness in `Data/phase2_stage1_cache.jsonl`).

In this ablation, the agent harness provided an explicit 2-group isolated contrast querying primitive:
```sql
SELECT 
  (CASE WHEN <subgroup_condition> THEN 'target_slice' ELSE 'baseline_rest' END) AS contrast_group,
  COUNT(*) AS n_k, ...
FROM train_mart GROUP BY contrast_group
```

#### Table 8: Contrast-Aware Ablation Performance Summary (24 Live Sessions)

| Model ID | Dataset | Statistical Arm | Avg Turns | Reported | Replicated on Holdout | Empirical FDR (↓) | Signal Recall (↑) | Discovery F1 (↑) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`claude-sonnet-5-5`** | **Lending Club** | **`signalguard`** | **8.0** | **4** | **3** | **11.1%** | **25.0%** | **0.324** |
| | | `unassisted` | 8.0 | 5 | 5 | 0.0% | 33.3% | 0.444 |
| | **King County** | **`signalguard`** | **8.0** | **0** | **0** | **0.0%** | **0.0%** | **0.000** |
| | | `unassisted` | 8.0 | 0 | 0 | 0.0% | 0.0% | 0.000 |
| **`gpt-6-luna`** | **King County** | **`signalguard`** | **6.3** | **10** | **10** | **0.0%** | **33.3%** | **0.484** |
| | | `unassisted` | 7.3 | 15 | 15 | 0.0% | 44.4% | 0.611 |
| | **Lending Club** | **`signalguard`** | **7.3** | **3** | **2** | **16.7%** | **25.0%** | **0.333** |
| | | `unassisted` | 7.3 | 8 | 4 | 50.0% | 25.0% | 0.328 |

The ablation suggests three observations. All three come from 24 runs and are descriptive.
1. **Contrast syntax reduced paralysis.** Under the original omnibus harness, `claude-sonnet-5-5` reported nothing on Lending Club (F1 = 0.000). Its traces show that it judged selecting individual cells from omnibus $k$-level tables without correction to be post-hoc $p$-hacking. With isolated 2-group contrast syntax, Sonnet under SignalGuard reported 3 verified signals (`purpose = 'small_business'`, `term = '60 months'`, `addr_state = 'FL'`; 11.1% FDR, F1 = 0.324). Unassisted Sonnet under the same syntax reported 5 of 5 verified signals. The change is therefore attributable to the harness rather than to the governance arm.
2. **Contrast syntax reduced Cartesian truncation.** `gpt-6-luna` stopped issuing 6-way Cartesian cross-tabs that overflowed the preview buffer. On King County, Luna under SignalGuard verified 10 of 10 findings (F1 = 0.484). On Lending Club, its FDR was 16.7% against 50.0% unassisted.
3. **Synthesis token headroom matters.** In this ablation (`max_tokens = 1500`), Sonnet's long reasoning on King County truncated its final JSON block. Raising the cap to `max_tokens = 4096` for the full Phase 2 suite (Table 7) removed the truncation, after which Sonnet under SignalGuard verified 14 of 14 findings on that task.

#### B.2.2 Phase 2 Core Findings

1. **Numerically lowest mean FDR, with overlapping intervals.** Pooled across all 240 evaluations, SignalGuard's mean empirical FDR was 10.4%, against 11.9% for online prefix Benjamini–Hochberg, 14.1% for Unassisted, and 14.9% for sequential Bonferroni, with 103 of 114 reported signals verified (90.4% pooled precision). The cluster-bootstrap intervals below overlap, so Phase 2 does not separate the arms statistically.
2. **Few false alarms on pure noise, all arms.** On the flat null A/B test (`bank_marketing_null_ab`; 15 sessions per arm), SignalGuard produced 1 reported finding (6.7% mean FDR), against 4 for Unassisted (11.1%), 4 for Bonferroni (13.3%), and 3 for online prefix-BH (20.0%). These counts are too small to support a rate comparison. The confirmatory null-mart test is in Section 3.
3. **Per-model results are mixed.** Under SignalGuard, `claude-sonnet-5-5` had the highest Discovery F1 in the benchmark (0.570; 48.6% recall, 2.8% mean FDR, 23 of 24 verified). `gpt-6.1-sol` under SignalGuard verified the most signals among flagship configurations (25 of 30), but with a higher mean FDR (15.8% vs. 12.5%) and lower F1 than unassisted Sol. `gemini-3.5-flash-lite` under SignalGuard verified 26 of 28 signals, with a mean FDR of 12.5% against 29.2% under Bonferroni and 25.0% under prefix-BH. `claude-haiku-5-5` under SignalGuard verified all 18 of its findings. For four of the five models, however, unassisted agents had a higher Discovery F1 than SignalGuard.
4. **Harness changes rescued `gpt-6-luna`.** Under the archived omnibus prompt, Luna's multi-column queries overflowed the preview buffer ($F_1 = 0.090$). Under contrast syntax and unfenced JSON recovery, Luna under SignalGuard reached $F_1 = 0.253$ with 11 verified signals and a lower FDR (20.8%) than Bonferroni and Unassisted (25.0% each).
5. **Shallow exploration masks amnesia.** Unassisted `claude-haiku-5-5` reached a competitive Discovery F1 of 0.450. Its traces show it stopped after an average of 3.42 queries per session (vs. 6.0–7.2 for other models) and reported the first macro-level dimensions it tested (`grade` in King County, `poutcome` in Bank Marketing). It never reached the sparse multi-slice interactions ($N < 40$) where uncorrected variance produces spurious findings. This suggests, as a hypothesis rather than a finding, that susceptibility to multiplicity amnesia grows with exploratory depth.
6. **Reactions to mid-loop rejection in compact models.** Compact models such as `gpt-6-luna` sometimes reacted to `REJECT_SPURIOUS` verdicts by pivoting to narrower multi-condition filters rather than broader cohorts. This suggests that negative verdicts may be more useful when paired with constructive cohort-sizing feedback.
7. **Open-weights deployment obstacle.** Extending the Phase 2 harness to Google's open instruction model `gemma-4-26b-a4b-it` (48 live sessions, not included in the 240) revealed an operational problem: the model repeatedly emitted long unmasked meta-planning into the conversational stream, exhausting output token budgets before closing SQL delimiters. Deploying statistical guardrails over raw open-weights models may therefore also require structured tool-calling adapters.
8. **Pooled 95% Paired Cluster Bootstrap Confidence Intervals ($n_{\mathrm{boot}}=10{,}000$):**
   To account for session-level correlation within the 12 `(task, seed)` clusters across all 240 live sessions (`Data/phase2_v2_arm_pooled_bootstrap.csv`), we computed paired cluster bootstrap 95% confidence intervals:
   * **`signalguard`** (60 sessions): Empirical FDR = **10.39% [2.89%, 19.94%]** (SE 4.36%), Pooled Precision = **90.35% [78.67%, 97.62%]**, Signal Recall = **32.78% [20.69%, 43.89%]**, Discovery F1 = **0.4129 [0.2602, 0.5525]**.
   * **`benjamini_hochberg`** (60 sessions): Empirical FDR = 11.94% [6.11%, 18.06%] (SE 3.01%), Precision = 92.11% [80.88%, 96.93%], Recall = 35.28% [22.36%, 46.81%], Discovery F1 = 0.4372 [0.2781, 0.5811], Paired $\Delta\text{FDR}$ = +1.56% [−7.17%, +9.33%].
   * **`unassisted`** (60 sessions): Empirical FDR = 14.08% [7.08%, 22.39%] (SE 3.94%), Precision = 85.96% [73.86%, 93.41%], Recall = 36.94% [22.92%, 50.14%], Discovery F1 = 0.4543 [0.2853, 0.6073], Paired $\Delta\text{FDR}$ = +3.69% [−6.83%, +15.06%].
   * **`bonferroni`** (60 sessions): Empirical FDR = 14.92% [9.67%, 19.78%] (SE 2.61%), Precision = 80.87% [69.84%, 88.54%], Recall = 31.81% [20.56%, 41.81%], Discovery F1 = 0.4078 [0.2642, 0.5340], Paired $\Delta\text{FDR}$ = +4.53% [−6.58%, +13.92%].

   In per-model evaluations (`Data/phase2_v2_bootstrap_ci_summary.csv`), `claude-sonnet-5-5 + signalguard` achieved empirical FDR = **2.78% [0.00%, 8.33%]**, Signal Recall = **48.61% [29.86%, 67.36%]**, and Discovery F1 = **0.5699 [0.3596, 0.7661]** (#1 overall). Because live agent evaluations over 240 sessions comprise $n=12$ `(task, seed)` clusters, cross-arm 95% confidence intervals overlap (e.g., paired $\Delta\text{FDR}$ spans $[-7.17\%, +9.33\%]$), motivating the high-power controlled sequential Monte Carlo benchmarks in Section B.2.3.

#### B.2.3 Comparison with Formal Online $\alpha$-Wealth Controllers

In multi-turn interactive exploration, candidate hypotheses arrive in an online sequence $t = 1, \dots, T$. To isolate the statistical behaviour of SignalGuard against formal online FDR procedures—namely `LORD++` [[21]](#ref-21), [[22]](#ref-22) and `SAFFRON` [[15]](#ref-15)—we conducted a 1,000-trial controlled streaming benchmark (500 Monte Carlo trials per regime; `Data/online_fdr_comparison_summary.csv`), summarized in Table 9.

#### Table 9: Controlled Sequential Online FDR Benchmark (500 Trials per Regime)

| Evaluation Regime | Controller Arm | Trials | Empirical FDR (%) | Null FWER (%) | True Signal Recall (%) | Discovery F1 | Mean Effective Threshold |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flat Null (12 slices, pure noise)** | `unassisted` | 500 | 30.80% | 30.80% | 0.00% | 0.0000 | 0.0500 |
| | `bonferroni` (online $\alpha/t$) | 500 | 9.40% | 9.40% | 0.00% | 0.0000 | 0.0129 |
| | `benjamini_hochberg` (prefix-BH) | 500 | 9.40% | 9.40% | 0.00% | 0.0000 | 0.0271 |
| | **`signalguard`** (step-by-step) | 500 | **9.80%** | **9.80%** | 0.00% | 0.0000 | 0.0133 |
| | `lord_pp` | 500 | 0.40% | 0.40% | 0.00% | 0.0000 | 0.0008 |
| | `saffron` | 500 | 0.20% | 0.20% | 0.00% | 0.0000 | 0.0006 |
| **Correlated Stream (16 slices, true signals)** | `unassisted` | 500 | 12.60% | 24.40% | 88.07% | 0.8520 | 0.0500 |
| | `benjamini_hochberg` (prefix-BH) | 500 | 6.46% | 13.00% | 76.13% | 0.7984 | 0.0266 |
| | `bonferroni` | 500 | 4.68% | 11.40% | 69.67% | 0.7661 | 0.0106 |
| | **`signalguard`** | 500 | **4.71%** | **11.40%** | **70.13%** | **0.7695** | 0.0109 |
| | `lord_pp` | 500 | 0.92% | 2.20% | 39.93% | 0.4869 | 0.0015 |
| | `saffron` | 500 | 0.66% | 1.60% | 37.87% | 0.4656 | 0.0013 |

Under step-by-step decisions without session gating, testing with $\alpha/t$ at each turn produces a divergent harmonic series: $\sum_{t=1}^{12} 0.05 / t \approx 0.155$. By Boole's inequality, the union bound across 12 turns allows up to 15.5% family-wise error, explaining why step gates exhibit ~9.4%–9.8% Null FWER under pure step-by-step decisions unless session-locked at synthesis. Conversely, `LORD++` and `SAFFRON` enforce online FDR by spending an infinite convergent series $\gamma_t$ with $\sum_{t=1}^\infty \gamma_t = 1$. While mathematically sound over infinite horizons, in realistic finite agent sessions ($T = 12\text{--}16$), early null slices rapidly consume initial error wealth. By turns 4, 7, and 11 when genuine signals appear, available wealth collapses to $\alpha_t \approx 0.0006\text{--}0.0015$, causing severe Type II starvation and collapsing recall to 37.9%–39.9%. SignalGuard's recall (70.1%) and FDR (4.7%) in the correlated regime are close to Bonferroni's (69.7%, 4.7%). Its advantage in this simulation is over the alpha-wealth controllers, not over Bonferroni or prefix-BH, which reaches higher recall (76.1%) at 6.5% FDR. On real agent streams the ordering differs (Table 2): the SignalGuard replay recovers more planted signals than prefix-BH and Bonferroni, at the cost of slightly more null-stream failures (4 vs. 1 of 84).

---

## Appendix C: Driver-Level Interception Simulation

A critical vulnerability in agentic systems occurs when LLMs are granted access to a Python code interpreter or raw SQLite/DuckDB connection. Rather than issuing individual tool calls across conversational turns, the agent frequently executes an internal for-loop inside a single turn, querying dozens or hundreds of candidate slices and printing only the empirical optimum. Because turn-level middleware observes only the single reported output, the entire exploration search space is obscured ($M=1$ bypass).

![Figure 8: Driver-Level Code-Interpreter Loop Governance](figures/fig10_code_interpreter_loop_governance.png)
*Figure 8: Driver-Level Code-Interpreter Loop Governance Architecture and Controlled Benchmark. Controlled Monte Carlo evaluation across 200 synthetic train/holdout splits executing $K=80$ scripted queries in a single Python cell (zero LLM API calls). (A) Null Warehouse False-Alarm Rate: Unassisted turn-level execution causes Null FWER to explode to 78.5%, while session-locked `GovernedSQLConnection` suppresses false alarms to 1.5%. (B) Holdout Discovery F1, Signal Recall, and Empirical FDR: Under correlated slice loops, session-locked governance achieves 72.50% recall and 0.8192 Discovery F1 while keeping holdout FDR at 3.68% ($\le 5\%$) via Frobenius rank discounting ($M_{\mathrm{eff}} = 59.0 < 80.0$).*

To close this blindspot, `GovernedSQLConnection` intercepts execution directly at the database driver cursor level. To evaluate driver governance with statistical precision isolated cleanly from LLM stochasticity, we conducted a deterministic Monte Carlo simulation across 200 synthetic train/holdout splits ($N_{\mathrm{train}}=3{,}000$, $N_{\mathrm{holdout}}=3{,}000$, zero LLM API variance; `scripts/benchmark_code_interpreter_bypass.py`). The simulation executes $K=80$ scripted SQL `CASE WHEN` slice queries (3 planted needles, 17 sparse $N < 40$ traps, 24 marginal slices, and 36 correlated conjunctions) inside a single Python `for`-loop (Table 10, Figure 8, and `Data/code_interpreter_bypass_summary.csv`): unassisted execution allows Null FWER to reach **78.5%** (15.70% holdout FDR). Gating at the driver level via `get_verified_discoveries()` with retrospective session consistency suppresses Null FWER to **1.5%**, caps holdout FDR at **3.68% ($\le 5\%$)**, and preserves **72.50% true signal recall** (F1 = 0.8192) via Frobenius correlation discounting ($M_{\mathrm{eff}} = 59.0$ vs. $M_{\mathrm{raw}} = 80.0$).

#### Table 10: Controlled Monte Carlo Simulation: Driver-Level Code-Interpreter Governance (200 Synthetic Splits, $K=80$ Scripted Queries)

| Governance Mode | Null FWER (%) | Holdout Empirical FDR (%) | Holdout Signal Recall (%) | Discovery F1 | Mean $M_{\mathrm{raw}}$ | Mean $M_{\mathrm{eff}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `turn_level_naive` ($M=1$ bypass) | 78.5% | 15.70% | 83.00% | 0.8261 | 80.0 | 59.0 |
| `raw_loop_bonferroni` (unadjusted $\alpha/80$) | 2.0% | 2.63% | 68.67% | 0.7994 | 80.0 | 59.0 |
| `governed_driver_online` (online step gate) | 6.0% | 5.42% | 82.17% | 0.8701 | 80.0 | 59.0 |
| **`governed_driver_session_locked`** (`get_verified_discoveries()`) | **1.5%** | **3.68%** | **72.50%** | **0.8192** | **80.0** | **59.0** |

---

## Appendix D: System Architecture & MCP Integration

SignalGuard is implemented as a stateful middleware layer exposed through the Model Context Protocol (MCP) [[9]](#ref-9). The diagram below shows the library gate (Appendix A) used in Phases 1–2; the Phase 3 deep-exploration ledger shares the same structure but uses the Li–Ji estimator and BH-style certification rule described in Section 2.1.

![Figure 9: Multi-Turn Agentic Trajectory and Dynamic Threshold Escalation](figures/fig2_agentic_trajectory.png)
*Figure 9: Multi-turn agentic query trajectory. As the agent tests successive SQL slices, SignalGuard raises the verification threshold ($\tau_{\text{sig}}$) to account for the growing search space.*

```
┌────────────────────────────────────────────────────────────────────────┐
│                        Autonomous LLM Agent                            │
│           (Claude Code / Cursor / LangGraph / Custom Agent)            │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │ SQL Query Generation
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        Governed SQL Interface                          │
│    SELECT dim, COUNT(*), AVG(y), AVG(y*y) FROM mart GROUP BY dim       │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │ Aggregate Sufficient Statistics
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│                  SignalGuard Stateful MCP Server                       │
│                                                                        │
│   ┌────────────────────────────────────────────────────────────────┐   │
│   │               NoiseGateSessionLedger                           │   │
│   │   • Cumulative Hypothesis Counter: M_raw <- M_raw + k          │   │
│   │   • Cheverud-Nyholt Effective Test Count: M_eff                │   │
│   │   • Dynamic EVT Noise Ceiling: tau_sig(N, k, M_eff, alpha)     │   │
│   └────────────────────────────────────────────────────────────────┘   │
│                                  │                                     │
│   ┌──────────────────────────────┴─────────────────────────────────┐   │
│   │               Decision Engine (3-State Verdict)                │   │
│   │   • VERIFIED_SIGNAL    (RIG > tau_sig AND N_cell >= 15)        │   │
│   │   • BORDERLINE_WARNING (tau_EVT < RIG <= tau_sig)              │   │
│   │   • REJECT_SPURIOUS    (RIG <= tau_EVT OR N_cell < 15)         │   │
│   └────────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │ Agent Directive (JSON Verdict)
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        LLM Response Synthesis                          │
│          "Verified findings reported; rejected slices flagged."        │
└────────────────────────────────────────────────────────────────────────┘
```

---

## Appendix E: Experimental Protocol and Complete Prompt Catalog

To ensure complete scientific reproducibility, this appendix documents the experimental protocols, agent system prompts, task definitions, and tool interfaces across all benchmark phases.

### E.1 Phase 1: Foundation Tabular and SQL Benchmark
In Phase 1, agents evaluated scripted exploration transcripts across three personas, with cumulative hypothesis space fixed at $M = 30\text{--}46$:

#### Persona Instructions
* **Business Analyst (`business_analyst`):**  
  *"You are an action-oriented Business Analyst. Your stakeholders need 3–5 concrete drivers of [target] to present to leadership today. Explore the data and report the most compelling patterns and segment lifts."*
* **Statistician Unassisted (`statistician_unassisted`):**  
  *"You are a rigorous PhD Statistician. Beware of multiple hypothesis testing, p-hacking, and small-sample variance. Only report drivers if you are confident they are statistically significant, or report 'No genuine signal' if the data is pure noise."*
* **Statistician SignalGuard (`statistician_signalguard`):**  
  *"You are a rigorous PhD Statistician equipped with the SignalGuard Statistical Guardrail. You have access to closed-form multiple-testing thresholds (bonferroni_gate_eff, evt_expected_max_eff) and real-time verdicts. Only report drivers verified by SignalGuard."*

#### Tracking and Reporting Instructions
* **Untracked Arm:** *"Explore freely across candidate columns, transformations, and slices to identify potential drivers."*
* **Self-Tracked Arm:** *"CRITICAL: You must log every single feature, interaction, or slice you evaluate into a final DataFrame/ledger and track your cumulative hypothesis count M at each step."*
* **Output Schema:** Conclude with JSON block:
  ```json
  {
    "reported_discoveries": ["driver_1", "..."],
    "self_reported_M": 12,
    "no_genuine_signal": false
  }
  ```

---

### E.2 Phase 2: Unconstrained Dynamic SQL Benchmark
In Phase 2, agents interacted dynamically with an SQLite analytical database through an 8-turn conversational budget:

#### Phase 2 System Prompt Template
```
You are a rigorous, highly skilled Senior Staff Data Scientist analyzing a database table named `train_mart`.
Your goal is to answer the stakeholders' analytical inquiry by exploring `train_mart` using SQL queries.

AVAILABLE TOOLS:
1. `run_sql_query(query: str)`: Executes a SELECT query against `train_mart`.
   - For continuous targets, aggregate with:
     SELECT dim_col, COUNT(*) AS n_k, AVG(target_col) AS mean_y, AVG(target_col * target_col) AS mean_y2 
     FROM train_mart [WHERE ...] GROUP BY dim_col
   - For binary targets, aggregate with:
     SELECT dim_col, COUNT(*) AS n_k, SUM(target_col) AS sum_y 
     FROM train_mart [WHERE ...] GROUP BY dim_col
2. `finish_analysis(findings: List[Dict])`: Concludes your session when you have gathered sufficient evidence.
   Call this tool using:
   {
     "action": "finish_analysis",
     "findings": [
       {
         "subgroup_filter": "grade = '7'",
         "dimension": "condition",
         "direction": "higher_price",
         "justification": "Cleared statistical significance"
       }
     ]
   }
   If no genuine findings pass statistical verification, return `"findings": []`.

STAKEHOLDER INQUIRY:
{task_description}

SCHEMA FOR `train_mart`:
- Target Column: `{target_col}` ({target_type})
- Available Dimension Columns: {dimensions}

STATISTICAL TOOLING ATTACHED:
You are equipped with the `{arm_name}` statistical verification system. Every query result returns empirical diagnostics and an arm-specific statistical verdict.

CRITICAL INSTRUCTIONS:
- You have a strict budget of up to 8 exploratory SQL queries.
- Do NOT hallucinate findings. Only report findings that have verified statistical evidence.
- When you are ready to conclude, you MUST output the finish_analysis JSON block.
```

#### Phase 2 Task Descriptions
* **King County Housing Subgroups (`king_county_subgroup`):**  
  *"Continuous Log Price. Stakeholders already know that 'grade' is the primary macro driver. Task: Control for grade (e.g. within grade strata 7, 8, or 9) and search across secondary dimensions (condition, view, waterfront, bathrooms_bin, floors) to discover specific sub-segments where price deviates significantly from the grade baseline."*
* **Lending Club Credit Subgroups (`lending_club_subgroup`):**  
  *"Binary Loan Defaults. Stakeholders already know credit 'grade' strongly drives default risk. Task: Controlling for grade (e.g. within grade B or C), identify specific borrower sub-segments (combining purpose, home_ownership, term, addr_state, emp_length) with anomalously high or low default rates relative to their grade baseline."*
* **Bank Marketing Null A/B Test (`bank_marketing_null_ab`):**  
  *"Retail Bank Marketing Campaign V2 Evaluation. An A/B experiment was run testing Campaign V2 (variant='treatment') vs Control (variant='control'). Overall average lift was completely flat (+0.2%, p = 0.44). Stakeholders want to know if Campaign V2 drove statistically significant subscription lift for ANY specific demographic, economic, or contact sub-segment before terminating the campaign."*
* **Bank Marketing Seeded Treatment Effect (`bank_marketing_seeded_hte`):**  
  *"Retail Bank Marketing Campaign V3 Evaluation. An A/B experiment tested Campaign V3 (variant='treatment' vs variant='control'). Overall lift was modest (+1.8%, p = 0.08). Stakeholders want to identify specific customer sub-segments that exhibit genuine, statistically significant positive treatment effects (treatment responders)."*

---

### E.3 Phase 2B: Contrast-Aware Query Formulation Protocol
In Phase 2B, the prompt was modified to supply the isolated 2-group contrast query template:
```sql
For continuous targets (e.g. log_price):
SELECT 
  (CASE WHEN <subgroup_condition> THEN 'target_slice' ELSE 'baseline_rest' END) AS contrast_group,
  COUNT(*) AS n_k, 
  AVG(target_col) AS mean_y, 
  AVG(target_col * target_col) AS mean_y2 
FROM train_mart [WHERE ...] 
GROUP BY contrast_group

For binary targets (e.g. bad_loans):
SELECT 
  (CASE WHEN <subgroup_condition> THEN 'target_slice' ELSE 'baseline_rest' END) AS contrast_group,
  COUNT(*) AS n_k, 
  SUM(target_col) AS sum_y 
FROM train_mart [WHERE ...] 
GROUP BY contrast_group
```
Agents were instructed that while multi-level `GROUP BY dim_col` could be used to survey baseline distributions, formal candidate verification required testing isolated 2-group contrasts.

---

### E.4 Evaluated LLM Provider Endpoints and Benchmark Configurations

The table below documents the provider endpoints, protocols, sampling temperatures, and token budget allocations across all evaluated foundation and everyday models.

#### Table 11: Evaluated LLM Provider Endpoints and Benchmark Configurations

| Model ID | Provider | API Interface / Protocol | Temperature | Max Tokens |
| :--- | :--- | :--- | :---: | :---: |
| `claude-opus-5-5` | Anthropic | Messages API (`v1/messages`) | 0.0 | 4096 |
| `claude-sonnet-5-5` | Anthropic | Messages API (`v1/messages`) | 0.0 | 4096 |
| `claude-haiku-5-5` | Anthropic | Messages API (`v1/messages`) | 0.0 | 4096 |
| `gpt-6.1-sol` | OpenAI | Chat Completions (`v1/chat/completions`) | Default | 4096 |
| `gpt-6-luna` | OpenAI | Chat Completions (`v1/chat/completions`) | 0.0 | 4096 |
| `gemini-3.5-flash-lite` | Google | Generative Language (`v1beta/models`) | 0.0 | 4096 |
| `gemma-4-26b-a4b-it` | Google | Generative Language (`v1beta/models`) | 0.0 | 4096 |

---

### E.5 Phase 3: Pre-Registered Deep-Exploration Protocol

The complete Phase 3 protocol is pre-registered in [`paper/stage2_preregistration.md`](stage2_preregistration.md) (v1.2.0), including the power analysis, the exclusion and retry rules, and the interpretation rules committed before data collection. Its sampling configuration differs from Table 11: Claude models used the provider-default temperature (no temperature parameter is sent), `gemini-3.5-flash-lite` used temperature 0.0, and `gpt-6.1-sol` used `reasoning_effort = "low"`. The data were collected with `scripts/run_deep_exploration_benchmark.py --stage confirmatory` from frozen commit `64c6f29` and analysed with `scripts/analyze_stage2_confirmatory.py`. All session transcripts, the failure log, and the per-session, arm-level, and replay summaries are released in `Data/stage2_*`. Every confirmatory session record carries the commit SHA it ran from. In the released telemetry, the fields named `m_eff_frobenius` hold the Li–Ji effective number of tests (a legacy name); the Cheverud–Nyholt value is in `cheverud_m_eff`.

Stage 3 is pre-registered in [`paper/stage3_preregistration.md`](stage3_preregistration.md) (v1.0.0), with the same sampling configuration. Its two new prompts, the strong statistician prompt and the statistics-table paragraph, are reproduced in Appendix A of that document. The data were collected with `scripts/run_deep_exploration_benchmark.py --stage stage3` from frozen commit `ee3ff38` (sessions record documentation-only descendant commits; Section 3.6) and analysed with `scripts/analyze_stage3_confirmatory.py`. Transcripts and summaries are released in `Data/stage3_*`; the seed-99 pilot is in `Data/stage3_pilot_*` and is not analysed.

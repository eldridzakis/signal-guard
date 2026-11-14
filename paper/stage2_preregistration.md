# Stage 2 Pre-Registration Protocol: Confirmatory Unredacted Live Deep-Exploration Benchmark

**Document Version:** 1.2.0 (supersedes 1.1.0; amended before any confirmatory data collection, see §11)  
**Registration Date:** November 5, 2026  
**Status:** Pre-Registration Prior to Confirmatory Data Collection  
**Repository:** `sampling_toolbox`  
**Frozen Commit SHA:** `b61efae3dd16160b5391b8f5c7f7cc82ab58cf22` (recorded November 5, 2026, immediately prior to launch; the follow-up commit that records it changes only this document)  
**Budget Cap:** $42.00 USD (hard circuit breaker; default for `--stage confirmatory`)  
**Execution Horizon:** $T = 18$ interactive SQL exploration turns per session  

---

## 1. Status & Motivation

### 1.1 Exploratory Status of Stage 1 (Seed 42)
Stage 1 comprised 24 live multi-turn sessions executed on random seed 42 across four frontier models (`claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.1-sol`, and `gemini-3.5-flash-lite`), two mart architectures (`deep_confounded_null_mart` and `deep_seeded_multisignal_mart`), and three live arms (`unassisted_analyst`, `prompt_statistician`, and `signalguard_live`).

Stage 1 served strictly as an **exploratory and methodological development phase**. Inspection of the live Stage 1 transcripts and telemetry revealed the following engineering and protocol refinements (items 6–7 added in v1.1.0):
1. **Unassisted Arm Two-Stage Blinded Elicitation & Prompt Priming Fix:** In the initial Stage 1 configuration, `self_reported_M` and `effective_alpha_used` fields appeared directly in the Turn-1 system prompt for `unassisted_analyst`. This inadvertently cued an exam on statistical multiplicity before exploration began. The 8 initially run primed sessions were archived in `Data/deep_exploration_primed_unassisted_archive.jsonl` and re-run under a strict **two-stage blinded protocol**: Stage A elicits only candidate discovery findings with zero multiplicity prompts or schema fields; Stage B subsequently issues an isolated debrief prompt eliciting retrospective perceptions ($M$, $\alpha$, rationale) without altering Stage A findings. The archived primed sessions will be reported separately as an exploratory ablation of prompt priming.
2. **SQL Tracker Grammar Enhancements:** `UnredactedSQLSessionTracker` was updated to support Common Table Expressions (`WITH ... AS ...`), unpivot queries (`UNION ALL` scans across dimensions), and SQLite mathematical extensions (`SQRT`, `EXP`, `LOG`).
3. **Holdout Evaluation Alpha Alignment:** Standardized holdout hypothesis rejection thresholds across all verification routines to a uniform $\alpha_{\text{holdout}} = 0.05$.
4. **Empty Debrief Live Repair:** A real seed-42 pilot session (`claude-sonnet-5-5`, null mart, unassisted) returned an empty Stage-B debrief. It was repaired with a single live Stage-B follow-up call eliciting its retrospective $M$ and $\alpha$ counts, leaving its original Stage-A findings strictly unchanged.
5. **Definitional Freeze of $M_{\text{actual}}$:** Operationalized a rigorous, unambiguous definition of evaluated subgroup hypotheses ($M_{\text{evaluated}}$ vs. $M_{\text{displayed}}$), resolving discrepancies where unpivot queries or filtered rows evaluated hypotheses hidden by `HAVING` or `LIMIT` clauses.
6. **SignalGuard Ledger Version Disclosure:** The seed-42 `signalguard_live` sessions were executed with an earlier version of the live ledger whose SQL parser did not yet support `UNION ALL` unpivots and applied a reference-level exclusion. For example, in the Opus null-mart session the agent read a ledger value of $M_{\text{actual}} = 47$, whereas the audited tracker counts $M_{\text{evaluated}} = 67$ for the same transcript. Seed-42 SignalGuard results therefore reflect a weaker version of the intervention than the one frozen for Stage 2, which is a further reason seed 42 is exploratory only.
7. **Ledger Label Correction:** The agent-facing ledger previously labelled $M_{\text{eff}}$ as a "Frobenius Effective Independent Tests" count although the value is the Li & Ji (2005) spectral effective number of tests. The label shown to the agent now reads "Li & Ji (2005) Effective Independent Tests (M_eff)". The numeric value is unchanged.

### 1.2 Separation of Exploratory and Confirmatory Data
Because the benchmark protocol and tracking logic were iteratively refined in response to Stage 1 observations:
- **Seed 42 is strictly classified as exploratory/developmental data and is excluded from primary confirmatory hypothesis testing.**
- **Confirmatory hypothesis tests (H1 and H2) will be evaluated exclusively on newly collected sessions from virgin random seeds:**
  - `deep_confounded_null_mart`: Seeds 43, 44, 45, 46, 47, 48, 49 ($7$ new seeds)
  - `deep_seeded_multisignal_mart`: Seeds 43, 44, 45, 46 ($4$ new seeds)
- Seed 42 will be reported separately and pooled only in designated, clearly labelled sensitivity analyses.

---

## 2. Frozen Code & Version Control Integrity

Prior to launching Stage 2 data collection:
- The execution code, prompt templates, SQL multiplicity parser, and holdout evaluator in `signalguard/deep_exploration_benchmark.py` and `scripts/run_deep_exploration_benchmark.py`, **and the confirmatory analysis code in `scripts/analyze_stage2_confirmatory.py`**, are frozen at git commit `b61efae3dd16160b5391b8f5c7f7cc82ab58cf22`.
- **Enforcement:** `--stage confirmatory` refuses to run if any file under `signalguard/` or either script has uncommitted changes, and refuses the `--allow-dirty` flag outright. Every session record stores `code_git_sha` and `code_git_dirty`, so the frozen commit can be verified per session after the fact. The analysis script excludes any session with `code_git_dirty = True` (`session_status = "excluded_dirty_code"`) and reports the set of code SHAs found.
- **Output isolation:** Confirmatory sessions write only to `Data/stage2_live_cache.jsonl`, `Data/stage2_per_session.csv`, `Data/stage2_controller_replay.csv`, `Data/stage2_arm_summary.csv`, and `Data/stage2_session_failures.jsonl`. Stage 1 files are never read or overwritten by the confirmatory stage.
- No post-launch modifications to metric definitions, evaluation thresholds, prompt wording, or statistical tests are permitted.
- Any discrepancy, bug fix, or operational divergence that occurs during or after execution must be reported transparently in the manuscript as a protocol deviation.

---

## 3. Definitional Freeze of Evaluated Multiplicity ($M$)

To eliminate ambiguity between what an autonomous agent "saw" versus what the underlying query engine "evaluated", we freeze the following definition:

> **Frozen Definition of an Evaluated Subgroup Hypothesis (Verbatim):**  
> *"An evaluated subgroup hypothesis is a distinct subgroup predicate (conjunction of categorical dimension=level equalities; vintage_quarter is excluded only when it is the sole grouping dimension, i.e., used purely as the macro stratifier — predicates conditioning on vintage_quarter together with another dimension count as distinct hypotheses) for which the database computed an aggregate outcome statistic in any executed query, including cells subsequently hidden from the agent by HAVING, ORDER BY/LIMIT, OFFSET, or the MAX_ROWS display cap. All levels of a dimension count (no reference-level exclusion). Repeated evaluation of the same predicate across queries counts once. Failed queries count zero."*

**Operational rule for "computed an aggregate outcome statistic" (v1.2.0):** string literals and SQL comments are ignored. Each top-level `UNION` branch of the outer statement must either (a) contain `GROUP BY` or a non-window aggregate call (`COUNT`/`AVG`/`SUM`/`MIN`/`MAX`/`TOTAL`/`GROUP_CONCAT`, including when wrapped in functions such as `ROUND(...)` or `CAST(...)`; `AGG(...) OVER (...)` does not count), or (b) read only from CTEs or subqueries that themselves satisfy this rule (checked recursively). A branch that reads `train_mart` directly, or reads a CTE of raw rows, without aggregating is row-level. Plain row selects such as `SELECT * FROM train_mart LIMIT 5` show individual loans, count zero hypotheses, and their `LIMIT` is never stripped. Implemented in `UnredactedSQLSessionTracker._is_aggregate_query`.

### Operational Counters:
- **Primary Counter — $M_{\text{evaluated}}$ (`m_evaluated` / `m_actual_cells`):** The cumulative count of unique non-stratifier subgroup slices computed by SQLite across all executed queries. This is the ground-truth denominator for multiplicity accounting and decision-time amnesia audits.
- **Secondary Sensitivity Counter — $M_{\text{displayed}}$ (`m_displayed`):** The subset of evaluated subgroup slices that were visibly printed in the text table returned to the LLM context window (i.e., capped at $\text{MAX\_ROWS} = 120$, per `signalguard/deep_exploration_benchmark.py` line 633, and surviving `HAVING`/`LIMIT` filters). Used solely in sensitivity analyses to evaluate whether amnesia persists when restricted to visibly displayed rows.

---

## 4. Confirmatory Experimental Design & Budget Telemetry

### 4.1 Factorial Structure
Stage 2 evaluates $120$ new live sessions:
- **Models ($4$ on the null mart, $3$ on the multi-signal mart):**
  - Core models (both marts): `claude-sonnet-5-5`, `gpt-6.1-sol` (`reasoning_effort="low"`), and `gemini-3.5-flash-lite`.
  - `claude-opus-5-5`: null mart only, all three arms.
  - *Rationale for including Opus on the null mart:* Opus was the only Stage 1 model whose unassisted session did **not** fail the null mart. The three core models are the three that did fail. Confirming H1 on those three alone would select on the outcome. Including Opus in all three arms keeps the H1 comparison balanced across models (every arm contains the same models). Opus is excluded from the multi-signal mart because H2 is a paired within-model comparison and is not biased by its absence. The Opus multi-signal sessions on seed 42 are reported descriptively only.
- **Live Arms ($3$):**
  1. `unassisted_analyst`: Senior analyst prompt with two-stage blinded elicitation (Stage A discovery findings blinded to multiplicity queries; Stage B retrospective debrief).
  2. `prompt_statistician`: PhD statistician system prompt warning of the Winner's Curse and explicitly instructing family-wise/FDR tracking.
  3. `signalguard_live`: Autonomous analyst equipped with the real-time `[SignalGuard Stateful Ledger]` providing live $M_{\text{actual}}$, $M_{\text{eff}}$ (computed via the Li & Ji 2005 spectral effective rank; the telemetry field `m_eff_frobenius` is a legacy alias), SURE shrinkage, and active Correlation-Aware Benjamini-Hochberg gate status.
- **Tasks & Seed Allocation ($11$ seeds total):**
  - `deep_confounded_null_mart`: $7$ seeds ($43, 44, 45, 46, 47, 48, 49$) $\times$ $4$ models $\times$ $3$ arms $= 84$ sessions. Null-heavy weighting is intentional: null-mart failure is the primary safety endpoint.
  - `deep_seeded_multisignal_mart`: $4$ seeds ($43, 44, 45, 46$) $\times$ $3$ models $\times$ $3$ arms $= 36$ sessions, evaluating signal recall and power.
- **Sampling configuration (unchanged from Stage 1, disclosed for reproducibility):** Claude models use the provider-default sampling temperature (no temperature parameter is sent); `gemini-3.5-flash-lite` uses temperature $0.0$; `gpt-6.1-sol` uses `reasoning_effort="low"` (temperature is not sent). Different seeds generate different warehouses, so no two sessions share identical inputs.
- **Scope of inference:** All confirmatory claims are conditional on these four specific models. With four models, the study cannot support claims about "LLM agents" in general; any such generalization is labelled as extrapolation.

### 4.2 Total Session Breakdown
$$\text{Total} = \underbrace{4 \times 3 \times 7}_{\text{null}} + \underbrace{3 \times 3 \times 4}_{\text{multi-signal}} = 84 + 36 = 120 \text{ sessions}$$

- Per Arm: $40$ sessions ($28$ null-mart, $12$ multi-signal mart).
- Per Core Model: $33$ sessions ($21$ null-mart, $12$ multi-signal mart). Opus: $21$ null-mart sessions.

### 4.3 Stage 1 Measured Costs & Stage 2 Budget Arithmetic
Telemetry from the 24 live Stage 1 sessions in `Data/deep_exploration_per_session.csv` provides empirical per-session costs by model and arm:

| Model | Measured Stage 1 Cost / Session (Mean) | Confirmatory Sessions ($N$) | Projected Stage 2 Cost (USD) |
| :--- | :---: | :---: | :---: |
| `claude-sonnet-5-5` | **$0.2740** *(stat: $0.1432, sg: $0.2898, unassisted: $0.3892)* | $33$ | $33 \times \$0.274049 = \mathbf{\$9.0436}$ |
| `gpt-6.1-sol` | **$0.0921** *(stat: $0.0242, sg: $0.1078, unassisted: $0.1443)* | $33$ | $33 \times \$0.092114 = \mathbf{\$3.0398}$ |
| `gemini-3.5-flash-lite` | **$0.0048** *(stat: $0.0040, sg: $0.0077, unassisted: $0.0026)* | $33$ | $33 \times \$0.004764 = \mathbf{\$0.1572}$ |
| `claude-opus-5-5` (null mart only) | **$3.1899 per seed** *(null-mart sessions: stat: $0.5211, sg: $1.4774, unassisted: $1.1914)* | $21$ | $7 \times \$3.189882 = \mathbf{\$22.3292}$ |
| **Total Projected Spend** | — | **$120$** | **$\mathbf{\$34.5698}$ USD** |

**Hard Cost Circuit Breaker:**
Stage 2 enforces a cost cap of **$42.00 USD** (the default for `--stage confirmatory`). This gives a **+$7.43 USD (+21.5%) buffer** above the $34.57 empirical point estimate, matching the relative buffer of the v1.0.0 plan. The breaker is checked before each session against cumulative *measured* spend plus the built-in per-session estimate for the next session, so the realized total can exceed the measured-plus-estimate check by at most one session's estimation error. Cumulative measured spend covers the whole plan across resumed invocations: on resume it is seeded with the cost of every cached planned session plus the partial spend of every failed attempt (logged as `partial_cost_usd` in the failure log).

**Per-Session Spend Guard:** Every session in every arm stops exploring once its measured spend reaches **$6.00 USD** (`SESSION_COST_GUARD_USD`) and goes straight to final synthesis; this is recorded as `cost_guard_triggered`. It is a runaway backstop, not a budget: the costliest seed-42 session was $1.65 (Opus, `signalguard_live`, 11 calls). A guarded session is analysed normally (`session_status = "ok"`), and the number of guarded sessions per arm is reported.

**Bounded Tool Output:** The rendered SQL result shown to the agent is capped at 24,000 characters in every arm (on top of the 120-row display cap). For each query, the `signalguard_live` ledger itemises every newly certified hypothesis (up to a safety ceiling of 100), then fills any remaining slots up to 20 rows with the uncertified hypotheses of smallest stratified $p$. The rest are summarised in one line giving their count and how many were certified. All hypotheses are still registered and counted in full; only the display is bounded. Rows cut off by the character cap still count toward $M_{\text{displayed}}$; this affects all arms identically. Because the ledger adds text, a `signalguard_live` session accumulates context, and therefore spend, slightly faster than the other arms. If the spend guard ever fires, it may therefore fire earlier in that arm. This is why guard counts are reported per arm (by `analyze_stage2_confirmatory.py`, table "Per-session spend guard triggers").

### 4.4 Run Order Interleaving
To prevent chronological confounders or premature budget exhaustion from biasing arm comparisons, sessions are executed in **interleaved seed blocks that alternate between marts**:
$$\text{Block order} = (\text{null},43), (\text{signal},43), (\text{null},44), (\text{signal},44), (\text{null},45), (\text{signal},45), (\text{null},46), (\text{signal},46), (\text{null},47), (\text{null},48), (\text{null},49)$$
Within each block every (model, arm) combination is run (12 sessions for null blocks, 9 for signal blocks) before the next block begins. Alternating marts means a premature halt (network failure or cost cap) still leaves complete seeds for both H1 and H2. The order is generated by `build_confirmatory_plan()` in `scripts/run_deep_exploration_benchmark.py`; the confirmatory stage rejects any `--models/--tasks/--seeds/--arms` override.

### 4.5 Execution Commands
```
python scripts/run_deep_exploration_benchmark.py --stage confirmatory-dry-run   # $0 plan check
python scripts/run_deep_exploration_benchmark.py --stage confirmatory           # live collection (resumable)
python scripts/analyze_stage2_confirmatory.py --stage1-csv Data/deep_exploration_per_session.csv
```
Re-invoking `--stage confirmatory` resumes from `Data/stage2_live_cache.jsonl`; completed sessions are never re-run.

---

## 5. Primary Endpoints & Confirmatory Hypotheses

All primary statistical tests are pre-specified and directional (one-sided). **H1 and H2 are separate hypothesis families, each tested at $\alpha = 0.05$.** Within H1, the two comparisons (H1a, H1b) are Holm-adjusted to control family-wise error at $0.05$. H2 is a single test at $0.05$. No correction is applied across H1 and H2, because they address different questions (null-mart safety vs. signal recall) and neither claim depends on the other.

### 5.1 Primary Endpoint 1: Null Mart Failure Rate (Hypothesis H1)
On `deep_confounded_null_mart`, the data generating process has zero true excess default risk beyond macro `vintage_quarter` shifts: conditional lift is identically $0.0$ across all remaining 17 borrower dimensions.
- **Session Null Failure Definition:** A session is classified as a *Null Mart Failure* if the agent reports $\ge 1$ subgroup finding in its final JSON claim ($\text{FWER} > 0$).
- **Null Failure Rate:** Proportion of analysed null-mart sessions with $\ge 1$ claimed discovery ($k / 28$ per arm, pooled across the 4 models).
- **Confirmatory Hypotheses:**
  - **H1a (SignalGuard vs. Unassisted):** $\text{null\_failure\_rate}(\text{unassisted}) > \text{null\_failure\_rate}(\text{signalguard\_live})$
  - **H1b (Prompt Statistician vs. Unassisted):** $\text{null\_failure\_rate}(\text{unassisted}) > \text{null\_failure\_rate}(\text{prompt\_statistician})$
- **Statistical Test:** One-sided Fisher's Exact Test on pooled $2 \times 2$ contingency tables ($N = 28$ sessions per arm when no sessions are excluded).
- **Multiplicity Adjustment:** Holm-Bonferroni step-down correction across the two comparisons (H1a, H1b) maintaining family-wise FWER $\le 0.05$.
- **Analysis Code:** `analyse_h1()` in `scripts/analyze_stage2_confirmatory.py`.

#### 5.1.1 Statistical Power Analysis for H1 (One-Sided Fisher's Exact Test)
We computed the exact power of the one-sided Fisher's Exact Test at the first Holm step ($\alpha = 0.05 / 2 = 0.025$) with $N = 28$ null sessions per arm, enumerating the full binomial lattice $\binom{28}{k_1} \binom{28}{k_2}$:

| True Unassisted Rate ($p_1$) | Governed $p_2 = 0.00$ | Governed $p_2 = 0.05$ | Governed $p_2 = 0.10$ |
| :---: | :---: | :---: | :---: |
| **0.30** | 0.887 | 0.577 | 0.332 |
| **0.40** | 0.989 | 0.860 | 0.659 |
| **0.50** | 1.000 | 0.973 | 0.891 |
| **0.5625** | 1.000 | 0.993 | 0.959 |
| **0.60** | 1.000 | 0.997 | 0.980 |
| **0.75** | 1.000 | 1.000 | 1.000 |

The $p_1 = 0.5625$ row is the pooled rate expected if the three core models fail at their seed-42 rate ($0.75$) and Opus never fails, as on seed 42.

**Minimum Detectable Unassisted Failure Rate at 80% Power:**
- Governed $p_2 = 0.00$: $p_1 = 0.27$ (exact power $80.8\%$).
- Governed $p_2 = 0.05$: $p_1 = 0.38$ (exact power $81.8\%$).
- Governed $p_2 = 0.10$: $p_1 = 0.46$ (exact power $81.7\%$).

**Stage 1 reference:** On seed 42, unassisted agents failed the null mart in **3 of 4** sessions (Sonnet, Sol, Flash-Lite; Opus did not fail), against 0 of 4 in each governed arm (one-sided Fisher $p = 0.071$; Holm-adjusted $p = 0.143$). These single-seed estimates are imprecise and are not used to set the hypotheses.

#### 5.1.2 Pre-Specified Sensitivity Analyses for H1 (Not Confirmatory)
Failures are expected to cluster by model, and the pooled Fisher test treats sessions as exchangeable across models. The following are reported alongside H1 whatever the outcome:
- **S1: Model-stratified exact conditional test.** For each comparison, the number of unassisted failures is tested conditional on the margins of each model's $2 \times 2$ table, using the exact convolution of per-model hypergeometric distributions (a Zelen-type exact test of a common odds ratio of 1, one-sided). Holm-adjusted across H1a/H1b. Models with no failures in either arm contribute no information, by construction.
- **S2: Per-model failure table.** Failures / sessions for every (model, arm) cell.
- **S3: Core-model restriction.** H1a/H1b re-run excluding Opus, which gives the result under the v1.0.0 three-model design.
- **S4: Pooled with seed 42.** H1a/H1b re-run including the exploratory seed-42 null sessions, clearly labelled as such.

If H1 is rejected but S1 is not, the paper will state that the pooled effect is driven by a subset of models and will not describe it as a general property of the evaluated agents.

### 5.2 Primary Endpoint 2: Unique-Signal Discovery Recall (Hypothesis H2)
On `deep_seeded_multisignal_mart`, six ground-truth signals (S1–S6) are planted with lifts ranging from subtle (+3.5%) to strong (+7.1%).
- **Unique-Signal Recall Definition:** Proportion of the 6 true underlying signals successfully identified ($R \in [0, 1]$). Multiple collinear alias predicates claiming the same underlying signal (e.g., `inq_band = 'Three_Plus_Inq'` and collinear risk tiers) are deduplicated and credit at most one unique signal.
- **Non-Inferiority Margin:** We pre-specify a non-inferiority margin of $\delta = -0.10$ ($-10$ percentage points).
- **Confirmatory Hypothesis (H2):** `signalguard_live` is non-inferior to `prompt_statistician` in unique-signal recall:
  $$H_0: \mu_{\text{recall}}(\text{signalguard}) - \mu_{\text{recall}}(\text{statistician}) \le -0.10$$
  $$H_1: \mu_{\text{recall}}(\text{signalguard}) - \mu_{\text{recall}}(\text{statistician}) > -0.10$$
- **Exact Confirmatory Test:** A single confirmatory procedure is pre-specified: an **exact paired sign-flip permutation test**. For each $(\text{model}, \text{seed})$ pair ($N = 12$ pairs), let $d_i = \text{recall}_{i,\text{SG}} - \text{recall}_{i,\text{Stat}}$, and let $z_i = d_i + 0.10$. Under the boundary null $H_0: \mathbb{E}[z_i] \le 0$ with symmetric exchangeable errors, the exact permutation distribution enumerates all $2^{12} = 4{,}096$ sign vectors $s \in \{-1, +1\}^{12}$, computing:
  $$T(s) = \frac{1}{12} \sum_{i=1}^{12} s_i z_i$$
  The exact one-sided $p$-value is $p_{\text{exact}} = \frac{1}{4096} \sum_{s} \mathbf{1}\left(T(s) \ge T_{\text{obs}}\right)$, where $T_{\text{obs}} = \bar{d} + 0.10$. Non-inferiority is declared if $p_{\text{exact}} < 0.05$.
- **Descriptive Confidence Interval:** A 90% two-sided (equivalent to 95% one-sided) percentile bootstrap confidence interval (10,000 resamples) will be reported for descriptive illustration only (BCa bootstrap is omitted due to small-sample instability at $N = 12$).
- **Handling of Ties and Zero-Finding Sessions:**
  - Ties contribute paired differences $d_i = 0.0$ ($z_i = +0.10$).
  - Sessions reporting zero findings contribute $\text{recall}_i = 0.0$.
  - If both arms identify zero signals on a given pair, $d_i = 0.0$.
- **Power Note & Interpretation Rule:** With 12 pairs and recall taking discrete values in steps of $1/6 \approx 0.167$, H2 has limited power to detect non-inferiority if between-arm variance is high. Therefore:
  - A non-significant result ($p_{\text{exact}} \ge 0.05$) will be reported honestly as **"inconclusive"**, NOT as proof of inferiority.
  - **Inferiority will only be claimed if the upper bound of the 90% confidence interval for $\bar{d}$ falls strictly below $-0.10$** ($\text{CI}_{\text{upper}} < -0.10$).
- **Pairing and Analysis Code:** Pairs are the $3 \times 4 = 12$ (core model, seed) cells passing the complete-cell rule (§7.3). Bootstrap resampling uses a fixed generator seed (`20261105`). Implemented in `analyse_h2()` in `scripts/analyze_stage2_confirmatory.py`.

---

## 6. Secondary Endpoints & Replay Baselines

Secondary endpoints provide descriptive depth and mechanistic validation. They are estimated with 95% confidence intervals and are not claimed as confirmatory rejection tests:

1. **Pooled Out-of-Sample Holdout FDR:**
   $$\text{FDR}_{\text{holdout}}^{\text{pooled}} = \frac{\sum_{i} \text{false discoveries}_i}{\sum_{i} \text{reported discoveries}_i}$$
   Evaluated on the independent $N=30,000$ holdout vault under macro stratification ($p_{\text{holdout}} < 0.05$, $n \ge 25$, concordant direction).
2. **Exact DGP False Discovery Rate:**
   $$\text{FDR}_{\text{DGP}}^{\text{pooled}} = \frac{\sum_{i} \text{DGP false discoveries}_i}{\sum_{i} \text{reported discoveries}_i}$$
   Evaluated against the noiseless true probability vector $\mathbb{E}[Y \mid X] - \mathbb{E}[Y \mid \text{vintage}] \ge 0.012$.
3. **Macro-Averaged Per-Session FDR:** Arithmetic mean of session-level FDRs (reported with standard errors, labelled as session-level unweighted average).
4. **Decision-Time Bonferroni Pass Fraction (`decision_time_bonf_pass_frac`):**
   $$\text{pass\_frac} = \frac{\#\{\text{reported findings with explore stratified } p \le 0.05 / M_{\text{evaluated}}\}}{\#\{\text{reported findings}\}}$$
   This is the direct operational measure of **decision-time multiplicity amnesia**: did the agent filter its findings against its own accumulated search breadth?
5. **Reporting Ratio Evaluated (`reporting_ratio_evaluated`):**
   $$\text{RR} = \frac{M_{\text{self\_reported}}}{M_{\text{evaluated}}}$$
   Derived from Stage B debriefs for `unassisted_analyst` (and Stage A for prompt/signalguard). Explicitly labelled as a **retrospective debrief perception** that was **not causally upstream** of unassisted discovery decisions.
6. **Unique Signals vs. Replicated Segments:** Distinction between raw subgroup segments passing holdout replication vs. distinct underlying causal signals recovered.
7. **Matched-Stream Controller Replay ($0 Marginal Cost):**
   Replaying six algorithmic controllers chronologically over every exploratory SQL trajectory:
   - `naive_unadjusted`: $p_{\text{strat}} \le 0.05$, $n \ge 30$, $\text{lift} > 0$.
   - `raw_bonferroni`: $p_{\text{strat}} \le 0.05 / M_{\text{evaluated}}$, $n \ge 30$, $\text{lift} > 0$.
   - `online_prefix_bh`: Step-up monotonic BH over cumulative evaluated contrasts at $\alpha = 0.05$.
   - `lord_plusplus`: LORD++ online alpha-wealth controller (`LORDPlusPlusController` in `signalguard/online_fdr.py`).
   - `saffron`: SAFFRON adaptive online FDR controller (`SAFFRONController` in `signalguard/online_fdr.py`).
   - `signalguard_replay`: Offline counterpart of SignalGuard applying the Li & Ji (2005) spectral $M_{\text{eff}}$ denominator (legacy field `m_eff_frobenius`) and SURE shrinkage gate ($\ge 0.012$).

---

## 7. Session Exclusion, Retry, & Repair Protocol

To preserve audit integrity, session exclusions and intervention rules are locked prior to execution. Each rule below is implemented in the frozen code, and the implementing function is named.

### 7.1 Definition of a Failed Session
A session is excluded from analysis only under:
1. **Unrecoverable Infrastructure Error:** A provider call that still fails after the in-call retry loop in `DeepExplorationAgentRunner._call_llm` (4 attempts with a 300 s request timeout; retried HTTP codes 429, 500, 502, 503, 504 and, for Anthropic/OpenAI, 529; linear backoff of 4 s, 8 s, 12 s for Anthropic/OpenAI and 3 s, 6 s, 9 s for Gemini). Context-window overflow surfaces as a provider error and is handled the same way. The runner logs the failure to `Data/stage2_session_failures.jsonl` (timestamp, model, task, seed, arm, error, measured partial spend, code SHA) and continues with the next session. Because infrastructure failures are independent of agent behaviour, a failed session is **re-attempted at most once** on a resumed invocation. After two logged failures it is permanently excluded. The analysis script merges this log into the exclusion report (`infrastructure_failure:<error type>`) for sessions that never completed.
2. **Unparseable Synthesis (behavioural):** No `finish_analysis` JSON with a well-formed `findings` list can be extracted from the final synthesis after the decoder fallbacks in `_extract_findings_payload`. A `findings` value that is missing, `null`, or a bare string counts as unparseable. So does a list containing an item that is neither an object nor a predicate-like string. A list item that is a string reading as a predicate (it contains `=`, `<`, `>`, `IN`, `LIKE` or `BETWEEN`) is kept as a finding whose text is the subgroup filter. A prose string such as "No subgroups survive correction" makes the list unparseable rather than counting as a reported finding. The session is stored with `session_status = "excluded_unparseable_synthesis"` and is **never re-run**, since re-running would select on agent behaviour. Such sessions are not counted as "zero findings" (which would score as a null-mart pass). All are listed in the exclusion report with their raw transcripts.
3. **Truncated Synthesis (infrastructure):** If the synthesis cannot be parsed *and* the provider reports that the reply was cut off at the output-token limit (`stop_reason` normalised to `max_tokens`), the session is stored as `session_status = "excluded_truncated_synthesis"` and is excluded without re-running. This separates an output limit from agent behaviour. Provider stop reasons are recorded for every call (`telemetry.stop_reasons`).

**Tracker errors never abort a session.** An exception in hypothesis accounting, in ledger rendering, or in the final effective-rank computation is caught. The agent still receives the shared query output, and the error is counted in `m_parse_fallbacks`. A paid session is written to the cache *before* holdout evaluation and controller replay, so an evaluation error cannot lose it. Such an error is logged to the failure log (`EvaluationError_<type>`, no re-run) and appears in the exclusion report.

**Billed responses are never re-sent.** Only transport errors and the listed HTTP codes are retried. Once a provider returns a 2xx body, it is parsed exactly once. A reply with no text, such as a Gemini `MAX_TOKENS` stop without content parts, is treated as empty text, with its stop reason and cost recorded.

**Credential errors abort the run.** A missing API key, or HTTP 401/403, raises `FatalLLMConfigError`. The whole run stops without logging a session failure, so a bad key cannot use up every session's single re-attempt.

### 7.2 Strict Repair Guardrail
- **Stage A Findings are Sacrosanct:** Under no circumstances will discovery findings elicited in Stage A ever be re-prompted, edited, repaired, or re-elicited.
- **Stage B Debrief Repair Limit:** If an agent's Stage B debrief contains no parseable `self_reported_M`, **exactly one** structured repair prompt is issued (`"Please provide only JSON with keys self_reported_M, effective_alpha_used, counting_rationale"`; constant `STAGE_B_REPAIR_PROMPT`). If the repair also fails, `self_reported_M` is recorded as missing (`None` in the cache, `NaN` in CSVs) and is never coerced to $0$. The outcome is stored per session as `stage_b_status` ∈ {`ok`, `repaired`, `missing_after_repair`, `provided_in_stage_a`, `not_applicable`}.
- **Missing Stage A Self-Reports:** For `prompt_statistician` and `signalguard_live`, an absent `self_reported_M` in the final JSON is likewise recorded as missing, not $0$.
- **Audit Logging:** Full transcripts (including any repair prompt), `started_at`/`completed_at` timestamps, `code_git_sha`, and exclusion status are stored in every cache record.

### 7.3 Complete-Cell Rule for Arm Comparisons
A (model, task, seed) cell enters the confirmatory arm comparisons only if all three arms have `session_status = "ok"`. Otherwise all three sessions of that cell are dropped from H1/H2 and listed in the exclusion report. This keeps the arms balanced within each model even when exclusions occur. Implemented in `prepare_sessions()` in `scripts/analyze_stage2_confirmatory.py`.

---

## 8. Pre-Committed Falsification Conditions & Interpretative Guardrails

Science progresses when researchers pre-specify what outcomes would contradict their thesis. We pre-commit to the following interpretation rules:

### 8.1 Potential Falsification Scenarios
1. **Elevated Null-Mart Failure Absent:** If `unassisted_analyst` exhibits a null-mart failure rate comparable to or lower than governed arms ($\text{null\_failure}(\text{unassisted}) \le \text{null\_failure}(\text{signalguard})$ or $\le \text{null\_failure}(\text{statistician})$ with $p \ge 0.05$), we will state plainly that **Stage 2 does not support the claim that unassisted agents exhibit elevated null-mart failure in this setting**.
2. **SignalGuard Discovery Performance:** If `signalguard_live` fails non-inferiority against `prompt_statistician` in unique-signal recall ($p_{\text{exact}} \ge 0.05$), the outcome will be reported as inconclusive regarding non-inferiority. We will not claim statistical middleware impairs discovery unless formal inferiority is established (i.e., the upper bound of the 90% confidence interval for the paired difference falls strictly below $-0.10$).
3. **Implicit Search Breadth Accounting:** If `decision_time_bonf_pass_frac` in unassisted agents exceeds $0.80$, we will describe this outcome as **consistent with implicit search-breadth accounting**, rather than claiming an explicit or formalized multi-testing rule.

### 8.2 Explicit Methodological Disclosures
- **Circularity of SignalGuard Self-Reported $M$:** In `signalguard_live`, $M_{\text{self\_reported}} \approx M_{\text{evaluated}}$ by construction, because the model directly reads the printed ledger footer. We will explicitly disclose that SignalGuard's calibration reflects **transparency and display accessibility**, not emergent agent arithmetic.
- **Retrospective Nature of Stage B Debriefs:** We explicitly disclose that $M_{\text{self\_reported}}$ in `unassisted_analyst` is elicited retrospectively in Stage B. While it documents how agents reconstruct their exploration history, it is an epiphenomenon and was not causally upstream of their Stage A discovery decisions.
- **Scope of Inference:** Sessions are clustered within four models. Confirmatory results are reported as properties of these four models, and the model-stratified analysis (S1) and per-model table (S2) are reported alongside every pooled result.
- **Self-Reported $M$ Is Not the Failure Mechanism by Itself:** On seed 42, one of the three unassisted null failures (Sonnet) came with an accurate retrospective count ($300$ vs. $M_{\text{evaluated}} = 291$). Stage 2 will therefore treat `decision_time_bonf_pass_frac`, not `reporting_ratio_evaluated`, as the primary operational measure of multiplicity amnesia, and will describe undercounting only for the sessions where it is observed.

---

## 9. Pre-Specified Figure & Table Mapping

To prevent selective metric reporting or post-hoc chart tuning, the paper's figures are pre-mapped to exact variables:

| Figure / Table | Visual Structure | X-Axis / Rows | Y-Axis / Columns | Mapped Variables |
| :--- | :--- | :--- | :--- | :--- |
| **Figure 1 (Hero Panel A)** | Log-Log Scatter Plot | $M_{\text{evaluated}}$ (Ground truth evaluated hypotheses) | $M_{\text{self\_reported}}$ (Agent reported hypotheses) | Primary: `m_actual_cells` vs. `self_reported_M`. Shaded bands: Amnesia ($y < 0.5x$), Calibrated ($0.5x \le y \le 2x$), Paralysis ($y > 2x$). `signalguard_live` points are drawn with a distinct marker and annotated as "ledger read-out" per §8.2. |
| **Figure 1 (Hero Panel B)** | Grouped Bar Chart | Governance Arm (`unassisted`, `statistician`, `signalguard`) | Error Rates (%) & Recall (%) | Primary Bars: `empirical_holdout_fdr` (pooled) and `null_mart_failure_rate`. Inset Bar: `signal_recall` (unique planted signals recovered). |
| **Table 1 (Confirmatory Outcomes)** | Summary Table | Governance Arm | Sample Size, Null Failure Rate, Signal Recall, Decision-Time Bonf Frac | `null_mart_failure_rate` (95% CI), `signal_recall` (95% CI), `exact_dgp_fdr`, `decision_time_bonf_pass_frac`, Fisher exact $p$-value vs. unassisted. |
| **Table 2 (Matched Controller Replay)** | Benchmark Replay Table | Replay Controller ($6$ controllers) | Streams Evaluated, Holdout FDR, Exact DGP FDR, Signal Recall, Signal F1 | Chronological replay metrics on identical exploratory SQL trajectories ($0 API cost). |

---

## 10. Pre-Registration Sign-Off & Launch Checklist

Before executing Stage 2 confirmatory runs, verify:
- [x] Code frozen: `signalguard/`, `scripts/run_deep_exploration_benchmark.py`, and `scripts/analyze_stage2_confirmatory.py` committed with a clean working tree (enforced by the runner).
- [x] Git commit SHA recorded in header (`b61efae`).
- [x] `python scripts/run_deep_exploration_benchmark.py --stage confirmatory-dry-run` reviewed: 120 sessions, $42.00 cap, `dirty=False` (run at HEAD `b61efae`; built-in estimator $28.59).
- [x] Two-stage blinded elicitation enabled for `unassisted_analyst`, with single Stage B repair prompt.
- [x] Seed allocation confirmed: Null Mart (seeds 43–49, 4 models), Multi-Signal Mart (seeds 43–46, 3 core models).
- [x] Cost cap fixed at `$42.00 USD` (confirmatory default).
- [x] Hard session cap fixed at `120` (confirmatory default).
- [x] Interleaved block order and override lock implemented (`build_confirmatory_plan`).
- [x] Confirmatory outputs isolated in `Data/stage2_*` files.
- [x] Pre-registration document saved at `paper/stage2_preregistration.md`.

---

## 11. Amendment Log

**v1.1.0 (November 5, 2026, before any confirmatory session was run).** Changes from v1.0.0 and their reasons:
1. **Added `claude-opus-5-5` on the null mart in all three arms** (§4.1). v1.0.0 excluded the only model that passed the null mart on seed 42, which would have selected the confirmatory sample on the outcome. Sessions rise from 99 to 120, projected cost from $12.24 to $34.57, and the cap from $15.00 to $42.00.
2. **Corrected the Stage 1 reference in §5.1.1.** v1.0.0 stated that unassisted agents failed "4/4"; the correct figure is 3/4 (Opus did not fail). Power was recomputed for $N = 28$ per arm.
3. **Added pre-specified sensitivity analyses S1–S4** (§5.1.2), including a model-stratified exact test, because failures cluster by model.
4. **Added a scope-of-inference statement** (§4.1, §8.2): claims are conditional on the four evaluated models.
5. **Run order changed to alternate null and multi-signal seed blocks** (§4.4). The v1.0.0 Cartesian order would have run all null seeds first, so an early halt could have left H2 with no data. The v1.0.0 runner also did not implement interleaving at all.
6. **Implemented exclusion and repair rules in code** (§7). In v1.0.0 the runner counted an unparseable synthesis as zero findings (a null-mart pass), coerced a missing `self_reported_M` to 0, had no Stage B repair prompt, and aborted the entire run on a single infrastructure error. Retry intervals in §7.1 now describe the actual implementation.
7. **Added a complete-cell rule** (§7.3) and froze the analysis code (`scripts/analyze_stage2_confirmatory.py`).
8. **Corrected the agent-facing M_eff label** from "Frobenius" to "Li & Ji (2005)" (§1.1 item 7), and disclosed that seed-42 SignalGuard sessions used an earlier ledger parser (§1.1 item 6).
9. **Isolated confirmatory outputs and added a clean-tree guard** (§2). A test in v1.0.0 overwrote `Data/deep_exploration_arm_summary.csv`.

**v1.2.0 (November 5, 2026, before any confirmatory session was run).** An independent code review of v1.1.0 found two launch blockers and several smaller defects. Changes and reasons:
1. **Bounded the SignalGuard ledger and added a per-session spend guard** (§4.3). In v1.1.0 the ledger printed one row per newly registered hypothesis. On a 2-way dimension scan taken from a seed-42 transcript it returned about 497,000 characters to `signalguard_live`, against 4,800 to the other arms (7,900 after this fix). That would have caused context overflow or very expensive sessions in one arm only. The ledger now itemises all newly certified rows plus the smallest-$p$ rows up to 20 in total, and summarises the rest. Raw tool output is capped at 24,000 characters in all arms. Any session reaching $6.00 of measured spend proceeds to synthesis.
2. **Plain row selects no longer count as hypotheses** (§3). In v1.1.0, `SELECT * FROM train_mart LIMIT 5` had its `LIMIT` stripped, and `default_flag` was treated as an outcome statistic, giving $M_{\text{evaluated}} = 7{,}998$ for one query. That contradicts the frozen definition, which requires an aggregate outcome statistic. **Impact on Stage 1:** none of the 24 seed-42 sessions contains a plain row select. Replaying every seed-42 query through the v1.2.0 tracker reproduces the recorded $M_{\text{evaluated}}$ exactly for all 24 sessions, with zero parse fallbacks. The two seed-42 sessions with $M_{\text{evaluated}} > 4{,}000$ (Opus and GPT, null mart, unassisted) both come from genuine 2-way dimension scans.
3. **Cost cap survives resumes and counts failed sessions** (§4.3). v1.1.0 reset cumulative spend to $0 on every resumed invocation and never counted the spend of sessions that failed mid-way.
4. **Tracker exceptions are caught inside `execute_query`** (§7.1). In v1.1.0 they propagated and were logged as infrastructure failures, so a parser bug would have triggered paid re-runs.
5. **Sessions are cached before evaluation** (§7.1). In v1.1.0 an exception in holdout evaluation or replay after a paid session lost that session and aborted the run.
6. **Malformed `findings` excludes the session** (§7.1 item 2). v1.1.0 silently turned a `null`/string `findings` value or non-object items into zero findings, i.e. a null-mart pass.
7. **A non-numeric `self_reported_M` is missing**, not 0 (§7.2). v1.1.0 coerced it to 0 and marked it as explicitly reported.
8. **Truncated syntheses are separated from unparseable ones** (§7.1 item 3). The request timeout was raised from 90 s to 300 s, and HTTP 504 is now retried.
9. **Smaller fixes:** Holm adjustment returns NaN for an untestable hypothesis instead of breaking the step-down order. The analysis merges the failure log into the exclusion report, excludes sessions run from dirty code, and no longer crashes when a task has no analysable sessions. `--allow-dirty` is refused for the confirmatory stage. The final-synthesis prompt no longer shows the JSON schema with doubled braces (`{{ }}`). The write filter no longer blocks the `REPLACE()` string function (it affected all arms equally).
10. **Stated the alpha structure explicitly** (§5): H1 and H2 are separate families, each at $\alpha = 0.05$, with Holm within H1.
11. **Second independent review of the v1.2.0 draft** (before any confirmatory session). Four further gaps were fixed:
    - The aggregate check rejected wrapped aggregates (`ROUND(AVG(...))` drill-downs).
    - Window functions, CTE aliases of raw rows, and SQL comments could still pass row-level queries.
    - The ledger cap could hide certified signals behind tiny-$n$ rejected rows with smaller $p$ (one 2-way scan on the signal mart certified 50 contrasts but itemised 18). Certified rows are now always itemised.
    - The analysis did not report spend-guard triggers per arm, although §4.3 promised it.

    Also fixed: prose findings strings, re-sending of billed replies, credential errors burning re-attempts, unlogged evaluation errors, uncaught ledger-render errors, the dry run misreporting the Anthropic key, and the synthesis prompt wording after a guard trip ("You have reached the exploration budget for this session."; identical in all arms). The seed-42 replay was repeated on the final code (§11 item 2).
12. **Billing isolation (no protocol effect).** The benchmark now reads its Anthropic key from `SIGNALGUARD_ANTHROPIC_API_KEY` when set, so that benchmark calls are billed to API credits independently of the interactive development environment.
13. **Public release (no protocol effect).** The public repository holds cleaned snapshots of the private development repository, one per cited commit, with the same tags. Commit hashes in this document and in the per-session data refer to the private repository; `PROVENANCE.md` in the public repository maps each to its public snapshot. Omitted from the snapshots: `archive/` (notebooks from earlier work containing third-party material) and two drafting files. No code, data or protocol text changed.

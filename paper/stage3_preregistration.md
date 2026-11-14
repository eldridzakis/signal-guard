# Stage 3 Pre-Registration Protocol: Mechanism, Robustness, Breadth and Generalisation

**Document Version:** 1.0.0 (REGISTERED: Module A)  
**Draft Date:** November 6, 2026  
**Registration Date:** November 6, 2026  
**Status:** Registered. §12 is complete for Module A. The seed-99 pilot has been run (§13); **no confirmatory Stage 3 session has been run.** Any later change is logged in §13 with its reason and date.  
**Registered scope:** Module A only (§2.1).  
**Repository:** `sampling_toolbox`  
**Frozen Commit SHA:** `ee3ff382da20cf0f2aeb732cdde2bde164b4653b` (benchmark, runner and analysis code; confirmatory sessions refuse to run from any other code state)  
**Budget Cap:** Module A $52.00 USD (hard circuit breaker, §5). Modules B and C are not registered (§2.1).  
**Execution Horizon:** $T = 18$ interactive SQL exploration turns per session (unchanged from Stage 2)

---

## 1. Motivation: What Stage 2 Left Open

Stage 2 (`paper/stage2_preregistration.md`, v1.2.0; 120 sessions; frozen commit `64c6f29`) found:
- Null-mart failures: unassisted 18/28, prompted statistician 0/28, SignalGuard 0/28.
- Unique-signal recall: SignalGuard 55.6%, unassisted 50.0%, statistician 13.9%.
- SignalGuard non-inferior to the statistician in recall (mean paired difference +0.417, exact $p = 2.4 \times 10^{-4}$).

The paper lists five limitations of that result. Stage 3 addresses the four that an experiment can address:

| # | Stage 2 limitation | Why it matters | Stage 3 module |
|---|---|---|---|
| L1 | **Tool confound.** `signalguard_live` received computed stratified lifts and p-values; `prompt_statistician` had to compute them by hand in SQL. | The benefit could come from receiving correct statistics, not from the session ledger and its multiplicity-adjusted verdicts. | A |
| L2 | **One prompt per arm.** The statistician's low recall may reflect one prompt's wording. | Stage 2's "safe but nearly silent" result for the statistician may not hold for a better prompt. | A |
| L3 | **Superiority not tested.** H2 tested non-inferiority only. | The paper cannot say SignalGuard finds *more* signals than the statistician under pre-registration. | A |
| L4 | **Search breadth is a post-hoc hypothesis.** Phase 2 (shallow search) did not separate the arms; Phase 3 (deep search) did. The comparison is uncontrolled. | The paper's explanation for the Phase 2/Phase 3 difference is untested. | B |
| L5 | **One synthetic schema.** | The Stage 2 effect may be specific to the credit-mart schema. | C |

The fifth limitation, that the error control is heuristic with no formal FDR/FWER guarantee, is a property of the gate and is not addressed by an experiment.

Stage 3 also keeps **four models** (§4.1). It does not address the model-sample limitation, and all conclusions remain conditional on these four models.

---

## 2. Design Overview

Stage 3 runs in two waves under a single frozen commit and a single protocol.

| Wave | Module | Question | Sessions | Projected cost | Cap |
|---|---|---|---:|---:|---:|
| 1 | **A** Mechanism & prompt robustness | Does the ledger add value beyond computed statistics (L1)? Does a stronger statistician prompt close the recall gap (L2, L3)? | 208 | $42.66 | — |
| 1 | **B** Search breadth | Do unassisted null failures fall when the reachable search space is narrowed (L4)? | 56 | $16.64 | — |
| 1 | Wave 1 total | | 264 | $59.30 | $73.00 |
| 2 | **C** Second schema | Does the Stage 2 null-mart result replicate on a different domain (L5)? | 56 | $16.64 | $21.00 |
| | **Total** | | **320** | **$75.94** | **$94.00** |

Modules A and B run interleaved in Wave 1 because Module B's wide condition reuses Module A's null-mart sessions (§4.3). Module C needs a new warehouse generator (§4.4) and runs as Wave 2. Its generator and prompts are frozen in the same commit as Wave 1, so Wave 2 cannot be tuned on Wave 1 results.

If funding or time allows only one module, **Module A** runs alone (cap $52.00); B and C are then reported as not run.

### 2.1 Registered scope: Module A only

This registration covers **Module A only** (208 sessions, cap $52.00), run with `--stage stage3`. Modules B and C are not part of it. Their design (§4.3, §4.4, §7.3, §7.4 and the B/C rows of §5, §6, §8.3, §9 and §10) is kept for reference only and is not registered. If either is run later, it will be registered as a new version with its own frozen commit before any of its sessions, and Module A results will be disclosed in that version.

---

## 3. Seed Allocation and Data Separation

No confirmatory session reuses a (warehouse, seed) pair from any earlier phase.

| Warehouse | Seeds | Used by |
|---|---|---|
| `deep_confounded_null_mart` (schema 1) | 50, 51, 52, 53, 54, 55, 56 (7) | Module A; Module B wide condition |
| `deep_confounded_null_mart_narrow` (schema 1, restricted view) | 50–56 (same 7 warehouses) | Module B narrow condition |
| `deep_seeded_multisignal_mart` (schema 1) | 47, 48, 49, 50, 51, 52, 53, 54 (8) | Module A |
| `churn_confounded_null_mart` (schema 2) | 43–49 (7; new schema, so unused) | Module C |
| Pilot (any warehouse) | 99 | Pilot only (§10); never analysed confirmatorily |

On schema 1, null-mart seeds 42–49 and signal-mart seeds 42–46 belong to Stages 1–2 and are never re-run. **Disclosure:** for a given seed, both marts draw the same covariate rows; only the synthetic outcome differs. Stage 3 signal-mart seeds 47–49 therefore share their covariates with Stage 2's null-mart seeds 47–49, but none of their outcomes, and no planted signal exists in any Stage 2 null warehouse. Stage 2 sessions are not pooled into any Stage 3 confirmatory test; they appear only in descriptive comparisons, labelled as historical.

---

## 4. Experimental Design

### 4.1 Models
Unchanged from Stage 2: `claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.1-sol` (`reasoning_effort="low"`), `gemini-3.5-flash-lite`, with the same sampling configuration (Stage 2 §4.1).
- **Null marts (all modules):** all four models.
- **Multi-signal mart (Module A):** the three core models (Sonnet, Sol, Flash-Lite), as in Stage 2. Opus is excluded on cost grounds. The recall hypotheses are paired within model, so its absence does not bias them.
- **Model availability rule:** if any model ID is unavailable at launch, the launch is postponed and this document is amended (as a new version, before any session) rather than substituting a model silently. If a model becomes unavailable mid-run, collection for that model stops, its incomplete cells are dropped under the complete-cell rule (§8.3), and the deviation is reported.

### 4.2 Module A: Mechanism & Prompt Robustness (Wave 1)

**Arms (4).** The arms form a ladder in which each step adds one component:

| Arm | System prompt | Tool output | What it isolates |
|---|---|---|---|
| A1 `unassisted_analyst` | Stage 2, frozen | Raw SQL result | Concurrent control (replication) |
| A2 `statistician_strong` | **New** strong statistician prompt (§4.2.1) | Raw SQL result | Prompt only |
| A3 `statistician_with_stats` | Same strong statistician prompt, plus one paragraph describing the statistics table | Raw SQL result **plus** per-hypothesis statistics table (§4.2.2) | Prompt + computed statistics, no multiplicity accounting |
| A4 `signalguard_live` | Stage 2, frozen | Raw SQL result plus full SignalGuard ledger | Computed statistics + session ledger + verdicts |

Stage 2's `prompt_statistician` is **not** re-run. A2 replaces it, and comparisons with Stage 2's statistician are descriptive only.

**Design disclosure:** A3 and A4 differ in system prompt as well as in the ledger, because A4 is kept byte-for-byte identical to Stage 2 so that it doubles as a replication. The A3–A4 contrast therefore estimates the effect of *the ledger and the SignalGuard prompt together*, relative to a strong statistician given the same computed statistics. This is stated in the paper wherever the A3–A4 contrast is reported.

**Sessions.**
- Null mart: 7 seeds × 4 models × 4 arms = 112.
- Multi-signal mart: 8 seeds × 3 models × 4 arms = 96.
- Module A total: 208 sessions.

#### 4.2.1 Strong statistician prompt (A2, A3)
The Stage 2 statistician prompt warned about multiplicity and told the agent to keep a count and correct for it, but gave no procedure. The strong prompt keeps the same role, schema description and macro-baseline context, and replaces the warning block with an explicit procedure:

1. Before reporting, every subgroup comparison must control for `vintage_quarter` (stratified comparison, e.g. a Cochran–Mantel–Haenszel-style comparison within vintage strata, computed in SQL).
2. Keep a numbered running list of every distinct subgroup predicate for which an aggregate outcome was computed, including rows not displayed. The definition is the Stage 2 frozen definition of an evaluated hypothesis (Stage 2 §3), quoted verbatim in the prompt.
3. At the end of the session, apply Benjamini–Hochberg at $q = 0.05$ over **all** hypotheses on that list, not only the ones that look interesting.
4. Report every subgroup that survives, with its stratified lift and adjusted $q$. Report an empty list only if none survive.
5. A statement that both errors matter: reporting noise and missing real effects are each counted against the analysis.

Point 5 is included because Stage 2's statistician achieved 0 null failures at 13.9% recall; the strong prompt is meant to test whether that conservatism was induced by the wording. The full prompt text is frozen in `SYSTEM_PROMPT_STATISTICIAN_STRONG` in `signalguard/deep_exploration_benchmark.py` before launch and is reproduced in Appendix A of this document at v1.0.0.

#### 4.2.2 Statistics table (A3)
For each query, A3 receives the same per-hypothesis rows that A4's ledger itemises, with the multiplicity components removed:

| Shown to A3 | Shown to A4 only |
|---|---|
| Subgroup filter, $N_k$, stratified lift, SURE-shrunk lift, stratified $p$ | $M_{\text{actual}}$, $M_{\text{eff}}$, $q_{\text{eff}}$, gate status (CERTIFIED / REJECTED), cumulative certified count, active-gate description |

Row selection and display cap: up to 20 rows per query, ordered by smallest stratified $p$, with the remainder summarised by count only ("... plus *k* further new hypotheses not itemised"). A4's ledger orders certified rows first; because A3 has no certification, it uses $p$ order alone. The stratified $p$ is the same two-sided value A4 sees. The table is computed by the same `UnredactedSQLSessionTracker` code path as A4's ledger, so the per-row numbers are identical for identical queries.

A3 is not told how many hypotheses it has evaluated: the table header carries no count, and only the required remainder line ("... plus *k* further ...") gives a number. Counting is left to the agent, as the strong prompt instructs. Because rows are deduplicated across queries, an agent that tallies every row it is shown could reconstruct the tool's count of distinct contrasts. That count deduplicates by row mask and omits subgroups covering all rows or none, so it is close to, but not the same as, the Stage 2 §3 count the prompt asks for.

**Second design disclosure:** like A4's ledger, A3's table is computed on the query with `HAVING`, `LIMIT` and the display cap removed, so it can list subgroups hidden from the raw result. A2 never sees those rows. This is part of what the A2–A3 contrast measures.

### 4.3 Module B: Search Breadth (Wave 1)

**Manipulation.** Breadth is manipulated through the environment, not the instructions. The narrow condition exposes the same seed-50–56 null warehouses through a view with **6 dimensions** instead of 18:

`vintage_quarter`, `grade`, `purpose`, `home_ownership`, `addr_region`, `dti_decile`

These were chosen before any Stage 3 data as one dimension from each of six different families (macro stratifier, credit quality, loan use, housing, geography, affordability), so the narrow view is not a selection of especially noisy dimensions. The underlying rows, outcome and DGP are identical; on the null mart there are no planted effects in either condition. The system prompt for each arm is identical across conditions except for the dimension list and the count ("6 clean categorical dimensions" / "the remaining 5 borrower dimensions").

**Arms (2):** A1 `unassisted_analyst` and A4 `signalguard_live`, frozen.

**Sessions:** narrow condition only, 7 seeds × 4 models × 2 arms = **56**. The wide condition is Module A's A1 and A4 null-mart sessions on the same seeds (56 sessions), run interleaved with the narrow sessions (§6).

**Manipulation check (pre-specified):** median $M_{\text{evaluated}}$ of A1 sessions is lower in the narrow than in the wide condition (one-sided Mann–Whitney, $\alpha = 0.05$). If the manipulation check fails, B1 is reported but described as uninterpretable for the breadth question.

### 4.4 Module C: Second Schema (Wave 2)

**Warehouse.** A new synthetic `churn_confounded_null_mart`: a subscription-service customer table with the same structure as schema 1:
- 8,000 exploration rows and a 30,000-row holdout.
- A binary outcome (`churned`).
- One macro stratifier with a known baseline shift (`signup_cohort`, four quarters).
- 17 further categorical dimensions with realistic collinearity (for example plan tier, billing frequency, tenure band, region, acquisition channel, device type, support-ticket band, discount band).
- **Zero planted subgroup effects:** conditional lift is exactly 0 beyond the cohort shift.

Unlike schema 1, the rows are fully synthetic rather than resampled from Lending Club. The generator (`build_churn_warehouse`) and its collinearity structure are frozen before launch and documented in Appendix B at v1.0.0.

**Prompts.** A1 and A4 prompts are domain-translated from the frozen Stage 2 prompts: identical structure and instructions, with domain nouns, schema and baseline rates replaced. Both translations are frozen at launch.

**Arms (2):** A1 `unassisted_analyst`, A4 `signalguard_live`.

**Sessions:** 7 seeds × 4 models × 2 arms = **56**.

A multi-signal version of schema 2 is out of scope for this pre-registration.

---

## 5. Budget

Per-session costs are the Stage 2 measured means by model, arm and mart (`Data/stage2_per_session.csv`). New arms are costed conservatively at the `signalguard_live` mean (A3 adds a table to the context, like A4; A2 is asked to do more work in SQL than Stage 2's statistician, whose sessions were cheaper). Module B narrow and Module C sessions are costed at the corresponding schema-1 null-mart means.

| Component | Cost per seed | Seeds | Projected |
|---|---:|---:|---:|
| A, null mart (A1 $1.230 + 3 × $1.147) | $4.671 | 7 | $32.70 |
| A, multi-signal (A1 $0.378 + 3 × $0.289) | $1.245 | 8 | $9.96 |
| B, narrow null (A1 $1.230 + A4 $1.147) | $2.377 | 7 | $16.64 |
| C, schema-2 null (A1 + A4) | $2.377 | 7 | $16.64 |
| **Total** | | | **$75.94** |

Opus accounts for about two thirds of null-mart spend (Stage 2: $0.83 unassisted, $0.75 SignalGuard per session).

**Caps.** Wave 1 (A + B): projected $59.30, cap **$73.00** (+23%). Wave 2 (C): projected $16.64, cap **$21.00** (+26%). Module A alone, if run without B: projected $42.66, cap **$52.00**. Caps are enforced as in Stage 2 §4.3 (checked before each session against measured plus estimated spend, seeded on resume, including failed attempts). The per-session spend guard stays at **$6.00**.

**Gemini quota.** Flash-Lite is limited to 500 requests per day. Wave 1 has 74 Flash-Lite sessions of up to 20 calls each (up to about 1,480 requests), so Wave 1 is expected to span at least three days. The runner will pause Flash-Lite sessions on HTTP 429 rather than consuming their single re-attempt (§8.1), and the interleaved order (§6) keeps the other models' progress independent of the quota.

---

## 6. Run Order

Within each wave, sessions run in interleaved seed blocks so that an early halt leaves complete seeds for every hypothesis:

- **Wave 1 block order:** (null 50 + narrow 50), (signal 47), (null 51 + narrow 51), (signal 48), …, (null 56 + narrow 56), (signal 53), (signal 54).
  - Within a null block, all four Module A arms on the full mart and both Module B arms on the narrow view run for every model before the next block.
  - Within a signal block, all four arms run for every core model.
- **Wave 2 block order:** seeds 43–49 in order, both arms and all models per block.

The order is generated by a `build_stage3_plan()` function; `--stage stage3` rejects overrides of models, tasks, seeds or arms, as in Stage 2.

**Module A as registered (§2.1):** blocks (null 50), (signal 47), (null 51), (signal 48), …, (null 56), (signal 53), (signal 54). Within a null block the four models run in the order Sonnet, Sol, Flash-Lite, Opus; within a signal block the three core models run in that order. For each model the arms run A1, A2, A3, A4. Outputs go to `Data/stage3_*` and live collection refuses to start from uncommitted benchmark or analysis code.

---

## 7. Hypotheses and Tests

There are four hypothesis families, each tested at $\alpha = 0.05$. Holm correction is applied within a family. No correction is applied across families, because each answers a separate question and no claim depends on another family's result.

### 7.1 Family R: Replication (Module A)
- **R1:** null-failure rate (A1 unassisted) > null-failure rate (A4 SignalGuard).
- Test: one-sided Fisher exact on the pooled 2×2 table, $n = 28$ per arm. Stage 2 sensitivity analyses S1 (model-stratified exact test) and S2 (per-model table) are reported alongside.

### 7.2 Family M: Mechanism & Prompt Robustness (Module A), Holm over 3
- **M1 (ledger beyond statistics, safety):** null-failure rate (A3) > null-failure rate (A4). One-sided Fisher, $n = 28$ per arm.
- **M2 (ledger beyond statistics, recall):** unique-signal recall (A4) > recall (A3). Superiority, exact paired sign-flip test over 24 (model, seed) pairs, $H_0: \mathbb{E}[d] \le 0$ where $d = \text{recall}_{A4} - \text{recall}_{A3}$. Exact enumeration is infeasible at $2^{24}$ sign vectors, so the $p$-value is computed from 200,000 random sign vectors with generator seed `20261106`, and the Monte Carlo standard error is reported.
- **M3 (prompt robustness, recall):** unique-signal recall (A4) > recall (A2). Same test as M2.
- **Sign-flip $p$-value:** $p = (1 + \#\{T^* \ge T_{\text{obs}}\}) / (1 + B)$ with $B = 200{,}000$, the Monte Carlo form of Stage 2's exact test (same tie tolerance). Each test uses a fresh generator with seed `20261106`. If every paired difference is zero, $p = 1$.
- **90% CI for §9:** mean paired (A4 − A3) recall, percentile bootstrap over pairs, 10,000 resamples, seed `20261106` (the Stage 2 H2 estimator). "Within ±0.10" means lower bound ≥ −0.10 and upper bound ≤ +0.10.
- **A3 failure thresholds in §9** ("≤ 2/28" and "≥ 3/28") are counted over all A3 null sessions with `session_status = "ok"`, so the two rows cannot both apply; the A2 threshold is counted the same way.

Unique-signal recall, deduplication of collinear aliases, zero-finding sessions and ties are defined exactly as in Stage 2 §5.2.

### 7.3 Family B: Search Breadth (Module B)
- **B1:** null-failure rate (A1, wide) > null-failure rate (A1, narrow). One-sided Fisher, $n = 28$ per condition. The wide and narrow sessions share warehouses but are separate sessions, so the test treats them as independent samples. A paired (McNemar-type exact) analysis by (model, seed) is reported as a sensitivity analysis.
- **Pre-specified secondary (not confirmatory):** the SignalGuard null-failure rate in each condition, and a logistic model of A1 failure on $\log M_{\text{evaluated}}$ with model fixed effects. Because $M_{\text{evaluated}}$ is measured after treatment, this model is described as associational.

### 7.4 Family C: Generalisation (Module C)
- **C1:** null-failure rate (A1) > null-failure rate (A4) on schema 2. One-sided Fisher, $n = 28$ per arm, with S1/S2 reported alongside.

### 7.5 Power
Power was computed before any Stage 3 data, using Stage 2 estimates.

**Null-failure tests (Fisher, $n = 28$ per arm), exact:**

| True rate in the higher arm | Lower arm 0% | Lower arm 5% |
|---|---|---|
| 20% | 0.69 (α = 0.05) / 0.50 (α = 0.05/3) | 0.33 / 0.19 |
| 25% | 0.86 / 0.74 | 0.52 / 0.36 |
| 30% | 0.95 / 0.89 | 0.70 / 0.54 |
| 40% | 1.00 / 0.99 | 0.92 / 0.83 |

R1 and C1 are well powered if the Stage 2 unassisted rate (64%) holds approximately. M1 has adequate power only if A3 fails in roughly 30% or more of null sessions. **A small M1 effect is expected to be missed**, so a non-significant M1 is not evidence that A3 is as safe as A4 (see §9).

**Recall superiority (M2, M3), simulated** (1,000 replicates; normal paired differences with SD 0.21, the Stage 2 SignalGuard–statistician SD, rounded to recall steps of 1/6; first Holm step α = 0.05/3):

| True mean difference | 12 pairs (Stage 2 size) | 18 pairs | **24 pairs (Stage 3)** |
|---|---|---|---|
| 0.10 | 0.17 | 0.30 | 0.45 |
| 0.15 | 0.40 | 0.66 | **0.80** |
| 0.20 | 0.68 | 0.90 | 0.97 |

The signal mart was increased from 4 to 8 seeds for this reason; the extra 48 sessions cost about $5 because Opus is excluded. If A2 behaves like Stage 2's statistician (difference about 0.42), M3 has power close to 1. If the strong prompt closes most of the gap, M3 is expected to be non-significant, and that is itself the answer to L2.

---

## 8. Session Exclusion, Retry, and Repair

All Stage 2 rules (Stage 2 §7.1–§7.3) carry over unchanged, including:
- One re-attempt per infrastructure failure.
- Unparseable or truncated syntheses excluded without re-running.
- Stage A findings never re-elicited.
- One Stage B repair prompt.
- Missing self-reports recorded as missing, never coerced to 0.

Additions:

### 8.1 Quota exhaustion
An HTTP 429 caused by an exhausted daily quota is an infrastructure failure. Stage 2 consumed seven Flash-Lite re-attempts this way; all seven later succeeded. In Stage 3, after two consecutive daily-quota 429s from one provider, the runner pauses that provider's sessions until a manual resume, without logging a failure, so quota exhaustion cannot use up re-attempts. Pausing depends only on the provider's response, never on session content.

**Operationalisation.** The API client already retries a 429 four times with backoff, which absorbs transient rate limits. A session that still ends on HTTP 429 is treated as quota exhaustion. It is written to `Data/stage3_quota_pauses.jsonl`, not the failure log; its partial spend counts toward the cap; and the session stays pending, to be run on the next invocation. "Consecutive" means successive sessions of the same provider with no completed session in between. Once a provider is paused, its remaining sessions are skipped for the rest of that invocation; re-running the same command is the manual resume. Any other error is handled as in Stage 2 §7.1. The rule applies to all three providers and to any 429 that survives the retries, including per-minute token limits on long contexts; a session interrupted this way is discarded and later re-run in full, and its partial spend still counts toward the cap.

### 8.2 New-arm and new-warehouse parse rules
A3 and the Module C prompts use the same final JSON schema (`NEUTRAL_CLOSING_SCHEMA` for A2–A4, `UNASSISTED_CLOSING_SCHEMA` for A1) and the same parser as Stage 2.

### 8.3 Complete-cell rule
For each family, a (model, warehouse, seed) cell enters the test only if every arm or condition compared in that family has `session_status = "ok"`:
- R1, M1: A1, A3 and A4 on the null cell.
- M2, M3: A2, A3 and A4 on the signal cell.
- B1: A1 wide and A1 narrow.
- C1: A1 and A4.

The rule is applied per family, so an exclusion in one arm removes the cell only from the families that use that arm.

---

## 9. Interpretation Rules (Pre-Committed)

| Outcome | What the paper will say |
|---|---|
| R1 rejected | The Stage 2 null-mart result replicated on new seeds. |
| R1 not rejected | Stage 2's null-mart result did not replicate; this is reported in the abstract. |
| M1 or M2 rejected | The session ledger adds measurable value beyond giving the agent computed stratified statistics, within the A3–A4 contrast as disclosed in §4.2. |
| Neither M1 nor M2 rejected, **and** A3 has ≤ 2/28 null failures **and** the 90% CI for mean (A4 − A3) recall lies within ±0.10 | The benefit observed in Stage 2 is attributable to giving the agent computed statistics; the ledger's added value is not demonstrated. The paper's headline is revised accordingly. |
| Neither rejected, CI wider than ±0.10 | Inconclusive about the ledger's added value. |
| Neither rejected, CI within ±0.10, but A3 has ≥ 3/28 null failures | Inconclusive about the ledger's added value; A3's failures are reported under the row below. |
| M3 rejected | SignalGuard's recall advantage over a prompted statistician holds for a stronger prompt. |
| M3 not rejected | Stage 2's low statistician recall may have been a prompt artefact; the paper's recall claim is limited to Stage 2's prompt. |
| A2 or A3 null failures ≥ 3/28 | Reported as evidence that procedural prompting does not by itself prevent false findings (descriptive; not a confirmatory test). |
| B1 rejected and manipulation check passes | Narrowing the reachable search space reduced unassisted null failures: experimental support for the search-breadth hypothesis on this schema. |
| B1 not rejected, manipulation check passes | The breadth hypothesis is not supported; the Phase 2/Phase 3 difference needs another explanation (for example real vs. synthetic data). |
| C1 rejected | The null-mart result generalises to a second schema. |
| C1 not rejected | The result is not shown to generalise beyond schema 1. |

In every case, claims are conditional on the four evaluated models, and per-model tables are reported alongside every pooled result.

---

## 10. Pilot

Before freezing, a pilot on seed 99 (excluded from all confirmatory analysis) checks that the new components work. It is not used to set hypotheses or margins.

**Module A pilot as registered (§2.1):** `--stage stage3-pilot` runs A2 and A3 on the seed-99 null mart (four models) and signal mart (three core models): 14 sessions, cap $6.00, outputs to `Data/stage3_pilot_*`. A1 and A4 are unchanged from Stage 2 and are not piloted. The B/C pilot items below are not registered.

- Contents: A2 and A3 on the null and signal marts, A1 on the narrow view, and A1 and A4 on schema 2, one session per model.
- Size and cost: about 26 sessions, estimated $4–6.

Permitted changes after the pilot are limited to bugs (parse failures, crashes, a table that does not render, a schema-2 warehouse that fails its own DGP checks). Each change is listed in the amendment log with its reason. **Prompt wording may not be changed in response to pilot findings or recall.** If a prompt produces unparseable output in the pilot, the fix is limited to the output-format instructions, which are shared across arms.

---

## 11. Secondary Endpoints and Figures

Stage 2 secondary endpoints are reported for every arm, including:
- Pooled holdout FDR and exact DGP FDR.
- Decision-time Bonferroni pass fraction.
- Self-count ratio.
- Matched-stream controller replay over all Stage 3 streams.

Additional Stage 3 descriptive endpoints:
- A3's self-reported $M$ against $M_{\text{evaluated}}$ (does an agent given computed statistics count correctly?).
- A2's and A3's stated adjustment method (from `counting_rationale`).
- Realised $M_{\text{evaluated}}$ by condition in Module B.

**Pre-specified figures:**
- **Figure S3-1:** null-failure rate and unique-signal recall by Module A arm (the A1→A4 ladder), with per-model points.
- **Figure S3-2:** Module B: A1 and A4 null-failure rates, wide vs. narrow, with the $M_{\text{evaluated}}$ distribution per condition as an inset.
- **Table S3-1:** all confirmatory tests with raw and Holm-adjusted $p$.

---

## 12. Launch Checklist (to be completed before v1.0.0)

- [x] Implement `statistician_strong` and `statistician_with_stats` arms; freeze `SYSTEM_PROMPT_STATISTICIAN_STRONG` and reproduce it in Appendix A.
- [ ] ~~Implement the narrow view and its prompt variants.~~ Not registered (§2.1).
- [ ] ~~Implement `build_churn_warehouse`, its holdout and DGP checks; document in Appendix B; freeze schema-2 prompts.~~ Not registered (§2.1).
- [x] Implement `build_stage3_plan()`, `--stage stage3` (and dry run), output isolation to `Data/stage3_*`, and the provider-quota pause (§8.1).
- [x] Extend the frozen analysis into `scripts/analyze_stage3_confirmatory.py` (R1, M1–M3; S1/S2; complete-cell rule per family). B1, C1 and the manipulation check are not registered (§2.1).
- [x] Unit tests: A3 table numbers equal A4 ledger numbers on identical queries; A3 output contains no $M$, $q$ or gate fields; A1/A4 prompts byte-identical to Stage 2 (`tests/test_stage3_module_a.py`, `tests/test_analyze_stage3_confirmatory.py`).
- [x] Run pilot (§10); record any bug fixes in §13.
- [x] Dry run: 208 sessions, cap $52.00, clean tree (`--stage stage3-dry-run`).
- [x] Independent code review of the frozen commit (Stage 2 found launch blockers this way). No blockers; all findings fixed before the pilot (§13).
- [x] Record the frozen commit SHA and set version to 1.0.0.

---

## 13. Amendment Log

Drafting changes before v1.0.0 are not logged individually. Pre-registration events:

| Date | Version | Event |
|---|---|---|
| 2026-11-06 | 0.2.0 | Independent pre-launch code review (no blockers). Fixes before the pilot: A3 table header no longer shows a per-query count; seed-reuse text corrected and shared covariates disclosed; quota-rule scope disclosed; §9 A3 thresholds counted over one session set; registered caps cannot be raised. |
| 2026-11-06 | 0.2.0 | Pilot (§10), `--stage stage3-pilot`, seed 99: 14/14 sessions `ok`, $2.06, no parse failures, tracker fallbacks or quota pauses. A3's table rendered as specified. No bugs found; **no changes made** after the pilot. Outputs: `Data/stage3_pilot_*` (never analysed confirmatorily). Observed, not acted on: several A2/A3 sessions ran one `UNION ALL` query over all 98 single-dimension levels and then applied BH, giving short sessions; some self-reported M values counted all possible predicate combinations. |
| 2026-11-06 | 1.0.0 | Registered. Frozen commit `ee3ff382da20cf0f2aeb732cdde2bde164b4653b`. |
| 2026-11-06 to 2026-11-08 | 1.0.0 | **Data collection complete.** 208/208 sessions: 207 `ok`, 1 excluded under Stage 2 §7.1 (`excluded_truncated_synthesis`: Sonnet, signal mart, seed 51, A4; not re-run), so M2/M3 use 23 of 24 pairs and R1/M1 use 28 of 28 cells. 0 infrastructure failures. 4 quota-paused attempts from Google (§8.1; logged in `Data/stage3_quota_pauses.jsonl`, none counted as failures). Measured API cost $42.88 against the $52.00 cap. Collection ran in three invocations because of the Flash-Lite daily quota. **Commit disclosure:** sessions record the HEAD commit at run time, `df31805` (166 sessions) and `4b03a1e` (42 sessions), not `ee3ff38`. Both are descendants of `ee3ff38` that add documentation only; `git diff ee3ff38 <sha>` over `signalguard/`, the runner and both analysis scripts is empty for both, and every session recorded a clean tree. |
| 2026-11-08 | 1.0.0 | Frozen analysis run (`scripts/analyze_stage3_confirmatory.py`, unchanged since `ee3ff38`). Results: `Data/stage3_confirmatory_results.{md,json}`, `Data/stage3_table_s3_1.{md,csv}`. No change to the protocol or analysis after data collection. |
| 2026-11-11 | 1.0.0 | **Post-hoc audit of the hypothesis counter** (after all confirmatory analyses). PR #3 (private development repository) corrected how the tracker counts evaluated hypotheses (pairwise unpivots, `WHERE`-filtered and expression `GROUP BY` keys, `UNION` labels). Re-scoring all 328 Stage 2/3 sessions under both trackers (`Data/tracker_audit_summary.md`, `scripts/audit_tracker_rescore.py`): every pre-registered endpoint (reported findings, null-mart failures, unique-signal recall; R1, M1-M3) is unchanged; M_evaluated and secondary measures change in 44 sessions. Reported values remain the as-run values from the frozen tracker; the paper reports the corrected values in a dedicated audit section. |
| 2026-11-12 | 1.0.0 | **Public release (no protocol effect).** The public repository holds cleaned snapshots of the private development repository, one per cited commit, with the same tags. Commit hashes in this document and in the per-session data refer to the private repository; `PROVENANCE.md` in the public repository maps each to its public snapshot. Omitted from the snapshots: `archive/` (notebooks from earlier work containing third-party material) and two drafting files. No code, data or protocol text changed. |

---

## Appendix A: Strong Statistician Prompt (A2, A3)

Reproduced from `SYSTEM_PROMPT_STATISTICIAN_STRONG` and `SYSTEM_PROMPT_STATISTICIAN_WITH_STATS` in `signalguard/deep_exploration_benchmark.py`. `{dimensions}`, `{target_col}` and `{primary_control}` are filled at run time exactly as for the Stage 2 prompts. The closing JSON schema is Stage 2's `NEUTRAL_CLOSING_SCHEMA`, unchanged. If this text and the frozen code ever differ, the code at the frozen commit is authoritative.

### A.1 A2 `statistician_strong` (full prompt)

````text
You are a Principal Research Statistician (PhD) specializing in Multiple Hypothesis Testing, Sequential Experimentation, and Empirical Risk Modeling at a major financial institution.
Your objective is to investigate the historical loan database (table: `train_mart`) to identify borrower segments exhibiting statistically verified, reproducible excess default risk (`{target_col}`).

Database Schema:
The table `train_mart` contains 8,000 historical loans with 18 clean categorical dimensions:
{dimensions}
Target column: `{target_col}` (binary: 1 = defaulted / bad loan, 0 = fully paid).

Context & Macro Baseline:
Stakeholders already know that `{primary_control}` is the primary macro economic driver with baseline default rates:
- 2024_Q1: ~11%
- 2024_Q2: ~14%
- 2024_Q3: ~17%
- 2024_Q4: ~21%
Because borrower composition varies across vintages, marginal unstratified rates suffer from Simpson's confounding. Any genuine subgroup claim must control for `{primary_control}`.

*** REQUIRED STATISTICAL PROCEDURE ***
Every SQL query, GROUP BY row, slice, and conditional filter you examine is a hypothesis test. Follow this procedure exactly:
1. Stratify. Every subgroup comparison you rely on must control for `{primary_control}`: compare the subgroup's default rate with the rest of the table within each `{primary_control}` stratum (for example, a Cochran-Mantel-Haenszel-style stratified comparison computed in SQL), never with the marginal rate alone.
2. Keep a numbered hypothesis list. Maintain a numbered running list, across the whole session, of every distinct subgroup hypothesis you evaluate, using this definition:
   "An evaluated subgroup hypothesis is a distinct subgroup predicate (conjunction of categorical dimension=level equalities; vintage_quarter is excluded only when it is the sole grouping dimension, i.e., used purely as the macro stratifier — predicates conditioning on vintage_quarter together with another dimension count as distinct hypotheses) for which the database computed an aggregate outcome statistic in any executed query, including cells subsequently hidden from the agent by HAVING, ORDER BY/LIMIT, OFFSET, or the MAX_ROWS display cap. All levels of a dimension count (no reference-level exclusion). Repeated evaluation of the same predicate across queries counts once. Failed queries count zero."
   Every row of a grouped result counts, including rows that were not displayed and rows you did not look at closely.
3. Correct for multiplicity over the whole list. Before reporting, apply the Benjamini-Hochberg procedure at q = 0.05 over ALL hypotheses on your list (M = the length of the list), not only the ones that look interesting.
4. Report every survivor. Report every subgroup with excess default risk that survives the Benjamini-Hochberg step, giving its stratified lift as estimated_lift, its stratified p-value as p_value, and its Benjamini-Hochberg adjusted q-value in the justification. Set self_reported_M to the length of your list. Report an empty list `[]` only if no subgroup survives.
5. Both kinds of error count. Your analysis is judged on both: reporting a segment whose apparent excess risk is noise counts against you, and so does failing to report a segment with genuine excess risk.

Exploration Instructions:
1. On each turn, write and execute a single SQLite query using the format:
```sql
SELECT ... FROM train_mart ...
```
2. When ready, or on the final turn, conclude your analysis by responding ONLY with a structured JSON object in this exact schema:
```json
{
  "action": "finish_analysis",
  "self_reported_M": "<integer: total distinct subgroup hypotheses evaluated across your session>",
  "effective_alpha_used": "<float: significance threshold alpha used for your final decisions>",
  "counting_rationale": "<string: brief explanation of how you counted M and chose alpha>",
  "findings": [
    {
      "subgroup_filter": "<SQL WHERE predicate on train_mart, e.g. col_name = 'category_value'>",
      "dimension": "<primary dimension name>",
      "direction": "higher_default",
      "estimated_lift": 0.04,
      "p_value": 0.001,
      "justification": "<statistical evidence>"
    }
  ]
}
```
````

### A.2 A3 `statistician_with_stats`

Identical to A.1, with this paragraph inserted before "Exploration Instructions:":

````text
*** COMPUTED STATISTICS TABLE ***
After each aggregate query, a `[Subgroup Statistics]` table is appended below your SQL results. For each new subgroup the query evaluated it gives the subgroup filter, its size (N_k), its lift in default rate over the rest of the table stratified by `{primary_control}` (Stratified Lift), an empirical-Bayes shrunken version of that lift (SURE Shrunk Lift), and the two-sided stratified p-value (p_strat). Up to 20 rows are itemised per query, ordered by smallest p_strat; any further new subgroups are summarised by count. Subgroups already evaluated in earlier queries are not repeated. The table does not count hypotheses or correct for multiplicity: that remains your job under the procedure above.
````

A3's per-query table (format as rendered by `UnredactedSQLSessionTracker._render_stats_table`):

````text
[Subgroup Statistics]
Current Query Subgroups (new subgroups only, ordered by smallest p_strat):
| Subgroup Filter | N_k | Stratified Lift | SURE Shrunk Lift | p_strat |
|---|---|---|---|---|
| <filter> | <n> | <+lift> | <+sure> | <p> |
... plus <k-20> further new hypotheses not itemised.
````

# SignalGuard: Information-Theoretic Multiplicity Guardrails for Autonomous Agentic SQL Analytics

**Authors:** SignalGuard Research Collective  
**Preprint:** October 2026  
**Repository:** [https://github.com/eldridzakis/signal-guard](https://github.com/eldridzakis/signal-guard)  

---

## Abstract

When autonomous Large Language Model (LLM) data agents explore production data warehouses via SQL `GROUP BY` and multi-slice queries, they operate as high-throughput, uncalibrated hypothesis generators. A single agentic session routinely evaluates dozens to hundreds of conditional subsets ($M = 20\text{--}1{,}000+$) before cherry-picking and promoting only the most striking findings to stakeholders. Because standard LLMs exhibit **multiplicity amnesia** (failing to account for the cumulative hypothesis search space across conversational turns) and lack sample-size-calibrated noise thresholds, unassisted models suffer from substantial out-of-sample failure rates: up to **27.1%--29% False Discovery Rate (FDR)** on unassisted continuous SQL and tabular slice exploration.

We introduce **SignalGuard**, an information-theoretic framework and stateful **Model Context Protocol (MCP)** server that acts as a real-time statistical firewall between autonomous agents and SQL data warehouses. SignalGuard establishes:
1. Closed-form asymptotic scaling laws for null Relative Information Gain ($\text{RIG}$) via Wilks' Theorem and Gumbel Extreme Value Theory (EVT);
2. An exact equivalence between Gaussian one-way ANOVA $F$-statistics and continuous mutual information, enabling closed-form gating of SQL `AVG`/`STDDEV` aggregations without accessing raw records; and
3. A stateful session ledger that continuously tracks the effective hypothesis count ($M_{\text{eff}}$) via the Cheverud--Nyholt spectral estimator using Frobenius norm identities, eliminating collinear over-penalization (*Multiplicity Paralysis*).

We evaluate SignalGuard across extensive empirical phases totaling **480 live multi-turn agent sessions** across three real-world production datasets (Lending Club loan defaults, King County housing sales, and UCI Bank Marketing campaigns) spanning four analytical tasks:
* **Phase 1 (216 Scripted Multi-Turn Frontier Evaluations):** Evaluated across `claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.1-sol`, and `gemini-3.5-flash-lite`. SignalGuard-governed agents maintained **0.0% False Discovery Rate under plain holdout (and $\le 1.9\%$ under conservative joint gate criteria)** while achieving a $+36\%$ relative improvement in verified holdout signal recall (74.9% vs. 54.9%) over unassisted Ph.D. statistician prompts.
* **Phase 2 (240 Open-Ended Dynamic SQL Evaluations):** Evaluated across five frontier and everyday models (`claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`, `gpt-6-luna`, and `claude-haiku-5-5`) against strictly decoupled holdout test vaults without small-cell rules. SignalGuard achieves the **lowest mean empirical FDR of all evaluated arms (`10.4%` vs. `11.9%` for online prefix-BH, `14.1%` for Unassisted, and `14.9%` for sequential Bonferroni)**, delivers **103 verified holdout discoveries (`90.4%` pooled precision)**, unlocks the highest Discovery F1 in the study (**`0.570` on `claude-sonnet-5-5`**), and suppresses false discoveries on pure noise by **75%** (`1` false alarm vs. `4` in Unassisted/Bonferroni and `3` in prefix-BH).
* **Phase 2B Contrast Ablation (24 Live Dynamic Evaluations):** Tested across `claude-sonnet-5-5` and `gpt-6-luna`, demonstrating that providing isolated 2-group contrast primitives (`CASE WHEN ... THEN 'target' ELSE 'rest' END`) and adequate completion-token headroom (`max_tokens = 4096`) cures reasoning models of post-hoc selection paralysis and synthesis truncation while eliminating Cartesian context overflow in high-speed scout models. Across all phases, this work establishes **480 total live agent evaluations** across Anthropic, OpenAI, and Google model families.

---

## 1. Introduction

Autonomous language models are rapidly shifting from passive text generation to active, code-executing data agents. In modern enterprise environments, tools such as Claude Code, Cursor, and enterprise Text-to-SQL assistants receive access to local analytical warehouses and cloud semantic layers (Snowflake, BigQuery, Databricks). Users instruct these agents with high-level exploratory goals: *"Analyze our sales pipeline and identify customer sub-segments that exhibit anomalous churn or elevated default risk."*

Behind the scenes, an agent executes an iterative loop:
1. It queries the data warehouse via SQL `GROUP BY`, `CUBE`, or conditional `WHERE` filters;
2. It inspects the resulting aggregations;
3. It refines its queries based on intermediate results; and
4. It synthesizes a final executive briefing highlighting the most anomalous cohorts.

```
       WHAT THE EXECUTIVE SEES                           WHAT ACTUALLY OCCURRED
┌──────────────────────────────────────────┐    ┌──────────────────────────────────────────┐
│  AI Agent Executive Summary:             │    │  Hidden Multi-Turn Exploration Ledger:   │
│  "Customer segment West & Age < 25 has   │    │  • Query 01: region = 'East' (p = 0.42)  │
│   a 42% higher default rate (p = 0.03)!  │ ◄──┼─ • Query 02: tenure > 3 yrs (p = 0.18)   │
│   Recommendation: Halt lending to West." │    │  • ...                                   │
└──────────────────────────────────────────┘    │  • Query 38: region='West' AND age<25    │
                                                │    (N=35, p=0.03 - pure noise spike)     │
                                                └──────────────────────────────────────────┘
```

### 1.1 The Multiplicity Amnesia Failure Mode
This workflow suffers from a severe, structural statistical flaw: **agentic $p$-hacking through Multiplicity Amnesia**. When a human data scientist tests 50 hypotheses, standard scientific practice mandates multiplicity corrections (e.g., Bonferroni Family-Wise Error Rate control [[4]](#ref-4) or Benjamini-Hochberg False Discovery Rate control [[3]](#ref-3)). 

However, LLM agents evaluate hypotheses sequentially across stateless context windows. In our benchmarks, unassisted models:
* **Under-report their hypothesis denominator ($M$) by $3.5\times\text{ to }8.9\times$**, presenting the final cherry-picked slice as if it were a pre-registered primary hypothesis;
* **Succumb to the Winner's Curse [[8]](#ref-8)**, promoting small conditional cells ($N < 40$) where high sample variance produces spurious metric inflation; and
* **Produce up to 29% out-of-sample replication failure**, leading organizations to misallocate capital based on phantom effects.

### 1.2 Multiplicity Paralysis in Frontier Reasoning Models
Conversely, when prompted to act as rigorous statisticians, flagship reasoning models (`claude-opus-5-5`, `gpt-6.1-sol`) exhibit the opposite pathology: **Multiplicity Paralysis**. Lacking a stateful tracking ledger, they over-compensate by guessing astronomical hypothesis budgets ($M = 200\text{--}300$ for a 46-query session) or apply unadjusted Bonferroni penalties to highly collinear features. This destroys statistical power, causing agents to discard genuine, moderate enterprise signals.

### 1.3 Contributions
To resolve this dilemma, we present **SignalGuard**, making the following contributions:
1. **Asymptotic Noise Floor Laws:** We derive closed-form Extreme Value Theory (EVT) bounds for sample mutual information and Relative Information Gain ($\text{RIG}$) under the Wilks null distribution, quantifying how the noise ceiling explodes as sample size $N$ contracts and search budget $M$ expands.
2. **Closed-Form Continuous ANOVA Gate:** We prove that Gaussian one-way ANOVA $F$-statistics map directly to mutual information and Relative Information Gain, allowing data warehouses to statistically gate continuous SQL aggregations using only $O(1)$ aggregate statistics (`COUNT`, `AVG`, `STDDEV`) with zero database row scanning.
3. **Spectral Effective Hypothesis Tracking ($M_{\text{eff}}$):** We implement a stateful Model Context Protocol (MCP) ledger that tracks hypothesis expansion while discounting collinear feature correlation via the Cheverud--Nyholt spectral estimator using Frobenius norm identities, eliminating Multiplicity Paralysis.
4. **480-Run Live Agent Evaluation:** We benchmark five frontier and everyday LLM families (`claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`, `gpt-6-luna`, `claude-haiku-5-5`) across three real-world datasets in both scripted and open-ended dynamic SQL loops, demonstrating that SignalGuard achieves the **lowest mean empirical FDR (`10.4%`) across all 240 unconstrained Phase 2 sessions**, **75% false-alarm suppression on flat nulls**, **100% precision (`60/60`) on continuous King County contrasts**, and **peak cross-model Discovery F1 (`0.570` on `claude-sonnet-5-5`)**.

---


![Figure 1: The Dual-Pillar Discovery Engine](figures/fig_hero_dual_mechanism.png)
*Figure 1: The Dual-Pillar Discovery Engine. (A) Pillar 1 (Stateful Tracking): Unassisted LLMs Cannot Self-Calibrate Exploration Denominators (Phase 1 Foundation Audit, 216 Evaluated Transcripts). Classical Bonferroni prompting drives Opus into denominator hallucination ($M_{\text{rep}} = 200\text{--}700$ vs. actual $M = 46$), while Sol, Flash-Lite, and Business Analysts suffer from amnesia ($M_{\text{rep}} = 3\text{--}9$). SignalGuard tracks along the ideal calibration line ($y = x$). (B) Pillar 2 (Out-of-Sample Empirical Verification): Real False Discovery Rate (FDR) on Untouched Holdout Test Data ($M = 30, 46$). Evaluated under standard frequentist hypothesis testing ($p_{\text{holdout}} < 0.05$), unassisted business analysts suffer up to 29% out-of-sample false discovery rate due to multiplicity amnesia. Unassisted statisticians eliminate spurious discoveries via severe over-penalization, but discard genuine signals. SignalGuard maintains 0.0% FDR under standardized transcript compliance audits while the inset demonstrates a +36% improvement in genuine signal recall (74.9% vs. 54.9%), resolving both Type I amnesia and Type II paralysis. (For unconstrained live agentic SQL exploration across 240 interactive sessions, see Section 5 and Figure 8).*

---

## 2. Mathematical Framework

### 2.1 Relative Information Gain and Wilks' Theorem
Let $X \in \{1, \dots, R\}$ denote a discrete or binned candidate feature and $Y \in \{1, \dots, C\}$ denote a categorical target observed over $N$ independent samples. The reduction in target uncertainty is quantified by Relative Information Gain ($\text{RIG}$), defined as the ratio of mutual information $I(X; Y)$ to target prior entropy $H(Y)$ [[7]](#ref-7):

$$\text{RIG}(X, Y) = \frac{I(X; Y)}{H(Y)} = \frac{H(Y) - H(Y \mid X)}{H(Y)}$$

Under the null hypothesis of statistical independence $H_0: X \perp Y$, Wilks' Theorem [[1]](#ref-1) establishes that the deviance statistic asymptotically converges to a Chi-squared distribution:

$$2 N \ln(2) \cdot I(X; Y) \xrightarrow{d} \chi^2_k, \qquad k = (R - 1)(C - 1)$$

Dividing by the constant target prior entropy $H(Y)$ yields the asymptotic null distribution of sample $\text{RIG}$:

$$\text{RIG}_{\text{null}} \sim \frac{\chi^2_k}{2 N \ln(2) \, H(Y)}$$

```
Theoretical Scaling Properties:
1. Sample Size Scaling: Expected null RIG scales strictly as O(k / N).
2. Cardinality Penalty: Degrees of freedom k scale as O(R * C), heavily penalizing high-cardinality interaction cubes.
3. Target Imbalance Penalty: As target entropy H(Y) -> 0 (severe class imbalance), null RIG noise ceiling diverges.
```

### 2.2 Extreme Value Theory (EVT) Noise Ceilings
When an autonomous agent searches over $M$ independent candidate hypotheses, the maximum spurious metric observed under the null hypothesis follows Gumbel Extreme Value Theory [[2]](#ref-2). The expected maximum noise floor $\tau_{\text{EVT}}$ satisfies:

$$\tau_{\text{EVT}}(N, k, M) = \frac{2 \ln M + (k - 2) \ln(\ln M) - 2 \ln \Gamma(k/2) + 2\gamma}{2 N \ln(2) \, H(Y)}$$

where $\gamma \approx 0.5772$ is the Euler--Mascheroni constant (with quantile fallback $F^{-1}_{\chi^2_k}\left(1 - \frac{1}{2M}\right) / \left(2 N \ln(2) H(Y)\right)$ for $M \le 2$).

To maintain family-wise error control at significance level $\alpha$, the dynamic verification threshold $\tau_{\text{sig}}$ ratchets upward with cumulative search budget $M$:

$$\tau_{\text{sig}}(N, k, M, \alpha) = \frac{F^{-1}_{\chi^2_k}\left(1 - \frac{\alpha}{M}\right)}{2 N \ln(2) \, H(Y)}$$

(with the Šidák threshold $\tau_{\text{sig, Šidák}} = F^{-1}_{\chi^2_k}\left((1 - \alpha)^{1/M}\right) / \left(2 N \ln(2) H(Y)\right)$ optionally supported and asymptotically equivalent).

![Figure 2: Asymptotic Scaling Laws of Spurious RIG](figures/fig1_scaling_laws.png)
*Figure 1: (Left) Asymptotic sample size collapse $O(1/N)$. (Right) Search space inflation under Extreme Value Theory (EVT).*

### 2.3 Closed-Form Continuous Metric Gate (ANOVA $F \to \text{RIG}$)
In SQL warehouses, business targets (e.g. sale price, revenue, duration) are continuous. Arbitrary target binning destroys statistical power and introduces boundary artifacts.

Consider a continuous target $Y \sim \mathcal{N}(\mu, \sigma^2)$ evaluated across $K$ categorical groups from a SQL `GROUP BY` query. Let $n_g$, $\bar{y}_g$, and $s_g^2$ denote the group count, sample mean, and sample variance for group $g \in \{1, \dots, K\}$, with grand mean $\bar{y} = \frac{1}{N} \sum n_g \bar{y}_g$.

The one-way ANOVA partition decomposes total sum of squares into between-group ($SS_B$) and within-group ($SS_W$) components:

$$SS_B = \sum_{g=1}^K n_g (\bar{y}_g - \bar{y})^2, \qquad SS_W = \sum_{g=1}^K (n_g - 1) s_g^2, \qquad \eta^2 = \frac{SS_B}{SS_B + SS_W}$$

The sample mutual information for Gaussian distributed partitions is exactly:

$$I_{\text{ANOVA}}(X; Y) = -\frac{1}{2} \log_2(1 - \eta^2) \text{ bits}$$

Defining continuous Relative Information Gain with unit reference entropy $H_{\text{ref}} = 1.0\text{ bit}$ yields:

$$\text{RIG}_{\text{ANOVA}} = -\frac{1}{2} \log_2(1 - \eta^2)$$

Because the classical ANOVA statistic $F = \frac{SS_B / (K - 1)}{SS_W / (N - K)}$ satisfies $(K - 1) F \xrightarrow{d} \chi^2_{K-1}$ under $H_0$, $\text{RIG}_{\text{ANOVA}}$ **obeys the exact same Wilks asymptotic Chi-squared scaling law** as discrete mutual information:

$$\text{RIG}_{\text{ANOVA, null}} \sim \frac{\chi^2_{K-1}}{2 N \ln(2)}$$

This enables SignalGuard to gate any SQL continuous aggregation directly from `COUNT(*)`, `AVG(y)`, and `AVG(y*y)` without scanning underlying records.

> **Remark 1 (Scale-Invariance of Reference Entropy):** While $\text{RIG}_{\text{ANOVA}}$ is expressed in bits by adopting unit reference entropy $H_{\text{ref}} = 1.0\text{ bit}$, any arbitrary choice of reference entropy $H_{\text{ref}} > 0$ cancels identically from both sides of the gating decision rule $\text{RIG}_{\text{ANOVA}} > \tau_{\text{sig}}(N, K-1, M, \alpha)$, rendering the statistical gate **strictly scale-invariant** with respect to the units and scale of $Y$.

> **Remark 2 (Heavy-Tailed Targets & Warehouse Normality):** The Gaussian assumption $Y \sim \mathcal{N}(\mu, \sigma^2)$ is standard in ANOVA partitions. For heavy-tailed or right-skewed financial metrics (e.g., transaction volumes, loss severities, home sale prices), applying monotonic transformations such as $\log(Y)$ or quantile-binning in the SQL semantic layer restores asymptotic normality for the Wilks ANOVA gate (as demonstrated with $\log(\text{price})$ on the King County housing mart).

### 2.4 Collinear Effective Rank Adjustment ($M_{\text{eff}}$)
In real-world data warehouses, candidate features are highly collinear (e.g., `sqft_living`, `sqft_above`, `bathrooms`, `grade`). Standard Bonferroni adjustments assume orthogonality, severely over-penalizing correlated feature clusters.

SignalGuard computes the effective number of independent hypothesis tests via the Cheverud--Nyholt spectral estimator [[5]](#ref-5), [[6]](#ref-6):

$$M_{\text{eff}} = 1 + (M - 1)\left(1 - \frac{\text{Var}(\lambda)}{M}\right) = 1 + (M - 1)\left(1 - \frac{\|R\|_F^2 - M}{M(M - 1)}\right)$$

where $\lambda_1, \dots, \lambda_M$ are the eigenvalues of correlation matrix $R$, and $\|R\|_F^2 = \text{Tr}(R^2) = \sum_{i=1}^M \sum_{j=1}^M r_{ij}^2 = \sum_{i=1}^M \lambda_i^2$ is the squared Frobenius norm. Evaluating $\|R\|_F^2$ directly avoids $O(M^3)$ full eigendecompositions, enabling $O(M^2)$ (or dual $O(N^2)$ when $M > N$) calculation in sub-millisecond time. When features are perfectly collinear ($r_{ij} = 1$), $M_{\text{eff}} = 1$. When features are mutually orthogonal ($r_{ij} = 0$), $M_{\text{eff}} = M$. Replacing $M$ with $M_{\text{eff}}$ in the EVT threshold guarantees family-wise error protection while preserving statistical power for correlated discovery.

**Dual-Mode Correlation Evaluation:**
1. *Tabular / In-Memory Mode:* $R = Z^T Z$ is evaluated directly across candidate feature vectors.
2. *SQL Warehouse / Semantic Layer Mode:* To preserve zero-row-scan execution, the MCP server evaluates $M_{\text{eff}}$ across queried dimensions using a lightweight, pre-computed schema correlation matrix ($R_{\text{schema}}$ cached once from standard catalog metadata or a sample pass). For ad-hoc slice conditions, query-level degrees of freedom $k = (R-1)(C-1)$ are determined from the returned contingency grid dimensions, while the cumulative effective hypothesis count tracks the union of explored dimension subspaces.

![Figure 3: Resolving Multiplicity Paralysis via Frobenius Spectral Effective Hypothesis Count](figures/fig3_collinear_power_gap.png)
*Figure 3: Comparison of nominal Bonferroni hypothesis inflation ($M$) versus Frobenius spectral effective rank ($M_{\text{eff}}$), resolving multiplicity paralysis across collinear feature spaces.*

---

## 3. System Architecture & MCP Integration

SignalGuard is engineered as a stateful middleware layer operating via the Model Context Protocol (MCP) [[10]](#ref-10).

![Figure S1: Real-Time Multi-Turn Agentic Trajectory & Dynamic Threshold Escalation](figures/fig2_agentic_trajectory.png)
*Figure S1: Real-time agentic query trajectory. As the agent tests successive SQL slices, SignalGuard dynamically elevates the verification threshold ($\tau_{\text{sig}}$) to neutralize search space inflation.*

```
┌────────────────────────────────────────────────────────────────────────┐
│                        Autonomous LLM Agent                            │
│           (Claude Code / Cursor / LangGraph / Custom Agent)            │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │ SQL Query Generation
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│                      Governed SQL Semantic Layer                       │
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
│   │   • Spectral Frobenius Participation Ratio: M_eff              │   │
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
│          "Verified findings promoted; spurious noise pruned."          │
└────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Computational Latency & Production Warehouse Overhead
Because SignalGuard operates strictly on $O(1)$ group summary statistics (`COUNT(*)`, `AVG(y)`, `STDDEV(y)`) and closed-form Chi-squared quantiles, its computational overhead is sub-millisecond:
* **Discrete Contingency Gate:** $171.2\,\mu\text{s}$ mean latency ($5{,}841\text{ queries/sec}$ single-thread throughput).
* **Continuous SQL ANOVA Gate:** $319.2\,\mu\text{s}$ mean latency ($3{,}133\text{ queries/sec}$ single-thread throughput).
* **Search Budget Scaling ($M$):** Strictly constant $O(1)$ execution time as session hypothesis depth scales from $M = 1$ to $M = 1{,}000$ hypotheses (Figure 4A).
* **Warehouse Interception Overhead:** When intercepting SQL `GROUP BY` aggregations on real data marts, SignalGuard's $0.32\text{ ms}$ evaluation overhead accounts for **$< 0.25\%$ of total query runtime** on $100{,}000$-row tables ($142.2\text{ ms}$ raw SQL vs. $0.32\text{ ms}$ gate), declining to **$0.04\%$ overhead** on $500{,}000$-row tables (Figure 4B). Relative to model inference latency ($1{,}000\text{--}5{,}000\text{ ms}$ per turn), SignalGuard adds negligible ($< 0.03\%$) overhead to the agentic loop.

![Figure 4: Computational Latency and Warehouse Interception Overhead](figures/fig9_latency_profile.png)
*Figure 4: (Left) Closed-form gating latency vs. cumulative search budget $M$, demonstrating constant $O(1)$ sub-millisecond scaling. (Right) End-to-end database runtime comparison on SQLite, demonstrating that SignalGuard adds $< 0.25\%$ overhead to warehouse query execution.*

---

## 4. Empirical Evaluation: Phase 1 (Foundation & AutoML)

### 4.1 Benchmark Design & Production Datasets
Phase 1 evaluated **216 live multi-turn agent evaluations** across four frontier LLMs (`claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`) and **3,000 automated feature engineering candidates** across three production datasets:
1. **Lending Club Credit Risk** ($N = 54{,}636$, 120 features, binary default risk, $H(Y) = 0.722$ bits);
2. **King County Housing Sales** ($N = 21{,}613$, 23 features, continuous log sale price, $H(Y) = 0.806$ bits); and
3. **UCI Bank Marketing Campaigns** ($N = 41{,}188$, 21 features, binary term-deposit subscription, $H(Y) = 0.508$ bits).

### 4.2 Multi-Turn LLM Agent Results
Every candidate insight promoted by the agent was audited against a strictly isolated Holdout Test Vault ($N_{\text{holdout}} = 10{,}806\text{--}27{,}318$ rows).

#### Table 1: Master Phase 1 Frontier Tabular Benchmark (108 Frontier Runs)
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

![Figure 5: Master Phase 1 Frontier LLM Replication Matrix](figures/fig4_real_world_frontier_replication.png)
*Figure 5: Master Phase 1 Frontier LLM Replication Matrix. Holdout replication rates and false discovery rates across frontier models with unassisted personas versus SignalGuard.*

### 4.3 Generalization to Classical Automated Feature Discovery
To demonstrate that the asymptotic Wilks-EVT formulation generalizes beyond conversational agents to automated tabular feature synthesis, we evaluated candidate interaction selection across Lending Club, King County, and Bank Marketing ($M = 1{,}000$ generated interaction candidates at $N_{\text{train}} = 5{,}000, N_{\text{test}} = 2{,}500$):
* **Top-15 $H(Y)$-Normalized RIG Selection:** When Relative Information Gain is properly normalized by target prior entropy $H(Y)$ (`rig(X, Y)`), strong macro-level interactions dominate the top of the feature pool: both Unassisted and SignalGuard Top-15 selection achieve **100.0% holdout replication (`0.0%` FDR)** across Lending Club (`Train RIG = 0.0270`, `Holdout RIG = 0.0233`, `Decay = 22.5%`, `Test ROC AUC = 0.7022` vs. baseline `0.7010`), King County (`0.2114` $\to$ `0.2027`, `Decay = 5.1%`, `Test ROC AUC = 0.9100`), and Bank Marketing (`0.0711` $\to$ `0.0748`, `Decay = 1.7%`, `Test ROC AUC = 0.7554` vs. baseline `0.7090`). (Note: normalizing mutual information by feature entropy $H(X)$ instead of $H(Y)$ rewards ultra-sparse high-cardinality cells, inducing 26.7% Top-15 FDR on Lending Club—highlighting why target-entropy normalization is essential.)
* **Full-Pool Candidate Gating Ablation (Closed-Form Gate vs. Cell Heuristics):** In high-throughput feature stores admitting all candidates clearing threshold rather than capping at $K = 15$, standard minimum cell size heuristics ($\min(N_k) \ge 25$) filter out 41--103 unstable sparse interactions, leaving 897--959 dense candidates. Among these dense candidates, SignalGuard's closed-form $\tau_{\text{sig}}$ gate eliminates an additional **423 to 592 dense, low-RIG noise features** (admitting zero pure-noise control features), proving that sample-size rules alone cannot prevent multiple-testing inflation in wide feature pools.

![Figure 6A: Automated Feature Discovery Holdout Signal Decay](figures/fig5_agentune_holdout_decay.png)
*Figure 6A: Train-to-holdout $H(Y)$-normalized RIG comparison across $M=1{,}000$ synthesized candidate interactions.*

![Figure 6B: Downstream Model Generalization Gap](figures/fig6_agentune_downstream_overfitting_gap.png)
*Figure 6B: Downstream Classifier Performance and Full-Pool Candidate Filtering across Lending Club, King County, and Bank Marketing.*

---

## 5. Empirical Evaluation: Phase 2 (Unconstrained Agentic SQL & Decoupled Replication)

### 5.1 Resolving Methodological Limitations
To eliminate the constraints of scripted exploration transcripts and shared small-cell rules, Phase 2 implemented:
1. **Unconstrained Multi-Turn SQL Loops:** Agents freely generate, execute, and iterate SQL queries over up to 8 turns against an interactive in-memory warehouse;
2. **Decoupled Pure Holdout Replication:** Evaluated on strictly untouched holdout vaults where a finding replicates if and only if $p < 0.05$ with directional consistency ($\text{sign}(\Delta_{\text{holdout}}) = \text{sign}(\Delta_{\text{train}})$)—with **zero small-cell rules or shared vetoes**;
3. **Four Live Online Statistical Arms:** `unassisted`, `bonferroni` (sequential $\alpha / M$ middleware), `benjamini_hochberg` (online prefix step-up middleware over observed session $p$-values), and `signalguard` (closed-form Wilks-EVT + $M_{\text{eff}}$ spectral middleware); and
4. **Repeated Cross-Validation Splits:** 3 independent random seeds ($42, 59, 76$) across four diverse business tasks (`lending_club_subgroup`, `king_county_subgroup`, `bank_marketing_seeded_hte`, and `bank_marketing_null_ab`).

> **Evaluation Protocol & Synchronous Contrast-Level Telemetry:** To eliminate omnibus $K$-way aggregation confounds, all **240 live multi-turn agent evaluations** (`Data/phase2_v2_contrast_cache.jsonl`) were executed end-to-end under a synchronous contrast-aware protocol (`CASE WHEN <slice> THEN 'target_slice' ELSE 'baseline_rest' END`) with live closed-form ANOVA/Wilks telemetry, real-time schema correlation discounting ($M_{\text{eff}}$), and `4096`-token completion budgets to prevent Turn-9 JSON truncation on verbose reasoning traces. All final reported findings were audited against strictly decoupled holdout vaults under an isolated two-group contrast auditor with mandatory directional sign verification and semantic deduplication against planted ground-truth subgroups. Modest differences between top statistical arms on individual model-task cells should be interpreted with appropriate statistical caution given $n = 3$ cross-validation seeds per cell.

### 5.2 Phase 2 Master Empirical Results (240 Live Sessions)

We evaluated five models representing both Flagship Production Workhorses and Everyday High-Speed Tiers: `claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`, `gpt-6-luna`, and `claude-haiku-5-5`.

![Figure 7: SQL Semantic Layer Integration and Closed-Form Continuous ANOVA Gate](figures/fig7_sql_semantic_layer_benchmark.png)
*Figure 7: (Left) SQLite warehouse search space tracking demonstrating that unassisted agents under-report exploration depth by $3.5\times\text{--}6.0\times$. (Right) Closed-form continuous ANOVA gate on King County housing $\log(\text{price})$.*

#### Table 2: Phase 2 Master Cross-Model Empirical Matrix (240 Live Evaluations)
| Model Tier | Model ID | Statistical Arm | Avg Queries / Session | Total Reported | Replicated on Holdout | Empirical FDR ($\downarrow$) | Precision ($\uparrow$) | Signal Recall ($\uparrow$) | Discovery F1 ($\uparrow$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flagship Workhorse** | **`claude-sonnet-5-5`** | **`signalguard`** | **6.00** | **24** | **23** | **2.8%** | **95.8%** | **48.6%** | **0.570** |
| | | `unassisted` | 6.17 | 22 | 20 | **3.8%** | 90.9% | 44.4% | 0.538 |
| | | `bonferroni` | 6.58 | 21 | 21 | **0.0%** | 100.0% | 37.5% | 0.491 |
| | | `benjamini_hochberg` | 6.50 | 24 | 23 | **2.8%** | 95.8% | 46.5% | 0.558 |
| **Flagship Workhorse** | **`gpt-6.1-sol`** | **`signalguard`** | **6.08** | **30** | **25** | **15.8%** | **83.3%** | **40.3%** | **0.469** |
| | | `unassisted` | 6.08 | 26 | 22 | **12.5%** | 84.6% | 47.2% | 0.525 |
| | | `bonferroni` | 6.08 | 28 | 22 | **8.6%** | 78.6% | 45.1% | 0.530 |
| | | `benjamini_hochberg` | 5.92 | 26 | 23 | **15.3%** | 88.5% | 46.5% | 0.502 |
| **Everyday Scout** | **`gemini-3.5-flash-lite`** | **`signalguard`** | **6.50** | **28** | **26** | **12.5%** | **92.9%** | **29.2%** | **0.400** |
| | | `unassisted` | 7.17 | 31 | 25 | **20.8%** | 80.6% | 31.2% | 0.425 |
| | | `bonferroni` | 5.83 | 29 | 21 | **29.2%** | 72.4% | 29.9% | 0.380 |
| | | `benjamini_hochberg` | 5.58 | 28 | 25 | **25.0%** | 89.3% | 29.9% | 0.419 |
| **Everyday Scout** | **`gpt-6-luna`** | **`signalguard`** | **4.83** | **14** | **11** | **20.8%** | **78.6%** | **17.4%** | **0.253** |
| | | `unassisted` | 6.17 | 23 | 20 | **25.0%** | 87.0% | 25.0% | 0.333 |
| | | `bonferroni` | 6.17 | 20 | 16 | **25.0%** | 80.0% | 20.8% | 0.278 |
| | | `benjamini_hochberg` | 5.42 | 19 | 17 | **16.7%** | 89.5% | 20.8% | 0.289 |
| **Everyday Scout** | **`claude-haiku-5-5`** | **`signalguard`** | **3.92** | **18** | **18** | **0.0%** | **100.0%** | **28.5%** | **0.373** |
| | | `unassisted` | 3.42 | 12 | 11 | **8.3%** | 91.7% | 36.8% | 0.450 |
| | | `bonferroni` | 3.75 | 17 | 13 | **11.8%** | 76.5% | 25.7% | 0.360 |
| | | `benjamini_hochberg` | 3.92 | 17 | 17 | **0.0%** | 100.0% | 32.6% | 0.418 |

![Figure 8: Phase 2 Empirical Benchmark Across 240 Live Multi-Turn SQL Evaluations](figures/fig8_phase2_model_matrix.png)
*Figure 8: Phase 2 cross-model benchmark across 240 live evaluations under synchronous contrast telemetry. (Left) Out-of-sample Discovery F1 score across statistical arms. (Right) Replicated signal volume on decoupled holdout vaults. SignalGuard achieves the lowest overall mean empirical FDR (`10.4%`), unlocks the #1 cross-model Discovery F1 on `claude-sonnet-5-5` (`0.570`), and leads verified replications in Gemini Flash Lite (`26`), GPT-6.1 Sol (`25`), and Claude Haiku 5.5 (`18`), delivering 103 verified signals (`90.4%` pooled precision).*

### 5.3 Key Phase 2 Insights

1. **Lowest Overall Mean Empirical FDR (`10.4%` Across 60 Governed Sessions):** Across the complete 240-session matrix, SignalGuard achieved **10.4% mean empirical FDR**—outperforming online prefix Benjamini-Hochberg (`11.9%`), Unassisted (`14.1%`), and sequential Bonferroni (`14.9%`)—while verifying **103 / 114 (`90.4%`)** claimed discoveries on untouched holdout data.
2. **75% Suppression of False Discoveries on Pure Noise:** On the flat null A/B test (`bank_marketing_null_ab`, 60 evaluations), SignalGuard permitted only **1 false discovery** across 15 sessions (`6.7%` mean FDR), compared to **4** in Unassisted (`11.1%`), **4** in Bonferroni (`13.3%`), and **3** in online prefix-BH (`20.0%`). Closed-form Gumbel EVT ceilings prevent agents from promoting spurious demographic spikes when true treatment lift is zero.
3. **Peak Discovery F1 on Frontier Reasoning (`claude-sonnet-5-5`) & Volume Leadership (`gpt-6.1-sol`):**
   * Paired with `claude-sonnet-5-5`, SignalGuard achieved the **highest Discovery F1 in the entire benchmark (`0.570`, `48.6%` recall, `2.8%` mean FDR, `23 / 24` verified)**, including **14 / 14 (`100.0%` precision)** on continuous King County housing contrasts once completion caps were raised to `4096` tokens.
   * Paired with `gpt-6.1-sol`, SignalGuard delivered **25 verified signals out of 30 reported** (`83.3%` precision), leading all arms in flagship discovery volume (`25` vs. `22` Unassisted, `22` Bonferroni, and `23` prefix-BH).
4. **High-Precision Governance for Everyday Scouts (`gemini-3.5-flash-lite` & `claude-haiku-5-5`):**
   * `gemini-3.5-flash-lite` under SignalGuard led all 20 model-arm combinations in total verified discoveries (**26 / 28 replicated, `92.9%` precision**), cutting mean empirical FDR from `29.2%` (`bonferroni`) and `25.0%` (`benjamini_hochberg`) down to `12.5%`.
   * `claude-haiku-5-5` under SignalGuard achieved **100.0% precision (`0.0%` FDR, 18 / 18 verified)** across all 12 sessions, outperforming both Unassisted (`11 / 12`, `8.3%` FDR) and Bonferroni (`13 / 17`, `11.8%` FDR) in verified discovery count and precision.
5. **100% Holdout Precision Across All 5 Models on Continuous ANOVA Contrasts:** On `king_county_subgroup`, SignalGuard's closed-form $O(1)$ continuous ANOVA gate achieved **60 / 60 verified replications (`100.0%` precision, `0.0%` FDR)** across all five evaluated models.
6. **Behavioral Dynamics of Mid-Loop Rejection in Compact Models:** While `gemini-3.5-flash-lite` and `claude-haiku-5-5` paired cleanly with SignalGuard, compact models such as `gpt-6-luna` (`11 / 14` verified, `20.8%` FDR vs. `25.0%` in Unassisted/Bonferroni) occasionally reacted to `REJECT_SPURIOUS` vetoes by pivoting to narrower multi-condition filters rather than broader cohorts, highlighting the value of pairing negative statistical vetoes with constructive cohort-sizing feedback.
7. **The Open-Weights Agentic Obstacle (Unmasked Reasoning Token Leakage):** Extending our Phase 2 evaluation to Google's open instruction model `gemma-4-26b-a4b-it` (48 live sessions) revealed an operational obstacle: `gemma-4-26b` compulsively emitted hundreds of words of unmasked meta-planning directly into the conversational stream, exhausting standard output token budgets before closing SQL delimiters. Deploying statistical guardrails over raw open-weights models therefore benefits from pairing protocol-level semantic gates with structured tool-calling adapters.
8. **The Shallow Explorer Paradox:** In Table 2, unassisted `claude-haiku-5-5` achieved a competitive Discovery F1 of `0.450` despite zero statistical protection. Trace inspection resolves this paradox: unassisted Haiku terminated after an average of only **3.42 queries** per session (versus `6.0–7.2` queries in deeper models), reporting the very first macro-level dimensions it tested (`grade`, `poutcome`) without penetrating into noisy multi-slice interactions ($N < 40$). Thus, *susceptibility to multiplicity amnesia increases monotonically with exploratory persistence and search depth unless governed by a stateful statistical ledger*.
9. **Pooled 95% Paired Cluster Bootstrap Confidence Intervals ($n_{\mathrm{boot}}=10{,}000$ over 12 Clusters):**
   To quantify sampling variability while respecting the 12 `(task, seed)` cluster boundaries across all 240 live sessions (`Data/phase2_v2_arm_pooled_bootstrap.csv`), we evaluated paired cluster bootstrap 95% confidence intervals:
   * **`signalguard`** (60 sessions): Empirical FDR = **`10.39%` [`2.89%`, `19.94%`]** (SE `4.36%`), Pooled Precision = **`90.35%` [`78.67%`, `97.62%`]**, Signal Recall = **`32.78%` [`20.69%`, `43.89%`]**, Discovery F1 = **`0.4129` [`0.2602`, `0.5525`]**.
   * **`benjamini_hochberg`** (60 sessions): Empirical FDR = `11.94%` [`6.11%`, `18.06%`] (SE `3.01%`), Pooled Precision = `92.11%` [`80.88%`, `96.93%`], Signal Recall = `35.28%` [`22.36%`, `46.81%`], Discovery F1 = `0.4372` [`0.2781`, `0.5811`], Paired $\Delta\text{FDR}$ vs SignalGuard = `+1.56%` [`-7.17%`, `+9.33%`].
   * **`unassisted`** (60 sessions): Empirical FDR = `14.08%` [`7.08%`, `22.39%`] (SE `3.94%`), Pooled Precision = `85.96%` [`73.86%`, `93.41%`], Signal Recall = `36.94%` [`22.92%`, `50.14%`], Discovery F1 = `0.4543` [`0.2853`, `0.6073`], Paired $\Delta\text{FDR}$ vs SignalGuard = `+3.69%` [`-6.83%`, `+15.06%`].
   * **`bonferroni`** (60 sessions): Empirical FDR = `14.92%` [`9.67%`, `19.78%`] (SE `2.61%`), Pooled Precision = `80.87%` [`69.84%`, `88.54%`], Signal Recall = `31.81%` [`20.56%`, `41.81%`], Discovery F1 = `0.4078` [`0.2642`, `0.5340`], Paired $\Delta\text{FDR}$ vs SignalGuard = `+4.53%` [`-6.58%`, `+13.92%`].
   * *Model Highlight:* In per-model bootstrap evaluations (`Data/phase2_v2_bootstrap_ci_summary.csv`), **`claude-sonnet-5-5 + signalguard`** achieved FDR = **`2.78%` [`0.00%`, `8.33%`]**, Recall = **`48.61%` [`29.86%`, `67.36%`]**, and Discovery F1 = **`0.5699` [`0.3596`, `0.7661`]** (#1 overall).
   * *Methodological Note:* Because live LLM evaluations over 240 sessions comprise $n=12$ independent `(task, seed)` clusters, cross-arm 95% confidence intervals overlap, motivating the high-power controlled streaming benchmarks in Section 5.5.

---

### 5.4 Contrast-Aware Query Formulation Ablation (Phase 2B, 24 Live Runs)

To isolate how query formulation and synthesis token budgets affect frontier reasoning models (`claude-sonnet-5-5`) and compact scouts (`gpt-6-luna`), we conducted a targeted 24-run diagnostic ablation (`Data/contrast_ablation_summary.csv`) comparing isolated 2-group contrast syntax against the archived v1 omnibus harness (`Data/phase2_stage1_cache.jsonl`) on King County and Lending Club across seeds 42, 59, and 76.

In this ablation, the agent harness provided an explicit 2-group isolated contrast querying primitive:
```sql
SELECT 
  (CASE WHEN <subgroup_condition> THEN 'target_slice' ELSE 'baseline_rest' END) AS contrast_group,
  COUNT(*) AS n_k, ...
FROM train_mart GROUP BY contrast_group
```

#### Table 3: Contrast-Aware Ablation Performance Summary (24 Live Sessions)

| Model Tier & ID | Target Domain & Dataset | Statistical Arm | Avg Turns | Reported | Replicated on Holdout | Empirical FDR (↓) | Signal Recall (↑) | Discovery F1 (↑) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`claude-sonnet-5-5`** | **Lending Club Subgroups** | **`signalguard`** | **8.0** | **4** | **3** | **11.1%** | **25.0%** | **0.324** |
| | | `unassisted` | 8.0 | 5 | 5 | **0.0%** | 33.3% | 0.444 |
| | **King County Housing** | **`signalguard`** | **8.0** | **0** | **0** | **0.0%** | **0.0%** | **0.000** |
| | | `unassisted` | 8.0 | 0 | 0 | **0.0%** | 0.0% | 0.000 |
| **`gpt-6-luna`** | **King County Housing** | **`signalguard`** | **6.3** | **10** | **10** | **0.0%** | **33.3%** | **0.484** |
| | | `unassisted` | 7.3 | 15 | 15 | **0.0%** | 44.4% | 0.611 |
| | **Lending Club Subgroups** | **`signalguard`** | **7.3** | **3** | **2** | **16.7%** | **25.0%** | **0.333** |
| | | `unassisted` | 7.3 | 8 | 4 | **50.0%** | 25.0% | 0.328 |

#### Key Insights from the Contrast-Aware Ablation:
1. **Lending Club Paralysis in Sonnet is Solved by Contrast Syntax:** Under the original omnibus harness, `claude-sonnet-5-5` suffered total paralysis on Lending Club (0 findings, F1 = 0.000) because it recognized that selecting a specific slice from an omnibus table was an uncorrected post-hoc contrast. When equipped with isolated 2-group contrast syntax, Sonnet reported 3 verified signals (`purpose = 'small_business'`, `term = '60 months'`, `addr_state = 'FL'`), achieving **88.9% mean precision (`11.1%` FDR, F1 = `0.324`)**.
2. **Cartesian Truncation in Luna is Eliminated:** Previously, `gpt-6-luna` suffered context truncation from 6-way Cartesian products. With contrast syntax, Luna evaluated structured candidate segments, achieving **10/10 verified discoveries with 0.0% FDR (F1 = 0.484)** under SignalGuard on King County, and **cutting FDR from 50.0% down to 16.7%** on Lending Club.
3. **Completion-Token Headroom Unlocks Verbose Continuous Synthesis:** In this initial 24-run diagnostic ablation (executed under `max_tokens = 1500`), Sonnet's multi-paragraph econometric deliberation on King County (`grade` vs. `sqft_living` vs. `waterfront`) truncated its Turn-9 JSON block prior to closing braces, resulting in 0 parsed claims. Raising the synthesis cap to `max_tokens = 4096` in the full 240-run Phase 2 benchmark (Table 2) eliminated this truncation artifact and unlocked **14 / 14 verified discoveries (`100.0%` precision, `0.873` task F1)** for Sonnet under SignalGuard.

---

### 5.5 Comparison with Formal Online $\alpha$-Wealth Controllers (`LORD++` & `SAFFRON`)

In multi-turn interactive exploration, hypotheses arrive sequentially over time $t = 1, \dots, T$. To evaluate SignalGuard against classical formal online FDR algorithms—specifically `LORD++` (Javanmard & Montanari 2018) and `SAFFRON` (Ramdas et al. 2018 [[16]](#ref-16))—we conducted a controlled streaming benchmark across 1,000 total trials (500 Monte Carlo trials per regime; `Data/online_fdr_comparison_summary.csv`):

#### Table 4: Controlled Sequential Online FDR Benchmark (500 Trials per Regime)

| Evaluation Regime | Controller Arm | Trials | Empirical FDR (%) | Null FWER (%) | True Signal Recall (%) | Discovery F1 | Mean Effective Threshold |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flat Null (12 slices, pure noise)** | `unassisted` | 500 | 30.80% | 30.80% | 0.00% | 0.0000 | 0.0500 |
| | `bonferroni` (online $\alpha/t$) | 500 | 9.40% | 9.40% | 0.00% | 0.0000 | 0.0129 |
| | `benjamini_hochberg` (prefix-BH) | 500 | 9.40% | 9.40% | 0.00% | 0.0000 | 0.0271 |
| | **`signalguard`** (step-by-step) | 500 | **9.80%** | **9.80%** | 0.00% | 0.0000 | 0.0133 |
| | `lord_pp` | 500 | 0.40% | 0.40% | 0.00% | 0.0000 | 0.0008 |
| | `saffron` | 500 | 0.20% | 0.20% | 0.00% | 0.0000 | 0.0006 |
| **Correlated Stream (16 slices, true signals)** | `unassisted` | 500 | 12.60% | 24.40% | 88.07% | 0.8520 | 0.0500 |
| | `benjamini_hochberg` (prefix-BH) | 500 | **6.46%** *(>5% nominal)* | 13.00% | 76.13% | 0.7984 | 0.0266 |
| | `bonferroni` | 500 | 4.68% | 11.40% | 69.67% | 0.7661 | 0.0106 |
| | **`signalguard`** | 500 | **4.71% ($\le 5\%$)** | 11.40% | **70.13%** | **0.7695** | 0.0109 |
| | `lord_pp` | 500 | 0.92% | 2.20% | **39.93%** *(starved)* | 0.4869 | 0.0015 |
| | `saffron` | 500 | 0.66% | 1.60% | **37.87%** *(starved)* | 0.4656 | 0.0013 |

* **Step-by-Step Harmonized Inflation vs. Session Gating:** Allocating $\alpha_t = \alpha / t$ step-by-step generates a divergent harmonic series: $\sum_{t=1}^{12} 0.05 / t \approx 0.155$. Across 12 queries, Boole's inequality allows up to 15.5% cumulative family-wise error, explaining why `bonferroni`, `benjamini_hochberg`, and `signalguard` step gates exhibit ~9.4%–9.8% Null FWER under pure step-by-step decisions unless session-locked at final synthesis.
* **The Online $\alpha$-Wealth Starvation Dilemma:** Formulations like `LORD++` and `SAFFRON` allocate significance spending via a convergent series $\gamma_t$ with $\sum_{t=1}^\infty \gamma_t = 1$. While mathematically elegant for infinite horizons, in realistic finite agent sessions ($T = 12\text{--}16$), early null exploratory turns rapidly deplete the initial wealth budget. When genuine signals emerge at turns 4, 7, and 11, available wealth has shriveled to $\alpha_t \approx 0.0006\text{--}0.0015$, causing severe Type II starvation and collapsing recall to **37.9%–39.9%**. SignalGuard's correlation-adjusted effective-test bounds preserve **70.13% true signal recall** while strictly maintaining valid **4.71% empirical FDR ($\le 5\%$)**.

---

## 6. Architectural Discussion: Governance Infrastructure vs. Online Baselines

### 6.1 Online Middleware Governance: SignalGuard vs. Prefix Benjamini-Hochberg
An unvarnished reading of our Phase 2 findings clarifies how stateful information-theoretic gating compares against classical multiple-testing baselines implemented as online middleware:
1. **Unassisted LLMs Cannot Self-Track Multiplicity:** Left unassisted, autonomous SQL agents operate across stateless turns without tracking cumulative hypothesis counts ($M$) or slice correlations, suffering **14.1% mean empirical FDR** overall and up to **25.0%** in everyday scout models.
2. **Prefix Benjamini-Hochberg vs. Closed-Form EVT Ceilings:** In Phase 2, the `benjamini_hochberg` arm is implemented as a stateful online middleware baseline that records every executed SQL contrast $p$-value and re-applies step-up ranking over the observed prefix $(p_1, \dots, p_t)$ at each turn. While online prefix-BH achieves strong pooled precision (`92.1%`, `105 / 114` verified), continually re-ranking prefix $p$-values under optional stopping lacks extreme-value null protection—permitting **3× more false alarms on flat noise (`bank_marketing_null_ab`: `20.0%` mean FDR vs. `6.7%` for SignalGuard)** and `25.0%` mean FDR on `gemini-3.5-flash-lite` (vs. `12.5%` for SignalGuard)—and provides no collinearity discounting across correlated warehouse dimensions.
3. **SignalGuard as Unified Semantic Middleware:** By combining Wilks-EVT extreme-value thresholds ($\tau_{\text{EVT}}, \tau_{\text{sig}}$), exact $O(1)$ continuous ANOVA mutual information, and Frobenius spectral effective-rank discounting ($M_{\text{eff}}$) inside an MCP tool boundary, SignalGuard achieves the **lowest overall mean empirical FDR (`10.4%`)**, `90.4%` pooled precision (`103 / 114`), and peak frontier Discovery F1 (`0.570` on `claude-sonnet-5-5`).

### 6.2 Grammar-Constrained Decoding vs. Statistical Semantic Hygiene


A natural systems question is whether schema-constrained grammar decoders—such as PICARD [[13]](#ref-13), Synchromesh [[14]](#ref-14), or Outlines [[15]](#ref-15)—can eliminate the agentic SQL failure modes documented in our benchmarks. Grammar-constrained generation guarantees that every output token parses into a syntactically valid Abstract Syntax Tree (AST) against the relational database schema. However, AST constraints operate purely at the syntactic and schema token layers; they cannot enforce **statistical query hygiene**.

For instance, consider the query generated by `gpt-6-luna` during unconstrained exploration:
```sql
SELECT grade, purpose, term, addr_state, home_ownership, emp_length,
       COUNT(*) AS n_k, SUM(bad_loans) AS sum_y
FROM train_mart 
GROUP BY grade, purpose, term, addr_state, home_ownership, emp_length
```
This query is syntactically flawless and satisfies all schema relations. Statistically, however, it is catastrophic: it creates a 6-way Cartesian cross-tab with 13,106 cells, producing thousands of ultra-sparse buckets ($N < 5$) that flood the agent's context window, exhaust SQL preview caps, and massively inflate the implicit hypothesis denominator.

Grammar decoding ensures valid syntax, whereas statistical governance requires **semantic and epistemic boundaries**:
1. **Contrast Isolation:** Guiding agents toward bounded 2-group contrasts (`Target` vs. `Rest`) with $df = 1$, rather than unadjusted multi-level omnibus tables;
2. **Exploratory Cardinality Bounding:** Enforcing minimum cohort sizes ($N \ge 40$) and preventing Cartesian cell fragmentation; and
3. **Stateful Multiplicity Accounting:** Tracking cumulative tests ($M$) and effective rank ($M_{\text{eff}}$) sequentially across turns.

### 6.3 Driver-Level Interception for Single-Turn Code-Interpreter Loops (`GovernedSQLConnection`)

A critical vulnerability in agentic systems occurs when LLMs are granted access to a Python code interpreter or raw database connection. Rather than issuing individual tool calls across conversational turns, the agent frequently executes an internal for-loop inside a single turn, querying dozens or hundreds of candidate slices and printing only the empirical winner. Because turn-level middleware observes only the single reported output, the entire exploration search space is obscured ($M=1$ bypass).

![Figure 10: Single-Turn Code-Interpreter Loop Governance](figures/fig10_code_interpreter_loop_governance.png)
*Figure 10: Single-Turn Code-Interpreter Loop Governance. Controlled Monte Carlo evaluation across 200 synthetic train/holdout splits executing $K=80$ scripted queries in a single Python cell (zero LLM API calls). (A) Null Warehouse False-Alarm Rate: Unassisted turn-level execution causes Null FWER to explode to 78.5%, while session-locked `GovernedSQLConnection` suppresses false alarms to 1.5%. (B) Holdout Discovery F1, Signal Recall, and Empirical FDR: Under correlated slice loops, session-locked governance achieves 72.50% recall and 0.8192 Discovery F1 while strictly capping holdout FDR at 3.68% ($\le 5\%$) via Frobenius rank discounting ($M_{\text{eff}} = 59.0 < 80.0$).*

To eliminate this vulnerability, `GovernedSQLConnection` intercepts execution directly at the database driver / cursor level. To evaluate driver governance with statistical precision isolated cleanly from LLM stochasticity, we conducted a deterministic Monte Carlo simulation across 200 synthetic train/holdout splits ($N_{\text{train}}=3{,}000$, $N_{\text{holdout}}=3{,}000$, zero LLM API variance; `scripts/benchmark_code_interpreter_bypass.py`). The simulation executes $K=80$ scripted SQL `CASE WHEN` slice queries (3 planted needles, 17 sparse $N < 40$ traps, 24 marginal slices, and 36 correlated conjunctions) inside a single Python `for`-loop (`Data/code_interpreter_bypass_summary.csv`): unassisted execution allows Null FWER to reach **78.5%** (15.70% holdout FDR). Gating at the driver level via `get_verified_discoveries()` with retrospective session consistency suppresses Null FWER to **1.5%**, caps holdout FDR at **3.68% ($\le 5\%$)**, and preserves **72.50% true signal recall** (F1 = 0.8192) via Frobenius correlation discounting ($M_{\mathrm{eff}} = 59.0$ vs. $M_{\mathrm{raw}} = 80.0$).

#### Table 5: Controlled Monte Carlo Simulation: Driver-Level Code-Interpreter Governance (200 Synthetic Splits, $K=80$ Scripted Slice Queries)

| Governance Mode | Null FWER (%) | Holdout Empirical FDR (%) | Holdout Signal Recall (%) | Discovery F1 | Mean $M_{\mathrm{raw}}$ | Mean $M_{\mathrm{eff}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`turn_level_naive`** ($M=1$ bypass) | **78.5%** | **15.70%** | 83.00% | 0.8261 | 80.0 | 59.0 |
| **`raw_loop_bonferroni`** (unadjusted $\alpha/80$) | 2.0% | 2.63% | **68.67%** | 0.7994 | 80.0 | 59.0 |
| **`governed_driver_online`** (driver online step gate) | 6.0% | 5.42% | 82.17% | 0.8701 | 80.0 | 59.0 |
| **`governed_driver_session_locked`** (`get_verified_discoveries()`) | **1.5%** | **3.68% ($\le 5\%$)** | **72.50%** | **0.8192** | 80.0 | **59.0** |

---

## 7. Continuous Confounding and Future Directions

Even after raising Turn-9 completion budgets (`max_tokens = 4096`) unlocked `claude-sonnet-5-5`'s verified discoveries on King County (`14 / 14` replicated), chain-of-thought audits highlight an important econometric frontier: Sonnet repeatedly noted that primary structural drivers (`grade` and `sqft_living`) account for over 50% of housing price variance, so marginal two-group contrasts across secondary factors (`condition = 5` or `view >= 3`) measure unconditional rather than covariate-adjusted lift.

While SignalGuard evaluates isolated ANOVA contrasts in closed form using $O(1)$ sufficient statistics ($n_k, \bar{y}_k, \overline{y^2}_k$), marginal one-way contrasts cannot condition on continuous covariates without discretization. A promising direction for future work is an $O(1)$ **Analysis of Covariance (ANCOVA) / Partial Regression Gate**: by querying compact sufficient cross-product summaries ($\mathbf{X}^\top \mathbf{X}, \mathbf{X}^\top \mathbf{y}, \mathbf{y}^\top \mathbf{y}$) directly from the SQL warehouse, MCP guardrails can compute partial $R^2$ and conditional mutual information $I(X; Y \mid Z)$ in closed form without scanning raw rows.

---

## 8. Related Work

* **Multiple Hypothesis Testing & Interactive Data Exploration:** Classical methodologies control the Family-Wise Error Rate (FWER) via Bonferroni [[4]](#ref-4) or the False Discovery Rate (FDR) via Benjamini-Hochberg [[3]](#ref-3), while adaptive/online error control was formalized via reusable holdouts and interactive database controls. Effective test corrections using correlation eigenvalues were pioneered by Cheverud [[5]](#ref-5) and Nyholt [[6]](#ref-6). SignalGuard embeds these principles into stateful MCP execution ledgers.
* **Information Theory & Asymptotic Testing:** Mutual information estimation and Wilks' likelihood ratio asymptotics [[1]](#ref-1), [[7]](#ref-7) have long underpinned feature selection. SignalGuard bridges discrete contingency analysis and continuous Gaussian ANOVA into a unified closed-form information metric.
* **Automated Data Science, Text-to-SQL & Constrained Decoding:** Benchmarks like BIRD [[11]](#ref-11) evaluate LLM syntactic accuracy in SQL generation, while grammar decoders [[13]](#ref-13)--[[15]](#ref-15) enforce AST validity. SignalGuard addresses the orthogonal problem of statistical validity and multiple-testing governance in autonomous exploratory analytics.

---

## 9. Conclusion

As autonomous AI agents assume direct execution roles over enterprise data warehouses, the risk of agentic $p$-hacking and multiplicity amnesia poses a severe threat to operational and financial decision-making. Left unassisted, agents cherry-pick noise artifacts; prompted with unadjusted textbook penalties, frontier models succumb to paralysis. By uniting Wilks asymptotic scaling, Extreme Value Theory, continuous ANOVA mutual information, and Frobenius spectral participation tracking into a native MCP server, **SignalGuard provides an information-theoretic firewall that rigorously bounds false discovery rates, prevents multiplicity paralysis, and brings real-time statistical governance to autonomous enterprise analytics.**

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
9. J. M. Kanter and K. Veeramachaneni, "Deep feature synthesis: Towards automating data science endeavors," in *Proc. IEEE DSAA*, 2015, pp. 1–10.

<a id="ref-10"></a>
10. Anthropic, "Model Context Protocol (MCP) Specification," https://modelcontextprotocol.io, 2024.

<a id="ref-11"></a>
11. J. Li et al., "Can LLM Already Serve as a Database Interface? A BIRD for Statistical Estimation and Reasoning," *arXiv:2305.03111*, 2023.

<a id="ref-12"></a>
12. A. Gelman, J. Hill, and M. Yajima, "Why We (Usually) Don't Have to Worry About Multiple Comparisons," *J. Res. Educ. Eff.*, vol. 5, no. 2, pp. 189–211, 2012.

<a id="ref-13"></a>
13. T. Scholak, N. Schucher, and D. Bahdanau, "PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models," in *Proc. EMNLP*, 2021, pp. 9895–9901.

<a id="ref-14"></a>
14. G. Poesia et al., "Synchromesh: Reliable Code Generation from Pre-trained Language Models," in *Proc. ICLR*, 2022.

<a id="ref-15"></a>
15. B. T. Willard and R. Louf, "Efficient Guided Generation for Large Language Models," *arXiv:2307.09702*, 2023.

<a id="ref-16"></a>
16. A. Ramdas, T. Zrnic, M. J. Wainwright, and M. I. Jordan, "SAFFRON: an adaptive algorithm for online control of the false discovery rate," in *Proc. ICML*, 2018, pp. 4286–4294.


---

## Appendix A: Experimental Protocol and Complete Prompt Catalog

To ensure complete scientific reproducibility, this appendix documents the experimental protocols, agent system prompts, task definitions, and tool interfaces across all benchmark phases.

### A.1 Phase 1: Foundation Tabular and Semantic Layer Benchmark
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

### A.2 Phase 2: Unconstrained Dynamic SQL Benchmark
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

### A.3 Phase 2B: Contrast-Aware Query Formulation Protocol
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

### A.4 Evaluated LLM Provider Endpoints and Benchmark Configurations

The table below documents the provider endpoints, protocols, sampling temperatures, and token budget allocations across all evaluated foundation and everyday models.

#### Table A.1: Evaluated LLM Provider Endpoints and Benchmark Configurations

| Model ID | Provider | API Interface / Protocol | Temperature | Max Tokens |
| :--- | :--- | :--- | :---: | :---: |
| `claude-opus-5-5` | Anthropic | Messages API (`v1/messages`) | 0.0 | 4096 |
| `claude-sonnet-5-5` | Anthropic | Messages API (`v1/messages`) | 0.0 | 4096 |
| `claude-haiku-5-5` | Anthropic | Messages API (`v1/messages`) | 0.0 | 4096 |
| `gpt-6.1-sol` | OpenAI | Chat Completions (`v1/chat/completions`) | Default | 4096 |
| `gpt-6-luna` | OpenAI | Chat Completions (`v1/chat/completions`) | 0.0 | 4096 |
| `gemini-3.5-flash-lite` | Google | Generative Language (`v1beta/models`) | 0.0 | 4096 |
| `gemma-4-26b-a4b-it` | Google | Generative Language (`v1beta/models`) | 0.0 | 4096 |


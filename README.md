# SignalGuard

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-90%20passed-brightgreen.svg)]()
[![MCP Server](https://img.shields.io/badge/MCP-Protocol%20Ready-purple.svg)](https://modelcontextprotocol.io)

> **Stateful statistical guardrails and Model Context Protocol (MCP) server for autonomous LLM data agents and Text-to-SQL semantic layers. Quantifying the Winner's Curse, estimating closed-form noise ceilings (both discrete contingency & continuous SQL ANOVA), and preventing agentic $p$-hacking.**
>
> 📄 **[Read the Full Standalone Technical & Empirical Report (`REPORT.md`)](REPORT.md)** — *Featuring 216 foundation frontier evaluations + 240 open-ended multi-turn agentic SQL evaluations across Google, Anthropic, and OpenAI (`claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`, `gpt-6-luna`, `claude-haiku-5-5`) + 24 live contrast-aware ablation runs, totaling 480 live agent evaluations.*
>
> 🎨 **[Open the Interactive Visual Executive Dashboard](https://eldridzakis.github.io/signal-guard/)** ([source](docs/index.html)) — *A visual explainer for leadership with interactive multi-testing simulations, role-based cost cards, and 1-click PDF export.*
>
> 👔 **[Read the Executive Brief for Non-Data Scientists (`EXECUTIVE_SUMMARY.md`)](EXECUTIVE_SUMMARY.md)** — *A 3-minute guide for Engineering Directors, VPs of Operations, and Finance Leaders on why AI-generated data insights need statistical guardrails.*

---

## ⚡ Executive TL;DR: Why Non-Data Scientists Care

If your organization connects autonomous LLM agents (Claude Code, Cursor, LangChain, Text-to-SQL assistants) to your SQL database or data warehouse to "automatically discover business insights," **your team faces a quiet reliability risk**:

```
           WHAT THE BUSINESS SEES                           WHAT ACTUALLY HAPPENED
┌──────────────────────────────────────────┐    ┌──────────────────────────────────────────┐
│  AI Agent Prompt Response:               │    │  Hidden SQL Session Behind the Scenes:   │
│  "We found that customer segment X has   │    │  • Query 1: region = 'East' (p=0.42, no) │
│   a 42% higher default rate (p < 0.05)!  │ ◄──┼─ • Query 2: age > 50 (p=0.18, no)        │
│   Recommendation: Halt lending to X."    │    │  • ...                                   │
└──────────────────────────────────────────┘    │  • Query 38: region='West' AND tenure<1  │
                                                │    (N=35, p=0.03 - plausibly just chance) │
                                                └──────────────────────────────────────────┘
```

1. **The Silent Multi-Testing Problem:** An LLM agent rarely executes a single query. To answer a high-level question, it slices, filters, and cross-tabulates data across dozens of tool calls, then reports only the most striking results.
2. **Small Slices Produce Convincing Noise:** Test enough segments on small cohorts ($N < 50$) and some will look significant at $p < 0.05$ purely by chance. In our benchmark, frontier LLMs reading a 38-query SQL exploration transcript that contained such small-slice results sometimes promoted them: on the continuous King County mart, **14%–41% of `business_analyst` findings failed holdout replication** (0%–27% under a plain holdout test), while a skeptical-statistician prompt avoided them. See [Phase 1 Foundation Archive](REPORT.md#6-supplementary-materials--phase-1-foundation-archive) in the report.
3. **The Business Fallout:**
   * 💰 **Finance & FP&A:** Budget and pricing decisions anchored on segment effects that do not hold up out-of-sample.
   * ⚙️ **Operations:** Workflows restructured around "bottlenecks" observed in a few dozen records.
   * 🛠️ **Engineering:** Pipelines and features built around signals that provide no real lift.

**What SignalGuard Does:**  
SignalGuard is a **statistical firewall** for agent workflows, exposed as an MCP server and as OpenAI/Anthropic tool schemas. It keeps a running count of how many hypotheses the agent has tested ($M$), raises the significance bar accordingly, and flags findings that do not clear the noise ceiling for that sample size and search budget. For SQL `GROUP BY` results it works from aggregate statistics (`COUNT`, `AVG`, `STDDEV`) rather than raw rows.

> **Benchmark Progression:**  
> * **Phase 1 (Proof-of-Mechanism, 216 runs):** In our scripted baseline benchmark, when the LLM was given SignalGuard's verdicts and instructed to report only verified findings, none of its reported findings failed holdout replication (demonstrating the gating mechanism under fixed transcripts and shared small-cell rules; see [Phase 1 Foundation Archive](REPORT.md#6-supplementary-materials--phase-1-foundation-archive)).
> * **Phase 2 (Independent Agentic Evaluation, 240 live runs):** To provide an unconstrained, independent estimate of production behavior, Phase 2 evaluated models in an interactive SQL loop with decoupled holdout auditing. Under synchronous contrast telemetry across 5 model families, SignalGuard delivered **103 verified holdout signals** (vs. 93 for Bonferroni and 98 for Unassisted) while enforcing **90.4% pooled precision** and the **lowest mean empirical FDR (10.4%)** across all arms (vs. 14.9% for Bonferroni, 14.1% for Unassisted, and 11.9% for online prefix-BH) and suppressing false discoveries on pure noise by **75%**. See [Phase 2 Master Benchmark](REPORT.md#3-headline-benchmark-unconstrained-agentic-sql-exploration-phase-2-240-live-runs).
> * **Phase 2B (Contrast Ablation, 24 live runs):** Tested whether model paralysis stemmed from prompt harness constraints. Supplying isolated contrast primitives (CASE WHEN ... THEN 'target' ELSE 'rest' END) cured Sonnet of Lending Club paralysis (achieving 100% precision on holdout) and prevented Cartesian row truncation in scout models. See [Section 5.3](REPORT.md#53-ablation-study-contrast-aware-query-formulation-and-multiplicity-paralysis-24-live-runs).

👉 *Want the full executive context? Read [`EXECUTIVE_SUMMARY.md`](EXECUTIVE_SUMMARY.md).*

---

## ⚡ 60-Second MCP & Python Driver Quickstart

### 1. Install & Verify
```bash
pip install "signalguard[mcp]"
signalguard-mcp --check
```

### 2. Connect to Claude Desktop or Cursor (`mcpServers`)
Add SignalGuard to your `claude_desktop_config.json` or Cursor settings with automatic schema and correlation preloading:
```json
{
  "mcpServers": {
    "signalguard": {
      "command": "signalguard-mcp",
      "args": ["--csv", "path/to/warehouse.csv", "--target-col", "default_status"]
    }
  }
}
```

### 3. Governed Python Code-Interpreter Driver (8 Lines)
Prevent agentic while-loops and single-turn code interpreters from bypassing multiplicity governance:
```python
import sqlite3
from signalguard import GovernedSQLConnection

raw_conn = sqlite3.connect("warehouse.db")
conn = GovernedSQLConnection(raw_conn, target_col="is_churn", alpha=0.05)
for slice_query in candidate_slice_queries:
    df_slice = conn.query_df(slice_query)  # Intercepted & tracked at driver level
verified = conn.get_verified_discoveries()
print(f"Verified Discoveries (FDR <= 5%): {len(verified)}")
```

> **Key Architectural Breakthroughs:**
> * **Driver-Level Loop Governance (`78.5% -> 1.5%` Null FWER):** In a controlled 200-split Monte Carlo simulation of a scripted Python `for`-loop executing $K=80$ slice queries inside a single cell (`scripts/benchmark_code_interpreter_bypass.py`, zero LLM API variance), turn-level guardrails are completely bypassed, spiking Null FWER to **78.5%** (15.7% holdout FDR). Intercepting at the SQLite cursor via `GovernedSQLConnection` reduces Null FWER to **1.5%** and enforces **3.68% holdout FDR ($\le 5\%$)** with **72.5% true signal recall**.
> * **Formal Online $\alpha$-Wealth Controllers (`LORD++` & `SAFFRON`):** Under controlled 500-trial sequential streams, classical online FDR algorithms suffer severe cold-start starvation when early exploratory queries hit null slices, collapsing true signal recall to **37.9%–39.9%**; SignalGuard maintains **70.1% recall** at **4.71% empirical FDR ($\le 5\%$)** and benchmark-high **0.7695 Discovery F1**.

---

## 📌 Overview

Autonomous LLM data agents (e.g. Claude Code, Cursor, LangGraph pipelines, Text-to-SQL slice explorers) and Automated Machine Learning (AutoML) engines explore massive hypothesis spaces—evaluating thousands to millions of candidate transformations, numerical cuts, n-grams, and database segments.

Selecting features or reporting insights that maximize sample metrics introduces **selection bias (The Winner's Curse)**:
1. **Spurious Discoveries Pass as Genuine:** Random noise slices and features inevitably achieve high sample metric scores purely by chance.
2. **Optimistic Overestimation:** Genuine features exhibit inflated scores on training data compared to test and production data ($`\text{Bias} = \text{Metric}_{\text{train}} - \text{Metric}_{\text{unseen}} > 0`$).
3. **Compounded by Large Search Budgets:** As the search space ($M$) expands, the noise floor and overestimation bias increase systematically.
4. **Agentic $p$-Hacking:** High-velocity autonomous agents that iteratively hypothesize, slice, and test patterns without stateful tracking quickly flood downstream models with multiple-testing artifacts.

**SignalGuard** provides an information-theoretic framework and a **Stateful Model Context Protocol (MCP) Guardrail Server** to:
* **Instantly calculate closed-form noise thresholds** given dataset size ($N$), target distribution ($p$), and search space size ($M$).
* **Act as an active statistical guardrail for LLM agents**, statefully tracking cumulative hypotheses ($M$) and flagging spurious correlations before agents report them as genuine insights.
* **Run vectorized Monte-Carlo permutation tests** (100x faster than traditional dataframe shuffling).
* **De-bias feature importances** and classify features into $1\sigma$ and $2\sigma$ statistical confidence tiers via bootstrap resampling.

---

## 📐 Mathematical Foundations

### 1. Relative Information Gain (RIG) & Wilks' Theorem
Relative Information Gain (normalized mutual information) measures the reduction in target entropy:
$$\text{RIG}(X, Y) = \frac{I(X; Y)}{H(Y)} = \frac{H(Y) - H(Y \mid X)}{H(Y)}$$

For arbitrary $R$-category features ($R \ge 2$) and $C$-class targets ($C \ge 2$), the target prior entropy generalizes to:
$$H(Y) = -\sum_{c=1}^{C} p_c \log_2(p_c) \in (0, \log_2 C] \text{ bits}$$

Under the null hypothesis $H_0$ that candidate feature $X$ and target $Y$ are independent, Wilks' Theorem establishes that the deviance statistic asymptotically follows a Chi-squared distribution with $k = df = (R - 1)(C - 1)$ degrees of freedom:
$$2 N \ln(2) \cdot I(X; Y) \sim \chi^2_k \quad (H_0)$$
which reduces identically to $df = (2-1)(2-1) = 1$ for boolean features and binary targets.

Dividing by the target prior entropy $H(Y)$ gives the asymptotic distribution of null RIG:
$$\text{RIG}_{\text{null}} \sim \frac{\chi^2_k}{2 N \ln(2) \cdot H(Y)}$$

```
Key Theoretical Insights:
• Scaling: Expected null RIG scales as O(k / N).
• Target Imbalance: Lower entropy H(Y) raises the null noise floor!
• High-Cardinality Penalty: A 10-category feature (R=10) on a 4-class target (C=4) carries k=27 df, requiring a proportionately higher RIG to clear noise gates than a binary feature (k=3 df).
• Invariance to Feature Marginals: Null RIG mean is invariant to feature marginal distribution P(X=x).
```

### 2. Search-Space-Aware Noise Gates ($M$ Evaluated Features)
When an AutoML engine or LLM agent evaluates $M$ candidate features:

* **Bonferroni / Šidák Significance Threshold ($\alpha = 0.05$):**

  $$\tau_{\text{significance}}(N, \mathbf{p}, M, k, \alpha) = \frac{F_{\chi^2_k}^{-1}\left(1 - \frac{\alpha}{M}\right)}{2 N \ln(2) \cdot H(Y)}$$

* **Generalized Extreme Value Theory (EVT) Expected Maximum:**

  $$\mathbb{E}\left[\max_{1 \le i \le M} \chi^2_k\right] \approx 2 \ln M + (k - 2) \ln(\ln M) - 2 \ln \Gamma\left(\frac{k}{2}\right) + 2\gamma \quad (\gamma \approx 0.5772)$$

  $$\tau_{\text{EVT}}(N, \mathbf{p}, M, k) \approx \frac{\mathbb{E}\left[\max_{1 \le i \le M} \chi^2_k\right]}{2 N \ln(2) \cdot H(Y)}$$

  > [!NOTE]
  > **Exact Reduction to Binary ($k = 1$):**
  > For binary classification ($C = 2$) and boolean features ($R = 2$), degrees of freedom $k = 1$. Since $\Gamma(1/2) = \sqrt{\pi}$, the EVT threshold simplifies identically to:
  > $$\tau_{\text{EVT}}(N, p, M) \approx \frac{2 \ln M - \ln(\ln M) - \ln \pi + 2\gamma}{2 N \ln(2) \cdot H(p)}$$

### 3. Correlation-Aware Noise Gates & Effective Hypotheses ($M_{\text{eff}} \le M_{\text{raw}}$)
When candidate features are collinear (e.g., interaction grids sharing parent columns, sliding windows, or dense quantile splits), plugging raw $M_{\text{raw}}$ into Bonferroni or EVT over-inflates the noise gate ($\tau(M_{\text{raw}}) > \tau(M_{\text{eff}})$), risking Type II false rejections of moderate genuine signals.

SignalGuard estimates the **Effective Number of Independent Hypotheses ($M_{\text{eff}} \le M_{\text{raw}}$)** in milliseconds using the Cheverud–Nyholt / Li–Ji eigenvalue variance scaling:
$$\text{Var}(\lambda) = \frac{\sum_{i=1}^M \lambda_i^2 - M}{M}, \quad M_{\text{eff}} = 1 + (M - 1)\left(1 - \frac{\text{Var}(\lambda)}{M}\right)$$

Rather than computing an expensive $O(M^3)$ eigendecomposition, SignalGuard evaluates the sum of squared eigenvalues via the Frobenius norm trace identity:
$$\sum_{i=1}^M \lambda_i^2 = \text{Tr}(\mathbf{R}^2) = \|\mathbf{R}\|_F^2$$
* **Primal Formulation ($M \le N$):** Computes sample correlation matrix $\mathbf{R} = \mathbf{Z}^T \mathbf{Z}$ ($M \times M$) in $O(M^2 N)$.
* **Dual Gram Trick ($M > N$):** Computes $\mathbf{G}_{\text{dual}} = \mathbf{Z} \mathbf{Z}^T$ ($N \times N$), which possesses the identical non-zero eigenvalues and computes in $O(N^2 M)$ time!

### 4. Closed-Form Continuous Metric Gate (`ANOVA F -> RIG`) for SQL `GROUP BY` Queries
For continuous business targets (e.g., revenue, house prices, latency) where SQL `GROUP BY` queries return only sufficient statistics `COUNT(*)`, `AVG(y)`, and `STDDEV(y)` across $K$ groups $`\{(n_g, \bar{y}_g, s_g)\}_{g=1}^K`$, SignalGuard avoids arbitrary target binning by using the exact Gaussian / one-way ANOVA mutual information identity:

$$SS_{\text{between}} = \sum_{g=1}^K n_g (\bar{y}_g - \bar{y}_{\text{grand}})^2, \qquad SS_{\text{within}} = \sum_{g=1}^K (n_g - 1) s_g^2, \qquad \eta^2 = \frac{SS_{\text{between}}}{SS_{\text{between}} + SS_{\text{within}}}$$

$$I_{\text{ANOVA}}(X; Y) = -\frac{1}{2} \log_2(1 - \eta^2), \qquad G_{\text{equiv}} = -N \ln(1 - \eta^2) \sim \chi^2_{K-1} \quad (H_0)$$

This maps any continuous SQL `GROUP BY` query directly onto SignalGuard's $\chi^2_{K-1}$ Extreme Value Theory envelope (`anova_rig_from_group_stats` and `evaluate_continuous_group_aggregation`) without requiring raw row-level data.

---

## 🏆 Key Empirical Benchmark Results (480 Live Agent Evaluations)

See **[`REPORT.md`](REPORT.md)** for the complete technical report, mathematical derivations, and full tables across **Anthropic Claude Opus 5.5** (`claude-opus-5-5`), **Claude Sonnet 5.5** (`claude-sonnet-5-5`), **OpenAI GPT-6.1 Sol** (`gpt-6.1-sol`), and **Google Gemini 3.5 Flash Lite** (`gemini-3.5-flash-lite`) on **Lending Club ($N=54.6\text{k}$)**, **King County Housing ($N=21.6\text{k}$)**, and **UCI Bank Marketing ($N=41.2\text{k}$)**.

![Phase 2 Cross-Model Empirical Matrix across 240 Live Agentic Sessions](notebooks/figures/fig8_phase2_model_matrix.png)
*Figure: Phase 2 Empirical Matrix across 240 live multi-turn agent evaluations. (Left) Out-of-sample Discovery F1 score across statistical arms. (Right) Replicated signal volume on decoupled holdout vaults. SignalGuard leads verified holdout replications in Gemini Flash Lite (26), GPT-6.1 Sol (25), Claude Sonnet 5.5 (23, benchmark-high 0.570 F1), and Claude Haiku 5.5 (18), delivering 103 verified signals across models with 90.4% pooled precision and 10.4% mean FDR.*

![Real-World Frontier LLM Replication & False Discovery Audit](notebooks/figures/fig4_real_world_frontier_replication.png)

![SQLite Warehouse + Semantic Layer + Continuous ANOVA Gate](notebooks/figures/fig7_sql_semantic_layer_benchmark.png)

### How Statistical Governance Arms Compare in Agent Loops

| Approach | How It Operates | Multiplicity Amnesia? | Collinear Spaces? | Sequential Stopping Valid? | Phase 2 Holdout Precision / Mean FDR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Unassisted LLM Agent** | Evaluates cohorts sequentially, reports top naive $p < 0.05$ lifts | ❌ **Severe** (forgets depth by 4×–8×) | ❌ Promotes noise artifacts | ❌ Uncalibrated | **86.0% Precision** (14.1% Mean FDR) |
| **Sequential Bonferroni (`alpha / M`)** | Divides $\alpha$ by raw cumulative query count $M_{\text{raw}}$ | ✅ Tracks $M_{\text{raw}}$ in middleware | ❌ Over-penalizes collinear slices | ✅ FWER valid | **80.9% Precision** (14.9% Mean FDR) |
| **Online Prefix-BH (`q < 0.05`)** | Re-runs Benjamini-Hochberg over prefix $p$-values at each turn | ✅ Tracks prefix $M$ in middleware | ⚠️ Assumes PRDS dependence | ⚠️ Heuristic mid-loop (non-formal stopping) | **92.1% Precision** (11.9% Mean FDR) |
| **SignalGuard MCP Server** | Stateful ledger + correlation-adjusted $\tau_{\text{sig}}(M_{\text{eff}})$ + small-cell veto | ✅ **Immune** (tracks exact $M_{\text{eff}}$) | ✅ **Spectral discounting** ($M_{\text{eff}} \le M_{\text{raw}}$) | ✅ **Native MCP Tool Interceptor** | **90.4% Precision** (**10.4% Mean FDR**, 75% null noise cut) |

* **Online FDR Wealth Starvation (`LORD++` & `SAFFRON`):** While classical online algorithms (Javanmard & Montanari 2018; Ramdas et al. 2018) guarantee asymptotic online FDR control, their decaying gamma schedules cause severe cold-start starvation in finite exploratory sessions ($T \le 16$), dropping true signal recall to **37.9%–39.9%** (vs. **70.1%** for SignalGuard at **4.71% FDR**).
* **Driver-Level Loop Governance (`GovernedSQLConnection`):** In a controlled 200-split Monte Carlo simulation of a single-turn Python `for`-loop executing 80 queries without turn-level tool calls (`scripts/benchmark_code_interpreter_bypass.py`), naive turn-level middleware allows a **78.5% Null FWER** (15.7% holdout FDR). Intercepting at the SQLite connection level via `GovernedSQLConnection` suppresses Null FWER to **1.5%** and holdout FDR to **3.68% ($\le 5\%$)** while preserving **72.5% true signal recall**.


---

## 🤖 Agentic ML & MCP Guardrail Integration

Autonomous data science and Text-to-SQL agents running in while-loops act as high-velocity multiple-testing machines. As they slice warehouses or engineer features, standard significance criteria fail because the search space ($M$) is constantly growing.

**SignalGuard** includes a stateful **Model Context Protocol (MCP)** server and framework-agnostic agent tools to act as an active gatekeeper:

```mermaid
flowchart LR
    A["LLM Agent (Claude Code / LangGraph / Cursor)"] -->|"Propose Feature or Slice"| B["SignalGuard (MCP Guardrail)"]
    B -->|"Stateful Tracker (M += 1)"| C{"Noise Gate Check"}
    C -->|"RIG >= tau_sig"| D["VERIFIED_SIGNAL<br>(Proceed)"]
    C -->|"tau_evt <= RIG < tau_sig"| E["BORDERLINE_WARNING<br>(Needs Holdout Validation)"]
    C -->|"RIG < tau_evt"| F["REJECT_SPURIOUS_NOISE<br>(Discard)"]
    D & E & F -->|"Agent Directive"| A
```

### 1. Registering the MCP Server in Claude Desktop / Cursor / Claude Code

Add the server to your `claude_desktop_config.json` (or Cursor MCP settings):

```json
{
  "mcpServers": {
    "signalguard": {
      "command": "signalguard-mcp"
    }
  }
}
```

Or run via Python directly:
```bash
pip install -e ".[mcp]"
signalguard-mcp
```

### 2. Available MCP & Agent Tools

* **`evaluate_feature_or_slice`**: Stateful gatekeeper for individual features or 2x2 / $R \times C$ contingency slices. Automatically ratchets $M$, checks the finite-sample Cochran condition ($\min E_{rc} \ge 1$ and $<20\%$ cells $< 5$), and returns authoritative agent directives (`VERIFIED_SIGNAL`, `BORDERLINE_WARNING`, `REJECT_SPURIOUS_NOISE`).
* **`audit_dataframe_candidates`**: Audits batches of features from CSV/Parquet files or in-memory DataFrames, running Out-of-Fold (OOF) cross-validation and $2\sigma$ bootstrap stability classification.
* **`get_search_budget_status`**: Returns current hypothesis testing volume ($M$), current noise floor, gate inflation ratio, and optimal stopping recommendations.
* **`reset_session_budget`**: Resets the hypothesis counter when starting a fresh dataset or analysis task.

### 3. Using in Python Agent Reflection Loops (LangGraph / CrewAI / Raw LLM)

```python
from signalguard import SignalGuardSessionLedger

ledger = SignalGuardSessionLedger()

# Agent evaluates an engineered feature or database slice
verdict = ledger.evaluate_feature_or_slice(
    observed_rig=0.012,
    nrows=4000,
    minority_frac=0.20,
    session_id="customer_churn_analysis",
    feature_name="days_since_last_login > 30"
)

print(verdict["verdict"])         # "VERIFIED_SIGNAL" | "BORDERLINE_WARNING" | "REJECT_SPURIOUS_NOISE"
print(verdict["agent_directive"]) # Authoritative natural-language directive for LLM
```

Or plug in ready-to-use OpenAI / Anthropic schemas:
```python
from signalguard import get_openai_tools, get_anthropic_tools, create_agent_tools

tools = create_agent_tools()
dispatch_dict = tools.to_callable_dict()
openai_tool_schemas = get_openai_tools()
```

---

## 🚀 Quickstart

### Installation
```bash
git clone https://github.com/eldridzakis/signal-guard.git
cd signal-guard
pip install -e .

# Or with MCP server support:
pip install -e ".[mcp]"
```

### 1. Instant Noise Threshold Calculation
Calculate how high a feature's RIG must be to be statistically distinguished from noise after evaluating $M=20,000$ candidates on a dataset of 5,000 rows with a 15% minority class:

```python
from signalguard import estimate_noise_threshold, SignalNoiseThreshold

# Instant lookup (< 1 millisecond)
tau = estimate_noise_threshold(nrows=5000, minority_frac=0.15, n_features_evaluated=20000, alpha=0.05)
print(f"Noise threshold: RIG must exceed {tau:.5f}")

# Full search-space sensitivity table
estimator = SignalNoiseThreshold(nrows=5000, target_distribution=0.15)
summary_df = estimator.evaluate_search_space([100, 1000, 10000, 100000])
print(summary_df)
```

### 2. Fast Monte-Carlo Permutation Test
```python
from signalguard import PermutationObject

perm = PermutationObject()
perm.set_data_parameters(nrows=2000, class_weights=[0.25])
perm.feature_fractions = [0.10]
perm.create_synthetic_data(seed=42)

# Runs 5,000 permutations in seconds using vectorized NumPy bincount
null_df = perm.calculate_null_rigs(permutations=5000)
perm.null_rigs_comparison(threshold=0.005)
```

### 3. Feature De-Biasing & Stability Classification
```python
from signalguard import SignalDebiaser

# 1. Compute holdout bias: Bias = Train_Metric - Unseen_Metric
df_bias = SignalDebiaser.compute_holdout_bias(df_train, df_test, target='target')
median_bias = df_bias['test_bias'].median()

# 2. De-bias and classify stability via Bootstrap 1-sigma & 2-sigma testing
df_stability = SignalDebiaser.bootstrap_stability_analysis(
    df=df_train,
    target='target',
    estimated_bias=median_bias,
    n_bootstraps=100
)

# Features with corrected_rig - 2*sigma > 0 are robust to selection bias
stable_features = df_stability[df_stability['is_2_sigma']]
print(stable_features[['feature', 'train_rig', 'corrected_rig', 'stability_class']])
```

---

## 📊 End-to-End Walkthrough Notebooks

| Notebook | Description |
| :--- | :--- |
| **[`01_feature_noise_thresholds.ipynb`](notebooks/01_feature_noise_thresholds.ipynb)** | Mathematical proofs, asymptotic $\chi^2$ vs Monte-Carlo permutations, parameter sweeps ($N$, minority class $p$), and Bonferroni/EVT noise gates. |
| **[`02_selection_bias_and_debiasing.ipynb`](notebooks/02_selection_bias_and_debiasing.ipynb)** | Quantifying the Winner's Curse on Lending Club loan defaults, measuring search complexity vs. bias, and executing $1\sigma / 2\sigma$ bootstrap de-biasing. |
| **[`03_agent_phacking_benchmark.ipynb`](notebooks/03_agent_phacking_benchmark.ipynb)** | Autonomous agent p-hacking benchmark ($M > 500$ hypotheses), real-time trajectory hero chart, subgroup slicing ($N \to 0$), Frobenius $M_{\text{eff}}$ analysis, and bootstrap needle recovery. |
| **[`04_llm_persona_and_modality_benchmark.ipynb`](notebooks/04_llm_persona_and_modality_benchmark.ipynb)** | LLM agent personas (Business Analyst vs. Statistician vs. SignalGuard), The Hawthorne Effect & Batch Blindness ($8\times$–$25\times$ gap), and Raw CSV vs. Governed Semantic Layer modality benchmark. |
| **[`05_frontier_llm_benchmark.ipynb`](notebooks/05_frontier_llm_benchmark.ipynb)** | **Synthetic Control Frontier LLM Benchmark:** Empirical validation across **Anthropic Claude Opus 5.5**, **OpenAI GPT-6.1 Sol**, **Google Gemini 3.5 Flash Lite**, and **Claude Sonnet 5.5** on synthetic control datasets. |
| **[`06_real_world_and_agentune_benchmark.ipynb`](notebooks/06_real_world_and_agentune_benchmark.ipynb)** | **Real-World Holdout, Local SQLite Semantic Warehouse, Continuous ANOVA Gate & Agentune AutoML Benchmark:** 216 live frontier LLM runs across Lending Club, King County Housing (both binary & continuous `log_price` SQL ANOVA), and UCI Bank Marketing, plus 3,000-candidate AutoML feature overfitting audit. |
| **[`07_phase2_agentic_sql_benchmark.ipynb`](notebooks/07_phase2_agentic_sql_benchmark.ipynb)** | **Phase 2 Open-Ended Agentic SQL Multiplicity Matrix & Decoupled Holdout Replication:** 240 live multi-turn agentic SQL sessions across 5 models (`gemini-3.5-flash-lite`, `gpt-6.1-sol`, `claude-haiku-5-5`, `claude-sonnet-5-5`, `gpt-6-luna`), analyzing Discovery F1, signal volume, and model behavioral profiles across 4 statistical arms. |


---

## 📂 Repository Structure

```
signal-guard/
├── REPORT.md                     # Standalone executive & technical empirical report
├── paper/                        # Academic paper, LaTeX manuscript, & figures
│   ├── main.tex
│   ├── references.bib
│   ├── paper.md
│   └── figures/
├── articles/                     # Practitioner deep-dives & executive assets
│   ├── medium_article.md
│   └── linkedin_post.md
├── signalguard/                   # Core library
│   ├── __init__.py               # Public API exports
│   ├── metrics.py                # Fast entropy, mutual info, RIG calculations
│   ├── threshold.py              # Analytical Chi-squared, EVT, Frobenius M_eff, & ANOVA F->RIG estimators
│   ├── permutation.py            # Vectorized Monte-Carlo permutation tester
│   ├── debias.py                 # Out-of-Fold (OOF) & Bootstrap de-biasing engine
│   ├── automl_utils.py           # AutoML operational log parsing & regression target binning
│   ├── mcp_server.py             # MCP guardrail server + stateful session ledger (NoiseGateSessionLedger)
│   ├── agent_tools.py            # OpenAI/Anthropic tool schemas & callable dispatchers
│   ├── agent_sandbox.py          # Synthetic benchmarks & agent simulation telemetry
│   ├── persona_benchmark.py      # LLM personas, Hawthorne self-tracking, & live LLM evals
│   ├── real_world_benchmark.py   # Real-world train/holdout vault benchmark
│   ├── agentune_benchmark.py     # Agentune-style AutoML overfitting benchmark
│   ├── sql_semantic_benchmark.py # Local SQLite warehouse + governed semantic layer SQL benchmark
│   ├── phase2_benchmark.py       # Phase 2 unconstrained multi-turn agentic SQL exploration benchmark
│   ├── online_fdr.py             # Formal online FDR controllers (LORD++, SAFFRON) & cluster bootstrap
│   └── governed_driver.py        # Driver-level code-interpreter loop interceptor (GovernedSQLConnection)
├── notebooks/                    # Self-contained walkthroughs
│   ├── 01_feature_noise_thresholds.ipynb
│   ├── 02_selection_bias_and_debiasing.ipynb
│   ├── 03_agent_phacking_benchmark.ipynb
│   ├── 04_llm_persona_and_modality_benchmark.ipynb
│   ├── 05_frontier_llm_benchmark.ipynb
│   ├── 06_real_world_and_agentune_benchmark.ipynb
│   ├── 07_phase2_agentic_sql_benchmark.ipynb
│   └── figures/                  # Publication-grade benchmark plots (fig1 through fig10, hero figure)
├── tests/                        # Automated unit tests (90 tests across 16 test suites)
├── .github/workflows/ci.yml      # Automated GitHub Actions test workflow across Python 3.10-3.13
├── Data/                         # Benchmark datasets & cached frontier LLM evaluation CSVs
├── pyproject.toml                # Modern package configuration (with CLI scripts)
└── README.md
```

---

## 🧪 Testing

Run the comprehensive unit and integration test suite (90 passing tests across mathematical bounds, ANOVA equivalence, MCP server protocol, online FDR controllers, and decoupled holdout benchmarks):

```bash
# Using pytest:
pytest -v

# Or using standard unittest:
python -m unittest discover -s tests -v
```

All 90 tests pass in about 60–90 seconds.

---

## 📜 Citation & License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

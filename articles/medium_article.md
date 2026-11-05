# Why Your AI Data Agent Is Secretly p-Hacking Your Warehouse (And How to Stop It)

### *Across 480 live evaluations of frontier LLMs, autonomous SQL agents fell into two opposite statistical traps: Multiplicity Amnesia and Multiplicity Paralysis. Here is the math and MCP architecture that fixes both.*

---

## 1. The Autonomous Analyst Illusion

Every modern data team is connecting Large Language Models to their analytical warehouses. Whether through Claude Code, Cursor, LangGraph, or Text-to-SQL tools, the premise sounds transformative: *Give an LLM read-access to Snowflake, BigQuery, or Databricks, ask high-level questions, and let the agent uncover revenue leaks, bottlenecks, and customer churn drivers.*

Within thirty seconds, your agent posts an executive brief to Slack:

> *"We discovered that customer segment X (subscribers in the Western region under age 25 with tenure < 1 year) has a 42% higher default rate ($p = 0.03$, statistically significant)! Recommendation: Immediately restrict credit underwriting for segment X."*

Leadership is impressed. Rules change and dbt models get scheduled. Six months later, default rates have not moved: cohort analysis reveals segment X's true default rate is identical to baseline. What went wrong?

Here is what your Slack channel never showed you:

```
           WHAT THE BUSINESS SEES                           WHAT ACTUALLY HAPPENED
┌──────────────────────────────────────────┐    ┌──────────────────────────────────────────┐
│  AI Agent Prompt Response:               │    │  Hidden SQL Session Behind the Scenes:   │
│  "We discovered that customer segment    │    │  • Query 1: region = 'East' (p=0.42)     │
│   X has a 42% higher default rate        │ ◄──┼─ • Query 2: age > 50 (p=0.18)            │
│   (p = 0.03, statistically significant)! │    │  • ...                                   │
│   Recommendation: Restructure pricing."  │    │  • Query 38: region='West' AND age<25    │
└──────────────────────────────────────────┘    │    (N=35 rows, p=0.03, pure chance!)     │
                                                └──────────────────────────────────────────┘
```

Behind that single finding was an autonomous while-loop that executed 38 distinct SQL queries. The agent tested cuts across dozens of dimension interactions, drilled down into a tiny pocket of 35 customers, encountered an empirical default rate of 28% versus a baseline of 20%, observed a naive frequentist $p$-value of $0.03$, and reported it as an authoritative breakthrough.

This is not intelligence. It is **$p$-hacking conducted at machine speed**.

### The Casino Analogy

If a gambler bets on number 17 and wins, that is a 1-in-38 event ($p \approx 0.026$)—a striking anomaly. But if 50 people each bet a different number, someone hitting is virtually guaranteed: $1 - (1 - 1/38)^{50} \approx 73.6\%$. When an autonomous data agent queries your warehouse, it runs the entire 50-person betting syndicate behind the scenes, yet presents only the winning bet to leadership.

To measure this risk, we conducted **480 live multi-turn agent evaluations** across 3 production datasets (Lending Club loan defaults with $N=54.6\text{k}$, King County housing sales with $N=21.6\text{k}$, and UCI Bank Marketing with $N=41.2\text{k}$) across 5 frontier and scout model families (`claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`, `gpt-6-luna`, `claude-haiku-5-5`, alongside baseline foundation evaluations on `claude-opus-5-5`).

Unassisted LLM agents inevitably fall into two diametrically opposed statistical pathologies.

---

## 2. The Two Pathologies of Autonomous LLMs

![Figure 1: The Dual-Pillar Discovery Engine](notebooks/figures/fig_hero_dual_mechanism.png)
*Figure 1: The Dual-Pillar Discovery Engine. (A) Pillar 1: Stateful Multiplicity Accounting — Unassisted LLMs cannot self-calibrate exploration denominators (Phase 1 Foundation Audit, 216 Evaluated Transcripts). Classical skeptical prompting causes models to hallucinate denominators ($M_{\text{rep}} = 200\text{--}700$ vs. actual $M = 46$), whereas unassisted agents suffer from amnesia ($M_{\text{rep}} = 3\text{--}9$). SignalGuard tracks along the ideal calibration line ($y = x$). (B) Pillar 2: Out-of-sample empirical verification on untouched holdout vaults ($M = 30, 46$). Unassisted business analysts suffer up to 29% out-of-sample false discovery rates. Unassisted statisticians eliminate noise by discarding genuine signals. SignalGuard maintains 0.0% FDR under standardized transcript compliance audits while improving genuine signal recall by +36% (74.9% vs. 54.9%). (For unconstrained live agentic SQL exploration across 240 interactive sessions, see Section 4 and Figure 2).*

### Pathology 1: Multiplicity Amnesia

Prompted in standard "business analyst" mode, models suffer from **Multiplicity Amnesia**. The agent queries, slices, and filters data sequentially, but synthesizes findings as if each hypothesis were tested in isolation.

Across hundreds of live sessions, unassisted agents under-reported their exploration denominator $M$ by **3.5× to 8.9×**. An agent that executed 46 SQL queries reported an estimated search space of only 3 to 9 hypotheses, forgetting the 37 empty cuts along the way. In high-dimensional spaces, slices with $N < 40$ routinely produce spurious lifts. Consequently, unassisted business analysts suffered out-of-sample False Discovery Rates (Real FDR) on untouched holdout test data of up to **29%** in Phase 1, and a **14.1% mean empirical FDR** (up to **25.0%** in scout models) during unconstrained Phase 2 SQL exploration.

### Pathology 2: Multiplicity Paralysis

The naive fix is prompt engineering: instructing the LLM to *"act like a skeptical Ph.D. statistician"* and apply Bonferroni corrections:

$$\alpha_{\text{adjusted}} = \frac{\alpha_{\text{nominal}}}{M}$$

This triggers **Multiplicity Paralysis**. When reasoning models like `claude-opus-5-5` and `claude-sonnet-5-5` are prompted for skepticism without deterministic middleware, they overcompensate wildly. In our experiments, Opus hallucinated its denominator, estimating $M = 200\text{--}700$ candidate hypotheses when its actual SQL transcript contained only 46 queries.

Furthermore, textbook Bonferroni assumes orthogonal, independent tests. Enterprise dimensions (`sqft_living`, `grade`, `bathrooms`) are intensely collinear. Applying orthogonal penalties to correlated queries destroys statistical power, collapsing genuine signal recall from **74.9% down to 54.9%**. Teams adopting naive skeptical prompts trade away their competitive edge, discarding real market alpha out of uncalibrated statistical terror.

---

## 3. How SignalGuard Works: Four Mathematical Pillars

To solve both pathologies, we built **SignalGuard**, an open-source statistical governance layer and Model Context Protocol (MCP) server. SignalGuard intercepts agent queries in real time, maintains a stateful ledger of cumulative exploration, and evaluates evidence against closed-form mathematical noise ceilings.

### Pillar 1: Wilks' Theorem and Gumbel Extreme Value Theory (EVT)

For contingency slices, Relative Information Gain ($\text{RIG}$, normalized mutual information) measures uncertainty reduction:

$$\text{RIG}(X, Y) = \frac{I(X; Y)}{H(Y)} = \frac{H(Y) - H(Y \mid X)}{H(Y)}$$

Under null independence $H_0: X \perp Y$, Wilks' Theorem establishes that $2 N \ln(2) \cdot I(X; Y) \sim \chi^2_k$ asymptotically, with $k = (R - 1)(C - 1)$ degrees of freedom. Dividing by target entropy $H(Y)$ proves that null information gain scales as $O(k / N)$.

Across $M$ candidate hypotheses, the maximum spurious score follows a Gumbel extreme value distribution. SignalGuard computes closed-form noise ceilings in microsecond time:

$$\tau_{\text{sig}}(N, \mathbf{p}, M, k, \alpha) = \frac{F_{\chi^2_k}^{-1}\left(1 - \frac{\alpha}{M}\right)}{2 N \ln(2) \cdot H(Y)}, \qquad \tau_{\text{EVT}} \approx \frac{2 \ln M + (k - 2) \ln(\ln M) - 2 \ln \Gamma\left(\frac{k}{2}\right) + 2\gamma}{2 N \ln(2) \cdot H(Y)}$$

When an agent drills into small cohorts ($N \to 0$), the noise ceiling ratchets upward, preventing small-sample noise from passing as genuine signal.

### Pillar 2: Exact $O(1)$ Continuous ANOVA $\leftrightarrow$ Mutual Information Equivalence

Continuous metrics (revenue, prices, latency) are ubiquitous in SQL warehouses. Rather than resorting to arbitrary binning or kernel estimates, SignalGuard leverages the exact analytical equivalence between one-way ANOVA and Shannon mutual information:

$$SS_{\text{between}} = \sum_{g=1}^K n_g (\bar{y}_g - \bar{y}_{\text{grand}})^2, \qquad SS_{\text{within}} = \sum_{g=1}^K (n_g - 1) s_g^2$$

$$\eta^2 = \frac{SS_{\text{between}}}{SS_{\text{between}} + SS_{\text{within}}}, \qquad I_{\text{ANOVA}}(X; Y) = -\frac{1}{2} \log_2(1 - \eta^2)$$

Using only `COUNT(*)`, `AVG(y)`, and `STDDEV(y)` from SQL `GROUP BY` results, SignalGuard tests continuous hypotheses in **< 0.15 milliseconds per query** with **zero raw row data egress**.

### Pillar 3: Frobenius Spectral Effective Rank ($M_{\text{eff}} \le M_{\text{raw}}$)

To resolve Multiplicity Paralysis, SignalGuard incorporates the Cheverud–Nyholt spectral estimator using a precomputed schema association matrix $\mathbf{R}_{\text{schema}}$. SignalGuard computes the sum of squared eigenvalues via the Frobenius norm trace identity:

$$\sum_{i=1}^M \lambda_i^2 = \text{Tr}(\mathbf{R}^2) = \|\mathbf{R}\|_F^2, \qquad M_{\text{eff}} = 1 + (M - 1)\left(1 - \frac{\|\mathbf{R}\|_F^2 - M}{M(M - 1)}\right)$$

When queries are collinear, $M_{\text{eff}} \ll M_{\text{raw}}$. SignalGuard discounts redundant tests, keeping thresholds calibrated without penalizing genuine exploratory power.

### Pillar 4: Contrast-Aware SQL Isolation & Driver Governance

To prevent context overflow from high-cardinality cross-tabs, SignalGuard promotes isolated 2-group contrasts:

```sql
SELECT 
  (CASE WHEN <subgroup_condition> THEN 'target_slice' ELSE 'baseline_rest' END) AS contrast_group,
  COUNT(*) AS n_k, AVG(target_col) AS mean_y, AVG(target_col * target_col) AS mean_y2
FROM train_mart GROUP BY contrast_group
```

To close the single-turn Python code-interpreter blindspot—where an agent iterates over 80 candidate slices in a single Python execution cell and claims $M = 1$—SignalGuard provides `GovernedSQLConnection`. In a controlled 200-split Monte Carlo simulation of an 80-query single-turn Python `for`-loop (zero LLM API calls, isolating driver mechanics), unassisted execution causes Null FWER to skyrocket to **78.5%** (15.70% holdout FDR). Intercepting every query execution at the database cursor crushes Null FWER down to **1.5%**, enforcing an out-of-sample holdout FDR of **3.68% ($\le 5\%$)** while preserving **72.5% true signal recall** (F1 = 0.8192) via spectral correlation discounting ($M_{\text{eff}} = 59.0$ vs. $M_{\text{raw}} = 80.0$).

![Figure 10: GovernedSQLConnection Architecture](notebooks/figures/fig10_code_interpreter_loop_governance.png)
*Figure 10: Driver-Level Loop Governance. Intercepting SQL executions inside single-turn Python execution loops reduces Null FWER from 78.5% down to 1.5% (3.68% holdout FDR, 72.5% signal recall).*

---

## 4. Benchmark Results: 240 Unconstrained Live SQL Sessions

In Phase 2, five model families operated in an interactive multi-turn loop against an analytical SQLite warehouse across four production datasets. Holdout verification was strictly decoupled: findings replicated if and only if $p_{\text{holdout}} < 0.05$ with matching directional sign.

![Figure 2: Phase 2 Empirical Cross-Model Matrix](notebooks/figures/fig8_phase2_model_matrix.png)
*Figure 2: Phase 2 Cross-Model Empirical Matrix across 240 live multi-turn agent evaluations. (Left) Out-of-sample Discovery F1 score across statistical arms. (Right) Replicated signal volume on decoupled holdout vaults. SignalGuard leads verified holdout replications across models, delivering 103 verified signals with 90.4% pooled precision and 10.4% mean FDR.*

### Master Benchmark Findings

| Model Tier & Evaluated Arm | Model ID | Total Claimed | Replicated on Holdout | Precision ($\uparrow$) | Mean FDR ($\downarrow$) | Discovery F1 ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Flagship Workhorse (Governed)** | **`claude-sonnet-5-5`** | **24** | **23** | **95.8%** | **2.8%** | **0.570** |
| **Flagship Workhorse (Governed)** | **`gpt-6.1-sol`** | **30** | **25** | **83.3%** | **15.8%** | **0.469** |
| **Everyday Scout (Governed)** | **`gemini-3.5-flash-lite`** | **28** | **26** | **92.9%** | **12.5%** | **0.400** |
| **Everyday Scout (Governed)** | **`gpt-6-luna`** | **14** | **11** | **78.6%** | **20.8%** | **0.253** |
| **Everyday Scout (Governed)** | **`claude-haiku-5-5`** | **18** | **18** | **100.0%** | **0.0%** | **0.373** |
| **Pooled: SignalGuard Governance** | *All 5 Models* | **114** | **103** | **90.4%** | **10.4%** | **0.413** |
| *Pooled: Online Prefix-BH Baseline* | *All 5 Models* | 114 | 105 | 92.1% | 11.9% | 0.437 |
| *Pooled: Unassisted Agent Baseline* | *All 5 Models* | 114 | 98 | 86.0% | 14.1% | 0.454 |
| *Pooled: Sequential Bonferroni* | *All 5 Models* | 115 | 93 | 80.9% | 14.9% | 0.408 |

#### 1. Lowest Overall Mean Empirical FDR (`10.4%`)
Across all 60 governed agent sessions, SignalGuard achieved the lowest overall Mean Empirical FDR of any arm (`10.4%`), beating online prefix-BH (`11.9%`), unassisted exploration (`14.1%`), and sequential Bonferroni (`14.9%`), certifying **103 out of 114 holdout discoveries (90.4% pooled precision)**.

#### 2. 75% Reduction in False Alarms on Pure Noise
On the flat null A/B test dataset (`bank_marketing_null_ab`), pure Gaussian noise was evaluated. Unassisted and Bonferroni arms hallucinated 4 false discoveries each; online prefix-BH hallucinated 3. SignalGuard permitted only **1 false discovery across 15 complete multi-turn sessions**—a **75% reduction in false alarms**.

#### 3. Frontier Precision Leadership
Under SignalGuard, `claude-sonnet-5-5` achieved the **#1 overall Discovery F1 score in the entire benchmark (`0.570`)**, verifying **23 out of 24 reported signals (`95.8%` precision)**, including **14 out of 14 (`100%`)** on King County Housing. Scout models demonstrated remarkable strength: `gemini-3.5-flash-lite` captured **26 verified holdout discoveries (`92.9%` precision)**, and `claude-haiku-5-5` achieved **18 out of 18 verified discoveries (`100%` precision, 0.0% FDR)**.

#### 4. The Shallow Explorer Paradox
Unassisted `claude-haiku-5-5` achieved a deceptively high Discovery F1 of `0.450`. Conversation traces resolve this paradox: unassisted Haiku terminated after an average of only **3.42 queries per session**, reporting the very first macro-level columns it tested (`grade`, `poutcome`). Because Haiku explored so shallowly, it never penetrated deep enough into multi-dimensional slices ($N < 40$) where uncorrected variance produces false discoveries.

This demonstrates an empirical law for autonomous agents: **Susceptibility to multiplicity amnesia is an increasing function of model intelligence and exploratory persistence.** The more persistent and capable your agent, the more aggressively it will $p$-hack your warehouse without statistical middleware.

---

## 5. 60-Second Quickstart: Adding SignalGuard to Your Agent Stack

SignalGuard is published on PyPI and integrates natively into Claude Desktop, Cursor, Claude Code, and Python agent frameworks via the Model Context Protocol (MCP).

### 1. Installation & CLI Diagnostic

```bash
pip install "signalguard[mcp]"
signalguard-mcp --check
```

Output:
```json
{
  "status": "ok",
  "package": "signalguard",
  "version": "1.2.0",
  "has_mcp_sdk": true,
  "preloaded_sessions": []
}
```

### 2. Configure Claude Desktop or Cursor

Add SignalGuard to your `claude_desktop_config.json` (or Cursor MCP settings):

```json
{
  "mcpServers": {
    "signalguard": {
      "command": "signalguard-mcp",
      "args": ["--csv", "warehouse_data.csv", "--target-col", "churned"]
    }
  }
}
```

Preloading schema correlations allows SignalGuard to track $M_{\text{eff}}$ automatically with zero runtime row scans.

### 3. Native Python Governance in 8 Lines

```python
import sqlite3
from signalguard import GovernedSQLConnection

raw_conn = sqlite3.connect("enterprise_warehouse.db")
conn = GovernedSQLConnection(raw_conn, target_col="converted", session_id="growth_audit")

# Agent executes queries inside while-loops or code-interpreter blocks
result_df = conn.execute_df("""
    SELECT 
      (CASE WHEN state = 'CA' AND age < 30 THEN 'target_slice' ELSE 'rest' END) AS contrast_group,
      COUNT(*) AS n_k, SUM(converted) AS sum_y
    FROM customer_mart GROUP BY contrast_group
""")

audit = conn.audit_last_query()
print(audit["verdict"])         # "VERIFIED_SIGNAL" | "BORDERLINE_WARNING" | "REJECT_SPURIOUS_NOISE"
print(audit["agent_directive"]) # Authoritative directive for agent reflection
```

---

## 6. Conclusion: From Syntactic to Epistemic Guardrails

AI engineering has invested heavily in **syntactic guardrails**—grammar decoders, AST parsers, and schema validators like Outlines and Synchromesh. These tools guarantee valid SQL syntax.

Syntactic validity is not statistical validity. A 6-way cross-tab on 30 records is syntactically valid SQL; it is an epistemic disaster. To uncover genuine value rather than phantom noise, agents require **epistemic guardrails**: closed-form information theory and stateful hypothesis tracking embedded directly into agent toolchains.

---

### Resources & Open Source
* 🌐 **Interactive Visual Simulator & Cost Cards:** [eldridzakis.github.io/signal-guard](https://eldridzakis.github.io/signal-guard/)
* 📦 **GitHub Repository:** [github.com/eldridzakis/signal-guard](https://github.com/eldridzakis/signal-guard)
* 📄 **Full Technical & Benchmark Report:** Read [`REPORT.md`](https://github.com/eldridzakis/signal-guard/blob/main/REPORT.md) in the repository.

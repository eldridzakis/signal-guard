# SignalGuard: LinkedIn Launch Assets & Carousel Deck

This document contains two ready-to-post, high-impact LinkedIn post variants (180–280 words each, zero fluff, verified canonical numbers) plus a 6-Slide PDF Carousel Copy Deck mapped directly to the repository's benchmark figures.

> 🖼️ **Recommended Single-Image Hero Attachment:** `notebooks/figures/fig_hero_dual_mechanism.png` (features the Two-Pillar Discovery Engine: Stateful Multiplicity Accounting vs. Real Out-of-Sample Holdout Verification across frontier LLMs).

---

## Variant 1: Empirical Discovery Angle (For Data & AI Leadership)

*Target Audience: VPs of Data/Engineering, Heads of FP&A, CDOs, and AI Product Leaders.*

If your team lets autonomous AI agents explore your data warehouse, you have a silent multiple-testing crisis.
Behind every "statistically significant" finding posted to Slack is a hidden trail of 38 unmentioned queries.

We conducted 480 live agent evaluations across 3 production datasets (Lending Club, King County Housing, UCI Bank Marketing) and 5 frontier models (Claude Sonnet 5.5, GPT-6.1 Sol, Gemini 3.5 Flash Lite, GPT-6 Luna, Claude Haiku 5.5, and Claude Opus 5.5).

Without statistical guardrails, agents fall into two opposite traps:
1. Multiplicity Amnesia: Unassisted models under-count their exploration budget by 3.5×–8.9×, chasing small slices (N < 40) into 29% out-of-sample false discovery rates.
2. Multiplicity Paralysis: Prompting models to "act like a Ph.D. statistician" causes Opus to hallucinate denominators (M = 200–700) and penalize collinear features, collapsing genuine signal recall from 74.9% to 54.9%.

We also uncovered The Shallow Explorer Paradox: Claude Haiku 5.5 only appeared precise because it quit after 3.42 queries. More capable, persistent agents actually p-hack more severely unless governed.

To solve both, we open-sourced SignalGuard (MIT).

In 240 unconstrained SQL sessions against decoupled holdout vaults:
• 10.4% Mean Empirical FDR across all arms (lowest in benchmark)
• 103 / 114 (90.4%) verified holdout discoveries
• 75% reduction in false alarms on pure noise
• #1 Discovery F1 (0.570) on Claude Sonnet 5.5 (23/24 verified, 95.8% precision)

Stop p-hacking your warehouse.

Interactive visual simulator: https://eldridzakis.github.io/signal-guard/
Open-source repository: https://github.com/eldridzakis/signal-guard

---

## Variant 2: Systems & MCP Engineering Angle (For AI & Data Engineers)

*Target Audience: AI Engineers, Analytics Engineers, LLM Platform Teams, and MLOps Architects.*

Your AST parser guarantees your AI agent writes valid SQL. It does not stop your agent from p-hacking your warehouse.
A 6-way cross-tab on 35 rows is 100% syntactically valid SQL; it is an epistemic disaster.

Worse, prompt engineering cannot solve multiple-testing. Nor can syntax linters catch an agent testing 80 slices inside a single Python code-interpreter loop and reporting M = 1.

We built SignalGuard: a stateful Model Context Protocol (MCP) server and database driver that acts as an information-theoretic firewall for data agents.

How it works under the hood:
1. Exact O(1) Continuous ANOVA: Maps SQL GROUP BY aggregations (COUNT, AVG, STDDEV) directly to Shannon mutual information in <0.15 ms—with zero raw row or PII egress.
2. Frobenius Spectral Effective Rank: Precomputes R_schema via Tschuprow's T and evaluates ||R||_F^2 to dynamically scale M_eff <= M_raw, avoiding crushing penalties on collinear dimensions.
3. GovernedSQLConnection: Intercepts queries at the driver level to close the Python while-loop blindspot.

Across 240 live multi-turn agent evaluations with decoupled holdout validation:
• 10.4% Mean Empirical FDR (vs. 11.9% online prefix-BH, 14.1% unassisted, 14.9% Bonferroni)
• 103 verified holdout signals (90.4% pooled precision)
• 75% false alarm suppression on pure Gaussian noise
• Benchmark-high 0.570 Discovery F1 on Claude Sonnet 5.5 (23/24 verified, 14/14 on King County)

Install in 60 seconds:
`pip install "signalguard[mcp]"`
`signalguard-mcp --check`

Try the interactive dashboard: https://eldridzakis.github.io/signal-guard/
GitHub repo: https://github.com/eldridzakis/signal-guard

---

## 6-Slide LinkedIn Carousel Copy Deck

*Format: 1:1 or 4:5 PDF Carousel slide deck for LinkedIn document sharing.*

### Slide 1: The Hook — The Ghost in Your Warehouse
- **Headline:** Your AI Data Agent Is Secretly p-Hacking Your Warehouse.
- **Visual:** Side-by-side comparison box (Slack output claiming $p = 0.03$ vs. the hidden 38-query iceberg).
- **Body Copy:**
  - When an AI agent explores your data warehouse, it rarely runs a single query.
  - It slices, filters, and cross-tabulates dozens of dimension interactions behind the scenes.
  - If you test 50 slices on small cohorts ($N < 40$), *something* will look significant ($p < 0.05$) purely by chance.
  - The business sees one breakthrough; the database saw 38 random bets.
- **Asset Reference:** `notebooks/figures/fig_hero_dual_mechanism.png` (Panel A: Cognitive Denominator Under-Counting vs. Stateful Accounting)

### Slide 2: The Two Pathologies of Autonomous LLMs
- **Headline:** 480 Live Sessions Revealed Two Opposite Statistical Traps.
- **Visual:** Calibration chart showing Denominator Under-Counting vs. Recall Collapse.
- **Body Copy:**
  - **Trap 1: Multiplicity Amnesia (Default Prompts)**
    - Agents under-report search space $M$ by **3.5× to 8.9×**.
    - Result: Up to **29% out-of-sample false discovery rates** on held-out test data.
  - **Trap 2: Multiplicity Paralysis (Statistician Prompts)**
    - Telling models to "be skeptical" causes them to hallucinate $M = 200\text{--}700$.
    - Orthogonal Bonferroni penalties crush power on collinear warehouse dimensions, collapsing genuine recall from **74.9% to 54.9%**.
- **Asset Reference:** `notebooks/figures/fig_hero_dual_mechanism.png` (Panel B: Real Holdout FDR and Genuine Signal Recall Inset)

### Slide 3: The Shallow Explorer Paradox
- **Headline:** Why Smarter Agents Fail Harder.
- **Visual:** Query depth vs. False Discovery Rate curve.
- **Body Copy:**
  - In our 240-session unconstrained benchmark, unassisted Claude Haiku 5.5 achieved a deceptively high precision.
  - Why? Haiku gave up after only **3.42 queries per session**, reporting only obvious macro columns (`grade`).
  - It never penetrated into multi-slice feature interactions where variance spikes.
  - **The Takeaway:** *Susceptibility to multiplicity amnesia increases with agent capability and exploratory persistence.* Smarter agents need stronger statistical guardrails.
- **Asset Reference:** `notebooks/figures/fig8_phase2_model_matrix.png` (Phase 2 Empirical Matrix & Query Depth vs. Precision)

### Slide 4: The Mathematical Firewall
- **Headline:** How SignalGuard Protects Your Data in Closed Form.
- **Visual:** Flow diagram of MCP Tool intercepting SQL queries with sub-millisecond noise gating.
- **Body Copy:**
  - **Closed-Form Wilks & EVT Gates:** Dynamically scales significance thresholds based on sample size $N$ and search depth $M$ in microseconds.
  - **$O(1)$ Continuous ANOVA Equivalence:** Computes exact Shannon mutual information from `COUNT`, `AVG`, and `STDDEV`—zero raw row or PII egress.
  - **Frobenius Spectral Effective Rank ($M_{\text{eff}}$):** Evaluates $\|\mathbf{R}\|_F^2$ across schema correlations to discount collinear tests without power loss.
- **Asset Reference:** `notebooks/figures/fig1_scaling_laws.png` & `notebooks/figures/fig7_sql_semantic_layer_benchmark.png`

### Slide 5: Closing the Code-Interpreter Blindspot
- **Headline:** Intercepting the Hidden Python `for`-Loop.
- **Visual:** Architecture diagram of `GovernedSQLConnection` wrapping SQLite/DuckDB.
- **Body Copy:**
  - What happens when an agent writes a Python script that iterates over 80 slices in a single tool call?
  - Traditional turn-level guardrails log $M = 1$, letting Null FWER spike to **78.5%** (15.70% holdout FDR).
  - **`GovernedSQLConnection`** intercepts query executions at the driver level inside Python loops.
  - Crushes Null FWER from **78.5% down to 1.5%** and enforces **3.68% holdout FDR ($\le 5\%$)** while preserving **72.5% true signal recall**.
- **Asset Reference:** `notebooks/figures/fig10_code_interpreter_loop_governance.png`

### Slide 6: Benchmark Results & 60-Second Quickstart
- **Headline:** 10.4% FDR & 103 Verified Discoveries Across 240 Runs.
- **Visual:** Summary leaderboard card + 3-line bash quickstart.
- **Body Copy:**
  - **#1 Discovery F1 (`0.570`):** Claude Sonnet 5.5 (23/24 verified, 95.8% precision).
  - **75% False Alarm Suppression:** Only 1 false discovery on pure Gaussian noise across 15 sessions.
  - **Open-Source Quickstart:**
    ```bash
    pip install "signalguard[mcp]"
    signalguard-mcp --check
    ```
  - **Explore the Interactive Simulator:** `https://eldridzakis.github.io/signal-guard/`
  - **Star the GitHub Repo:** `https://github.com/eldridzakis/signal-guard`
- **Asset Reference:** `notebooks/figures/fig8_phase2_model_matrix.png` & `notebooks/figures/fig_hero_dual_mechanism.png`

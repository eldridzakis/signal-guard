# SignalGuard: Executive Brief for Engineering & Business Leadership

**Why AI Data Agents Report Insights That Don't Hold Up, and How a Statistical Guardrail Helps**

*A 3-minute guide for Engineering Directors, VPs of Operations, and Finance Leaders.*

> 🎨 **Interactive Visual Dashboard:** An interactive visual explainer version of this brief featuring live multi-testing simulations, visual side-by-side diagrams, and 1-click PDF export is available live at **[eldridzakis.github.io/signal-guard](https://eldridzakis.github.io/signal-guard/)** (or via [docs/index.html](docs/index.html)).

---

## 1. The Problem: "The Ghost in the Data Warehouse"

Many companies are giving Large Language Models (LLMs), via Claude Code, Cursor, LangGraph, or internal Text-to-SQL tools, direct access to their data warehouse (Snowflake, BigQuery, Databricks, PostgreSQL).

The pitch: *"Ask your data questions in plain English, and the AI will uncover hidden revenue leaks, operational bottlenecks, and customer risks."*

**The trap is easy to miss:**

```
           WHAT THE BUSINESS SEES                           WHAT ACTUALLY HAPPENED
┌──────────────────────────────────────────┐    ┌──────────────────────────────────────────┐
│  AI Agent Slack / Dashboard Output:      │    │  Hidden SQL Session Behind the Scenes:   │
│                                          │    │  • Query 1: region = 'East' (no trend)   │
│  "We discovered that customer segment    │    │  • Query 2: tenure > 3 years (no trend)  │
│   X has a 42% higher default rate        │ ◄──┼─ • ...                                   │
│   (p = 0.03, statistically significant)! │    │  • Query 38: region='West' AND age<25    │
│   Recommendation: Restructure pricing."  │    │    (N=35 rows, p=0.03, plausibly chance) │
└──────────────────────────────────────────┘    └──────────────────────────────────────────┘
```

When a careful analyst runs 40 queries, they know they tested 40 hypotheses and adjust for it. An AI agent exploring a database often doesn't:
* It may run **dozens of SQL queries** behind the scenes.
* Some of those queries drill into small cohorts (e.g. $N = 35$ customers).
* With enough small cuts, some will look "statistically significant" purely by chance.
* The agent reports the most striking result as a finding, without accounting for the queries that came up empty.

In a pre-registered test (described in Section 3) where AI agents ran their own queries, unassisted agents reported fake findings in **18 of 28** runs on data that contained nothing real.

---

## 2. Why Leadership Should Care: The Cost of Error by Role

| Executive Role | The Risk | Business Consequence |
| :--- | :--- | :--- |
| **Director of Finance / Head of FP&A** | **The Winner's Curse**<br>The most impressive-looking segment effects are, on average, overstated, and some are noise. | **Misallocated budget:** pricing, credit, or marketing decisions anchored on effects that shrink or vanish out-of-sample. |
| **VP of Operations & Supply Chain** | **Over-reacting to small samples**<br>"Urgent bottlenecks" flagged from a few dozen records. | **Wasted effort:** teams re-engineer processes to fix problems that may not exist at scale. |
| **Director of Engineering / Platform** | **Building on weak signals**<br>AI-generated findings get turned into pipelines, features, and alerts. | **Technical debt:** sprints spent on dbt models, features, and dashboards around signals that provide little real lift. |

---

## 3. What Our Benchmark Shows (and What It Doesn't)

### The Main Test: Pre-Registered, With Known Answers

We **published the hypotheses and analysis plan before collecting any data**, so the results could not be tuned afterwards. In this test:
* The AI agents chose **their own queries**, with nothing scripted and no hidden rows.
* The data came from a simulated loan warehouse where **we know the truth exactly**. In one version nothing real is there at all (pure noise). In another, six real effects are planted.
* We compared three setups across four AI models (`claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`): an unassisted analyst, an analyst told to "act as a PhD statistician," and an analyst with SignalGuard. In total there were 120 runs.

| Setup | Runs That Reported a "Finding" in Pure Noise | Real Effects Found (of Those Planted) |
| :--- | :---: | :---: |
| **Unassisted analyst** | **18 of 28 (64%)** | 50% |
| **"Act as a PhD statistician" prompt** | 0 of 28 | **14%** |
| **SignalGuard** | **0 of 28** | **56%** |

**What this means:** Left alone, the AI analyst reported at least one fake insight in nearly two-thirds of runs where there was nothing to find. Telling it to act as a careful statistician stopped the fake insights, but it then missed most of the real ones: it got safe by saying almost nothing. **SignalGuard was the only setup that was both safe and useful.** It reported no fake insights and found the most real ones. Both results passed the statistical tests we committed to in advance, and if the setups were really equally safe, the chance of seeing a gap this large is below one in a million. The results apply to the four models tested.

### Earlier, Exploratory Tests on Real Data

Before the main test, we ran two less controlled studies on public datasets (Lending Club loans, King County housing, UCI Bank Marketing):
* **A scripted test (216 runs).** Each model read a fixed exploration transcript that included small-sample traps and chose what to report. On the King County housing data, 14%–41% of findings from an unassisted "business analyst" prompt failed to replicate on held-out data, against 0% with the statistician prompt or with SignalGuard. Because the queries were scripted and the replication check shares a small-sample rule with SignalGuard, this shows the problem is real but **does not estimate error rates in production**.
* **A free-exploration test (240 runs).** Models wrote their own queries, but searched far fewer combinations per session than in the main test. Here the setups **did not show a clear difference**.

> [!IMPORTANT]
> **Limitations.** The main test used four AI models and one simulated warehouse, so it shows the problem and the fix in that setting, not for every AI system or database. SignalGuard also gives the agent calculated statistics that the "statistician" prompt does not get, and some findings it rejects may be real but under-powered effects. See [Limitations](REPORT.md#6-limitations).

**Takeaways:**
* **Two ways AI analysts go wrong:** Left alone, they lose track of how many things they have tested and report noise as findings. Told to be careful, they over-correct and report almost nothing.
* **Confirmed under pre-registration:** With agents writing their own queries against data with known answers, unassisted agents reported fake findings in 18 of 28 pure-noise runs vs. 0 of 28 with SignalGuard, and SignalGuard found 56% of real effects vs. 14% for the "act as a statistician" prompt.
* **The risk seems to grow with how broadly the AI searches:** The real-data test, where agents ran shallower searches, did not show a clear difference between the setups. That fits the idea that the risk grows with how many combinations the AI tries, but we have not yet tested this directly.
* **Limitations:** The main result covers four AI models and one simulated warehouse.
* **Counting, not prompting:** A guardrail that keeps an exact count of what was tested, and adjusts for overlapping tests, worked better here than asking the model to be careful.

---

## 4. How SignalGuard Works (Without Math)

### The Casino Analogy
Imagine a roulette table:
* If one person bets on number 17 and wins, that's a 1-in-38 event, impressive.
* If 50 people each pick a number, it's very likely *someone* hits 17. That's not skill; it's the number of bets.

An AI agent querying your database is often making many bets. When it reports back, it can look like the one lucky bettor.

**SignalGuard keeps count of the bets:**
1. **Session ledger:** every hypothesis the agent tests is recorded.
2. **Rising bar:** the more hypotheses tested, and the smaller the sample, the stronger the evidence required before something is called a finding.
3. **Verdicts back to the agent:** results that don't clear the bar are flagged as likely noise (or "needs validation") before they reach a report.

---

## 5. Architecture

```
┌────────────────────────┐      ┌──────────────────────────┐      ┌────────────────────────┐
│  AI Agent / Workflow   │ ───► │   SignalGuard Guardrail  │ ───► │  SQL Warehouse / Lake  │
│ (Claude, LangGraph)    │ ◄─── │ (MCP Server / Tool APIs) │ ◄─── │ (Snowflake, BigQuery)  │
└────────────────────────┘      └──────────────────────────┘      └────────────────────────┘
                                 • Works on aggregate statistics
                                 • Closed-form math (no simulations needed)
                                 • Stateful hypothesis count per session
```

1. **Sub-millisecond latency:** for SQL `GROUP BY` results, the check evaluates aggregate statistics (`COUNT`, `AVG`, `STDDEV`) in closed form in about **0.2–0.3 ms per test**, which is negligible next to the seconds an AI model spends on each step (see [REPORT §5.1](REPORT.md#51-sub-millisecond-database-interception)).
2. **Works on aggregates:** the continuous-metric check needs only group-level summaries, not row-level records, which can simplify data-governance review.
3. **Fits agent toolchains:** ships as a **Model Context Protocol (MCP)** server (Claude Desktop, Cursor, Claude Code) and as OpenAI/Anthropic tool schemas for custom Python agents.

---

## 6. Three Questions to Ask Your Team

If your team is deploying LLMs or automated analytics against company data:

1. **"Does our agent track how many hypotheses it tests across a session, or is each query judged in isolation?"**  
   *(If in isolation, expect more false positives the longer the agent explores.)*
2. **"When the agent drills into a small cohort (say $N < 100$), does the bar for calling something significant go up?"**  
   *(Fixed thresholds like $p < 0.05$ or "3× lift" are easily cleared by chance in small groups.)*
3. **"How do we check whether AI-recommended insights hold up on data the agent didn't see?"**  
   *(A holdout check, plus a guardrail like SignalGuard during exploration, substantially reduces the risk.)*

---

## Next Steps

* **For the full mathematical derivations, benchmark charts, and limitations:** Read [`REPORT.md`](REPORT.md).
* **To install and run the MCP server:** Read [`README.md`](README.md).

# SignalGuard: Executive Brief for Engineering & Business Leadership

**Why AI Data Agents Report Insights That Don't Hold Up, and What Actually Helps**

*A 3-minute guide for Engineering Directors, VPs of Operations, and Finance Leaders.*

> 🎨 **Interactive Visual Dashboard:** an interactive version of this brief, covering all three studies, is at **[eldridzakis.github.io/signal-guard](https://eldridzakis.github.io/signal-guard/)** (or via [docs/index.html](docs/index.html)).
>
> **Update (December 2026).** This brief describes the first two pre-registered tests. The paper ([arXiv:2612.15333](https://arxiv.org/abs/2612.15333)) adds a third that repeated both with two open-weight models run on local hardware: unassisted agents reported fake findings in 111 of 112 runs on data with nothing real, and for the main local model SignalGuard was safer than the same statistics without it.

---

## 1. The Problem: "The Ghost in the Data Warehouse"

Many companies are giving Large Language Models (LLMs), via Claude Code, Cursor, LangGraph, internal Text-to-SQL tools or a semantic layer, direct access to their data warehouse (Snowflake, BigQuery, Databricks, PostgreSQL).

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
* It may run **dozens of SQL queries** behind the scenes, each comparing many segments at once.
* With enough comparisons, some will look "statistically significant" purely by chance.
* Some segments look different only because of their mix, for example more loans from a bad quarter, not because the segment itself is riskier.
* The agent reports the most striking result as a finding, without accounting for everything else it checked.

A clean, governed semantic layer does not fix this. It makes the queries correct; it does not stop the agent from picking the most striking of many correct numbers.

In two pre-registered tests (Section 3) where AI agents ran their own queries, unassisted agents reported fake findings in **18 of 28** and then **21 of 28** runs on data that contained nothing real.

---

## 2. Why Leadership Should Care: The Cost of Error by Role

| Executive Role | The Risk | Business Consequence |
| :--- | :--- | :--- |
| **Director of Finance / Head of FP&A** | **The Winner's Curse**<br>The most impressive-looking segment effects are, on average, overstated, and some are noise. | **Misallocated budget:** pricing, credit, or marketing decisions anchored on effects that shrink or vanish out-of-sample. |
| **VP of Operations & Supply Chain** | **Over-reacting to chance and mix effects**<br>"Urgent bottlenecks" flagged from noise or from a segment's composition. | **Wasted effort:** teams re-engineer processes to fix problems that may not exist. |
| **Director of Engineering / Platform** | **Building on weak signals**<br>AI-generated findings get turned into pipelines, features, and alerts. | **Technical debt:** sprints spent on dbt models, features, and dashboards around signals that provide little real lift. |

---

## 3. What Our Tests Show (and What They Don't)

### Two Pre-Registered Tests, With Known Answers

We **published the hypotheses and analysis plan before collecting any data**, so the results could not be tuned afterwards. In both tests the AI agents chose **their own queries** against a simulated loan warehouse where **we know the truth exactly**: in one version nothing real is there at all, in another six real effects are planted. Four AI models took part (`claude-opus-5-5`, `claude-sonnet-5-5`, `gpt-6.1-sol`, `gemini-3.5-flash-lite`), 328 runs in total.

**Test 1 (120 runs)** compared an unassisted analyst, an analyst told to "act as a PhD statistician", and an analyst with SignalGuard.

| Setup | Runs That Reported a "Finding" in Pure Noise | Real Effects Found |
| :--- | :---: | :---: |
| Unassisted analyst | **18 of 28 (64%)** | 50% |
| "Act as a PhD statistician" prompt | 0 of 28 | 14% |
| SignalGuard | 0 of 28 | 56% |

**Test 2 (208 runs, new data)** repeated this and asked *why* SignalGuard helped. It added a statistician with step-by-step instructions, and the same statistician given the same per-segment statistics SignalGuard computes, but without SignalGuard's running count or verdicts.

| Setup | Runs That Reported a "Finding" in Pure Noise | Reported Findings That Failed on Fresh Data | Real Effects Found |
| :--- | :---: | :---: | :---: |
| Unassisted analyst | **21 of 28 (75%)** | 39% | 58% |
| Statistician with step-by-step instructions | 3 of 28 | 16% | 43% |
| Statistician given the per-segment statistics | 6 of 28 | 9% | **69%** |
| SignalGuard | 4 of 28 | **3%** | 57% |

**What this means:**
* **The problem is real and repeatable.** Unassisted AI analysts reported fake insights in most runs where there was nothing to find, in both tests.
* **Much of the benefit appears to come from giving the agent the right numbers.** An agent handed correctly calculated, mix-adjusted statistics for every segment it looked at was about as safe as SignalGuard and found more real effects. SignalGuard's extra machinery (the running count and verdicts) did not show a clear added benefit, though its individual findings were the most reliable.
* **Better instructions help, but not on every model.** Step-by-step statistical instructions made strong models careful without making them silent, but the smallest model reported nothing at all.
* **No setup was perfect.** Every guarded setup still reported something in pure noise in some runs, SignalGuard included.

The results apply to the four models and the simulated warehouse tested.

**Counting correction (dated, 2026-11-30).** After both tests, an audit found defects in how the tracker counted the comparisons each agent made. Correcting them leaves every pre-registered result unchanged. It does raise the counts for the unassisted analysts (median 154 to 2,211 comparisons in Test 1). It also lowers the share of their findings that survive a standard correction at their own count, from 26% to 23.5% in Test 1 and from 43% to 36% in Test 2. See [REPORT §2.1](REPORT.md#21-stage-2-key-findings-120-live-sessions).

### Earlier, Exploratory Tests on Real Data

Before the main tests, we ran two less controlled studies on public datasets (Lending Club loans, King County housing, UCI Bank Marketing). In a test on scripted transcripts (216 live model runs), many unassisted findings failed to replicate, but the design does not estimate production error rates. In a free-exploration test (240 runs), agents searched far fewer combinations and the setups **did not show a clear difference**. That is consistent with, but does not show, a link between how broadly the agent searches and how often it reports noise. These comparisons use three seeds per cell and are uncontrolled.

> [!IMPORTANT]
> **Limitations.** One simulated warehouse with a yes/no outcome, four AI models, and agents that could run SQL but not Python. Which factor to adjust for (here, the loan's quarter) was known in advance. See [Limitations](REPORT.md#6-limitations).

**Takeaways:**
* **Two ways AI analysts go wrong:** left alone, they lose track of how much they tested and report noise; told to be careful without the right tools, some over-correct and report nothing.
* **Give agents correct, adjusted statistics:** the step that helped most in these tests was returning properly calculated segment comparisons instead of raw averages.
* **Instructions are not a guarantee:** even well-instructed agents reported noise in 1 in 10 to 1 in 5 runs.
* **Check before acting:** treat agent findings as leads until they hold up on data the agent didn't see.

---

## 4. How SignalGuard Works (Without Math)

### The Casino Analogy
Imagine a roulette table:
* If one person bets on number 17 and wins, that's a 1-in-38 event, impressive.
* If 50 people each pick a number, it's very likely *someone* hits 17. That's not skill; it's the number of bets.

An AI agent querying your database is often making many bets. When it reports back, it can look like the one lucky bettor.

**SignalGuard sits between the agent and the database:**
1. **Correct comparisons:** for each segment a query touches that it recognises, it calculates how that segment differs from the rest, after adjusting for known drivers such as the loan's quarter. Our tests suggest this is where much of the benefit comes from.
2. **Session ledger:** every comparison the agent makes is recorded, including ones it never saw on screen, which gives an audit trail of how much was searched.
3. **Rising bar and verdicts:** the more comparisons made, the stronger the evidence required before something is called a finding.

---

## 5. Architecture

```
┌────────────────────────┐      ┌──────────────────────────┐      ┌────────────────────────┐
│  AI Agent / Workflow   │ ───► │   SignalGuard Guardrail  │ ───► │  SQL Warehouse / Lake  │
│ (Claude, LangGraph)    │ ◄─── │ (MCP Server / Tool APIs) │ ◄─── │ (Snowflake, BigQuery)  │
└────────────────────────┘      └──────────────────────────┘      └────────────────────────┘
                                 • Works on aggregate statistics
                                 • Stateful count of comparisons per session
```

1. **Low latency:** the check adds well under a second per query (a median of about 0.09 s for the version tested in the pre-registered studies; about 0.3 ms for the simpler library version), which is small next to the seconds an AI model spends on each step (see [REPORT §5.1](REPORT.md#51-overhead)).
2. **Fits agent toolchains:** ships as a **Model Context Protocol (MCP)** server (Claude Desktop, Cursor, Claude Code) and as OpenAI/Anthropic tool schemas for custom Python agents. Note: the MCP server currently ships the earlier library version of the check, not the version tested in the pre-registered studies; unifying them is planned. Its verdicts rely on the statistics the agent supplies, so they are only as reliable as those inputs.

---

## 6. Questions to Ask Your Team

If your team is deploying LLMs, semantic layers, or automated analytics against company data:

1. **"When the agent compares segments, does it get properly adjusted statistics, or raw averages?"**
   *(Raw averages invite both chance findings and mix effects.)*
2. **"Have we declared the known drivers for each key metric, such as time period or product mix?"**
   *(A semantic layer's metric definitions are a natural place to record them.)*
3. **"Does anything count how many comparisons were made, across a session and across users?"**
   *(If each question is judged in isolation, expect more false positives the more people explore.)*
4. **"How do we check whether AI-recommended insights hold up on data the agent didn't see?"**
   *(Treat findings as leads until they replicate.)*
5. **"Which model sits behind the agent?"**
   *(Unassisted fake-finding rates ranged from 1 or 2 in 7 runs (Claude Opus) to 7 in 7 (Gemini Flash-Lite), depending on the model.)*

---

## Next Steps

* **For the full results, methods and limitations:** read the paper ([arXiv:2612.15333](https://arxiv.org/abs/2612.15333)) and [`REPORT.md`](REPORT.md).
* **To install and run the MCP server:** read [`README.md`](README.md).

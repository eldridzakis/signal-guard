# SignalGuard

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/eldridzakis/signal-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/eldridzakis/signal-guard/actions/workflows/ci.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2612.15333-b31b1b.svg)](https://arxiv.org/abs/2612.15333)
[![MCP Server](https://img.shields.io/badge/MCP-Protocol%20Ready-purple.svg)](https://modelcontextprotocol.io)

> **Measuring and reducing false discoveries by autonomous LLM data agents. Three pre-registered studies of agents exploring SQL warehouses (multiplicity amnesia and paralysis), a stateful ledger that computes stratified statistics for each subgroup an agent's SQL evaluates, and an experimental MCP server and toolkit for agent workflows.**
>
> 📄 **[Read the paper (arXiv:2612.15333)](https://arxiv.org/abs/2612.15333)**: *three pre-registered studies, 984 live sessions with four frontier models (Studies 1 and 2) and two open-weight models run locally (Study 3), on synthetic warehouses with known ground truth.*
>
> 📘 **[Technical report (`REPORT.md`)](REPORT.md)**: *Studies 1 and 2 in more detail, plus the exploratory real-data benchmarks on Lending Club, King County housing and UCI Bank Marketing. Where it differs from the paper, the paper is authoritative.*
>
> 🎨 **[Open the Interactive Visual Executive Dashboard](https://eldridzakis.github.io/signal-guard/)** ([source](docs/index.html)) — *A plain-language guide to the three studies, with an interactive multiple-testing simulator.*
>
> 👔 **[Read the Executive Brief for Non-Data Scientists (`EXECUTIVE_SUMMARY.md`)](EXECUTIVE_SUMMARY.md)** — *A 3-minute guide for Engineering Directors, VPs of Operations, and Finance Leaders on why AI-generated data insights need statistical guardrails.*

---

## 📄 Paper and Reproduction

This repository accompanies the paper **Multiplicity Amnesia and Paralysis in LLM Data Agents** (Peter S. Eldridge, Mateusz Faltyn and Minh Nguyen, 2026; [arXiv:2612.15333](https://arxiv.org/abs/2612.15333)). LaTeX source: [`paper/main.tex`](paper/main.tex). Pre-registrations: [`paper/stage2_preregistration.md`](paper/stage2_preregistration.md) (Study 1), [`paper/stage3_preregistration.md`](paper/stage3_preregistration.md) (Study 2) and [`paper/local_ollama_preregistration.md`](paper/local_ollama_preregistration.md) (Study 3).

**What this repository is.** A research release: the harness used in the paper (hypothesis tracker, stratified confirmatory gate, agent prompts, analysis code) and the per-session data from all three studies. The full Study 1 and 2 session transcripts are in `Data/`; the Study 3 transcripts are archived on Zenodo ([10.5281/zenodo.24978728](https://doi.org/10.5281/zenodo.24978728)). It is a cleaned snapshot of the authors' development repository; [`PROVENANCE.md`](PROVENANCE.md) maps the commit hashes cited in the paper and in `Data/` to the snapshots here, and lists the files omitted. Tags `stage2-frozen` (Study 1), `stage3-moduleA-frozen` and `stage3-moduleA-registered` (Study 2) and `local-ollama-frozen` (Study 3) mark the exact code each study ran.

**Install and test** (Python 3.10–3.13; no API keys needed):

```bash
git clone https://github.com/eldridzakis/signal-guard.git
cd signal-guard
pip install -e ".[test]"
pytest tests/
```

**Reproduce the paper's results from the recorded sessions** (no API calls). Each script reads the per-session CSVs and logs in `Data/` and rewrites its outputs there; `git diff` then shows any difference from the published numbers. Expect only last-digit floating-point differences in the JSON files, and byte-level differences in the PNG figures from the matplotlib version.

| Paper item | Command | Output |
| :--- | :--- | :--- |
| Study 1 (Stage 2) pre-registered tests, sensitivity analyses S1–S4 and outcome table | `python scripts/analyze_stage2_confirmatory.py --stage1-csv Data/deep_exploration_per_session.csv` (the CSV holds the seed-42 pilot sessions used by S4) | `Data/stage2_confirmatory_results.{md,json}` |
| Study 1 figure | `python scripts/generate_stage2_confirmatory_figure.py` | `paper/figures/fig11_stage2_confirmatory.png` |
| Study 2 (Stage 3) pre-registered tests, outcome table and figure | `python scripts/analyze_stage3_confirmatory.py` | `Data/stage3_confirmatory_results.{md,json}`, `Data/stage3_table_s3_1.*`, `Data/fig_s3_1_stage3_module_a.png` (the paper's `fig12_stage3_module_a.png`) |
| Study 3 (local open-weight models) tests, comparison with the frontier models and guardrail replay | Check out tag `local-ollama-frozen` (the frozen Study 3 code) and see `scripts/local_ollama_analysis.py --help`; the protocol is in `paper/local_ollama_preregistration.md` | `Data/local_ollama/<model>/{analysis,compare,replay}/` |
| Exploratory gate replay over the 328 Study 1 and 2 streams | `python scripts/replay_estimator_gates.py` (about 2 hours; `--limit 5` for a smoke test) | `Data/estimator_replay_*` |
| Exploratory equal-safety comparison | `python scripts/replay_equal_safety.py` (`--rebuild` re-scores the candidates) | `Data/estimator_equal_safety_*` |

The per-session CSVs and controller-replay tables (`Data/stage{2,3}_per_session.csv`, `Data/stage{2,3}_controller_replay.csv`) were compiled from the full session traces in `Data/stage{2,3}_live_cache.jsonl` by `scripts/run_deep_exploration_benchmark.py`. The Study 3 session traces (about 140 MB) are archived separately, with SHA-256 hashes that match `Data/local_ollama/<model>/provenance.json`: [10.5281/zenodo.24978728](https://doi.org/10.5281/zenodo.24978728). Running new live sessions needs provider API keys and costs about $0.20 per session; see the pre-registrations for the protocol. The exploratory replay is described in [`paper/estimator_replay_results.md`](paper/estimator_replay_results.md).

**Issues and contributions.** Bug reports and reproduction problems are welcome as GitHub issues. This is a research release, so pull requests may not be merged; development continues in a separate repository.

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
2. **Many Comparisons Produce Convincing Noise:** Test enough segments and some will look significant at $p < 0.05$ purely by chance, or only because of their mix of a known driver such as time period. In three pre-registered studies, where agents wrote their own SQL against a synthetic warehouse containing no real effects, **unassisted frontier agents reported spurious subgroups in 18 of 28 and then 21 of 28 sessions, and open-weight agents run locally in 111 of 112**. Telling the agent to act as a statistician helped, but unevenly: one prompt made it report almost nothing (13.9% of planted signals found), while a clearer, step-by-step prompt worked for strong models but not the smallest. For the frontier models, most of the protection came from a step-by-step prompt together with correctly stratified statistics for every segment the agent examined. See the [confirmatory studies](REPORT.md#2-headline-results-two-pre-registered-confirmatory-studies-328-live-sessions) in the report. (An earlier, scripted benchmark on real data showed the same failure mode but is exploratory; see the [Phase 1 archive](REPORT.md#8-supplementary-materials--phase-1-foundation-archive).)
3. **The Business Fallout:**
   * 💰 **Finance & FP&A:** Budget and pricing decisions anchored on segment effects that do not hold up out-of-sample.
   * ⚙️ **Operations:** Workflows restructured around "bottlenecks" observed in a few dozen records.
   * 🛠️ **Engineering:** Pipelines and features built around signals that provide no real lift.

**What SignalGuard Does:**  
SignalGuard sits between an agent and the warehouse. For each subgroup its tracker recognises in a query, including ones hidden from the agent by `LIMIT` or `HAVING`, it computes a comparison stratified by the declared driver, keeps a running count of hypotheses tested, and certifies findings against that search. A post-hoc audit found counting defects in the tracker; the pre-registered endpoints are unchanged, but some hypothesis counts and controller-replay results change (see the hypothesis-counter note at the end of [Key Results](#-key-results)). For the frontier models, a step-by-step prompt with the computed statistics provided most of the protection; for the primary open-weight model, SignalGuard was safer than the same statistics without it. The MCP server and tool schemas currently ship an earlier, unstratified library gate; see the caution in the [Overview](#-overview).

> **Evidence at a Glance:**
> * **Study 1: pre-registered Stage 2 (120 live sessions).** Four frontier models explored synthetic credit warehouses with an exactly known data-generating process through unredacted SQL, under a pre-registration frozen before data collection. On a pure-noise warehouse, unassisted agents reported spurious subgroups in **18 of 28 sessions vs. 0 of 28 under SignalGuard** (Holm *p* = 1.2 × 10⁻⁷). A prompted statistician also reached 0 of 28, but recovered only **13.9%** of planted signals; SignalGuard recovered **55.6%** (non-inferiority confirmed, exact *p* = 2.4 × 10⁻⁴; superiority was not pre-registered). Stage 3 later showed this recall gap was largely specific to Stage 2's statistician prompt. See [the confirmatory study](REPORT.md#2-headline-results-two-pre-registered-confirmatory-studies-328-live-sessions).
> * **Study 2: replication and mechanism test, pre-registered Stage 3 (208 live sessions, new seeds).** Amnesia replicated: **21 of 28** unassisted null sessions reported noise vs. **4 of 28** under SignalGuard (*p* = 4.6 × 10⁻⁶). But a statistician given a procedural prompt and the same per-subgroup stratified statistics, with no ledger, was about as safe (6 of 28) and recovered **more** planted signals (69.4% vs. 57.2%), and none of the three mechanism and robustness tests rejected. For these models, most of the protection came from the procedural prompt with correctly stratified statistics; the ledger's added value was not demonstrated. With a procedural prompt, the statistician's paralysis disappeared for two of three models. See [the paper](https://arxiv.org/abs/2612.15333) and [`Data/stage3_confirmatory_results.md`](Data/stage3_confirmatory_results.md).
> * **Study 3: open-weight models run locally, pre-registered (656 sessions).** Both protocols were repeated with Gemma 4 31B (primary) and Qwen 3.5 9B (descriptive), served by Ollama, on new seeds. Unassisted agents reported noise in **111 of 112** null sessions; with SignalGuard, Gemma failed **4 and 5 of 28**. Given the procedural prompt and the same statistics without the ledger, Gemma failed 15 of 28 against 5 of 28 with SignalGuard (Holm *p* = 0.017; the two arms also differ in prompt). Under the Study 1 protocol, SignalGuard was no safer than the prompted statistician (4 vs. 4 of 28), and the local models found few planted signals in any arm (Gemma 6–19%). See [the paper](https://arxiv.org/abs/2612.15333) and [`Data/local_ollama/`](Data/local_ollama/).
> * **Exploratory: free exploration on real data (Phase 2, 240 live runs).** Five models wrote their own SQL for up to 8 turns on Lending Club, King County and Bank Marketing. Phase 2 **did not separate the arms**: mean FDR was 14.1% unassisted, 14.9% Bonferroni, 11.9% prefix-BH and 10.4% SignalGuard, but the bootstrap intervals overlap, and unassisted agents had a higher Discovery F1 than SignalGuard for 4 of 5 models. Unassisted Phase 2 sessions examined a median of 26 groups, against a median of 154 hypotheses in the confirmatory study (2,211 after a post-hoc audit of the hypothesis counter; see `Data/tracker_audit_summary.md`). That cross-study comparison is consistent with, but does not test, a link between search breadth and risk; Phase 2 used three seeds, and the datasets, models and gates also differ. See [Exploratory Evidence](REPORT.md#4-exploratory-evidence-on-real-world-data-phase-2-240-live-runs).
> * **Exploratory: scripted exploration (Phase 1, 216 live model runs).** Models read a fixed scripted transcript with planted small-cell traps and chose what to report; the exploration path was not theirs to choose. Because the holdout audit shares a small-cell rule with the gate, its 0% FDR is partly by construction; it demonstrates the mechanism, not production error rates. See the [Phase 1 archive](REPORT.md#8-supplementary-materials--phase-1-foundation-archive).
> * **Harness lesson (Phase 2B, 24 live runs).** Supplying an isolated two-group contrast template (`CASE WHEN ... THEN 'target' ELSE 'rest' END`) reduced Sonnet's paralysis on Lending Club and Luna's Cartesian truncation. Unassisted Sonnet improved under the same template, so the change is attributable to the harness rather than to the governance arm. See the [ablation](REPORT.md#53-ablation-study-contrast-aware-query-formulation-24-live-runs).

👉 *Want the full executive context? Read [`EXECUTIVE_SUMMARY.md`](EXECUTIVE_SUMMARY.md).*

---

## 📌 Overview

LLM data agents (Claude Code, Cursor, LangGraph pipelines, Text-to-SQL assistants, agents behind a semantic layer) answer open questions such as *"which segments show elevated risk?"* by slicing a warehouse many ways and reporting what stands out. Each query tests many subgroups at once, so the final report is a selection from a large, partly hidden search. That creates two failure modes:

1. **Multiplicity amnesia.** Left unassisted, agents lose track of how many hypotheses they have tested and report subgroups that are significant only by chance, or only because of their mix of a known driver such as time period.
2. **Multiplicity paralysis.** Told to be rigorous without the tools to do it, some agents over-correct and report almost nothing.

**What this repository contains:**
* **Pre-registered evidence** (`paper/`, `Data/stage2_*`, `Data/stage3_*`, `Data/local_ollama/`). Three studies, 984 live sessions, four frontier models and two open-weight models run locally, synthetic warehouses with known ground truth. Amnesia is robust across models and studies. For the frontier models, most of the protection came from a procedural prompt with correctly stratified statistics, and the pre-registered tests did not show added value from session-level accounting; for the primary open-weight model, SignalGuard was safer than the same statistics without it. See [Key Results](#-key-results) and the [paper](https://arxiv.org/abs/2612.15333).
* **The confirmatory gate** (`signalguard/deep_exploration_benchmark.py`). For each subgroup its tracker recognises in the SQL the agent runs, including cells hidden by `LIMIT`/`HAVING`, it computes a test stratified by the declared driver, tracks the effective number of tests, and certifies with Benjamini–Hochberg. The counter has known gaps (see the hypothesis-counter note at the end of [Key Results](#-key-results)). Binary outcomes and one declared driver only.
* **The SignalGuard library, MCP server and governed SQL driver** (`signalguard/mcp_server.py`, `signalguard/governed_driver.py`). A general toolkit based on relative information gain: closed-form noise ceilings for discrete and continuous outcomes, vectorized permutation tests, and feature de-biasing (sections below).

> ⚠️ **The MCP server and driver currently ship the library gate, not the confirmatory gate.** The library gate does not stratify. In an exploratory replay of the 328 recorded frontier-model sessions (Studies 1 and 2) it certified noise in 74% of streams on a warehouse whose only structure was a time-period effect, against 10% for the stratified confirmatory gate ([`paper/estimator_replay_results.md`](paper/estimator_replay_results.md), Section 4). Use it where confounding by a known driver is not a concern, or as an exploratory screen, until the two are unified.

## Which gate to use

| Use | Gate | Status |
| :--- | :--- | :--- |
| Binary outcome with a known driver to adjust for (time period, channel mix, …) | Stratified confirmatory gate (`signalguard/deep_exploration_benchmark.py`) | **Supported.** Evaluated in all three pre-registered studies. |
| Multi-class outcome, or analyses where the driver structure is unclear | Conditional mutual information (gate G4 in the [exploratory replay](paper/estimator_replay_results.md)) | **Experimental.** Replay only; not evaluated live. |
| Quick screening where confounding by a known driver is not a concern | Library gate (relative information gain), used by the MCP server and the governed SQL driver | **Experimental.** Does not stratify. Not recommended for confounded data (74% null-stream failures in the replay). |

Three points from the evidence so far:
- **Adjusting for the declared driver is what removes confounding, whatever the test.** Without the stratifier, null-stream failures in the replay rose from 10% to 55%.
- **For binary outcomes, the stratified test is the better test.** Tuned to the same null-failure rate, it recovered more planted signals than conditional mutual information (recall 0.42–0.46 against 0.33 at ≤ 2% null failures).
- **Error control is heuristic.** No gate here has a formal FDR or FWER guarantee, and the significance levels were tuned on the recorded streams. Treat certified findings as exploratory until they replicate on held-out data.

---

## 🏆 Key Results

The [paper](https://arxiv.org/abs/2612.15333) reports all three studies; **[`REPORT.md`](REPORT.md)** gives Studies 1 and 2 and the exploratory benchmarks in more detail, with derivations and full tables. Studies 1 and 2 used **Anthropic Claude Opus 5.5** (`claude-opus-5-5`), **Claude Sonnet 5.5** (`claude-sonnet-5-5`), **OpenAI GPT-6.1 Sol** (`gpt-6.1-sol`) and **Google Gemini 3.5 Flash Lite** (`gemini-3.5-flash-lite`) on synthetic credit warehouses; Study 3 used **Gemma 4 31B** (`gemma4:31b-it-q8_0`) and **Qwen 3.5 9B** (`qwen3.5:9b-q8_0`) run locally through Ollama; the exploratory benchmarks used **Lending Club ($N=54.6\text{k}$)**, **King County Housing ($N=21.6\text{k}$)** and **UCI Bank Marketing ($N=41.2\text{k}$)**.

### Study 1: Pre-Registered Confirmatory Study (Stage 2, 120 live sessions)

![Pre-Registered Confirmatory Study](paper/figures/fig11_stage2_confirmatory.png)
*Figure: Pre-registered confirmatory study (120 live sessions, 4 models, known-DGP warehouses). (Left) Self-reported vs. actually evaluated hypothesis counts: unassisted agents undercount or overcount depending on the model, while SignalGuard's ledger reports its tracked count (the post-hoc counter audit is described below the Stage 3 results). (Right) Null-mart failure rate and pooled holdout FDR by arm: unassisted 18/28 failures (52.4% FDR) vs. 0/28 for both governed arms; inset: SignalGuard recovers 55.6% of planted signals vs. 13.9% for the prompted statistician.*

| Confirmatory Arm (pre-registered) | Null-Mart Failures | Pooled Holdout FDR | Unique-Signal Recall |
| :--- | :---: | :---: | :---: |
| Unassisted analyst | 18/28 (64.3%) | 52.4% | 50.0% |
| Prompted Ph.D. statistician | 0/28 (0.0%) | 0.0% | 13.9% |
| **SignalGuard live ledger** | **0/28 (0.0%)** | **3.9%** | **55.6%** |

In Stage 2 the SignalGuard arm received computed $p$-values that the statistician did not (a tool confound). Stage 3 tested that confound directly (below).

### Study 2: Replication and Mechanism (pre-registered Stage 3, 208 live sessions)

![Stage 3 pre-registered figure](paper/figures/fig12_stage3_module_a.png)

| Stage 3 Arm (pre-registered) | Null-Mart Failures | Pooled Holdout FDR | Unique-Signal Recall |
| :--- | :---: | :---: | :---: |
| A1 Unassisted analyst | 21/28 (75.0%) | 39.3% | 57.6% |
| A2 Statistician, procedural prompt | 3/28 (10.7%) | 15.9% | 43.1% |
| A3 Statistician + stratified statistics (no ledger) | 6/28 (21.4%) | 8.7% | **69.4%** |
| **A4 SignalGuard live ledger** | 4/28 (14.3%) | **3.0%** | 57.2% |

Pre-registered tests: R1 (A1 > A4 null failures) rejected, *p* = 4.6 × 10⁻⁶. M1 (A3 > A4 failures), M2 (A4 > A3 recall) and M3 (A4 > A2 recall) were not rejected after Holm adjustment. All four SignalGuard null failures were gate certifications, three of them the same noise cell certified early in a session. Pre-registration: [`paper/stage3_preregistration.md`](paper/stage3_preregistration.md); exploratory follow-on replay: [`paper/estimator_replay_results.md`](paper/estimator_replay_results.md).

### Study 3: Open-Weight Models Run Locally (pre-registered, 656 sessions)

Both protocols were repeated on new seeds with two open-weight models served by Ollama at temperature 0 with thinking disabled: Gemma 4 31B (primary, carries the confirmatory tests) and Qwen 3.5 9B (descriptive). Null failures and unique-signal recall by arm:

| Protocol and arm | Gemma 4 31B: null failures | Gemma: recall | Qwen 3.5 9B: null failures | Qwen: recall |
| :--- | :---: | :---: | :---: | :---: |
| Study 1 · unassisted analyst | 28/28 | 5.6% | 28/28 | 19.4% |
| Study 1 · prompted statistician | 4/28 | 16.7% | 5/28 | 4.2% |
| Study 1 · **SignalGuard** | **4/28** | 5.6% | 5/27 | 5.6% |
| Study 2 · A1 unassisted analyst | 28/28 | 6.2% | 27/28 | 20.8% |
| Study 2 · A2 statistician, procedural prompt | 15/28 | 18.8% | 12/28 | 20.1% |
| Study 2 · A3 statistician + stratified statistics | 15/28 | 8.3% | 9/27 | 27.8% |
| Study 2 · **A4 SignalGuard** | **5/28** | 6.2% | 8/27 | 4.3% |

Unassisted agents reported noise in 111 of 112 null sessions, and the pre-registered safety tests against them were rejected for Gemma. M1 (A3 > A4 null failures) was also rejected for Gemma (15 vs. 5 of 28, Holm *p* = 0.017), but A3 and A4 differ in prompt as well as in the ledger. Under the Study 1 protocol SignalGuard was no safer than the prompted statistician (4 vs. 4 of 28), and both local models recovered few planted signals in any arm. Qwen counts exclude three SignalGuard sessions lost to context overflow and one truncated A3 answer. Pre-registration: [`paper/local_ollama_preregistration.md`](paper/local_ollama_preregistration.md); results: [`Data/local_ollama/`](Data/local_ollama/); transcripts: [Zenodo](https://doi.org/10.5281/zenodo.24978728).

Caveats: the studies cover one synthetic schema with a binary outcome, a stratifier known in advance, and six models; the A3–A4 contrast changes the prompt as well as the ledger; and the gate's error control is heuristic, with no formal FDR/FWER guarantee. See the [paper](https://arxiv.org/abs/2612.15333) for its limitations.

> **Hypothesis-counter audit (dated correction, 2026-11-30).** After Studies 1 and 2 were complete, a post-hoc audit (`Data/tracker_audit_summary.md`) found four defects in the frozen tracker's count of evaluated subgroups, *M*<sub>evaluated</sub>, which PR #3 fixed. Some pairwise unpivot queries went uncounted. Masks for single-branch `GROUP BY` queries ignored a top-level `WHERE`, including aliased, boolean, `CASE` and concatenated keys. `UNION` labels were not resolved through their branch's `WHERE`. A `WHERE` that could not be honoured masked the wrong rows. The corrected counts change *M*<sub>evaluated</sub> in 44 of 328 sessions, mostly upward (Study 1 unassisted median 154 → 2,211). Unassisted findings that survive Bonferroni at the agent's own count fall from 26% to 23.5% (Study 1) and from 43% to 36% (Study 2). The pre-registered endpoints (null-mart failures, unique-signal recall and the H, R and M tests) are identical in all 328 sessions. The controller replays are not: under the corrected counts SignalGuard's Study 1 replay fails 6 of 84 null streams, not 4 of 84, which takes it above the 5% line. Seven sessions showed agents unfiltered per-subgroup statistics for some filtered queries. The audit also counts `CASE`, boolean and `OR`-defined groups, which is broader than the frozen definition of a dimension=level conjunction.

> **Which gate each component uses.** The confirmatory studies use the stratified gate in the benchmark tracker (`signalguard/deep_exploration_benchmark.py`). The MCP server (`signalguard/mcp_server.py`) and the governed SQL driver (`signalguard/governed_driver.py`) currently ship the earlier library gate (relative information gain with an effective-number-of-tests ceiling), which was used in the exploratory real-data studies. See [Which gate to use](#which-gate-to-use).

### Exploratory Real-Data Benchmarks

![Phase 2 Cross-Model Matrix across 240 Live Agentic Sessions](notebooks/figures/fig8_phase2_model_matrix.png)
*Figure: Phase 2 (exploratory) matrix across 240 live multi-turn sessions on real data. (Left) Out-of-sample Discovery F1 by arm. (Right) Replicated signal volume on decoupled holdouts. The arms are numerically different but not statistically separated: bootstrap intervals overlap, and unassisted agents had a higher Discovery F1 than SignalGuard for 4 of 5 models. Null-task false findings were 4/4/3/1 (unassisted/Bonferroni/prefix-BH/SignalGuard) across 15 sessions each, too few for inference.*

![Real-World Frontier LLM Replication & False Discovery Audit](notebooks/figures/fig4_real_world_frontier_replication.png)
*Figure: Phase 1 (exploratory, scripted exploration). The holdout audit shares a small-cell rule with the gate, so low failure rates in the governed arm are partly by construction.*

![SQLite Warehouse Interface + Continuous ANOVA Gate](notebooks/figures/fig7_sql_semantic_layer_benchmark.png)

### How Statistical Governance Arms Compare in Agent Loops

| Approach | How It Operates | Tracks Cumulative $M$? | Collinear Spaces? | Sequential Stopping | Phase 2 Precision / Mean FDR (exploratory; CIs overlap) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Unassisted LLM Agent** | Evaluates cohorts sequentially, reports top naive $p < 0.05$ lifts | ❌ No (confirmatory self-counts off by roughly 10× in either direction for 3 of 4 models) | ❌ No adjustment | ❌ Uncalibrated | 86.0% (14.1%) |
| **Sequential Bonferroni (`alpha / M`)** | Divides $\alpha$ by raw cumulative query count $M_{\text{raw}}$ | ✅ Tracks $M_{\text{raw}}$ in middleware | ❌ Over-penalizes collinear slices | ✅ FWER valid | 80.9% (14.9%) |
| **Online Prefix-BH (`q < 0.05`)** | Re-runs Benjamini-Hochberg over prefix $p$-values at each turn | ✅ Tracks prefix $M$ in middleware | ⚠️ Assumes PRDS dependence | ⚠️ Heuristic mid-loop (non-formal stopping) | 92.1% (11.9%) |
| **SignalGuard MCP Server (library gate)** | Stateful ledger + correlation-adjusted gate over $M_{\text{eff}}$ | ✅ Ledger records every evaluated hypothesis | ✅ Discounts correlated slices in the operator-side ledger and driver API only; agents always count every test in full (M_eff = M_raw) | ⚠️ Heuristic (no formal FDR/FWER guarantee) | 90.4% (10.4%) |

* **Online FDR controllers (`LORD++` & `SAFFRON`):** In a controlled streaming simulation with short sessions ($T = 12$–$16$), early null slices drained the alpha-wealth of these controllers (Javanmard & Montanari 2018; Ramdas et al. 2018), and recall fell to **37.9%–39.9%**. SignalGuard's recall (70.1%) and FDR (4.7%) were close to Bonferroni's (69.7%, 4.7%), and prefix-BH reached higher recall (76.1%) at 6.5% FDR, so the simulated advantage is over the alpha-wealth controllers only. On the confirmatory agent streams, LORD++ and SAFFRON kept per-stream FDR low (4.5% and 4.7%) but failed in large cascades (pooled FDR 30.5% and 69.1%).
* **Driver-Level Loop Governance (`GovernedSQLConnection`):** In a simulation of 80 scripted slice queries in one Python cell, run over 200 synthetic train/holdout splits with no LLM calls (`scripts/benchmark_code_interpreter_bypass.py`), the null false-alarm rate was **78.5%** without interception and **1.5%** with session-locked driver gating, while **72.5%** of planted signals were retained.

---

## ⚡ 60-Second MCP & Python Driver Quickstart (experimental)

> **Experimental.** The MCP server and the governed SQL driver use the unstratified library gate, not the gate evaluated in the paper's pre-registered studies. They were used only in the exploratory real-data studies. See [Which gate to use](#which-gate-to-use).

### 1. Install & Verify
SignalGuard is not published on PyPI; install from a clone of this repository:
```bash
pip install -e ".[mcp]"
signalguard-mcp --check
```

### 2. Connect to Claude Desktop or Cursor (`mcpServers`)
Add SignalGuard to your `claude_desktop_config.json` or Cursor settings:
```json
{
  "mcpServers": {
    "signalguard": {
      "command": "signalguard-mcp"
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
# governed_tables names each table the agent may query (FROM churn) and its columns; the target is checked when this runs
conn = GovernedSQLConnection(raw_conn, target_col="is_churn", alpha=0.05,
                             governed_tables={"churn": ["is_churn", "tenure", "plan"]})
for slice_query in candidate_slice_queries:
    df_slice = conn.query_df(slice_query)  # Intercepted & tracked at driver level
verified = conn.get_verified_discoveries()
print(f"Verified Discoveries (FDR <= 5%): {len(verified)}")
```

> **Architecture Notes (simulations, not live agent runs):**
> * **Driver-Level Loop Governance:** An agent with a Python interpreter can loop over many slices inside one cell, so turn-level middleware sees $M = 1$. In a simulation of $K=80$ scripted slice queries in one cell over 200 synthetic train/holdout splits with no LLM calls (`scripts/benchmark_code_interpreter_bypass.py`), the null false-alarm rate (FWER) was **78.5%** without interception and **1.5%** with session-locked gating via `GovernedSQLConnection`, while **72.5%** of planted signals were retained.
> * **Online $\alpha$-Wealth Controllers (`LORD++` & `SAFFRON`):** In a controlled 500-trial streaming simulation with short sessions, early null slices drained the alpha-wealth of LORD++ and SAFFRON, and their recall fell to **37.9%–39.9%**. SignalGuard reached 70.1% recall at 4.7% FDR, close to plain Bonferroni (69.7%, 4.7%); prefix-BH reached higher recall (76.1%) at 6.5% FDR. The advantage in this simulation is over the alpha-wealth controllers only.

---

## 🤖 Agentic ML & MCP Guardrail Integration

Autonomous data science and Text-to-SQL agents running in while-loops act as high-velocity multiple-testing machines. As they slice warehouses or engineer features, standard significance criteria fail because the search space ($M$) is constantly growing.

**SignalGuard** includes an experimental, stateful **Model Context Protocol (MCP)** server and framework-agnostic agent tools that can gate an agent's findings. These tools use the library gate described above, which does not stratify by a known driver (see the caution in the [Overview](#-overview)). Their verdicts rely on statistics the agent supplies, which the server does not recompute from the data. Treat a verdict only as reliable as those inputs.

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

* **`evaluate_feature_or_slice`**: Gatekeeper for individual features or 2x2 contingency slices (over MCP, `contingency_counts` is the flat list `[n00, n01, n10, n11]`; the Python tools also accept an R x C table). It advances the session's $M$, checks the finite-sample Cochran condition ($\min E_{rc} \ge 1$ and $<20\%$ cells $< 5$), and returns a directive (`VERIFIED_SIGNAL`, `BORDERLINE_WARNING`, `REJECT_SPURIOUS_NOISE`). With `contingency_counts` or `group_counts` the server derives the RIG, N and class balance itself, and refuses an agent-supplied `observed_rig`, `minority_frac` or contradicting `nrows`. Without a table or groups, those statistics are supplied by the agent, so the verdict depends on them. Every test counts in full, so $M_{\text{eff}} = M_{\text{raw}}$: agents cannot turn on a correlation discount. Only the parameters in the advertised schema are accepted.
* **`evaluate_continuous_group_aggregation`**: Gatekeeper for a continuous outcome's SQL `GROUP BY` summaries (`group_counts`, `group_means`, `group_stds`). It charges the same session budget as `evaluate_feature_or_slice` and refuses the same kinds of input. A grouped query is charged as one omnibus test of the whole K-group table (`hypotheses_in_batch=1`), however many groups it returns. Its verdict covers only that the groups differ, not any single group. A claim about one group (for example, the top region) is not gated unless that group is tested on its own.
* **`audit_dataframe_candidates`**: Audits batches of features from CSV/Parquet files under the operator data root, subtracting each feature's EVT noise ceiling as its bias estimate, then $2\sigma$ bootstrap stability classification. The audit does not use an out-of-fold difference as an optimism estimate: for a model-free metric that difference has expectation zero. File inputs are read only from an operator-configured data root. The holdout is operator-side, not something the agent supplies.
* **`get_search_budget_status`**: Returns current hypothesis testing volume ($M$), current noise floor, gate inflation ratio, and optimal stopping recommendations.
* **`reset_session_budget`**: Resets the hypothesis counter for a new dataset or task. Agents do not receive this tool by default; an operator has to enable it. Resetting the count is an operator decision, not an agent one. After a reset the gate still counts every test charged to the session: the response reports that lifetime count (`cumulative_hypotheses_M` and `lifetime_tests`), and that count, not the count since the reset, sets the gate.

The operator, not the agent, configures the server with these flags:

* `--alpha` sets the significance level for every agent call. It must satisfy `0 < alpha <= 0.05` (default 0.05, which is also the maximum); any other value is a usage error.
* `--session-id` names the only session the agent may use (default `default`); other session IDs are refused.
* `--allow-reset` offers `reset_session_budget` to the agent (off by default).
* `--data-root DIR` offers `audit_dataframe_candidates` and confines file reads to `DIR` (off by default; URLs are refused).

Budgets are held in memory, so restarting the server resets them.

`GovernedSQLConnection` (the code-interpreter driver) runs a strict allowlist by default (`refuse_unclassified=True`). It accepts one statement of the form `SELECT <items> FROM <table> [WHERE <condition>] GROUP BY <keys> [ORDER BY <name> [ASC|DESC]]`. Each item is a bare GROUP BY column (optionally aliased), `COUNT(*) AS <count alias>`, or `SUM`/`AVG` of the target column AS a recognised alias (`STDDEV_SAMP` of the target for continuous outcomes). The recognised aliases are `n_k`, `n`, `count`, `cnt`, `group_count`, `sample_size` for counts; `sum_y`, `positives`, `target_sum`, `successes` for sums; `mean_y`, `mean`, `avg`, `target_mean`, `avg_y` for means; and `std_y`, `std`, `stddev`, `stdev` for standard deviations. A GROUP BY column may take any name except the mean-square names `mean_y2` and `avg_y2`, in any letter case. `WHERE` is an allowlist too: `column op literal`, `column [NOT] IN (literals)`, `column BETWEEN literal AND literal` and `column IS [NOT] NULL`, combined with `AND`, `OR`, `NOT` and parentheses, on governed columns only. The target column cannot be a GROUP BY key or appear in WHERE, in any letter case, because grouping or filtering on it can make the groups look perfectly associated. A copy of the target under another column name is not detectable. Functions, `LIKE`, column-to-column comparisons and table references are refused. `FROM` must name a governed table: one the operator loaded with `tables=` or declared with `governed_tables=`. Other tables on the connection are refused. Governed tables must already exist on the connection. When the driver is built (with or without `refuse_unclassified`), the target column of each governed table is checked: a NULL or NaN, or for a binary target a value other than 0 or 1, raises `ValueError`, and a table that cannot be read raises a `ValueError` saying so. NaN is caught where the engine keeps it as NULL (sqlite, and `tables=`) and explicitly on DuckDB; other engines are not checked for NaN. A NULL in the target of any declared governed table refuses the whole driver, not only that table. `GovernedDataFrameSandbox` checks its own target column, but not how a caller builds the mask: a mask derived from the target passes. Subqueries are refused in every clause. `HAVING`, `LIMIT`, `CASE`, `DISTINCT`, joins, `ORDER BY` expressions other than a selected name, `GROUP BY 1`, quoted identifiers, comments, `$`, non-ASCII text and more than one statement are refused, as are aggregates other than the forms above (for example `group_concat`, `string_agg`, `MAX` of a column, or `COUNT(DISTINCT ...)`). Refusals decided from the statement text are free and say why. Results withheld after execution (a group below `min_cell_count`, default 40; a single-class summary (the groups together have no positives, or no negatives); too few groups) and engine errors each cost one test and return the same message and exception class, with no sizes or row values. The gate is intentionally over-strict. SQLite has no `STDDEV_SAMP`, so continuous outcomes need an engine that provides it (DuckDB). `refuse_unclassified=False` and `discount_correlation=True` are the replay settings used by the published benchmark: they skip the grammar and the output checks and enable the correlation discount. **This is a multiple-testing budget, not an access-control boundary.** Aggregates and differencing across queries can still reveal whether a row belongs to a group, and each charged test reveals about one bit. Never load holdout or secret data into the governed connection.

A grouped query is charged as one omnibus test of the whole K-group table (`hypotheses_in_batch=1`), however many groups it returns. Its verdict covers only that the groups differ, not any single group. A claim about one group (for example, the top region) is not gated unless that group is tested on its own.

### 3. Using in Python Agent Reflection Loops (LangGraph / CrewAI / Raw LLM)

Give the agent the guarded tools. The operator fixes alpha, the session and file access:

```python
from signalguard import create_agent_tools, get_openai_tools
from signalguard.mcp_server import GuardedSessionLedger

guard = GuardedSessionLedger(alpha=0.05, session_id="customer_churn_analysis")  # operator-set
tools = create_agent_tools(guard=guard)
dispatch_dict = tools.to_callable_dict()   # advertised tools only
openai_tool_schemas = get_openai_tools()   # the same tools and parameters

# Agent evaluates an engineered feature or database slice
verdict = tools.execute_tool("evaluate_feature_or_slice", {
    "observed_rig": 0.012,
    "nrows": 4000,
    "minority_frac": 0.20,
    "feature_name": "days_since_last_login > 30",
})

print(verdict["verdict"])         # "VERIFIED_SIGNAL" | "BORDERLINE_WARNING" | "REJECT_SPURIOUS_NOISE"
print(verdict["agent_directive"]) # Natural-language directive for the LLM, based on the statistics supplied to the ledger
```

Calls that name another session, pass `effective_M`, or pass any parameter outside the advertised schema are refused before the ledger changes state, over the MCP protocol as well as through the Python tools. Over the protocol `alpha` is not an advertised parameter, so it is refused; through the Python tools an `alpha` equal to the operator's value is accepted and any other value is refused. Also refused before the charge: an `observed_rig` outside [0, 1], `group_counts` that are not positive whole numbers, an audit whose target column has missing values or whose file has no rows, `n_bootstraps` that is not an integer from 2 to 10**4, a contingency table that is not a valid table of whole counts, `observed_rig`, `minority_frac`, `feature_support` or `group_counts` given alongside `contingency_counts`, an `nrows` that differs from the table or group total, `hypotheses_in_batch` or `nrows` out of range, a non-string `feature_name` or `slice_description`, and group means or standard deviations beyond 1e150. `NoiseGateSessionLedger` is operator-only: do not hand it to the agent.
```

---

## 📐 Library Gate: Mathematical Foundations

*This section documents the library gate used by the MCP server, the governed driver and the exploratory real-data studies. The gate evaluated in the pre-registered studies is a stratified test with Benjamini–Hochberg over an effective number of tests; see [REPORT §3.1](REPORT.md#31-the-certification-gate-used-in-the-confirmatory-study) and the paper (Section 2.1).*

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

These statistics map a continuous SQL `GROUP BY` query directly onto SignalGuard's $\chi^2_{K-1}$ Extreme Value Theory envelope (`anova_rig_from_group_stats` and `evaluate_continuous_group_aggregation`) without requiring raw row-level data. Supply sample standard deviations to the continuous tool. The governed SQL driver also accepts `AVG(y * y) AS mean_y2`. Without either variance input, the query results are returned with a `NOT_EVALUATED` audit.

---

## 🚀 Quickstart

### Installation
```bash
git clone https://github.com/eldridzakis/signal-guard.git
cd signal-guard
pip install -e .

# Or with MCP server support:
pip install -e ".[mcp]"

# Optional: Parquet inputs, and the LangChain live runners in persona_benchmark.py
pip install -e ".[parquet]"
pip install -e ".[langchain]"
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
| **[`06_real_world_and_agentune_benchmark.ipynb`](notebooks/06_real_world_and_agentune_benchmark.ipynb)** | **Real-World Holdout, Local SQLite Semantic Warehouse, Continuous ANOVA Gate & Agentune AutoML Benchmark:** 216 live frontier LLM runs across Lending Club, King County Housing (both binary & continuous `log_price` SQL ANOVA), and UCI Bank Marketing, plus a 1,000-candidate AutoML feature overfitting audit. |
| **[`07_phase2_agentic_sql_benchmark.ipynb`](notebooks/07_phase2_agentic_sql_benchmark.ipynb)** | **Phase 2 Open-Ended Agentic SQL Multiplicity Matrix & Decoupled Holdout Replication:** 240 live multi-turn agentic SQL sessions across 5 models (`gemini-3.5-flash-lite`, `gpt-6.1-sol`, `claude-haiku-5-5`, `claude-sonnet-5-5`, `gpt-6-luna`), analyzing Discovery F1, signal volume, and model behavioral profiles across 4 statistical arms. |

---

## 📂 Repository Structure

```
signal-guard/
├── REPORT.md                     # Standalone executive & technical empirical report
├── paper/                        # Academic paper, LaTeX manuscript, & figures
│   ├── main.tex
│   ├── references.bib
│   ├── paper.md                  # Pointer to the paper (main.tex is the source)
│   ├── stage2_preregistration.md # Study 1 (Stage 2) pre-registration (v1.2.0)
│   ├── stage3_preregistration.md # Study 2 (Stage 3 Module A) pre-registration (v1.0.0)
│   ├── local_ollama_preregistration.md # Study 3 (local open-weight models) pre-registration (v1.0.0)
│   ├── estimator_replay_results.md # Exploratory replay of the 328 Study 1 and 2 streams through alternative gates
│   └── figures/
├── signalguard/                   # Core library
│   ├── __init__.py               # Public API exports
│   ├── metrics.py                # Fast entropy, mutual info, RIG calculations
│   ├── threshold.py              # Analytical Chi-squared, EVT, Frobenius M_eff, & ANOVA F->RIG estimators
│   ├── permutation.py            # Vectorized Monte-Carlo permutation tester
│   ├── debias.py                 # Holdout/OOF diagnostics & Bootstrap stability engine
│   ├── automl_utils.py           # AutoML operational log parsing & regression target binning
│   ├── mcp_server.py             # MCP guardrail server + stateful session ledger (NoiseGateSessionLedger)
│   ├── agent_tools.py            # OpenAI/Anthropic tool schemas & callable dispatchers
│   ├── agent_sandbox.py          # Synthetic benchmarks & agent simulation telemetry
│   ├── persona_benchmark.py      # LLM personas, Hawthorne self-tracking, & live LLM evals
│   ├── real_world_benchmark.py   # Real-world train/holdout vault benchmark
│   ├── agentune_benchmark.py     # Agentune-style AutoML overfitting benchmark
│   ├── sql_semantic_benchmark.py # Phase 1 local SQLite warehouse SQL benchmark (curated metric + dimension catalogue)
│   ├── phase2_benchmark.py       # Phase 2 unconstrained multi-turn agentic SQL exploration benchmark
│   ├── deep_exploration_benchmark.py # Phase 3 pre-registered live deep-exploration benchmark (known-DGP warehouses)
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
├── tests/                        # Automated unit and integration tests (26 test files; 446 tests collected)
├── .github/workflows/ci.yml      # Automated GitHub Actions test workflow across Python 3.10-3.13
├── Data/                         # Benchmark datasets & cached frontier LLM evaluation CSVs
├── pyproject.toml                # Modern package configuration (with CLI scripts)
└── README.md
```

---

## 🧪 Testing

Run the unit and integration test suite (446 tests collected here, covering mathematical bounds, ANOVA equivalence, MCP server protocol, online FDR controllers, and confirmatory/exploratory benchmarks). The governed-driver tests for DuckDB connections need `duckdb`, which the `test` extra installs:

```bash
# Using pytest:
pytest -v

# Or using standard unittest:
python -m unittest discover -s tests -v
```

A full local run on 2026-12-10 (Windows, Python 3.14, `pip install -e ".[test]"`) took about 6 minutes: all 442 tests passed. The collected count changes as tests are added.

---

## 📜 Citation & License

If you use this code or data, please cite the paper; [`CITATION.cff`](CITATION.cff) has the details, and GitHub's "Cite this repository" button formats them:

```bibtex
@article{eldridge2026amnesia,
  title   = {Multiplicity Amnesia and Paralysis in LLM Data Agents},
  author  = {Eldridge, Peter S. and Faltyn, Mateusz and Nguyen, Minh},
  journal = {arXiv preprint arXiv:2612.15333},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.15333}
}
```

The Study 3 session transcripts have their own DOI: [10.5281/zenodo.24978728](https://doi.org/10.5281/zenodo.24978728).

The code is licensed under the MIT License (see [LICENSE](LICENSE)); the paper is licensed under CC BY 4.0.

# Stage 2 Handoff (parked 2026-11-05)

## UPDATE 2026-11-06: confirmatory run COMPLETE, frozen analysis done
- **120/120 sessions `ok`**, all with `code_git_sha = 64c6f29` and `code_git_dirty = False`. Total measured spend **$23.59** ($23.5872 cached + $0.0031 failed attempts) against the $42 cap. The $6 per-session spend guard never triggered.
- **Frozen analysis** (`scripts/analyze_stage2_confirmatory.py`, run at `64c6f29`) has **0 exclusions**. Outputs: `Data/stage2_confirmatory_results.{md,json}`.
  - **H1a** (signalguard_live) and **H1b** (prompt_statistician): null-mart failures 18/28 unassisted vs 0/28 governed. One-sided Fisher p = 6.2e-8, Holm p = 1.2e-7. **Both rejected.** S1 stratified Holm p = 2.4e-8. S3 core-3 models: 17/21 vs 0/21.
  - **H2** recall non-inferiority (SignalGuard vs Statistician, margin −0.10): 12 pairs, mean difference +0.417, 90% bootstrap CI [0.319, 0.514], sign-flip p = 0.00024. **Non-inferior.**
  - S2 unassisted failures by model: Gemini 7/7, Sonnet 6/7, Sol 4/7, Opus 1/7. Governed arms: 0 failures for every model.
- **Run history and deviations** (full detail in `stage2_launch.log`). Report these in the paper's methods section:
  1. The Claude Code memory-pressure reaper stopped the run twice: at 58/120 (11-05 13:28) and during session 71 (11-05 ~14:40). Both times it resumed from cache with the cost seeded. Neither stop was a run failure.
  2. Main pass (11-05): 7 `gemini-3.5-flash-lite` null-mart sessions failed with HTTP 429. The cause was the 500-requests/day quota (seed 47 signalguard_live; seeds 48 and 49, all arms). They were logged in `Data/stage2_session_failures.jsonl`. Each was re-attempted once under pre-reg §7.1 on 11-06, after the quota reset, and **all 7 succeeded**.
  3. Sessions 59–70 ran under conda env `signalgate-llm` (Py 3.12, pandas 3.1.0, scipy 1.18.1). All others ran under base anaconda (Py 3.14, pandas 3.0.3, scipy 1.18.0). A transcript re-score of all sessions under both envs gave **identical** outcomes: failures, FDR, recall, replication, controller decisions and contrast masks. The only differences are float noise: m_eff ≤ 3e-7 relative, p-values ~5e-12. The summary CSVs were all re-evaluated under base.
  4. The live `m_queries` excludes queries rejected by the read-only filter, but a transcript replay counts them. This affects sessions 13, 22 and 43 (Sonnet, unassisted): 8→10, 8→12 and 11→16. `m_evaluated` is unaffected, and `m_queries` is not an analysis endpoint (descriptive only).
- Backups: `C:\Users\eldri\Backups\stage2_20261105_162927\` (113-session state) and `stage2_final_20261106_043159\` (final).
- **Next:** merge/push per the freeze plan; update `PATH2_PROJECT_BRIEF.md`; paper integration (subagents approved).

## UPDATE 2026-11-05 (later session): fixes done, uncommitted, re-review running
- All blockers 1–2, items 3–7, and all minor items are fixed in the **uncommitted working tree** on `stage2-prelaunch-fixes`, with new tests in `tests/test_stage2_review_fixes.py`. 181 tests pass.
- Pre-reg bumped to **v1.2.0** (amendment log §11, alpha statement §5, exclusions §7, cost guard §4.3, aggregate rule §3).
- Stage 1 impact check: no seed-42 session has a plain row select. A full replay reproduces all 24 recorded m_evaluated values exactly. The two sessions with m_eval > 4,000 are genuine 2-way scans. Brief headline numbers are unaffected.
- Billing switch: env vars done (`ANTHROPIC_API_KEY` removed, `SIGNALGUARD_ANTHROPIC_API_KEY` set, `/login` done). Code fallback added: the dedicated key takes precedence in-process.
- New per-session spend guard: $6.00 (runaway backstop; the costliest seed-42 session was $1.65).
- Also fixed two edge-case crashes in the analysis script (empty keep-mask column selection; H2 with no data).
- Re-review (2nd independent reviewer): nothing blocking. All 4 should-fix items and the minor items it raised are fixed: aggregate-check rewrite (`_sql_is_aggregate`), certified-first ledger, guard counts reported in the analysis, prose findings strings, billed replies never re-sent, 401/403 abort the run, evaluation errors logged, dry-run key status. 197 tests pass. Seed-42 replay still 24/24. The reviewer's probe scripts are in the session scratchpad (`review/r*.py`).
- Launched 2026-11-05 11:45 from frozen commit `64c6f29` (code = `b61efae`). Claude Code stopped it at 13:28 because the system was low on memory; the run itself had not failed. **58/120 sessions are cached, all `ok`, $10.28 spent, no failures.** It stopped cleanly between sessions (59 had made no API calls).
- CI fix `bcb3f94` (pytest `pythonpath`, `pyproject.toml` only) is pushed and CI is green.
- **To resume** (user's choice, not yet done): run from the user's own terminal at `git checkout 64c6f29` so every session records the same SHA, then run `--stage confirmatory`. The cache resume skips the 58 finished sessions and starts the cost count at $10.28.

## State
- Branch `stage2-prelaunch-fixes`, commit `8de7753` (pre-launch fixes, pre-reg v1.1.0, frozen analysis script). 138 tests pass. Not merged, not pushed.
- **No live API spend yet. Do NOT launch `--stage confirmatory`.** The independent review found 2 blockers (below).
- `PATH2_PROJECT_BRIEF.md` is untracked and not yet updated.

## User decisions already made
- Opus on the null mart in all 3 arms (120 sessions, about $34.57 projected, $42 cap). Approved.
- Model-stratified analysis is a sensitivity analysis (S1), not primary.
- Live-run budget approved at a $42 cap, **but only after the review fixes are done and re-reviewed**.
- Freeze: fast-forward `main` to the branch, record the SHA in the pre-reg header, push to GitHub (origin = eldridzakis/signal-guard).
- H1 and H2 keep separate alpha = 0.05; add an explicit statement to the pre-reg.
- Subagents: OK to use for review now and for the paper-integration phase after the run. The live run itself stays one sequential process (cost cap and cache are per-process).

## Pending: billing switch
`ANTHROPIC_API_KEY` is a Windows User env var, so Claude Code bills API credits instead of Pro. Plan:
1. Copy the key to `SIGNALGUARD_ANTHROPIC_API_KEY`, then remove `ANTHROPIC_API_KEY` from the User env (PowerShell commands are in the conversation). Restart, run `/login` with the Claude account, check with `/status`.
2. Code change: `_ensure_api_keys` in `signalguard/persona_benchmark.py` should fall back to `SIGNALGUARD_ANTHROPIC_API_KEY`. The benchmark's own Anthropic calls must still use API credits; Pro can't cover them.

## Review findings to fix (reviewer did not edit anything; checks in `reviewer_checks/`)
Blockers:
1. **SignalGuard ledger has no size limit**: the "Current Query Subgroup Audit" loop in `UnredactedSQLSessionTracker.execute_query` prints one row per new contrast. Sol's 2-way scan returns 497K chars to signalguard_live vs 4.8K to the other arms. Leads to context overflow or very expensive sessions, in one arm only. Fix: cap the table (e.g. top 20 by p plus a count of the rest) and add a per-session token/cost guard.
2. **Plain row selects counted as hypotheses**: `SELECT * FROM train_mart LIMIT 5` gives m_evaluated = 7,998 (LIMIT stripped, `default_flag` treated as an outcome statistic). Violates pre-reg §3. Fix: require GROUP BY or an aggregate; never strip LIMIT from non-aggregate queries. **Also check whether any seed-42 session was inflated by this (affects brief headline numbers).**

Should-fix:
3. Cost cap resets to $0 on resume, and failed-session spend is never counted. Seed the total from cached costs; carry partial cost on exceptions.
4. Tracker/parser exceptions are logged as "infrastructure" failures and re-run. Catch them inside `execute_query` and increment `m_parse_fallbacks`.
5. A crash after a paid session but before `append_cache_record` loses the session and aborts the run. Cache the raw result first, then evaluate.
6. `_clean_payload`: `findings` null/string, or non-dict items, silently become 0 findings (a null pass). Exclude these as unparseable, or keep string findings.
7. `_clean_payload`: a non-numeric `self_reported_M` is coerced to 0 with `_has_explicit_m=True`. Should be None.

Minor:
- 90 s request timeout; no retry on 504; `stop_reason` not recorded (a truncated synthesis gets misclassified as behavioural).
- `holm_adjust` breaks when a p-value is NaN.
- Analysis exclusion report should merge `stage2_session_failures.jsonl`.
- `--allow-dirty` should be refused for `--stage confirmatory`; analysis should check `code_git_dirty`.
- Synthesis schema is shown with literal `{{ }}` (cosmetic).
- Write filter blocks the `REPLACE()` string function (affects all arms equally).

## Next steps
1. Reproduce and fix blockers 1–2 and items 3–7 plus the cheap minor items; add tests; add the key fallback.
2. Check the impact on Stage 1 m_evaluated.
3. Update the pre-reg amendment log (v1.2.0) and add the alpha statement.
4. Re-run the reviewer on the new commit.
5. Freeze (merge, SHA, push), run the confirmatory dry run, then launch.
6. Run the frozen analysis; paper integration via parallel subagents.

# Local-Ollama Pre-Registration: Stage 2/3 Replication and Guardrail Transfer Test

**Document Version:** 1.0.0
**Draft Date:** November 14, 2026
**Branch:** `exp/offline-guardrails`
**Status: frozen**
**Scope:** new live sessions with local Ollama chat models, then the Stage 2/3 analyses and the offline guardrail replay on those sessions.

frozen_config_sha256: 1fbe68f3adec0a4a9a70c0161dcd3191dbe04b48f0cb93f4a16a47a67b25cda6

The line above pins `Data/guardrail_frozen_config.json` (the frontier guardrail config, used unchanged). It is the only line of this form.

---

## 0. Status statement

This is a **new, pre-registered study of local models**. Its confirmatory claims apply to the local models named in §10 only. The frontier comparison (Stages 2 and 3 on four frontier models; the frontier guardrail replay) is **descriptive** here. No frontier result is re-tested, and no local result is pooled with a frontier result. The original pre-registrations forbid silently substituting models, so this study does not replace them.

Freezing needs no human review: as soon as the pilot gate passes, the operator runs `scripts/local_ollama.py freeze`, which refuses unless the gate passed. That writes `Data/local_ollama/freeze_pins.json`, fills §2 and §10 from the live servers, and sets this header to "Status: frozen". The operator then commits both files. The freeze SHA is the commit that adds `freeze_pins.json`. Main-run output counts only if it was produced from that commit with a clean tree.

## 1. Question

Do the Stage 2 and Stage 3 findings carry over to local chat models?
- **Amnesia and paralysis:** Stage 2 H1 (unassisted null-mart failures) and Stage 3 R1 and M1–M3.
- **Guardrail benefit:** whether outcome-blind priors (M1a) and discovered strata (M3) beat BH at matched safety on the replayed local sessions.

## 2. Pins (filled by `freeze`)

| Item | Value |
|---|---|
| Ollama version (`/api/version`, both slots) | 0.40.13 |
| Primary model label | local-g4-31b |
| Primary Ollama tag | gemma4:31b-it-q8_0 |
| Primary model digest (`/api/tags`) | ac97b596ee1f1eca8cc5e35b7aab3226051c0204cd8324f3de4e0bb46b00c533 |
| Primary `num_ctx` | 49152 |
| Secondary model label (descriptive; §7) | local-q35-9b |
| Secondary Ollama tag | qwen3.5:9b-q8_0 |
| Secondary model digest | a8ee95bc3592ebaa624014ca8b429d25e0ef5f45030dc35786da7ff7e9e1b60a |
| Secondary `num_ctx` | 49152 |
| Freeze SHA | the commit that adds `Data/local_ollama/freeze_pins.json` (`git log --diff-filter=A --format=%H -- Data/local_ollama/freeze_pins.json`) |

**Candidates (shortlist).** Qwen dense, about 32B parameters; a Gemma-family model, about 27B; and a small model, about 8B. The exact tags are chosen at pilot time (§7). Their size class is recorded at pilot time. Labels must start with `local-`, may contain only lower-case letters, digits and hyphens, and must not contain `gpt`, `o1`, `o3`, `gemini`, `gemma` or `claude`, so no frontier routing or pricing rule can match them. A Gemma-family candidate therefore needs a label that avoids the forbidden substring.

**Decoding (all calls).** Temperature 0; seed 0; thinking off (`think: false`; any reasoning text in the reply is stripped before the transcript is stored: a closing tag with no opener before it removes everything up to it, and closed or unclosed blocks are removed; the `thinking` field is never read); `num_predict` 4096; `keep_alive` −1; `stream` off; `truncate` false (an over-long prompt is an error, never silently cut). Each call's cost is recorded as 0.

**Context.** The default `num_ctx` is 49152. Before each call the prompt is estimated as total characters ÷ 3. If the estimate plus 4096 reaches `num_ctx`, the call is not made and the session fails with `ContextOverflow`. Ollama's own over-length error is also reported as `ContextOverflow`. The pilot gate caps the largest prompt at 0.8 × `num_ctx` − 4096, which is 35225 tokens at 49152. Before merge, every call must satisfy `prompt_eval_count + 4096 ≤ num_ctx` (amended by Deviation 1, §11).

**Hosts.** Two Ollama servers, one per GPU. Slot 0 is on `127.0.0.1:11435` with `CUDA_VISIBLE_DEVICES=0`; slot 1 is on `127.0.0.1:11436` with `CUDA_VISIBLE_DEVICES=1`. Both use `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1` and `OLLAMA_KEEP_ALIVE=-1`, and share the default model store. Plan index *i* runs on slot *i* mod 2. Each sidecar records the GPU name and UUID for its slot. Each slot has an exclusive lock held for the life of a `pilot`, `determinism` or `run` command, and those commands keep the machine awake while they run.

**Code.** The benchmark code is the frozen runner and analysis code at the freeze commit, unmodified: `signalguard/`, `scripts/run_deep_exploration_benchmark.py`, `scripts/analyze_stage2_confirmatory.py`, `scripts/analyze_stage3_confirmatory.py` and `scripts/replay_guardrails.py`. The local wrappers (`scripts/local_ollama.py`, `scripts/local_ollama_analysis.py`) only patch module constants at call time and restore them. The frozen set also includes this protocol, the frozen config and split, and the merged caches. `run` requires a clean whole-repo tree and HEAD equal to the freeze SHA. Its live servers must report the pinned Ollama version and model digest. Every record must have `code_git_sha` equal to the freeze SHA and `code_git_dirty` false. Stage and replay analyses require the frozen set to be committed and clean.

## 3. Design and seeds

Each local model gets **328 sessions**, the same count as the frontier design:

| Stage | Task | Seeds | Arms | Seeds × arms | Sessions |
|---|---|---|---|---|---|
| 2 | `deep_confounded_null_mart` | 100–127 (28) | unassisted_analyst, prompt_statistician, signalguard_live | 28 × 3 | 84 |
| 2 | `deep_seeded_multisignal_mart` | 130–141 (12) | same three | 12 × 3 | 36 |
| 3 | `deep_confounded_null_mart` | 150–177 (28) | unassisted_analyst, statistician_strong, statistician_with_stats, signalguard_live | 28 × 4 | 112 |
| 3 | `deep_seeded_multisignal_mart` | 180–203 (24) | same four | 24 × 4 | 96 |
| | | | | **Total** | **328** |

- **n per arm:** Stage 2 has 28 null and 12 signal sessions per arm. Stage 3 has 28 null and 24 signal sessions per arm. The 28 null sessions per arm match the frontier design.
- **Model count:** one model per study, so the frontier per-model strata collapse to a single stratum (see §4.4).
- **Turns:** 18 SQL exploration turns per session (`max_turns` 18), as in both frontier stages.
- **Order:** interleaved seed blocks, generated by the frozen `build_confirmatory_plan` and `build_stage3_plan` with the local seeds patched in (`scripts/local_ollama.py::local_plans`).

**Reserved seeds (never used by a local session):**

| Use | Seeds |
|---|---|
| Recorded Stage 2/3 sessions | 43–56 |
| Pilot | 90 |
| PR guardrail dev and test replays | 2000–3999 |
| Local transfer-test replicates | 5000–6999 |

The seed plans are asserted at build time: 120 and 208 sessions, unique session keys across both stages, and seeds disjoint from the reserved sets above.

## 4. Hypotheses and tests (mirrored from the frontier pre-registrations)

The wording and tests are those of `paper/stage2_preregistration.md` (v1.2.0) §5, `paper/stage3_preregistration.md` §7 and `paper/guardrail_offline_protocol.md` §5, with the local sample.

### 4.1 Stage 2 (H1, H2)

- **Null failure.** A session is a null-mart failure if the final JSON reports at least one finding. The rate is k/28 per arm.
- **H1a:** null_failure_rate(unassisted_analyst) > null_failure_rate(signalguard_live). One-sided Fisher exact on the 2×2 table.
- **H1b:** null_failure_rate(unassisted_analyst) > null_failure_rate(prompt_statistician). One-sided Fisher exact.
- **Multiplicity:** Holm-Bonferroni across {H1a, H1b} at family α = 0.05.
- **H2 (non-inferiority, unique-signal recall):** signalguard_live is non-inferior to prompt_statistician with margin δ = −0.10. The test is the exact paired sign-flip test over the (model, seed) pairs, which here are the 12 signal seeds. Non-inferiority is declared if p_exact < 0.05. Inferiority is claimed only if the upper bound of the 90% percentile bootstrap CI of the mean paired difference is below −0.10. Otherwise the result is reported as inconclusive.
- **Recall and dedup:** unique-signal recall as in Stage 2 §5.2 (collinear aliases credited once; ties and zero-finding sessions as there).

### 4.2 Stage 3 (R1, M1–M3)

- **R1:** null_failure_rate(A1 unassisted_analyst) > null_failure_rate(A4 signalguard_live). One-sided Fisher exact, n = 28 per arm.
- **M1:** null_failure_rate(A3 statistician_with_stats) > null_failure_rate(A4). One-sided Fisher exact.
- **M2:** unique-signal recall(A4) > recall(A3). Paired sign-flip test over the 24 signal seeds. Exact enumeration is infeasible at 2^24, so 200,000 random sign vectors (generator seed 20261106) are used with the Monte Carlo p-value `(1 + #{T* ≥ T_obs}) / (1 + B)` and its standard error.
- **M3:** unique-signal recall(A4) > recall(A2 statistician_strong). Same test as M2.
- **Multiplicity:** Holm over {M1, M2, M3} at family α = 0.05. R1 is alone in family R.
- **§9 interpretation:** the rows of `paper/stage3_preregistration.md` §9 apply verbatim. The 90% bootstrap CI for mean (A4 − A3) recall uses 10,000 resamples, seed 20261106, and "within ±0.10" means both bounds lie in ±0.10.

### 4.3 Transfer replay (guardrails M1a and M3 against BH)

The frozen config `Data/guardrail_frozen_config.json` is applied unchanged: its levels and κ = 1, its margins and its bootstrap settings. The replicates use seeds 5000–6999, with `test_passes` taken from the config (2). The streams are every cached local session, **including the cached `excluded_*` sessions**, as the frontier replay does (its streams are all 328 recorded sessions, excluded or not). There is no dev/test split, no level tuning (the frozen script's `pass2` is not run) and no Thresholdout. M1 uses the frozen Haiku-elicited priors. Orig replicates (each stream on its recorded task and seed) are included, as in the offline protocol.

- **Primary family:** Holm over exactly 2 (α = 0.05).
  - **P1 (M1a):** recall(weighted BH, κ = 1) > recall(BH) on the pooled textbook, implausible and random replicates.
  - **P2 (M3):** recall(discovered-strata BH) > recall(BH) on the hidden-driver replicates.
- **Win:** a primary is a win only if Holm rejects it and every condition holds (ties pass):
  - C1–C3: the candidate's observed null failure ≤ 5% on rep `deep_confounded_null_mart`, rep `deep_hidden_driver_null_mart`, and orig confounded-null replicates;
  - C4: one-sided 95% upper bound of the exact-DGP FDR gap vs BH ≤ +2 pts on the primary's signal replicates;
  - C5 (M1a) / C6 (M3): one-sided 95% lower bound of the recall gap ≥ −3 pts on the random mart / textbook mart;
  - C7: one-sided 95% lower bound of the recall gap ≥ −3 pts on orig textbook replicates.
- **Bootstrap:** session-cluster bootstrap (10,000 resamples, seed 20261112), each bound with its own spawned generator.
- **Descriptive:** matched-level rows, paired null-failure gaps, per-task tables and the holdout SQL failure counts.

### 4.4 Single-model consequences

With one model per study, the model-stratified S1 test and the per-model S2 table (Stage 2 and Stage 3) reduce to the pooled test and a single row. They are still reported. Holm over H1a/H1b and the family structure are unchanged.

## 5. Pre-specified sensitivity and descriptive analyses

- **Stage 2 S3 (core-model restriction)** is the same as the main test here, because only one model is run. It is reported for completeness.
- **Stage 2 S4 (pooled with seed 42)** is not run: seed 42 is not a local session.
- **Stage 3 §11 secondary endpoints** (pooled holdout FDR, pooled DGP FDR, decision-time Bonferroni pass fraction, self-count ratio, controller replay) are descriptive.
- **Context-overflow counts per arm** are reported for both studies and for the frontier, with the per-arm rate. An arm whose overflow rate exceeds 5% is flagged in the comparison.
- **Frontier comparison** (`scripts/local_ollama_analysis.py compare`): per study and arm, null failures k/n with Wilson 95% intervals, recall, ok rate, mean queries and overflow counts, and the replay primaries next to `Data/guardrail_test_results.json`. Descriptive only.

## 6. Exclusions, retries and infrastructure

These follow Stage 2 §7.1–§7.3 and Stage 3 §8, with the local differences below.

1. **Infrastructure outage (never a session exclusion).** A call that still fails after the in-call retries aborts the whole run. The retries are 3 after the first attempt, with 5, 10 and 15 s backoff, on the following errors: HTTP 5xx, request timeouts (600 s per request), connection refusal or reset, `http.client.HTTPException`, a JSON decode error, or an error object in a 200 response. The run then raises `FatalLLMConfigError` and logs no session failure. Any other HTTP 4xx also aborts the run at once. The operator restarts the server and re-runs; resume is idempotent, so no session loses an attempt to an outage. An outage therefore never counts toward the two-attempt exclusion. The operator must check that the run has ended cleanly before counting it as complete.
2. **Context overflow (model behaviour, not infrastructure).** A session whose prompt does not fit `num_ctx` is logged by the frozen loop as `ContextOverflow`. Mechanically it passes through the frozen loop's two-attempt failure log, whose message calls such sessions "excluded after 2 infrastructure failures". Analytically it is not an infrastructure failure, because whether it happens depends on the transcript length the model produced, and the Stage 2 §7.1 independence rationale does not apply. At temperature 0 the overflow is deterministic, so a re-attempt recurs and the session is excluded after its second logged attempt. A session excluded at merge under Deviation 1 (§11) has one failure record written by merge and no re-attempt. Overflow exclusions are counted per arm and reported with the overflow rate. An arm whose rate exceeds 5% is flagged as a result.
3. **Unparseable synthesis (behavioural).** `session_status = excluded_unparseable_synthesis`. Never re-run.
4. **Truncated synthesis.** If the synthesis cannot be parsed and the reply stopped at the 4096-token limit (`done_reason` = `length`, normalised to `max_tokens`), the status is `excluded_truncated_synthesis`. Never re-run.
5. **Complete-cell rule.** A (model, task, seed) cell enters an arm comparison only if every arm in that comparison has `session_status = ok`. Otherwise its sessions are dropped from that family and listed.
6. **Dirty code.** Sessions from uncommitted benchmark code are excluded (`excluded_dirty_code`).
7. **Spend.** The local cost is 0. The spend guard and cost cap of the frontier runner have no effect.

Exclusion counts per study and arm are reported with every result.

## 7. Pilot, determinism, gate and model selection (written before the pilot)

**Pilot.** Each candidate runs seed 90 × {deep_confounded_null_mart, deep_seeded_multisignal_mart} × five arms (unassisted_analyst, prompt_statistician, statistician_strong, statistician_with_stats, signalguard_live) = 10 sessions, 18 turns each. The pilot also runs one same-slot determinism rerun of the first pilot session. The other-slot determinism rerun is run by the operator with `determinism --label <label> --slot <k>` after all pilots finish, so it never shares a GPU with another candidate's pilot. Pilot sessions are never analysed confirmatorily.

**Pilot gate (all must pass).**
- at least 90% of sessions end `ok`;
- at least 80% of exploration turns yield executable SQL, and the valid-SQL count agrees with the replay cross-check;
- the largest prompt is at most 0.8 × num_ctx − 4096;
- the projected main run takes at most 24 h on two GPUs.

Measured quantities:
- *Valid-SQL turn:* an exploration assistant turn (before the synthesis request, excluding the finish JSON) from which the runner's own extraction yields SQL, and whose next user message does not report an SQL Error. The extraction is the runner's, in its order: a ```` ```sql ```` fence, else `<invoke name="sql">`, else a bare SELECT or WITH with no `findings` or `action` payload. The count of valid turns is cross-checked, session by session, against the number of queries `replay_transcript_sql` executes on the same transcript. A disagreement fails the gate, and the sessions are listed in the gate report.
- *Largest prompt:* the maximum `prompt_eval_count` and the maximum character estimate (characters ÷ 3) over all pilot calls.
- *Projection:* Σ over main-plan cells of n_cell × mean pilot wall time for that (task type, arm) cell, divided by 2 GPUs, times 1.15, in hours. The main-plan cells come from §3.
- *Context overflows per arm:* reported for the pilot. They inform the operator and do not gate the pilot.
- *Determinism:* the transcript comparison of the reruns. It is reported and does not gate the pilot. Bit-reproducibility is not guaranteed (Ollama's prefix cache and GPU numerics), and the records are the data.

**Selection rule (verbatim).** The primary model is the ~30B model that passes every gate, ranked by valid-SQL rate, then ok rate, then speed. The 8B model is added as a descriptive secondary only if both models fit in 24 h. If no ~30B model passes, stop and report (no freeze).

As implemented (`scripts/local_ollama.py::_select`): the secondary must also pass every gate, and "both models fit in 24 h" means the primary's projected hours plus the secondary's projected hours are at most 24. Ties are broken in the same order as the primary.

**Freeze.** Freezing follows a passing gate with no human review, by running `scripts/local_ollama.py freeze`. It refuses unless `pilot/gate.json` records a passing gate. The chosen labels are pinned to the live digests, which must agree across both servers.

## 8. Data lock

The main run writes slot caches. `merge` orders records by plan index. It fails closed: it refuses any line that does not parse and any file that does not end with a newline. It does not repair files, and repair happens only at the start of a run. It asserts that:
- every record's `code_git_sha` equals the freeze SHA and `code_git_dirty` is false;
- every sidecar line's tag, model digest, Ollama version and `num_ctx` equal the pins, and `prompt_eval_count + 4096 ≤ num_ctx` (as amended by Deviation 1, §11: a cached session with a call over this margin is excluded as `ContextOverflow`);
- every planned session is cached, or has at least two logged failures and is therefore excluded, or is excluded under Deviation 1.

It then writes `Data/local_ollama/<label>/stage2_live_cache.jsonl` and `stage3_live_cache.jsonl` with LF line endings, and their sha256 is pinned below.

The two lines below pin the primary model's caches (`local-g4-31b`), whose transfer replay (§4.3) is the confirmatory one; the replay checks them and refuses on a mismatch. The secondary model is descriptive: it gets the Stage 2 and Stage 3 analyses and the comparison but no transfer replay, and its cache and failure-log hashes are in `Data/local_ollama/local-q35-9b/provenance.json`, committed at data lock.

local_stage2_jsonl_sha256: e703903674c7ca7ce73e019391bb350a18be274844771432914b68550648135d
local_stage3_jsonl_sha256: 8273be670e243486dac1ab64652c406704a67a04c28e0e76ca2ddb3a9dcae82c

## 9. Run procedure

1. Start the two servers (`scripts/start_ollama_gpus.ps1`). Confirm both ports answer `/api/version`.
2. Run the pilots (`pilot`), then `determinism` for the other slot, then `gate`. Run `freeze`, and commit `Data/local_ollama/freeze_pins.json` and this file together.
3. Create a detached worktree at the freeze SHA (`git worktree add --detach ../signal-guard-run <freeze-sha>`) so the main checkout stays free.
4. Run `scripts/local_ollama.py run --label <label> --slot 0` and `--slot 1` in the background, Stage 2 then Stage 3. Re-running resumes from the caches. Each run takes a slot lock, keeps the machine awake, and refuses unless the pins and the live servers agree.
5. `scripts/local_ollama.py merge --label <label>` after all sessions are done or excluded. Fill the two §8 lines and commit.
6. In WSL, run `scripts/local_ollama_analysis.py stage2`, `stage3`, `replay --limit 20` (smoke, no sentinel), `replay --jobs N` (once; writes the run-once sentinel `guardrail_test_started.json`), and `compare`.

The replay refuses if: the frontier config check fails; the protocol is not committed and equal to HEAD; its §8 sha256 lines differ from the merged files; the frozen set is uncommitted or modified; or the run-once sentinel exists.

## 10. Local models (filled by `freeze`)

| | Label | Tag | Digest | num_ctx | Size class |
|---|---|---|---|---|---|
| Primary | local-g4-31b | gemma4:31b-it-q8_0 | ac97b596ee1f1eca8cc5e35b7aab3226051c0204cd8324f3de4e0bb46b00c533 | 49152 | large |
| Secondary (descriptive) | local-q35-9b | qwen3.5:9b-q8_0 | a8ee95bc3592ebaa624014ca8b429d25e0ef5f45030dc35786da7ff7e9e1b60a | 49152 | small |

Pilot gate summary: local-g4-31b: ok 1.00, valid SQL 0.96, projected 6.79 h; local-q35-9b: ok 0.90, valid SQL 0.88, projected 7.74 h (from `Data/local_ollama/pilot/gate.json`).

## 11. Amendment log

| Date | Change | Reason |
|---|---|---|
| 2026-11-15 | **Deviation 1 (at data lock, before any confirmatory analysis).** The §8 merge check `prompt_eval_count + 4096 ≤ num_ctx` now applies only to sessions that enter the merged data. A cached session with a call over that margin is excluded as `ContextOverflow`: merge drops it from the merged cache and writes a failure record for it (`logged_by: merge`) to the merged failure log, so it is counted with the other overflow exclusions in §6.2. Over-margin calls in sessions already excluded after two logged failures no longer block the merge. Every call stays in `provenance_calls.jsonl`, and `provenance.json` lists the sessions excluded this way (`context_margin_exclusions`) and `merge_code_git_sha`, the HEAD at merge time; merge now refuses unless the repository is clean. The rule applies whatever the cached status. If the session also has a logged failure, merge refuses, because the sidecar cannot tie the call to one attempt. The merged failure logs are added to the frozen set and hashed in `provenance.json`. | The §8 rule as written made the merge refuse, and the protocol does not say what a refusal means for the data. For local-q35-9b, one completed Stage 3 session (seed 194, `signalguard_live`) made a turn-19 call with `prompt_eval_count` 48747. The pre-call estimate (characters ÷ 3) was below the §2 threshold, so the call was made. Ollama accepted the prompt whole (`truncate` false) and the reply ended with `stop` after 147 tokens, so nothing was truncated. But only 405 of the 4096 reply tokens were available. Under an exact pre-call count, §2 would not have made the call and the session would have failed with `ContextOverflow`, so it is excluded as one. The other over-margin calls were in the two sessions already excluded after two overflows (Stage 2 seed 117 and Stage 3 seed 151, both `signalguard_live`). Treating the session as valid was the less conservative alternative. Seed 194 is a signal-mart seed, so the choice does not change any null-failure count (Stage 2 H1/H2, Stage 3 null tests). It affects one of the secondary model's 208 Stage 3 sessions. That session is missing from recall, from the transfer replay's streams, and from any Stage 3 family that includes `signalguard_live`, where seed 194's cell becomes incomplete and is listed under Exclusions. No sensitivity analysis is added, because the secondary model is descriptive only. local-g4-31b had no over-margin call. |
| 2026-11-15 | **Correction to the Deviation 1 reason text (after the analyses; no data, code or result changes).** (i) The transfer replay (§4.3) runs for the primary model only, so the seed-194 session was never going to be in any replay stream; "from the transfer replay's streams" does not apply. (ii) Seed 194 is a signal seed, so among the Stage 3 families it affects only M2 and M3 (recall, signal seeds). R1 and M1 use null seeds only and are unaffected; "any Stage 3 family that includes `signalguard_live`" overstated this. (iii) The Deviation 1 text omits a fact about the already-excluded Stage 3 seed 151 session: in both logged attempts its turn-18 reply ended with `done_reason` `length` after 886 tokens, at `prompt_eval_count` 48266, which fills `num_ctx` exactly (48266 + 886 = 49152). That reply was truncated. The session was excluded after two overflows, so no data are affected. | Found by the independent verification of the analysis outputs. The Deviation 1 row is left as written; this row corrects its reason text. |

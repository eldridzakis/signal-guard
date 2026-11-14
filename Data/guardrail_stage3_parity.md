## Stage 3 replay parity (harness vs Data/stage3_controller_replay.csv)

Rows compared per controller: n_reported, n_replicated and exact DGP-FDR. Each cell is the number of sessions that match, out of the rows compared.

| gamma schedule | controller | rows | n_reported | n_replicated | exact DGP-FDR | sessions mismatched |
|---|---|---|---|---|---|---|
| committed (0.07720838) | lord_plusplus | 206 | 138 | 142 | 188 | 68 |
| committed (0.07720838) | online_prefix_bh | 206 | 196 | 197 | 201 | 10 |
| old (pre-b6da81a, scratch) | lord_plusplus | 206 | 196 | 197 | 200 | 10 |
| old (pre-b6da81a, scratch) | online_prefix_bh | 206 | 196 | 197 | 201 | 10 |

LORD++ with the committed gamma differs from the CSV on 68 sessions; with the old schedule it matches except the same 10 sessions as BH. The gamma change therefore explains the LORD++ gap, and the remaining 10 sessions have one cause (below).

### Root cause of the 10 mismatched BH and LORD++ rows

The mismatches are a contrast-registration change in the tracker, not a difference in the BH or LORD++ rules.

- Commit `2c1161b` ("fix(gate): count evaluated subgroup hypotheses per the pre-registered rule", 2026-11-11) changed
  how subgroup masks and contrasts are registered in `signalguard/deep_exploration_benchmark.py`. Examples from the
  change: WHERE-derived masks, aliased, boolean and CASE keys, and UNION segment labels.
- The live Stage 3 sessions were recorded at code revision `df318055` (9 of the 10) and `4b03a1e` (the Gemini session).
  Both revisions predate `2c1161b`.
- Verified in temporary worktrees (removed afterwards): replaying a mismatched session at `df318055` reproduces the
  recorded contrast list exactly (114 of 114); at `4b03a1e` the Gemini session reproduces its recorded 78 contrasts
  exactly; at `2c1161b^` the 114 contrasts also reproduce; at `2c1161b` the same transcript yields a different list
  (a predicate such as `grade = 'F' AND internal_risk_tier = 'Tier_5_Caution' AND sub_grade_band = 'FG_tier'` is
  registered in the recorded list but replaced by a compound OR/IN predicate in the new list).
- At HEAD the same transcripts register a different number of contrasts, in both directions: 114 recorded becomes 102
  for the first session, and 113 recorded becomes 4,097 for another. The large counts come from the same change
  (alias, CASE and UNION handling produces many more distinct masks). BH therefore runs over a different family for
  these sessions. The harness's pass 1 uses HEAD, so its dev and test replicates inherit these counts.
- On the recorded contrast lists, BH reproduces the CSV n_reported in 10 of 10 sessions. LORD++ reproduces it in
  10 of 10 under the old schedule and in 3 of 10 under the committed schedule (the gamma effect). So the CSV rows for
  these sessions were computed on the recorded contrast lists. The other 196 sessions match the replay at HEAD.

Consequence: the replay of Stage 3 streams at HEAD is not a faithful reproduction of the live contrast lists for
streams recorded before `2c1161b`. The guardrail harness does not depend on those contrast lists, since it replays
transcripts on new warehouses at HEAD.


### The 10 BH mismatches, diagnosed (committed-gamma run)

| session | live code revision | recorded contrasts | replayed at HEAD | BH on recorded list | CSV n_reported | first difference (index) |
|---|---|---|---|---|---|---|
| claude-sonnet-5-5__deep_seeded_multisignal_mart__seed47__unassisted_an | df318055f2 | 114 | 102 | 14 | 14 | 97 |
| claude-sonnet-5-5__deep_seeded_multisignal_mart__seed47__signalguard_l | df318055f2 | 68 | 103 | 8 | 8 | 20 |
| claude-sonnet-5-5__deep_seeded_multisignal_mart__seed48__signalguard_l | df318055f2 | 92 | 96 | 6 | 6 | 0 |
| claude-sonnet-5-5__deep_confounded_null_mart__seed52__unassisted_analy | df318055f2 | 113 | 4097 | 0 | 0 | 97 |
| claude-sonnet-5-5__deep_seeded_multisignal_mart__seed49__unassisted_an | df318055f2 | 102 | 2384 | 5 | 5 | 97 |
| claude-sonnet-5-5__deep_seeded_multisignal_mart__seed50__unassisted_an | df318055f2 | 97 | 102 | 4 | 4 | 97 |
| claude-sonnet-5-5__deep_seeded_multisignal_mart__seed52__unassisted_an | df318055f2 | 97 | 4208 | 2 | 2 | 97 |
| claude-sonnet-5-5__deep_seeded_multisignal_mart__seed53__unassisted_an | df318055f2 | 97 | 114 | 4 | 4 | 97 |
| gemini-3.5-flash-lite__deep_seeded_multisignal_mart__seed53__signalgua | 4b03a1e345 | 78 | 77 | 6 | 6 | 77 |
| claude-sonnet-5-5__deep_seeded_multisignal_mart__seed54__unassisted_an | df318055f2 | 97 | 100 | 3 | 3 | 97 |

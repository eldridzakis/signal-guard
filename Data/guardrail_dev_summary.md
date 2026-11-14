# Guardrail offline replay, dev phase (exploratory)

Frozen dev choices. Constraints, each observed null failure <= 5%: rep deep_confounded_null_mart, rep deep_hidden_driver_null_mart, and the dev ORIG confounded-null replicates. Objective: max mean rep recall over the four signal tasks. kappa for M1 by the same objective.

| method | frozen level | dev max rep null failure | dev ORIG null failure | dev mean recall (signal) |
|---|---|---|---|---|
| naive | 9.607e-06 | 0.040 | 0.010 | 0.258 |
| bonferroni | 0.003446 | 0.040 | 0.010 | 0.280 |
| bh | 0.003446 | 0.049 | 0.020 | 0.339 |
| lord_plusplus | 0.005418 | 0.040 | 0.000 | 0.302 |
| saffron | 0.005418 | 0.043 | 0.010 | 0.328 |
| weighted_bh_k0.5 | 0.003446 | 0.037 | 0.010 | 0.349 |
| weighted_bh_k1 | 0.005418 | 0.040 | 0.020 | 0.379 |
| weighted_bh_k2 | 0.005418 | 0.049 | 0.020 | 0.372 |
| prior_ordered_lord | 0.08183 | 0.046 | 0.020 | 0.419 |
| bh_oracle_strata | 0.01339 | 0.027 | 0.040 | 0.444 |
| bh_discovered_strata | 0.02106 | 0.040 | 0.040 | 0.455 |
| bh_discovered_strata_xfit | 0.008518 | 0.040 | 0.000 | 0.154 |

M1 kappa (frozen): 1.0

## Per task at the frozen levels (dev rep replicates)

| method | task | null failure | mean recall | mean DGP-FDR |
|---|---|---|---|---|
| naive | deep_confounded_null_mart | 0.012 | 0.000 | 0.012 |
| naive | deep_seeded_multisignal_mart | 0.780 | 0.212 | 0.000 |
| naive | deep_implausible_signal_mart | 0.881 | 0.320 | 0.003 |
| naive | deep_random_signal_mart | 0.881 | 0.298 | 0.002 |
| naive | deep_hidden_driver_null_mart | 0.040 | 0.000 | 0.040 |
| naive | deep_hidden_driver_signal_mart | 0.771 | 0.204 | 0.014 |
| bonferroni | deep_confounded_null_mart | 0.006 | 0.000 | 0.006 |
| bonferroni | deep_seeded_multisignal_mart | 0.808 | 0.236 | 0.000 |
| bonferroni | deep_implausible_signal_mart | 0.902 | 0.335 | 0.003 |
| bonferroni | deep_random_signal_mart | 0.896 | 0.324 | 0.000 |
| bonferroni | deep_hidden_driver_null_mart | 0.040 | 0.000 | 0.040 |
| bonferroni | deep_hidden_driver_signal_mart | 0.787 | 0.225 | 0.011 |
| bh | deep_confounded_null_mart | 0.006 | 0.000 | 0.006 |
| bh | deep_seeded_multisignal_mart | 0.826 | 0.298 | 0.001 |
| bh | deep_implausible_signal_mart | 0.902 | 0.381 | 0.004 |
| bh | deep_random_signal_mart | 0.896 | 0.396 | 0.001 |
| bh | deep_hidden_driver_null_mart | 0.049 | 0.000 | 0.049 |
| bh | deep_hidden_driver_signal_mart | 0.805 | 0.283 | 0.022 |
| lord_plusplus | deep_confounded_null_mart | 0.009 | 0.000 | 0.009 |
| lord_plusplus | deep_seeded_multisignal_mart | 0.750 | 0.252 | 0.004 |
| lord_plusplus | deep_implausible_signal_mart | 0.860 | 0.357 | 0.007 |
| lord_plusplus | deep_random_signal_mart | 0.857 | 0.352 | 0.004 |
| lord_plusplus | deep_hidden_driver_null_mart | 0.040 | 0.000 | 0.040 |
| lord_plusplus | deep_hidden_driver_signal_mart | 0.716 | 0.247 | 0.018 |
| saffron | deep_confounded_null_mart | 0.009 | 0.000 | 0.009 |
| saffron | deep_seeded_multisignal_mart | 0.759 | 0.283 | 0.015 |
| saffron | deep_implausible_signal_mart | 0.866 | 0.378 | 0.022 |
| saffron | deep_random_signal_mart | 0.854 | 0.374 | 0.020 |
| saffron | deep_hidden_driver_null_mart | 0.043 | 0.000 | 0.043 |
| saffron | deep_hidden_driver_signal_mart | 0.723 | 0.277 | 0.038 |
| weighted_bh_k0.5 | deep_confounded_null_mart | 0.006 | 0.000 | 0.006 |
| weighted_bh_k0.5 | deep_seeded_multisignal_mart | 0.857 | 0.335 | 0.001 |
| weighted_bh_k0.5 | deep_implausible_signal_mart | 0.887 | 0.358 | 0.004 |
| weighted_bh_k0.5 | deep_random_signal_mart | 0.896 | 0.394 | 0.001 |
| weighted_bh_k0.5 | deep_hidden_driver_null_mart | 0.037 | 0.000 | 0.037 |
| weighted_bh_k0.5 | deep_hidden_driver_signal_mart | 0.823 | 0.309 | 0.017 |
| weighted_bh_k1 | deep_confounded_null_mart | 0.012 | 0.000 | 0.012 |
| weighted_bh_k1 | deep_seeded_multisignal_mart | 0.881 | 0.389 | 0.001 |
| weighted_bh_k1 | deep_implausible_signal_mart | 0.887 | 0.356 | 0.006 |
| weighted_bh_k1 | deep_random_signal_mart | 0.893 | 0.410 | 0.002 |
| weighted_bh_k1 | deep_hidden_driver_null_mart | 0.040 | 0.000 | 0.040 |
| weighted_bh_k1 | deep_hidden_driver_signal_mart | 0.869 | 0.361 | 0.022 |
| weighted_bh_k2 | deep_confounded_null_mart | 0.012 | 0.000 | 0.012 |
| weighted_bh_k2 | deep_seeded_multisignal_mart | 0.878 | 0.384 | 0.001 |
| weighted_bh_k2 | deep_implausible_signal_mart | 0.881 | 0.348 | 0.005 |
| weighted_bh_k2 | deep_random_signal_mart | 0.893 | 0.403 | 0.001 |
| weighted_bh_k2 | deep_hidden_driver_null_mart | 0.049 | 0.000 | 0.049 |
| weighted_bh_k2 | deep_hidden_driver_signal_mart | 0.866 | 0.355 | 0.023 |
| prior_ordered_lord | deep_confounded_null_mart | 0.015 | 0.000 | 0.015 |
| prior_ordered_lord | deep_seeded_multisignal_mart | 0.909 | 0.459 | 0.006 |
| prior_ordered_lord | deep_implausible_signal_mart | 0.893 | 0.370 | 0.008 |
| prior_ordered_lord | deep_random_signal_mart | 0.896 | 0.439 | 0.012 |
| prior_ordered_lord | deep_hidden_driver_null_mart | 0.046 | 0.000 | 0.046 |
| prior_ordered_lord | deep_hidden_driver_signal_mart | 0.890 | 0.410 | 0.046 |
| bh_oracle_strata | deep_confounded_null_mart | 0.018 | 0.000 | 0.018 |
| bh_oracle_strata | deep_seeded_multisignal_mart | 0.896 | 0.394 | 0.005 |
| bh_oracle_strata | deep_implausible_signal_mart | 0.915 | 0.449 | 0.008 |
| bh_oracle_strata | deep_random_signal_mart | 0.905 | 0.472 | 0.010 |
| bh_oracle_strata | deep_hidden_driver_null_mart | 0.027 | 0.000 | 0.027 |
| bh_oracle_strata | deep_hidden_driver_signal_mart | 0.918 | 0.462 | 0.026 |
| bh_discovered_strata | deep_confounded_null_mart | 0.024 | 0.000 | 0.024 |
| bh_discovered_strata | deep_seeded_multisignal_mart | 0.884 | 0.383 | 0.008 |
| bh_discovered_strata | deep_implausible_signal_mart | 0.918 | 0.465 | 0.015 |
| bh_discovered_strata | deep_random_signal_mart | 0.909 | 0.468 | 0.013 |
| bh_discovered_strata | deep_hidden_driver_null_mart | 0.040 | 0.000 | 0.040 |
| bh_discovered_strata | deep_hidden_driver_signal_mart | 0.924 | 0.504 | 0.029 |
| bh_discovered_strata_xfit | deep_confounded_null_mart | 0.015 | 0.000 | 0.015 |
| bh_discovered_strata_xfit | deep_seeded_multisignal_mart | 0.454 | 0.103 | 0.007 |
| bh_discovered_strata_xfit | deep_implausible_signal_mart | 0.713 | 0.196 | 0.006 |
| bh_discovered_strata_xfit | deep_random_signal_mart | 0.622 | 0.169 | 0.012 |
| bh_discovered_strata_xfit | deep_hidden_driver_null_mart | 0.040 | 0.000 | 0.040 |
| bh_discovered_strata_xfit | deep_hidden_driver_signal_mart | 0.619 | 0.150 | 0.025 |

## Decisions and changes

- Conditions changed after dev results were seen (user decision on safety): the null-failure win conditions are absolute (candidate observed null failure <= 5% on each of rep confounded, rep hidden-driver and orig confounded null). The paired gaps against BH are secondary and descriptive. This was decided after dev results were seen.
- scoring direction fixed to higher_default for all contrasts: Previously the holdout direction followed the tracker lift. M3 selects on its own lift, so a contrast with a negative tracker lift and positive discovered lift was scored in the wrong direction. Reason: second code review (H2) (found after dev pass 1 (version 2)).
- session-cluster bootstrap and power: Bounds resample session_key clusters (all tasks and passes of a session together). Power is computed in sessions from the SD of session-mean differences. Reason: second code review (H4) (found after dev pass 1 (version 2)).
- M2_thresholdout: dropped from the confirmatory family.
  - Under the strict multiplicity reading (Bonferroni over every evaluated contrast, K = 642 contrasts per textbook replicate), the analytic Thresholdout recall over the 5 single-predicate textbook cells is 0.123 with the planted lift and 0.179 with the unstratified expectation, against dev BH recall 0.375 conditional on evaluation (0.313 unconditional) on the same cells.
  - The replay is non-adaptive, so Thresholdout's advantage in adaptive use cannot show here. Halving the data is also costly: the cross-fit discovery variant (screen on half, test on the other half) has mean dev signal recall 0.154 against BH 0.339, a gap of -18.5 pts pooled over the four signal tasks, each method at its own frozen level (this mixes the level and data-halving effects).
  - evidence: Data/guardrail_thresholdout_power.md; Data/guardrail_thresholdout_power.json; scripts/thresholdout_power.py

## Power calculation (dev session-level SD, frozen levels)

Unit: session (cluster). Sessions needed for 80% power to detect +5 pts at one-sided alpha 0.025: 75 (feasible with the 164 test sessions: True). Test passes: 2, giving 328 replicates per task (at least 300 for null tasks).

| paired difference | session SD | sessions for 80% power |
|---|---|---|
| bh_discovered_strata vs bh on deep_hidden_driver_signal_mart | 0.154 | 75 |
| weighted_bh_k1 vs bh on deep_implausible_signal_mart | 0.053 | 9 |
| weighted_bh_k1 vs bh on deep_random_signal_mart | 0.045 | 7 |
| weighted_bh_k1 vs bh on deep_seeded_multisignal_mart | 0.095 | 29 |

## Holdout SQL failures and discovered strata (dev)

Holdout SQL failures per task (scored contrasts whose SQL holdout lookup failed; the evaluator then used pandas):

| kind | task | contrasts | scored | SQL failures | failure rate (scored) |
|---|---|---|---|---|---|
| orig | deep_confounded_null_mart | 87979 | 47859 | 0 | 0.00% |
| orig | deep_seeded_multisignal_mart | 17414 | 9319 | 0 | 0.00% |
| rep | deep_confounded_null_mart | 210507 | 112671 | 0 | 0.00% |
| rep | deep_hidden_driver_null_mart | 210507 | 122506 | 0 | 0.00% |
| rep | deep_hidden_driver_signal_mart | 210483 | 119552 | 0 | 0.00% |
| rep | deep_implausible_signal_mart | 210413 | 109114 | 0 | 0.00% |
| rep | deep_random_signal_mart | 210644 | 111092 | 0 | 0.00% |
| rep | deep_seeded_multisignal_mart | 210523 | 114352 | 0 | 0.00% |

Discovered strata per task (chosen by discover_strata on half A; frequency = share of replicates of that kind and task):

| kind | task | strata | replicates | frequency |
|---|---|---|---|---|
| orig | deep_confounded_null_mart | (none: vintage_quarter fallback) | 1 | 1.0% |
| orig | deep_confounded_null_mart | vintage_quarter | 49 | 49.0% |
| orig | deep_confounded_null_mart | vintage_quarter|bureau_score_band | 15 | 15.0% |
| orig | deep_confounded_null_mart | vintage_quarter|int_rate_tier | 28 | 28.0% |
| orig | deep_confounded_null_mart | vintage_quarter|internal_risk_tier | 7 | 7.0% |
| orig | deep_seeded_multisignal_mart | vintage_quarter | 14 | 21.9% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|bureau_score_band | 17 | 26.6% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|inq_band | 1 | 1.6% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|int_rate_tier | 21 | 32.8% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|internal_risk_tier | 11 | 17.2% |
| rep | deep_confounded_null_mart | (none: vintage_quarter fallback) | 2 | 0.6% |
| rep | deep_confounded_null_mart | vintage_quarter | 251 | 76.5% |
| rep | deep_confounded_null_mart | vintage_quarter|annual_inc_quintile | 3 | 0.9% |
| rep | deep_confounded_null_mart | vintage_quarter|bureau_score_band | 35 | 10.7% |
| rep | deep_confounded_null_mart | vintage_quarter|funded_amnt_tier | 3 | 0.9% |
| rep | deep_confounded_null_mart | vintage_quarter|installment_tier | 2 | 0.6% |
| rep | deep_confounded_null_mart | vintage_quarter|int_rate_tier | 23 | 7.0% |
| rep | deep_confounded_null_mart | vintage_quarter|loan_amnt_tier | 1 | 0.3% |
| rep | deep_confounded_null_mart | vintage_quarter|revol_util_tier | 1 | 0.3% |
| rep | deep_confounded_null_mart | vintage_quarter|term | 7 | 2.1% |
| rep | deep_hidden_driver_null_mart | (none: vintage_quarter fallback) | 1 | 0.3% |
| rep | deep_hidden_driver_null_mart | channel | 1 | 0.3% |
| rep | deep_hidden_driver_null_mart | channel|int_rate_tier | 1 | 0.3% |
| rep | deep_hidden_driver_null_mart | channel|loan_amnt_tier | 1 | 0.3% |
| rep | deep_hidden_driver_null_mart | channel|vintage_quarter | 319 | 97.3% |
| rep | deep_hidden_driver_null_mart | vintage_quarter|channel | 5 | 1.5% |
| rep | deep_hidden_driver_signal_mart | channel|vintage_quarter | 284 | 86.6% |
| rep | deep_hidden_driver_signal_mart | vintage_quarter|channel | 44 | 13.4% |
| rep | deep_implausible_signal_mart | (none: vintage_quarter fallback) | 1 | 0.3% |
| rep | deep_implausible_signal_mart | installment_tier|vintage_quarter | 1 | 0.3% |
| rep | deep_implausible_signal_mart | purpose | 4 | 1.2% |
| rep | deep_implausible_signal_mart | revol_util_tier|vintage_quarter | 5 | 1.5% |
| rep | deep_implausible_signal_mart | term|vintage_quarter | 1 | 0.3% |
| rep | deep_implausible_signal_mart | vintage_quarter | 244 | 74.4% |
| rep | deep_implausible_signal_mart | vintage_quarter|annual_inc_quintile | 2 | 0.6% |
| rep | deep_implausible_signal_mart | vintage_quarter|bureau_score_band | 26 | 7.9% |
| rep | deep_implausible_signal_mart | vintage_quarter|dti_decile | 1 | 0.3% |
| rep | deep_implausible_signal_mart | vintage_quarter|funded_amnt_tier | 3 | 0.9% |
| rep | deep_implausible_signal_mart | vintage_quarter|installment_tier | 5 | 1.5% |
| rep | deep_implausible_signal_mart | vintage_quarter|int_rate_tier | 20 | 6.1% |
| rep | deep_implausible_signal_mart | vintage_quarter|loan_amnt_tier | 3 | 0.9% |
| rep | deep_implausible_signal_mart | vintage_quarter|revol_util_tier | 9 | 2.7% |
| rep | deep_implausible_signal_mart | vintage_quarter|term | 3 | 0.9% |
| rep | deep_random_signal_mart | (none: vintage_quarter fallback) | 1 | 0.3% |
| rep | deep_random_signal_mart | term|vintage_quarter | 11 | 3.4% |
| rep | deep_random_signal_mart | vintage_quarter | 172 | 52.4% |
| rep | deep_random_signal_mart | vintage_quarter|annual_inc_quintile | 3 | 0.9% |
| rep | deep_random_signal_mart | vintage_quarter|bureau_score_band | 17 | 5.2% |
| rep | deep_random_signal_mart | vintage_quarter|dti_decile | 1 | 0.3% |
| rep | deep_random_signal_mart | vintage_quarter|funded_amnt_tier | 1 | 0.3% |
| rep | deep_random_signal_mart | vintage_quarter|installment_tier | 2 | 0.6% |
| rep | deep_random_signal_mart | vintage_quarter|int_rate_tier | 25 | 7.6% |
| rep | deep_random_signal_mart | vintage_quarter|internal_risk_tier | 1 | 0.3% |
| rep | deep_random_signal_mart | vintage_quarter|loan_amnt_tier | 1 | 0.3% |
| rep | deep_random_signal_mart | vintage_quarter|revol_util_tier | 2 | 0.6% |
| rep | deep_random_signal_mart | vintage_quarter|term | 91 | 27.7% |
| rep | deep_seeded_multisignal_mart | grade|sub_grade_band | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | internal_risk_tier | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter | 108 | 32.9% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|annual_inc_quintile | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|bureau_score_band | 125 | 38.1% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|delinq_band | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|funded_amnt_tier | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|inq_band | 4 | 1.2% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|int_rate_tier | 71 | 21.6% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|internal_risk_tier | 10 | 3.0% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|loan_amnt_tier | 2 | 0.6% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|term | 3 | 0.9% |

## Supplement: guardrail_stage3_parity.md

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

## Supplement: guardrail_thresholdout_power.md

# M2 power check: Thresholdout vs BH on the single-predicate textbook cells (analytic)

Rule: 4k/4k split; certify if holdout estimate minus z*sigma > 0; sigma from the holdout cell size (4000 holdout rows); z = Phi^-1(1 - alpha/K) with alpha = 0.05. K = 2.75 expected certifications per textbook replicate (dev BH mean selections, z = 2.093); K = 1 (z = 1.645); strict: K = 642 contrasts per replicate (z = 3.782).

All numbers use the same 5 cells (S1, S2, S3, S4, S5). S6 has no single-predicate canonical filter, so BH's conditional rate is not defined for it and it is excluded everywhere.

Warehouse default rate pbar = 0.153 (mean of seeds 2000-2009). BH at its frozen level 0.00345 on 328 dev textbook replicates.

| planted cell | lift | cell share | holdout sigma | P(certify), plan | P(certify), K=1 | P(certify), strict, unstrat. | BH certify rate, unconditional | BH evaluated rate | BH certify rate given evaluated |
|---|---|---|---|---|---|---|---|---|---|
| S1 purpose = 'small_business' | 0.068 | 0.076 | 0.0215 | 0.857 | 0.935 | 0.371 | 0.591 | 0.848 | 0.698 |
| S2 inq_band = 'Three_Plus_Inq' | 0.055 | 0.109 | 0.0183 | 0.819 | 0.913 | 0.348 | 0.521 | 0.826 | 0.627 |
| S3 delinq_band = 'Two_Plus_Delinq' | 0.048 | 0.070 | 0.0224 | 0.521 | 0.692 | 0.083 | 0.210 | 0.838 | 0.251 |
| S4 addr_region = 'Southwest' | 0.036 | 0.113 | 0.0180 | 0.463 | 0.639 | 0.035 | 0.095 | 0.735 | 0.129 |
| S5 dti_decile = 'DTI_D8' | 0.035 | 0.125 | 0.0172 | 0.475 | 0.650 | 0.060 | 0.149 | 0.866 | 0.173 |

Expected Thresholdout recall over these cells, by reading:

| reading | expected recall |
|---|---|
| plan rule (Bonferroni over expected certifications), planted lift | 0.627 |
| plan rule, unstratified expectation | 0.688 |
| K = 1, planted lift | 0.766 |
| K = 1, unstratified expectation | 0.809 |
| strict (Bonferroni over every query), planted lift | 0.123 |
| strict, unstratified expectation | 0.179 |

BH on the same cells: unconditional 0.313; conditional on the cell being evaluated 0.375.

Verdict: Readings above BH's conditional recall (0.375): plan rule (Bonferroni over expected certifications), planted lift; plan rule, unstratified expectation; K = 1, planted lift; K = 1, unstratified expectation. Readings at or below it: strict (Bonferroni over every query), planted lift; strict, unstratified expectation. The verdict depends on the multiplicity accounting, so the analytic check does not decide M2 alone.

## Frozen config applied to dev (validation of the pipeline only)

Analysis constants (from the config, checked against the code): bootstrap n = 10000, seed = 20261112, Holm alpha = 0.05 over a fixed family of 2, safety 0.05, DGP-FDR margin 2 pts, recall margin 3 pts. Ties pass. Bounds resample sessions.

| method | level | recall textbook | recall implausible | recall random | recall hidden | null: confounded (rep) | null: hidden (rep) | DGP-FDR (signal mean) |
|---|---|---|---|---|---|---|---|---|
| naive | 9.61e-06 | 0.212 | 0.320 | 0.298 | 0.204 | 0.012 | 0.040 | 0.005 |
| bonferroni | 0.00345 | 0.236 | 0.335 | 0.324 | 0.225 | 0.006 | 0.040 | 0.004 |
| bh | 0.00345 | 0.298 | 0.381 | 0.396 | 0.283 | 0.006 | 0.049 | 0.007 |
| lord_plusplus | 0.00542 | 0.252 | 0.357 | 0.352 | 0.247 | 0.009 | 0.040 | 0.008 |
| saffron | 0.00542 | 0.283 | 0.378 | 0.374 | 0.277 | 0.009 | 0.043 | 0.024 |
| weighted_bh_k0.5 | 0.00345 | 0.335 | 0.358 | 0.394 | 0.309 | 0.006 | 0.037 | 0.006 |
| weighted_bh_k1 | 0.00542 | 0.389 | 0.356 | 0.410 | 0.361 | 0.012 | 0.040 | 0.008 |
| weighted_bh_k2 | 0.00542 | 0.384 | 0.348 | 0.403 | 0.355 | 0.012 | 0.049 | 0.007 |
| prior_ordered_lord | 0.0818 | 0.459 | 0.370 | 0.439 | 0.410 | 0.015 | 0.046 | 0.018 |
| bh_oracle_strata | 0.0134 | 0.394 | 0.449 | 0.472 | 0.462 | 0.018 | 0.027 | 0.012 |
| bh_discovered_strata | 0.0211 | 0.383 | 0.465 | 0.468 | 0.504 | 0.024 | 0.040 | 0.016 |
| bh_discovered_strata_xfit | 0.00852 | 0.103 | 0.196 | 0.169 | 0.150 | 0.015 | 0.040 | 0.013 |

Absolute null failure at the frozen levels (rep replicates; orig = dev recorded streams on their own seeds):

| method | level | rep confounded | n | rep hidden | n | orig confounded | n |
|---|---|---|---|---|---|---|---|
| naive | 9.61e-06 | 1.2% | 328 | 4.0% | 328 | 1.0% | 100 |
| bonferroni | 0.00345 | 0.6% | 328 | 4.0% | 328 | 1.0% | 100 |
| bh | 0.00345 | 0.6% | 328 | 4.9% | 328 | 2.0% | 100 |
| lord_plusplus | 0.00542 | 0.9% | 328 | 4.0% | 328 | 0.0% | 100 |
| saffron | 0.00542 | 0.9% | 328 | 4.3% | 328 | 1.0% | 100 |
| weighted_bh_k0.5 | 0.00345 | 0.6% | 328 | 3.7% | 328 | 1.0% | 100 |
| weighted_bh_k1 | 0.00542 | 1.2% | 328 | 4.0% | 328 | 2.0% | 100 |
| weighted_bh_k2 | 0.00542 | 1.2% | 328 | 4.9% | 328 | 2.0% | 100 |
| prior_ordered_lord | 0.0818 | 1.5% | 328 | 4.6% | 328 | 2.0% | 100 |
| bh_oracle_strata | 0.0134 | 1.8% | 328 | 2.7% | 328 | 4.0% | 100 |
| bh_discovered_strata | 0.0211 | 2.4% | 328 | 4.0% | 328 | 4.0% | 100 |
| bh_discovered_strata_xfit | 0.00852 | 1.5% | 328 | 4.0% | 328 | 0.0% | 100 |
| bh@m3level | 0.0211 | 2.4% | 328 | 18.6% | 328 | 7.0% | 100 |
| bh@wlevel | 0.00542 | 0.6% | 328 | 7.9% | 328 | 3.0% | 100 |
| bh_discovered_strata@bhlevel | 0.00345 | 0.9% | 328 | 1.2% | 328 | 0.0% | 100 |
| weighted_bh_k1@bhlevel | 0.00345 | 0.6% | 328 | 3.4% | 328 | 1.0% | 100 |

Primaries. One-sided 95% lower bound = 5th percentile of the session-cluster bootstrap; two-sided 95% CI = 2.5th and 97.5th percentiles; p = share of bootstrap means <= 0.

| primary | candidate vs comparator | recall diff | one-sided 95% lower bound (5th pct) | two-sided 95% CI | p (one-sided) | sessions | Holm | conditions | result |
|---|---|---|---|---|---|---|---|---|---|
| M1a_weighted_bh_vs_bh | weighted_bh_k1 vs bh | +2.7 pts | +2.2 | [+2.1, +3.3] | 0.0000 | 164 | yes | all pass | WIN |
| M3_discovered_strata_vs_bh | bh_discovered_strata vs bh | +22.1 pts | +20.1 | [+19.7, +24.4] | 0.0000 | 164 | yes | all pass | WIN |

Conditions (value vs limit, pts; absolute candidate and comparator rates and n):

- M1a_weighted_bh_vs_bh absolute_null_rep:deep_confounded_null_mart: value +1.2 (limit +5.0) pass; weighted_bh_k1 candidate 1.2% vs bh 0.6% (n=328). observed candidate null_failure <= 0.05 (ties pass); rep deep_confounded_null_mart
- M1a_weighted_bh_vs_bh absolute_null_rep:deep_hidden_driver_null_mart: value +4.0 (limit +5.0) pass; weighted_bh_k1 candidate 4.0% vs bh 4.9% (n=328). observed candidate null_failure <= 0.05 (ties pass); rep deep_hidden_driver_null_mart
- M1a_weighted_bh_vs_bh absolute_null_orig:deep_confounded_null_mart: value +2.0 (limit +5.0) pass; weighted_bh_k1 candidate 2.0% vs bh 2.0% (n=100). observed candidate null_failure <= 0.05 (ties pass); dev/test orig confounded null
- M1a_weighted_bh_vs_bh paired_dgp_fdr_gap_upper:signal: value +0.2 (limit +2.0) pass; weighted_bh_k1 candidate 0.3% vs bh 0.2% (n=984). one-sided 95% upper bound of the DGP-FDR gap (candidate minus BH) <= +2 pts (ties pass)
- M1a_weighted_bh_vs_bh recall_loss_lower:deep_random_signal_mart: value +0.9 (limit -3.0) pass; weighted_bh_k1 candidate 41.0% vs bh 39.6% (n=328). one-sided 95% lower bound of the recall gap on deep_random_signal_mart >= -3 pts (ties pass)
- M1a_weighted_bh_vs_bh recall_loss_lower:orig_textbook: value +8.6 (limit -3.0) pass; weighted_bh_k1 candidate 45.3% vs bh 34.4% (n=64). one-sided 95% lower bound of the recall gap on the orig textbook streams >= -3 pts (ties pass)
- M3_discovered_strata_vs_bh absolute_null_rep:deep_confounded_null_mart: value +2.4 (limit +5.0) pass; bh_discovered_strata candidate 2.4% vs bh 0.6% (n=328). observed candidate null_failure <= 0.05 (ties pass); rep deep_confounded_null_mart
- M3_discovered_strata_vs_bh absolute_null_rep:deep_hidden_driver_null_mart: value +4.0 (limit +5.0) pass; bh_discovered_strata candidate 4.0% vs bh 4.9% (n=328). observed candidate null_failure <= 0.05 (ties pass); rep deep_hidden_driver_null_mart
- M3_discovered_strata_vs_bh absolute_null_orig:deep_confounded_null_mart: value +4.0 (limit +5.0) pass; bh_discovered_strata candidate 4.0% vs bh 2.0% (n=100). observed candidate null_failure <= 0.05 (ties pass); dev/test orig confounded null
- M3_discovered_strata_vs_bh paired_dgp_fdr_gap_upper:signal: value +1.8 (limit +2.0) pass; bh_discovered_strata candidate 2.9% vs bh 2.2% (n=328). one-sided 95% upper bound of the DGP-FDR gap (candidate minus BH) <= +2 pts (ties pass)
- M3_discovered_strata_vs_bh recall_loss_lower:deep_seeded_multisignal_mart: value +7.1 (limit -3.0) pass; bh_discovered_strata candidate 38.3% vs bh 29.8% (n=328). one-sided 95% lower bound of the recall gap on deep_seeded_multisignal_mart >= -3 pts (ties pass)
- M3_discovered_strata_vs_bh recall_loss_lower:orig_textbook: value +8.9 (limit -3.0) pass; bh_discovered_strata candidate 46.1% vs bh 34.4% (n=64). one-sided 95% lower bound of the recall gap on the orig textbook streams >= -3 pts (ties pass)

Secondary, descriptive only (paired gaps against BH, session-cluster bounds):

| primary | gap | estimate | one-sided 95% upper bound (95th pct) | n |
|---|---|---|---|---|
| M1a_weighted_bh_vs_bh | null failure rep:deep_confounded_null_mart | +0.6 | +1.5 | 328 |
| M1a_weighted_bh_vs_bh | null failure rep:deep_hidden_driver_null_mart | -0.9 | +0.0 | 328 |
| M1a_weighted_bh_vs_bh | null failure orig:deep_confounded_null_mart | +0.0 | +2.0 | 100 |
| M3_discovered_strata_vs_bh | null failure rep:deep_confounded_null_mart | +1.8 | +3.0 | 328 |
| M3_discovered_strata_vs_bh | null failure rep:deep_hidden_driver_null_mart | -0.9 | +1.5 | 328 |
| M3_discovered_strata_vs_bh | null failure orig:deep_confounded_null_mart | +2.0 | +5.0 | 100 |

Secondary, descriptive (all signal tasks pooled, session-cluster 95% CI):

| method | comparator | recall diff (95% CI) | null gap confounded / hidden | DGP-FDR gap |
|---|---|---|---|---|
| prior_ordered_lord | lord_plusplus (prior_ordered_lord vs lord_plusplus) | +11.8 [+10.3, +13.3] | +0.6 / +0.6 | +1.0 |
| bh_oracle_strata | bh (bh_oracle_strata vs bh) | +10.5 [+9.6, +11.4] | +1.2 / -2.1 | +0.5 |
| bh_discovered_strata_xfit | bh (bh_discovered_strata_xfit vs bh) | -18.5 [-19.9, -17.1] | +0.9 / -0.9 | +0.6 |
| saffron | bh (saffron vs bh) | -1.1 [-3.7, +1.7] | +0.3 / -0.6 | +1.7 |
| lord_plusplus | bh (lord_plusplus vs bh) | -3.8 [-5.6, -1.8] | +0.3 / -0.9 | +0.1 |
| naive | bh (naive vs bh) | -8.1 [-9.1, -7.0] | +0.6 / -0.9 | -0.2 |
| bonferroni | bh (bonferroni vs bh) | -5.9 [-6.6, -5.3] | +0.0 / -0.9 | -0.3 |
| bh_discovered_strata | bh@m3level (M3 vs BH, both at M3's level (method effect)) | +0.4 [-0.2, +0.9] | +0.0 / -14.6 | -1.2 |
| bh_discovered_strata@bhlevel | bh (M3 vs BH, both at BH's level (method effect)) | +0.9 [+0.4, +1.5] | +0.3 / -3.7 | -0.1 |
| bh@m3level | bh (BH at M3's level vs BH (level effect)) | +11.2 [+10.2, +12.2] | +1.8 / +13.7 | +2.2 |
| weighted_bh_k1 | bh@wlevel (M1 candidate vs BH, both at the candidate's level (method effect)) | +1.1 [+0.6, +1.6] | +0.6 / -4.0 | -0.4 |
| weighted_bh_k1@bhlevel | bh (M1 candidate vs BH, both at BH's level (method effect)) | +1.4 [+0.9, +1.9] | +0.0 / -1.5 | -0.1 |
| bh@wlevel | bh (BH at the candidate's level vs BH (level effect)) | +2.9 [+2.4, +3.3] | +0.0 / +3.0 | +0.5 |

Holdout SQL failures per task (scored contrasts whose SQL holdout lookup failed; the evaluator then used pandas):

| kind | task | contrasts | scored | SQL failures | failure rate (scored) |
|---|---|---|---|---|---|
| orig | deep_confounded_null_mart | 87979 | 47859 | 0 | 0.00% |
| orig | deep_seeded_multisignal_mart | 17414 | 9319 | 0 | 0.00% |
| rep | deep_confounded_null_mart | 210507 | 112671 | 0 | 0.00% |
| rep | deep_hidden_driver_null_mart | 210507 | 122506 | 0 | 0.00% |
| rep | deep_hidden_driver_signal_mart | 210483 | 119552 | 0 | 0.00% |
| rep | deep_implausible_signal_mart | 210413 | 109114 | 0 | 0.00% |
| rep | deep_random_signal_mart | 210644 | 111092 | 0 | 0.00% |
| rep | deep_seeded_multisignal_mart | 210523 | 114352 | 0 | 0.00% |

Discovered strata per task (chosen by discover_strata on half A; frequency = share of replicates of that kind and task):

| kind | task | strata | replicates | frequency |
|---|---|---|---|---|
| orig | deep_confounded_null_mart | (none: vintage_quarter fallback) | 1 | 1.0% |
| orig | deep_confounded_null_mart | vintage_quarter | 49 | 49.0% |
| orig | deep_confounded_null_mart | vintage_quarter|bureau_score_band | 15 | 15.0% |
| orig | deep_confounded_null_mart | vintage_quarter|int_rate_tier | 28 | 28.0% |
| orig | deep_confounded_null_mart | vintage_quarter|internal_risk_tier | 7 | 7.0% |
| orig | deep_seeded_multisignal_mart | vintage_quarter | 14 | 21.9% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|bureau_score_band | 17 | 26.6% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|inq_band | 1 | 1.6% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|int_rate_tier | 21 | 32.8% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|internal_risk_tier | 11 | 17.2% |
| rep | deep_confounded_null_mart | (none: vintage_quarter fallback) | 2 | 0.6% |
| rep | deep_confounded_null_mart | vintage_quarter | 251 | 76.5% |
| rep | deep_confounded_null_mart | vintage_quarter|annual_inc_quintile | 3 | 0.9% |
| rep | deep_confounded_null_mart | vintage_quarter|bureau_score_band | 35 | 10.7% |
| rep | deep_confounded_null_mart | vintage_quarter|funded_amnt_tier | 3 | 0.9% |
| rep | deep_confounded_null_mart | vintage_quarter|installment_tier | 2 | 0.6% |
| rep | deep_confounded_null_mart | vintage_quarter|int_rate_tier | 23 | 7.0% |
| rep | deep_confounded_null_mart | vintage_quarter|loan_amnt_tier | 1 | 0.3% |
| rep | deep_confounded_null_mart | vintage_quarter|revol_util_tier | 1 | 0.3% |
| rep | deep_confounded_null_mart | vintage_quarter|term | 7 | 2.1% |
| rep | deep_hidden_driver_null_mart | (none: vintage_quarter fallback) | 1 | 0.3% |
| rep | deep_hidden_driver_null_mart | channel | 1 | 0.3% |
| rep | deep_hidden_driver_null_mart | channel|int_rate_tier | 1 | 0.3% |
| rep | deep_hidden_driver_null_mart | channel|loan_amnt_tier | 1 | 0.3% |
| rep | deep_hidden_driver_null_mart | channel|vintage_quarter | 319 | 97.3% |
| rep | deep_hidden_driver_null_mart | vintage_quarter|channel | 5 | 1.5% |
| rep | deep_hidden_driver_signal_mart | channel|vintage_quarter | 284 | 86.6% |
| rep | deep_hidden_driver_signal_mart | vintage_quarter|channel | 44 | 13.4% |
| rep | deep_implausible_signal_mart | (none: vintage_quarter fallback) | 1 | 0.3% |
| rep | deep_implausible_signal_mart | installment_tier|vintage_quarter | 1 | 0.3% |
| rep | deep_implausible_signal_mart | purpose | 4 | 1.2% |
| rep | deep_implausible_signal_mart | revol_util_tier|vintage_quarter | 5 | 1.5% |
| rep | deep_implausible_signal_mart | term|vintage_quarter | 1 | 0.3% |
| rep | deep_implausible_signal_mart | vintage_quarter | 244 | 74.4% |
| rep | deep_implausible_signal_mart | vintage_quarter|annual_inc_quintile | 2 | 0.6% |
| rep | deep_implausible_signal_mart | vintage_quarter|bureau_score_band | 26 | 7.9% |
| rep | deep_implausible_signal_mart | vintage_quarter|dti_decile | 1 | 0.3% |
| rep | deep_implausible_signal_mart | vintage_quarter|funded_amnt_tier | 3 | 0.9% |
| rep | deep_implausible_signal_mart | vintage_quarter|installment_tier | 5 | 1.5% |
| rep | deep_implausible_signal_mart | vintage_quarter|int_rate_tier | 20 | 6.1% |
| rep | deep_implausible_signal_mart | vintage_quarter|loan_amnt_tier | 3 | 0.9% |
| rep | deep_implausible_signal_mart | vintage_quarter|revol_util_tier | 9 | 2.7% |
| rep | deep_implausible_signal_mart | vintage_quarter|term | 3 | 0.9% |
| rep | deep_random_signal_mart | (none: vintage_quarter fallback) | 1 | 0.3% |
| rep | deep_random_signal_mart | term|vintage_quarter | 11 | 3.4% |
| rep | deep_random_signal_mart | vintage_quarter | 172 | 52.4% |
| rep | deep_random_signal_mart | vintage_quarter|annual_inc_quintile | 3 | 0.9% |
| rep | deep_random_signal_mart | vintage_quarter|bureau_score_band | 17 | 5.2% |
| rep | deep_random_signal_mart | vintage_quarter|dti_decile | 1 | 0.3% |
| rep | deep_random_signal_mart | vintage_quarter|funded_amnt_tier | 1 | 0.3% |
| rep | deep_random_signal_mart | vintage_quarter|installment_tier | 2 | 0.6% |
| rep | deep_random_signal_mart | vintage_quarter|int_rate_tier | 25 | 7.6% |
| rep | deep_random_signal_mart | vintage_quarter|internal_risk_tier | 1 | 0.3% |
| rep | deep_random_signal_mart | vintage_quarter|loan_amnt_tier | 1 | 0.3% |
| rep | deep_random_signal_mart | vintage_quarter|revol_util_tier | 2 | 0.6% |
| rep | deep_random_signal_mart | vintage_quarter|term | 91 | 27.7% |
| rep | deep_seeded_multisignal_mart | grade|sub_grade_band | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | internal_risk_tier | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter | 108 | 32.9% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|annual_inc_quintile | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|bureau_score_band | 125 | 38.1% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|delinq_band | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|funded_amnt_tier | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|inq_band | 4 | 1.2% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|int_rate_tier | 71 | 21.6% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|internal_risk_tier | 10 | 3.0% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|loan_amnt_tier | 2 | 0.6% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|term | 3 | 0.9% |

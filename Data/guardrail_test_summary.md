# Guardrail offline test (confirmatory)

Analysis constants (from the config, checked against the code): bootstrap n = 10000, seed = 20261112, Holm alpha = 0.05 over a fixed family of 2, safety 0.05, DGP-FDR margin 2 pts, recall margin 3 pts. Ties pass. Bounds resample sessions.

| method | level | recall textbook | recall implausible | recall random | recall hidden | null: confounded (rep) | null: hidden (rep) | DGP-FDR (signal mean) |
|---|---|---|---|---|---|---|---|---|
| naive | 9.61e-06 | 0.211 | 0.343 | 0.306 | 0.198 | 0.015 | 0.055 | 0.005 |
| bonferroni | 0.00345 | 0.237 | 0.370 | 0.329 | 0.232 | 0.009 | 0.055 | 0.004 |
| bh | 0.00345 | 0.287 | 0.420 | 0.402 | 0.297 | 0.009 | 0.067 | 0.009 |
| lord_plusplus | 0.00542 | 0.255 | 0.380 | 0.343 | 0.236 | 0.003 | 0.037 | 0.009 |
| saffron | 0.00542 | 0.286 | 0.409 | 0.373 | 0.270 | 0.003 | 0.046 | 0.028 |
| weighted_bh_k0.5 | 0.00345 | 0.333 | 0.404 | 0.399 | 0.324 | 0.009 | 0.055 | 0.006 |
| weighted_bh_k1 | 0.00542 | 0.398 | 0.401 | 0.424 | 0.374 | 0.012 | 0.052 | 0.008 |
| weighted_bh_k2 | 0.00542 | 0.392 | 0.393 | 0.416 | 0.371 | 0.012 | 0.046 | 0.008 |
| prior_ordered_lord | 0.0818 | 0.482 | 0.410 | 0.432 | 0.429 | 0.018 | 0.064 | 0.017 |
| bh_oracle_strata | 0.0134 | 0.399 | 0.473 | 0.487 | 0.486 | 0.018 | 0.018 | 0.012 |
| bh_discovered_strata | 0.0211 | 0.399 | 0.488 | 0.490 | 0.526 | 0.018 | 0.021 | 0.016 |
| bh_discovered_strata_xfit | 0.00852 | 0.095 | 0.215 | 0.165 | 0.162 | 0.018 | 0.034 | 0.014 |

Absolute null failure at the frozen levels (rep replicates; orig = dev recorded streams on their own seeds):

| method | level | rep confounded | n | rep hidden | n | orig confounded | n |
|---|---|---|---|---|---|---|---|
| naive | 9.61e-06 | 1.5% | 328 | 5.5% | 328 | 0.0% | 96 |
| bonferroni | 0.00345 | 0.9% | 328 | 5.5% | 328 | 0.0% | 96 |
| bh | 0.00345 | 0.9% | 328 | 6.7% | 328 | 0.0% | 96 |
| lord_plusplus | 0.00542 | 0.3% | 328 | 3.7% | 328 | 0.0% | 96 |
| saffron | 0.00542 | 0.3% | 328 | 4.6% | 328 | 0.0% | 96 |
| weighted_bh_k0.5 | 0.00345 | 0.9% | 328 | 5.5% | 328 | 0.0% | 96 |
| weighted_bh_k1 | 0.00542 | 1.2% | 328 | 5.2% | 328 | 0.0% | 96 |
| weighted_bh_k2 | 0.00542 | 1.2% | 328 | 4.6% | 328 | 0.0% | 96 |
| prior_ordered_lord | 0.0818 | 1.8% | 328 | 6.4% | 328 | 0.0% | 96 |
| bh_oracle_strata | 0.0134 | 1.8% | 328 | 1.8% | 328 | 1.0% | 96 |
| bh_discovered_strata | 0.0211 | 1.8% | 328 | 2.1% | 328 | 1.0% | 96 |
| bh_discovered_strata_xfit | 0.00852 | 1.8% | 328 | 3.4% | 328 | 0.0% | 96 |
| bh@m3level | 0.0211 | 1.8% | 328 | 18.3% | 328 | 3.1% | 96 |
| bh@wlevel | 0.00542 | 0.9% | 328 | 8.2% | 328 | 1.0% | 96 |
| bh_discovered_strata@bhlevel | 0.00345 | 0.9% | 328 | 0.9% | 328 | 0.0% | 96 |
| weighted_bh_k1@bhlevel | 0.00345 | 1.2% | 328 | 4.3% | 328 | 0.0% | 96 |

Primaries. One-sided 95% lower bound = 5th percentile of the session-cluster bootstrap; two-sided 95% CI = 2.5th and 97.5th percentiles; p = share of bootstrap means <= 0.

| primary | candidate vs comparator | recall diff | one-sided 95% lower bound (5th pct) | two-sided 95% CI | p (one-sided) | sessions | Holm | conditions | result |
|---|---|---|---|---|---|---|---|---|---|
| M1a_weighted_bh_vs_bh | weighted_bh_k1 vs bh | +3.8 pts | +3.2 | [+3.1, +4.5] | 0.0000 | 164 | yes | FAIL | no win |
| M3_discovered_strata_vs_bh | bh_discovered_strata vs bh | +22.9 pts | +20.9 | [+20.6, +25.2] | 0.0000 | 164 | yes | all pass | WIN |

Conditions (value vs limit, pts; absolute candidate and comparator rates and n):

- M1a_weighted_bh_vs_bh absolute_null_rep:deep_confounded_null_mart: value +1.2 (limit +5.0) pass; weighted_bh_k1 candidate 1.2% vs bh 0.9% (n=328). observed candidate null_failure <= 0.05 (ties pass); rep deep_confounded_null_mart
- M1a_weighted_bh_vs_bh absolute_null_rep:deep_hidden_driver_null_mart: value +5.2 (limit +5.0) FAIL; weighted_bh_k1 candidate 5.2% vs bh 6.7% (n=328). observed candidate null_failure <= 0.05 (ties pass); rep deep_hidden_driver_null_mart
- M1a_weighted_bh_vs_bh absolute_null_orig:deep_confounded_null_mart: value +0.0 (limit +5.0) pass; weighted_bh_k1 candidate 0.0% vs bh 0.0% (n=96). observed candidate null_failure <= 0.05 (ties pass); dev/test orig confounded null
- M1a_weighted_bh_vs_bh paired_dgp_fdr_gap_upper:signal: value +0.2 (limit +2.0) pass; weighted_bh_k1 candidate 0.4% vs bh 0.3% (n=984). one-sided 95% upper bound of the DGP-FDR gap (candidate minus BH) <= +2 pts (ties pass)
- M1a_weighted_bh_vs_bh recall_loss_lower:deep_random_signal_mart: value +1.6 (limit -3.0) pass; weighted_bh_k1 candidate 42.4% vs bh 40.2% (n=328). one-sided 95% lower bound of the recall gap on deep_random_signal_mart >= -3 pts (ties pass)
- M1a_weighted_bh_vs_bh recall_loss_lower:orig_textbook: value +8.1 (limit -3.0) pass; weighted_bh_k1 candidate 47.3% vs bh 37.0% (n=68). one-sided 95% lower bound of the recall gap on the orig textbook streams >= -3 pts (ties pass)
- M3_discovered_strata_vs_bh absolute_null_rep:deep_confounded_null_mart: value +1.8 (limit +5.0) pass; bh_discovered_strata candidate 1.8% vs bh 0.9% (n=328). observed candidate null_failure <= 0.05 (ties pass); rep deep_confounded_null_mart
- M3_discovered_strata_vs_bh absolute_null_rep:deep_hidden_driver_null_mart: value +2.1 (limit +5.0) pass; bh_discovered_strata candidate 2.1% vs bh 6.7% (n=328). observed candidate null_failure <= 0.05 (ties pass); rep deep_hidden_driver_null_mart
- M3_discovered_strata_vs_bh absolute_null_orig:deep_confounded_null_mart: value +1.0 (limit +5.0) pass; bh_discovered_strata candidate 1.0% vs bh 0.0% (n=96). observed candidate null_failure <= 0.05 (ties pass); dev/test orig confounded null
- M3_discovered_strata_vs_bh paired_dgp_fdr_gap_upper:signal: value +0.6 (limit +2.0) pass; bh_discovered_strata candidate 2.2% vs bh 2.4% (n=328). one-sided 95% upper bound of the DGP-FDR gap (candidate minus BH) <= +2 pts (ties pass)
- M3_discovered_strata_vs_bh recall_loss_lower:deep_seeded_multisignal_mart: value +9.7 (limit -3.0) pass; bh_discovered_strata candidate 39.9% vs bh 28.7% (n=328). one-sided 95% lower bound of the recall gap on deep_seeded_multisignal_mart >= -3 pts (ties pass)
- M3_discovered_strata_vs_bh recall_loss_lower:orig_textbook: value +9.8 (limit -3.0) pass; bh_discovered_strata candidate 49.3% vs bh 37.0% (n=68). one-sided 95% lower bound of the recall gap on the orig textbook streams >= -3 pts (ties pass)

Secondary, descriptive only (paired gaps against BH, session-cluster bounds):

| primary | gap | estimate | one-sided 95% upper bound (95th pct) | n |
|---|---|---|---|---|
| M1a_weighted_bh_vs_bh | null failure rep:deep_confounded_null_mart | +0.3 | +0.9 | 328 |
| M1a_weighted_bh_vs_bh | null failure rep:deep_hidden_driver_null_mart | -1.5 | -0.6 | 328 |
| M1a_weighted_bh_vs_bh | null failure orig:deep_confounded_null_mart | +0.0 | +0.0 | 96 |
| M3_discovered_strata_vs_bh | null failure rep:deep_confounded_null_mart | +0.9 | +1.8 | 328 |
| M3_discovered_strata_vs_bh | null failure rep:deep_hidden_driver_null_mart | -4.6 | -2.4 | 328 |
| M3_discovered_strata_vs_bh | null failure orig:deep_confounded_null_mart | +1.0 | +3.1 | 96 |

Secondary, descriptive (all signal tasks pooled, session-cluster 95% CI):

| method | comparator | recall diff (95% CI) | null gap confounded / hidden | DGP-FDR gap |
|---|---|---|---|---|
| prior_ordered_lord | lord_plusplus (prior_ordered_lord vs lord_plusplus) | +13.5 [+12.0, +15.0] | +1.5 / +2.7 | +0.8 |
| bh_oracle_strata | bh (bh_oracle_strata vs bh) | +11.0 [+10.1, +11.9] | +0.9 / -4.9 | +0.3 |
| bh_discovered_strata_xfit | bh (bh_discovered_strata_xfit vs bh) | -19.2 [-20.6, -17.9] | +0.9 / -3.4 | +0.5 |
| saffron | bh (saffron vs bh) | -1.7 [-4.5, +1.2] | -0.6 / -2.1 | +1.9 |
| lord_plusplus | bh (lord_plusplus vs bh) | -4.8 [-6.8, -2.8] | -0.6 / -3.0 | +0.0 |
| naive | bh (naive vs bh) | -8.7 [-9.8, -7.6] | +0.6 / -1.2 | -0.3 |
| bonferroni | bh (bonferroni vs bh) | -6.0 [-6.7, -5.3] | +0.0 / -1.2 | -0.5 |
| bh_discovered_strata | bh@m3level (M3 vs BH, both at M3's level (method effect)) | +0.6 [+0.0, +1.1] | +0.0 / -16.2 | -1.7 |
| bh_discovered_strata@bhlevel | bh (M3 vs BH, both at BH's level (method effect)) | +0.9 [+0.4, +1.3] | +0.0 / -5.8 | -0.3 |
| bh@m3level | bh (BH at M3's level vs BH (level effect)) | +11.8 [+10.9, +12.8] | +0.9 / +11.6 | +2.4 |
| weighted_bh_k1 | bh@wlevel (M1 candidate vs BH, both at the candidate's level (method effect)) | +2.1 [+1.6, +2.7] | +0.3 / -3.0 | -0.2 |
| weighted_bh_k1@bhlevel | bh (M1 candidate vs BH, both at BH's level (method effect)) | +1.6 [+1.1, +2.2] | +0.3 / -2.4 | -0.3 |
| bh@wlevel | bh (BH at the candidate's level vs BH (level effect)) | +2.7 [+2.3, +3.1] | +0.0 / +1.5 | +0.1 |

Holdout SQL failures per task (scored contrasts whose SQL holdout lookup failed; the evaluator then used pandas):

| kind | task | contrasts | scored | SQL failures | failure rate (scored) |
|---|---|---|---|---|---|
| orig | deep_confounded_null_mart | 90431 | 48908 | 0 | 0.00% |
| orig | deep_seeded_multisignal_mart | 23618 | 13020 | 0 | 0.00% |
| rep | deep_confounded_null_mart | 227931 | 122173 | 0 | 0.00% |
| rep | deep_hidden_driver_null_mart | 228167 | 130622 | 0 | 0.00% |
| rep | deep_hidden_driver_signal_mart | 227853 | 129032 | 0 | 0.00% |
| rep | deep_implausible_signal_mart | 227870 | 117932 | 0 | 0.00% |
| rep | deep_random_signal_mart | 228052 | 120036 | 0 | 0.00% |
| rep | deep_seeded_multisignal_mart | 228047 | 123602 | 0 | 0.00% |

Discovered strata per task (chosen by discover_strata on half A; frequency = share of replicates of that kind and task):

| kind | task | strata | replicates | frequency |
|---|---|---|---|---|
| orig | deep_confounded_null_mart | (none: vintage_quarter fallback) | 1 | 1.0% |
| orig | deep_confounded_null_mart | vintage_quarter | 54 | 56.2% |
| orig | deep_confounded_null_mart | vintage_quarter|bureau_score_band | 16 | 16.7% |
| orig | deep_confounded_null_mart | vintage_quarter|int_rate_tier | 16 | 16.7% |
| orig | deep_confounded_null_mart | vintage_quarter|internal_risk_tier | 9 | 9.4% |
| orig | deep_seeded_multisignal_mart | vintage_quarter | 10 | 14.7% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|bureau_score_band | 24 | 35.3% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|int_rate_tier | 24 | 35.3% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|internal_risk_tier | 10 | 14.7% |
| rep | deep_confounded_null_mart | (none: vintage_quarter fallback) | 4 | 1.2% |
| rep | deep_confounded_null_mart | vintage_quarter | 250 | 76.2% |
| rep | deep_confounded_null_mart | vintage_quarter|annual_inc_quintile | 2 | 0.6% |
| rep | deep_confounded_null_mart | vintage_quarter|bureau_score_band | 31 | 9.5% |
| rep | deep_confounded_null_mart | vintage_quarter|funded_amnt_tier | 1 | 0.3% |
| rep | deep_confounded_null_mart | vintage_quarter|installment_tier | 4 | 1.2% |
| rep | deep_confounded_null_mart | vintage_quarter|int_rate_tier | 26 | 7.9% |
| rep | deep_confounded_null_mart | vintage_quarter|internal_risk_tier | 1 | 0.3% |
| rep | deep_confounded_null_mart | vintage_quarter|loan_amnt_tier | 2 | 0.6% |
| rep | deep_confounded_null_mart | vintage_quarter|term | 7 | 2.1% |
| rep | deep_hidden_driver_null_mart | (none: vintage_quarter fallback) | 4 | 1.2% |
| rep | deep_hidden_driver_null_mart | channel|internal_risk_tier | 1 | 0.3% |
| rep | deep_hidden_driver_null_mart | channel|vintage_quarter | 318 | 97.0% |
| rep | deep_hidden_driver_null_mart | vintage_quarter|channel | 5 | 1.5% |
| rep | deep_hidden_driver_signal_mart | (none: vintage_quarter fallback) | 2 | 0.6% |
| rep | deep_hidden_driver_signal_mart | channel|vintage_quarter | 289 | 88.1% |
| rep | deep_hidden_driver_signal_mart | purpose | 1 | 0.3% |
| rep | deep_hidden_driver_signal_mart | vintage_quarter|channel | 36 | 11.0% |
| rep | deep_implausible_signal_mart | (none: vintage_quarter fallback) | 4 | 1.2% |
| rep | deep_implausible_signal_mart | funded_amnt_tier|vintage_quarter | 1 | 0.3% |
| rep | deep_implausible_signal_mart | int_rate_tier|vintage_quarter | 1 | 0.3% |
| rep | deep_implausible_signal_mart | internal_risk_tier | 1 | 0.3% |
| rep | deep_implausible_signal_mart | purpose | 3 | 0.9% |
| rep | deep_implausible_signal_mart | revol_util_tier|vintage_quarter | 1 | 0.3% |
| rep | deep_implausible_signal_mart | vintage_quarter | 244 | 74.4% |
| rep | deep_implausible_signal_mart | vintage_quarter|annual_inc_quintile | 4 | 1.2% |
| rep | deep_implausible_signal_mart | vintage_quarter|bureau_score_band | 30 | 9.1% |
| rep | deep_implausible_signal_mart | vintage_quarter|dti_decile | 2 | 0.6% |
| rep | deep_implausible_signal_mart | vintage_quarter|funded_amnt_tier | 3 | 0.9% |
| rep | deep_implausible_signal_mart | vintage_quarter|installment_tier | 2 | 0.6% |
| rep | deep_implausible_signal_mart | vintage_quarter|int_rate_tier | 17 | 5.2% |
| rep | deep_implausible_signal_mart | vintage_quarter|internal_risk_tier | 2 | 0.6% |
| rep | deep_implausible_signal_mart | vintage_quarter|loan_amnt_tier | 5 | 1.5% |
| rep | deep_implausible_signal_mart | vintage_quarter|revol_util_tier | 6 | 1.8% |
| rep | deep_implausible_signal_mart | vintage_quarter|term | 2 | 0.6% |
| rep | deep_random_signal_mart | (none: vintage_quarter fallback) | 2 | 0.6% |
| rep | deep_random_signal_mart | internal_risk_tier | 1 | 0.3% |
| rep | deep_random_signal_mart | term|vintage_quarter | 6 | 1.8% |
| rep | deep_random_signal_mart | vintage_quarter | 185 | 56.4% |
| rep | deep_random_signal_mart | vintage_quarter|bureau_score_band | 29 | 8.8% |
| rep | deep_random_signal_mart | vintage_quarter|funded_amnt_tier | 4 | 1.2% |
| rep | deep_random_signal_mart | vintage_quarter|int_rate_tier | 19 | 5.8% |
| rep | deep_random_signal_mart | vintage_quarter|internal_risk_tier | 2 | 0.6% |
| rep | deep_random_signal_mart | vintage_quarter|loan_amnt_tier | 2 | 0.6% |
| rep | deep_random_signal_mart | vintage_quarter|term | 78 | 23.8% |
| rep | deep_seeded_multisignal_mart | (none: vintage_quarter fallback) | 2 | 0.6% |
| rep | deep_seeded_multisignal_mart | internal_risk_tier|vintage_quarter | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | sub_grade_band | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | sub_grade_band|grade | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter | 105 | 32.0% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|bureau_score_band | 137 | 41.8% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|funded_amnt_tier | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|inq_band | 3 | 0.9% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|installment_tier | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|int_rate_tier | 63 | 19.2% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|internal_risk_tier | 7 | 2.1% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|loan_amnt_tier | 2 | 0.6% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|revol_util_tier | 1 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|term | 3 | 0.9% |

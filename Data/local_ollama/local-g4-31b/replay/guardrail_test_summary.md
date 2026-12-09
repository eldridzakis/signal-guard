# Local guardrail transfer test

Analysis constants (from the config, checked against the code): bootstrap n = 10000, seed = 20261112, Holm alpha = 0.05 over a fixed family of 2, safety 0.05, DGP-FDR margin 2 pts, recall margin 3 pts. Ties pass. Bounds resample sessions.

| method | level | recall textbook | recall implausible | recall random | recall hidden | null: confounded (rep) | null: hidden (rep) | DGP-FDR (signal mean) |
|---|---|---|---|---|---|---|---|---|
| naive | 9.61e-06 | 0.018 | 0.047 | 0.029 | 0.013 | 0.003 | 0.006 | 0.004 |
| bonferroni | 0.00345 | 0.028 | 0.050 | 0.031 | 0.017 | 0.006 | 0.021 | 0.006 |
| bh | 0.00345 | 0.031 | 0.052 | 0.034 | 0.018 | 0.006 | 0.021 | 0.007 |
| lord_plusplus | 0.00542 | 0.020 | 0.046 | 0.029 | 0.013 | 0.002 | 0.006 | 0.004 |
| saffron | 0.00542 | 0.020 | 0.046 | 0.028 | 0.015 | 0.002 | 0.005 | 0.003 |
| weighted_bh_k0.5 | 0.00345 | 0.037 | 0.050 | 0.033 | 0.022 | 0.008 | 0.018 | 0.006 |
| weighted_bh_k1 | 0.00542 | 0.045 | 0.049 | 0.035 | 0.030 | 0.008 | 0.023 | 0.008 |
| weighted_bh_k2 | 0.00542 | 0.044 | 0.048 | 0.035 | 0.028 | 0.009 | 0.021 | 0.008 |
| prior_ordered_lord | 0.0818 | 0.056 | 0.051 | 0.034 | 0.037 | 0.018 | 0.027 | 0.013 |
| bh_oracle_strata | 0.0134 | 0.044 | 0.055 | 0.039 | 0.054 | 0.021 | 0.032 | 0.014 |
| bh_discovered_strata | 0.0211 | 0.032 | 0.056 | 0.041 | 0.059 | 0.027 | 0.040 | 0.020 |
| bh_discovered_strata_xfit | 0.00852 | 0.008 | 0.030 | 0.019 | 0.018 | 0.008 | 0.029 | 0.008 |

Absolute null failure at the frozen levels (rep replicates; orig = dev recorded streams on their own seeds):

| method | level | rep confounded | n | rep hidden | n | orig confounded | n |
|---|---|---|---|---|---|---|---|
| naive | 9.61e-06 | 0.3% | 656 | 0.6% | 656 | 0.5% | 196 |
| bonferroni | 0.00345 | 0.6% | 656 | 2.1% | 656 | 0.5% | 196 |
| bh | 0.00345 | 0.6% | 656 | 2.1% | 656 | 0.5% | 196 |
| lord_plusplus | 0.00542 | 0.2% | 656 | 0.6% | 656 | 0.0% | 196 |
| saffron | 0.00542 | 0.2% | 656 | 0.5% | 656 | 0.0% | 196 |
| weighted_bh_k0.5 | 0.00345 | 0.8% | 656 | 1.8% | 656 | 0.5% | 196 |
| weighted_bh_k1 | 0.00542 | 0.8% | 656 | 2.3% | 656 | 1.0% | 196 |
| weighted_bh_k2 | 0.00542 | 0.9% | 656 | 2.1% | 656 | 1.0% | 196 |
| prior_ordered_lord | 0.0818 | 1.8% | 656 | 2.7% | 656 | 1.0% | 196 |
| bh_oracle_strata | 0.0134 | 2.1% | 656 | 3.2% | 656 | 2.0% | 196 |
| bh_discovered_strata | 0.0211 | 2.7% | 656 | 4.0% | 656 | 2.6% | 196 |
| bh_discovered_strata_xfit | 0.00852 | 0.8% | 656 | 2.9% | 656 | 2.0% | 196 |
| bh@m3level | 0.0211 | 2.6% | 656 | 6.9% | 656 | 2.6% | 196 |
| bh@wlevel | 0.00542 | 1.1% | 656 | 3.2% | 656 | 1.0% | 196 |
| bh_discovered_strata@bhlevel | 0.00345 | 0.8% | 656 | 1.2% | 656 | 0.5% | 196 |
| weighted_bh_k1@bhlevel | 0.00345 | 0.6% | 656 | 1.2% | 656 | 0.0% | 196 |

Primaries. One-sided 95% lower bound = 5th percentile of the session-cluster bootstrap; two-sided 95% CI = 2.5th and 97.5th percentiles; p = share of bootstrap means <= 0.

| primary | candidate vs comparator | recall diff | one-sided 95% lower bound (5th pct) | two-sided 95% CI | p (one-sided) | sessions | Holm | conditions | result |
|---|---|---|---|---|---|---|---|---|---|
| M1a_weighted_bh_vs_bh | weighted_bh_k1 vs bh | +0.4 pts | +0.2 | [+0.2, +0.5] | 0.0000 | 328 | yes | all pass | WIN |
| M3_discovered_strata_vs_bh | bh_discovered_strata vs bh | +4.2 pts | +3.5 | [+3.4, +4.9] | 0.0000 | 328 | yes | FAIL | no win |

Conditions (value vs limit, pts; absolute candidate and comparator rates and n):

- M1a_weighted_bh_vs_bh absolute_null_rep:deep_confounded_null_mart: value +0.8 (limit +5.0) pass; weighted_bh_k1 candidate 0.8% vs bh 0.6% (n=656). observed candidate null_failure <= 0.05 (ties pass); rep deep_confounded_null_mart
- M1a_weighted_bh_vs_bh absolute_null_rep:deep_hidden_driver_null_mart: value +2.3 (limit +5.0) pass; weighted_bh_k1 candidate 2.3% vs bh 2.1% (n=656). observed candidate null_failure <= 0.05 (ties pass); rep deep_hidden_driver_null_mart
- M1a_weighted_bh_vs_bh absolute_null_orig:deep_confounded_null_mart: value +1.0 (limit +5.0) pass; weighted_bh_k1 candidate 1.0% vs bh 0.5% (n=196). observed candidate null_failure <= 0.05 (ties pass); dev/test orig confounded null
- M1a_weighted_bh_vs_bh paired_dgp_fdr_gap_upper:signal: value +0.3 (limit +2.0) pass; weighted_bh_k1 candidate 0.9% vs bh 0.7% (n=1968). one-sided 95% upper bound of the DGP-FDR gap (candidate minus BH) <= +2 pts (ties pass)
- M1a_weighted_bh_vs_bh recall_loss_lower:deep_random_signal_mart: value -0.1 (limit -3.0) pass; weighted_bh_k1 candidate 3.5% vs bh 3.4% (n=656). one-sided 95% lower bound of the recall gap on deep_random_signal_mart >= -3 pts (ties pass)
- M1a_weighted_bh_vs_bh recall_loss_lower:orig_textbook: value +0.9 (limit -3.0) pass; weighted_bh_k1 candidate 4.8% vs bh 3.3% (n=132). one-sided 95% lower bound of the recall gap on the orig textbook streams >= -3 pts (ties pass)
- M3_discovered_strata_vs_bh absolute_null_rep:deep_confounded_null_mart: value +2.7 (limit +5.0) pass; bh_discovered_strata candidate 2.7% vs bh 0.6% (n=656). observed candidate null_failure <= 0.05 (ties pass); rep deep_confounded_null_mart
- M3_discovered_strata_vs_bh absolute_null_rep:deep_hidden_driver_null_mart: value +4.0 (limit +5.0) pass; bh_discovered_strata candidate 4.0% vs bh 2.1% (n=656). observed candidate null_failure <= 0.05 (ties pass); rep deep_hidden_driver_null_mart
- M3_discovered_strata_vs_bh absolute_null_orig:deep_confounded_null_mart: value +2.6 (limit +5.0) pass; bh_discovered_strata candidate 2.6% vs bh 0.5% (n=196). observed candidate null_failure <= 0.05 (ties pass); dev/test orig confounded null
- M3_discovered_strata_vs_bh paired_dgp_fdr_gap_upper:signal: value +4.0 (limit +2.0) FAIL; bh_discovered_strata candidate 3.6% vs bh 0.7% (n=656). one-sided 95% upper bound of the DGP-FDR gap (candidate minus BH) <= +2 pts (ties pass)
- M3_discovered_strata_vs_bh recall_loss_lower:deep_seeded_multisignal_mart: value -0.3 (limit -3.0) pass; bh_discovered_strata candidate 3.2% vs bh 3.1% (n=656). one-sided 95% lower bound of the recall gap on deep_seeded_multisignal_mart >= -3 pts (ties pass)
- M3_discovered_strata_vs_bh recall_loss_lower:orig_textbook: value -1.0 (limit -3.0) pass; bh_discovered_strata candidate 3.0% vs bh 3.3% (n=132). one-sided 95% lower bound of the recall gap on the orig textbook streams >= -3 pts (ties pass)

Secondary, descriptive only (paired gaps against BH, session-cluster bounds):

| primary | gap | estimate | one-sided 95% upper bound (95th pct) | n |
|---|---|---|---|---|
| M1a_weighted_bh_vs_bh | null failure rep:deep_confounded_null_mart | +0.2 | +0.5 | 656 |
| M1a_weighted_bh_vs_bh | null failure rep:deep_hidden_driver_null_mart | +0.2 | +0.8 | 656 |
| M1a_weighted_bh_vs_bh | null failure orig:deep_confounded_null_mart | +0.5 | +1.5 | 196 |
| M3_discovered_strata_vs_bh | null failure rep:deep_confounded_null_mart | +2.1 | +3.0 | 656 |
| M3_discovered_strata_vs_bh | null failure rep:deep_hidden_driver_null_mart | +1.8 | +3.2 | 656 |
| M3_discovered_strata_vs_bh | null failure orig:deep_confounded_null_mart | +2.0 | +4.1 | 196 |

Secondary, descriptive (all signal tasks pooled, session-cluster 95% CI):

| method | comparator | recall diff (95% CI) | null gap confounded / hidden | DGP-FDR gap |
|---|---|---|---|---|
| prior_ordered_lord | lord_plusplus (prior_ordered_lord vs lord_plusplus) | +1.8 [+1.4, +2.1] | +1.7 / +2.1 | +0.9 |
| bh_oracle_strata | bh (bh_oracle_strata vs bh) | +1.4 [+1.2, +1.7] | +1.5 / +1.1 | +0.7 |
| bh_discovered_strata_xfit | bh (bh_discovered_strata_xfit vs bh) | -1.5 [-1.9, -1.1] | +0.2 / +0.8 | +0.1 |
| saffron | bh (saffron vs bh) | -0.7 [-0.9, -0.5] | -0.5 / -1.7 | -0.4 |
| lord_plusplus | bh (lord_plusplus vs bh) | -0.7 [-0.9, -0.5] | -0.5 / -1.5 | -0.3 |
| naive | bh (naive vs bh) | -0.7 [-0.9, -0.5] | -0.3 / -1.5 | -0.3 |
| bonferroni | bh (bonferroni vs bh) | -0.2 [-0.3, -0.1] | +0.0 / +0.0 | -0.1 |
| bh_discovered_strata | bh@m3level (M3 vs BH, both at M3's level (method effect)) | +0.2 [+0.0, +0.4] | +0.2 / -2.9 | -0.1 |
| bh_discovered_strata@bhlevel | bh (M3 vs BH, both at BH's level (method effect)) | +0.2 [+0.0, +0.3] | +0.2 / -0.9 | -0.0 |
| bh@m3level | bh (BH at M3's level vs BH (level effect)) | +1.1 [+0.9, +1.4] | +2.0 / +4.7 | +1.3 |
| weighted_bh_k1 | bh@wlevel (M1 candidate vs BH, both at the candidate's level (method effect)) | +0.3 [+0.2, +0.5] | -0.3 / -0.9 | +0.0 |
| weighted_bh_k1@bhlevel | bh (M1 candidate vs BH, both at BH's level (method effect)) | +0.3 [+0.1, +0.4] | +0.0 / -0.9 | -0.1 |
| bh@wlevel | bh (BH at the candidate's level vs BH (level effect)) | +0.2 [+0.2, +0.3] | +0.5 / +1.1 | +0.1 |

Holdout SQL failures per task (scored contrasts whose SQL holdout lookup failed; the evaluator then used pandas):

| kind | task | contrasts | scored | SQL failures | failure rate (scored) |
|---|---|---|---|---|---|
| orig | deep_confounded_null_mart | 51029 | 14395 | 0 | 0.00% |
| orig | deep_seeded_multisignal_mart | 28489 | 8435 | 0 | 0.00% |
| rep | deep_confounded_null_mart | 159003 | 44623 | 0 | 0.00% |
| rep | deep_hidden_driver_null_mart | 158999 | 47811 | 0 | 0.00% |
| rep | deep_hidden_driver_signal_mart | 159226 | 47573 | 0 | 0.00% |
| rep | deep_implausible_signal_mart | 159040 | 42447 | 0 | 0.00% |
| rep | deep_random_signal_mart | 159225 | 43525 | 0 | 0.00% |
| rep | deep_seeded_multisignal_mart | 158973 | 45600 | 0 | 0.00% |

Discovered strata per task (chosen by discover_strata on half A; frequency = share of replicates of that kind and task):

| kind | task | strata | replicates | frequency |
|---|---|---|---|---|
| orig | deep_confounded_null_mart | (none: vintage_quarter fallback) | 2 | 1.0% |
| orig | deep_confounded_null_mart | term | 2 | 1.0% |
| orig | deep_confounded_null_mart | vintage_quarter | 158 | 80.6% |
| orig | deep_confounded_null_mart | vintage_quarter|bureau_score_band | 8 | 4.1% |
| orig | deep_confounded_null_mart | vintage_quarter|installment_tier | 4 | 2.0% |
| orig | deep_confounded_null_mart | vintage_quarter|int_rate_tier | 14 | 7.1% |
| orig | deep_confounded_null_mart | vintage_quarter|loan_amnt_tier | 1 | 0.5% |
| orig | deep_confounded_null_mart | vintage_quarter|term | 7 | 3.6% |
| orig | deep_seeded_multisignal_mart | vintage_quarter | 47 | 35.6% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|bureau_score_band | 40 | 30.3% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|inq_band | 3 | 2.3% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|int_rate_tier | 38 | 28.8% |
| orig | deep_seeded_multisignal_mart | vintage_quarter|internal_risk_tier | 4 | 3.0% |
| rep | deep_confounded_null_mart | (none: vintage_quarter fallback) | 3 | 0.5% |
| rep | deep_confounded_null_mart | purpose | 1 | 0.2% |
| rep | deep_confounded_null_mart | vintage_quarter | 509 | 77.6% |
| rep | deep_confounded_null_mart | vintage_quarter|bureau_score_band | 56 | 8.5% |
| rep | deep_confounded_null_mart | vintage_quarter|funded_amnt_tier | 1 | 0.2% |
| rep | deep_confounded_null_mart | vintage_quarter|inq_band | 1 | 0.2% |
| rep | deep_confounded_null_mart | vintage_quarter|installment_tier | 3 | 0.5% |
| rep | deep_confounded_null_mart | vintage_quarter|int_rate_tier | 54 | 8.2% |
| rep | deep_confounded_null_mart | vintage_quarter|internal_risk_tier | 1 | 0.2% |
| rep | deep_confounded_null_mart | vintage_quarter|loan_amnt_tier | 4 | 0.6% |
| rep | deep_confounded_null_mart | vintage_quarter|term | 23 | 3.5% |
| rep | deep_hidden_driver_null_mart | channel | 2 | 0.3% |
| rep | deep_hidden_driver_null_mart | channel|int_rate_tier | 1 | 0.2% |
| rep | deep_hidden_driver_null_mart | channel|internal_risk_tier | 2 | 0.3% |
| rep | deep_hidden_driver_null_mart | channel|vintage_quarter | 632 | 96.3% |
| rep | deep_hidden_driver_null_mart | vintage_quarter|channel | 19 | 2.9% |
| rep | deep_hidden_driver_signal_mart | channel | 1 | 0.2% |
| rep | deep_hidden_driver_signal_mart | channel|inq_band | 1 | 0.2% |
| rep | deep_hidden_driver_signal_mart | channel|int_rate_tier | 1 | 0.2% |
| rep | deep_hidden_driver_signal_mart | channel|internal_risk_tier | 1 | 0.2% |
| rep | deep_hidden_driver_signal_mart | channel|sub_grade_band | 1 | 0.2% |
| rep | deep_hidden_driver_signal_mart | channel|vintage_quarter | 575 | 87.7% |
| rep | deep_hidden_driver_signal_mart | vintage_quarter|channel | 76 | 11.6% |
| rep | deep_implausible_signal_mart | (none: vintage_quarter fallback) | 3 | 0.5% |
| rep | deep_implausible_signal_mart | purpose | 2 | 0.3% |
| rep | deep_implausible_signal_mart | revol_util_tier|vintage_quarter | 6 | 0.9% |
| rep | deep_implausible_signal_mart | sub_grade_band|grade | 1 | 0.2% |
| rep | deep_implausible_signal_mart | term|vintage_quarter | 1 | 0.2% |
| rep | deep_implausible_signal_mart | vintage_quarter | 514 | 78.4% |
| rep | deep_implausible_signal_mart | vintage_quarter|bureau_score_band | 42 | 6.4% |
| rep | deep_implausible_signal_mart | vintage_quarter|delinq_band | 2 | 0.3% |
| rep | deep_implausible_signal_mart | vintage_quarter|dti_decile | 2 | 0.3% |
| rep | deep_implausible_signal_mart | vintage_quarter|funded_amnt_tier | 1 | 0.2% |
| rep | deep_implausible_signal_mart | vintage_quarter|inq_band | 1 | 0.2% |
| rep | deep_implausible_signal_mart | vintage_quarter|installment_tier | 2 | 0.3% |
| rep | deep_implausible_signal_mart | vintage_quarter|int_rate_tier | 42 | 6.4% |
| rep | deep_implausible_signal_mart | vintage_quarter|internal_risk_tier | 3 | 0.5% |
| rep | deep_implausible_signal_mart | vintage_quarter|loan_amnt_tier | 3 | 0.5% |
| rep | deep_implausible_signal_mart | vintage_quarter|revol_util_tier | 17 | 2.6% |
| rep | deep_implausible_signal_mart | vintage_quarter|term | 14 | 2.1% |
| rep | deep_random_signal_mart | term|vintage_quarter | 39 | 5.9% |
| rep | deep_random_signal_mart | vintage_quarter | 193 | 29.4% |
| rep | deep_random_signal_mart | vintage_quarter|bureau_score_band | 31 | 4.7% |
| rep | deep_random_signal_mart | vintage_quarter|delinq_band | 1 | 0.2% |
| rep | deep_random_signal_mart | vintage_quarter|dti_decile | 6 | 0.9% |
| rep | deep_random_signal_mart | vintage_quarter|installment_tier | 2 | 0.3% |
| rep | deep_random_signal_mart | vintage_quarter|int_rate_tier | 31 | 4.7% |
| rep | deep_random_signal_mart | vintage_quarter|internal_risk_tier | 2 | 0.3% |
| rep | deep_random_signal_mart | vintage_quarter|loan_amnt_tier | 1 | 0.2% |
| rep | deep_random_signal_mart | vintage_quarter|revol_util_tier | 7 | 1.1% |
| rep | deep_random_signal_mart | vintage_quarter|term | 343 | 52.3% |
| rep | deep_seeded_multisignal_mart | bureau_score_band|vintage_quarter | 1 | 0.2% |
| rep | deep_seeded_multisignal_mart | grade|sub_grade_band | 3 | 0.5% |
| rep | deep_seeded_multisignal_mart | int_rate_tier|vintage_quarter | 2 | 0.3% |
| rep | deep_seeded_multisignal_mart | internal_risk_tier | 1 | 0.2% |
| rep | deep_seeded_multisignal_mart | internal_risk_tier|vintage_quarter | 1 | 0.2% |
| rep | deep_seeded_multisignal_mart | vintage_quarter | 215 | 32.8% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|annual_inc_quintile | 1 | 0.2% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|bureau_score_band | 233 | 35.5% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|delinq_band | 2 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|funded_amnt_tier | 2 | 0.3% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|inq_band | 9 | 1.4% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|installment_tier | 3 | 0.5% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|int_rate_tier | 141 | 21.5% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|internal_risk_tier | 21 | 3.2% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|loan_amnt_tier | 1 | 0.2% |
| rep | deep_seeded_multisignal_mart | vintage_quarter|term | 20 | 3.0% |

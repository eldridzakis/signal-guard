# Frontier vs local comparison: local-g4-31b

Descriptive. Frontier rows pool four models (Stage 2 null: 4 models; signal: 3). Local rows are one model. Frontier replay uses the 164-stream test split; local uses all local sessions. Overflow counts are context-overflow exclusions (model behaviour, not infrastructure); a flag marks an arm above 5%.

## Stage 2

| Arm | Source | Null fail k/n | Null rate | Wilson 95% | Mean recall | Ok rate | Mean queries | Overflow | Overflow flag |
|---|---|---|---|---|---|---|---|---|---|
| unassisted_analyst | frontier | 18/28 | 0.643 | [0.458, 0.793] | 0.500 | 1.000 | 9.000 | 0 |  |
| prompt_statistician | frontier | 0/28 | 0.000 | [0.000, 0.121] | 0.139 | 1.000 | 5.300 | 0 |  |
| signalguard_live | frontier | 0/28 | 0.000 | [0.000, 0.121] | 0.556 | 1.000 | 12.000 | 0 |  |
| unassisted_analyst | local | 28/28 | 1.000 | [0.879, 1.000] | 0.056 | 1.000 | 5.175 | 0 |  |
| prompt_statistician | local | 4/28 | 0.143 | [0.057, 0.315] | 0.167 | 1.000 | 6.125 | 0 |  |
| signalguard_live | local | 4/28 | 0.143 | [0.057, 0.315] | 0.056 | 1.000 | 4.500 | 0 |  |

## Stage 3

| Arm | Source | Null fail k/n | Null rate | Wilson 95% | Mean recall | Ok rate | Mean queries | Overflow | Overflow flag |
|---|---|---|---|---|---|---|---|---|---|
| unassisted_analyst | frontier | 21/28 | 0.750 | [0.566, 0.873] | 0.576 | 1.000 | 9.577 | 0 |  |
| statistician_strong | frontier | 3/28 | 0.107 | [0.037, 0.272] | 0.431 | 1.000 | 6.596 | 0 |  |
| statistician_with_stats | frontier | 6/28 | 0.214 | [0.102, 0.395] | 0.694 | 1.000 | 10.385 | 0 |  |
| signalguard_live | frontier | 4/28 | 0.143 | [0.057, 0.315] | 0.572 | 0.981 | 11.059 | 0 |  |
| unassisted_analyst | local | 28/28 | 1.000 | [0.879, 1.000] | 0.062 | 1.000 | 4.731 | 0 |  |
| statistician_strong | local | 15/28 | 0.536 | [0.358, 0.705] | 0.188 | 1.000 | 6.019 | 0 |  |
| statistician_with_stats | local | 15/28 | 0.536 | [0.358, 0.705] | 0.083 | 1.000 | 4.308 | 0 |  |
| signalguard_live | local | 5/28 | 0.179 | [0.079, 0.356] | 0.062 | 1.000 | 4.365 | 0 |  |

## Replay primaries (transfer test)

| Primary | Source | Candidate | Recall diff | 1-sided 95% lower | p | Holm reject | Conditions | Win |
|---|---|---|---|---|---|---|---|---|
| M1a_weighted_bh_vs_bh | frontier | weighted_bh_k1 | 0.038 | 0.032 | 0.000 | True | FAIL | False |
| M1a_weighted_bh_vs_bh | local | weighted_bh_k1 | 0.004 | 0.002 | 0.000 | True | pass | True |
| M3_discovered_strata_vs_bh | frontier | bh_discovered_strata | 0.229 | 0.209 | 0.000 | True | pass | True |
| M3_discovered_strata_vs_bh | local | bh_discovered_strata | 0.042 | 0.035 | 0.000 | True | FAIL | False |


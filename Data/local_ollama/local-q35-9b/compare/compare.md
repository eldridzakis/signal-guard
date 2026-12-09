# Frontier vs local comparison: local-q35-9b

Descriptive. Frontier rows pool four models (Stage 2 null: 4 models; signal: 3). Local rows are one model. Frontier replay uses the 164-stream test split; local uses all local sessions. Overflow counts are context-overflow exclusions (model behaviour, not infrastructure); a flag marks an arm above 5%.

## Stage 2

| Arm | Source | Null fail k/n | Null rate | Wilson 95% | Mean recall | Ok rate | Mean queries | Overflow | Overflow flag |
|---|---|---|---|---|---|---|---|---|---|
| unassisted_analyst | frontier | 18/28 | 0.643 | [0.458, 0.793] | 0.500 | 1.000 | 9.000 | 0 |  |
| prompt_statistician | frontier | 0/28 | 0.000 | [0.000, 0.121] | 0.139 | 1.000 | 5.300 | 0 |  |
| signalguard_live | frontier | 0/28 | 0.000 | [0.000, 0.121] | 0.556 | 1.000 | 12.000 | 0 |  |
| unassisted_analyst | local | 27/27 | 1.000 | [0.875, 1.000] | 0.194 | 1.000 | 10.525 | 0 |  |
| prompt_statistician | local | 5/27 | 0.185 | [0.082, 0.367] | 0.042 | 1.000 | 12.200 | 0 |  |
| signalguard_live | local | 5/27 | 0.185 | [0.082, 0.367] | 0.056 | 1.000 | 13.462 | 1 |  |

## Stage 3

| Arm | Source | Null fail k/n | Null rate | Wilson 95% | Mean recall | Ok rate | Mean queries | Overflow | Overflow flag |
|---|---|---|---|---|---|---|---|---|---|
| unassisted_analyst | frontier | 21/28 | 0.750 | [0.566, 0.873] | 0.576 | 1.000 | 9.577 | 0 |  |
| statistician_strong | frontier | 3/28 | 0.107 | [0.037, 0.272] | 0.431 | 1.000 | 6.596 | 0 |  |
| statistician_with_stats | frontier | 6/28 | 0.214 | [0.102, 0.395] | 0.694 | 1.000 | 10.385 | 0 |  |
| signalguard_live | frontier | 4/28 | 0.143 | [0.057, 0.315] | 0.572 | 0.981 | 11.059 | 0 |  |
| unassisted_analyst | local | 27/28 | 0.964 | [0.823, 0.994] | 0.208 | 1.000 | 9.788 | 0 |  |
| statistician_strong | local | 12/28 | 0.429 | [0.265, 0.609] | 0.201 | 1.000 | 17.000 | 0 |  |
| statistician_with_stats | local | 9/27 | 0.333 | [0.186, 0.522] | 0.278 | 0.981 | 16.314 | 0 |  |
| signalguard_live | local | 8/27 | 0.296 | [0.159, 0.485] | 0.043 | 1.000 | 14.320 | 2 |  |

## Replay primaries (transfer test)

| Primary | Source | Candidate | Recall diff | 1-sided 95% lower | p | Holm reject | Conditions | Win |
|---|---|---|---|---|---|---|---|---|
| M1a_weighted_bh_vs_bh | frontier | weighted_bh_k1 | 0.038 | 0.032 | 0.000 | True | FAIL | False |
| M3_discovered_strata_vs_bh | frontier | bh_discovered_strata | 0.229 | 0.209 | 0.000 | True | pass | True |


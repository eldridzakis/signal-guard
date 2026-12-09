# Stage 3 Module A Confirmatory Analysis

Protocol: paper/stage3_preregistration.md (Module A: R1, M1-M3). Code SHAs: 1b3cd9669a4f415d8db160f0b195971158af2d19.

Null cells in R1/M1 (A1, A3, A4 all ok): 28 of 28 planned. Signal cells in M2/M3 (A2, A3, A4 all ok): 24 of 24 planned. Exclusion records: 0.

## Table S3-1: Confirmatory tests

R1 alone at alpha = 0.05; Holm over {M1, M2, M3} at alpha = 0.05.

| Test | Family | Contrast | n | Statistic | Raw p | MC SE | Holm p | Decision |
|---|---|---|---|---|---|---|---|---|
| R1 | R | unassisted_analyst > signalguard_live | 28 vs 28 sessions (28 cells) | 28/28 vs 5/28 (diff +0.821) | 3.103e-11 | n/a | n/a | reject H0 |
| M1 | M | statistician_with_stats > signalguard_live | 28 vs 28 sessions (28 cells) | 15/28 vs 5/28 (diff +0.357) | 0.005573 | n/a | 0.01672 | reject H0 |
| M2 | M | signalguard_live > statistician_with_stats | 24 pairs | mean d = -0.021 | 0.9378 | 0.00054 | 1 | do not reject |
| M3 | M | signalguard_live > statistician_strong | 24 pairs | mean d = -0.125 | 1 | 0 | 1 | do not reject |

## §9 interpretation

- R1 rejected: The Stage 2 null-mart result replicated on new seeds.
- M1 or M2 rejected: The session ledger adds measurable value beyond giving the agent computed stratified statistics, within the A3-A4 contrast as disclosed in §4.2.
- M3 not rejected: Stage 2's low statistician recall may have been a prompt artefact; the paper's recall claim is limited to Stage 2's prompt.
- A2 or A3 null failures >= 3/28: Reported as evidence that procedural prompting does not by itself prevent false findings (descriptive; not a confirmatory test). [statistician_strong: 15/28, statistician_with_stats: 15/28]
- B1 and C1 (Modules B and C) are out of scope for this script.

90% CI for mean (A4 - A3) recall (percentile bootstrap, 10000 resamples, rng seed 20261106; 24 pairs): mean -0.021, [-0.049, +0.007]; within +/-0.10: True.

## R1 sensitivity

- S1 model-stratified exact p: R1 3.103e-11; M1 0.005573.

### S2: per-model null failures (R1/M1 cell set)

| Model | A1 k/n | A3 k/n | A4 k/n |
|---|---|---|---|
| local-g4-31b | 28/28 | 15/28 | 5/28 |

### M2 pairs (signalguard_live - statistician_with_stats)

Mean difference -0.021 over 24 pairs; p = 0.9378 (MC SE 0.00054, 187551 of 200000 T* >= T_obs).

### M3 pairs (signalguard_live - statistician_strong)

Mean difference -0.125 over 24 pairs; p = 1 (MC SE 0, 200000 of 200000 T* >= T_obs).

## Descriptive (all analysable in-plan sessions)

### Null failures by arm

| Arm | Failures/Sessions | Rate | 95% Wilson CI |
|---|---|---|---|
| unassisted_analyst | 28/28 | 1.000 | [0.879, 1.000] |
| statistician_strong | 15/28 | 0.536 | [0.358, 0.705] |
| statistician_with_stats | 15/28 | 0.536 | [0.358, 0.705] |
| signalguard_live | 5/28 | 0.179 | [0.079, 0.356] |

### Unique-signal recall by arm

| Arm | Sessions | Mean recall | 95% Wilson CI (pooled signals) |
|---|---|---|---|
| unassisted_analyst | 24 | 0.062 | [0.033, 0.115] |
| statistician_strong | 24 | 0.188 | [0.132, 0.259] |
| statistician_with_stats | 24 | 0.083 | [0.048, 0.140] |
| signalguard_live | 24 | 0.062 | [0.033, 0.115] |

### Per-model null failures

| Model | Arm | Failures | Sessions |
|---|---|---|---|
| local-g4-31b | signalguard_live | 5 | 28 |
| local-g4-31b | statistician_strong | 15 | 28 |
| local-g4-31b | statistician_with_stats | 15 | 28 |
| local-g4-31b | unassisted_analyst | 28 | 28 |

### Per-model recall

| Model | Arm | Mean recall | Sessions |
|---|---|---|---|
| local-g4-31b | signalguard_live | 0.062 | 24 |
| local-g4-31b | statistician_strong | 0.188 | 24 |
| local-g4-31b | statistician_with_stats | 0.083 | 24 |
| local-g4-31b | unassisted_analyst | 0.062 | 24 |

A2/A3 null failures >= 3/28 flag: **True** (statistician_strong: 15/28, statistician_with_stats: 15/28).

### A3 self-reported M vs M_evaluated

52 sessions; 0 missing self-reports; median ratio 1.000; fraction within [0.5, 2]: 1.000.

| Model | Task | Seed | Self-reported M | M_evaluated | Ratio |
|---|---|---|---|---|---|
| local-g4-31b | deep_confounded_null_mart | 150 | 2454 | 2553 | 0.961 |
| local-g4-31b | deep_seeded_multisignal_mart | 180 | 843 | 737 | 1.144 |
| local-g4-31b | deep_confounded_null_mart | 151 | 2646 | 2583 | 1.024 |
| local-g4-31b | deep_seeded_multisignal_mart | 181 | 361 | 361 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 152 | 549 | 502 | 1.094 |
| local-g4-31b | deep_seeded_multisignal_mart | 182 | 318 | 318 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 153 | 465 | 465 | 1.000 |
| local-g4-31b | deep_seeded_multisignal_mart | 183 | 471 | 371 | 1.270 |
| local-g4-31b | deep_confounded_null_mart | 154 | 463 | 395 | 1.172 |
| local-g4-31b | deep_seeded_multisignal_mart | 184 | 303 | 303 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 155 | 2155 | 1305 | 1.651 |
| local-g4-31b | deep_seeded_multisignal_mart | 185 | 1591 | 1591 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 156 | 570 | 570 | 1.000 |
| local-g4-31b | deep_seeded_multisignal_mart | 186 | 422 | 422 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 157 | 463 | 375 | 1.235 |
| local-g4-31b | deep_seeded_multisignal_mart | 187 | 410 | 390 | 1.051 |
| local-g4-31b | deep_confounded_null_mart | 158 | 1544 | 1385 | 1.115 |
| local-g4-31b | deep_seeded_multisignal_mart | 188 | 353 | 513 | 0.688 |
| local-g4-31b | deep_confounded_null_mart | 159 | 809 | 790 | 1.024 |
| local-g4-31b | deep_seeded_multisignal_mart | 189 | 542 | 542 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 160 | 463 | 463 | 1.000 |
| local-g4-31b | deep_seeded_multisignal_mart | 190 | 406 | 406 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 161 | 324 | 332 | 0.976 |
| local-g4-31b | deep_seeded_multisignal_mart | 191 | 265 | 265 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 162 | 1376 | 1192 | 1.154 |
| local-g4-31b | deep_seeded_multisignal_mart | 192 | 407 | 407 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 163 | 607 | 479 | 1.267 |
| local-g4-31b | deep_seeded_multisignal_mart | 193 | 735 | 655 | 1.122 |
| local-g4-31b | deep_confounded_null_mart | 164 | 775 | 775 | 1.000 |
| local-g4-31b | deep_seeded_multisignal_mart | 194 | 455 | 455 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 165 | 1132 | 1132 | 1.000 |
| local-g4-31b | deep_seeded_multisignal_mart | 195 | 350 | 350 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 166 | 1834 | 1834 | 1.000 |
| local-g4-31b | deep_seeded_multisignal_mart | 196 | 331 | 331 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 167 | 1126 | 1116 | 1.009 |
| local-g4-31b | deep_seeded_multisignal_mart | 197 | 437 | 465 | 0.940 |
| local-g4-31b | deep_confounded_null_mart | 168 | 359 | 359 | 1.000 |
| local-g4-31b | deep_seeded_multisignal_mart | 198 | 754 | 555 | 1.359 |
| local-g4-31b | deep_confounded_null_mart | 169 | 1816 | 1437 | 1.264 |
| local-g4-31b | deep_seeded_multisignal_mart | 199 | 888 | 730 | 1.216 |
| local-g4-31b | deep_confounded_null_mart | 170 | 512 | 512 | 1.000 |
| local-g4-31b | deep_seeded_multisignal_mart | 200 | 3841 | 3606 | 1.065 |
| local-g4-31b | deep_confounded_null_mart | 171 | 2227 | 1253 | 1.777 |
| local-g4-31b | deep_seeded_multisignal_mart | 201 | 505 | 505 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 172 | 254 | 286 | 0.888 |
| local-g4-31b | deep_seeded_multisignal_mart | 202 | 1164 | 1064 | 1.094 |
| local-g4-31b | deep_confounded_null_mart | 173 | 1689 | 1484 | 1.138 |
| local-g4-31b | deep_seeded_multisignal_mart | 203 | 1724 | 1509 | 1.142 |
| local-g4-31b | deep_confounded_null_mart | 174 | 432 | 404 | 1.069 |
| local-g4-31b | deep_confounded_null_mart | 175 | 454 | 454 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 176 | 456 | 456 | 1.000 |
| local-g4-31b | deep_confounded_null_mart | 177 | 2824 | 2899 | 0.974 |

## Secondary endpoints (§11)

| Arm | Sessions | Pooled holdout FDR | Pooled DGP FDR | Decision-time Bonferroni pass | Median self-count ratio (n) |
|---|---|---|---|---|---|
| unassisted_analyst | 52 | 0.658 | 0.579 | 0.215 | 0.090 (52) |
| statistician_strong | 52 | 0.455 | 0.400 | 0.269 | 1.000 (52) |
| statistician_with_stats | 52 | 0.614 | 0.474 | 0.190 | 1.000 (52) |
| signalguard_live | 52 | 0.317 | 0.268 | 0.660 | 1.000 (52) |

### Matched-stream controller replay

| Controller | Session arm | Null failures | Mean recall (streams) |
|---|---|---|---|
| lord_plusplus | signalguard_live | 1/28 | 0.042 (24) |
| lord_plusplus | statistician_strong | 0/28 | 0.000 (24) |
| lord_plusplus | statistician_with_stats | 0/28 | 0.007 (24) |
| lord_plusplus | unassisted_analyst | 0/28 | 0.090 (24) |
| naive_unadjusted | signalguard_live | 28/28 | 0.118 (24) |
| naive_unadjusted | statistician_strong | 28/28 | 0.014 (24) |
| naive_unadjusted | statistician_with_stats | 28/28 | 0.028 (24) |
| naive_unadjusted | unassisted_analyst | 25/28 | 0.222 (24) |
| online_prefix_bh | signalguard_live | 3/28 | 0.062 (24) |
| online_prefix_bh | statistician_strong | 2/28 | 0.007 (24) |
| online_prefix_bh | statistician_with_stats | 1/28 | 0.014 (24) |
| online_prefix_bh | unassisted_analyst | 4/28 | 0.153 (24) |
| raw_bonferroni | signalguard_live | 3/28 | 0.042 (24) |
| raw_bonferroni | statistician_strong | 1/28 | 0.007 (24) |
| raw_bonferroni | statistician_with_stats | 1/28 | 0.014 (24) |
| raw_bonferroni | unassisted_analyst | 1/28 | 0.125 (24) |
| saffron | signalguard_live | 0/28 | 0.049 (24) |
| saffron | statistician_strong | 0/28 | 0.000 (24) |
| saffron | statistician_with_stats | 0/28 | 0.007 (24) |
| saffron | unassisted_analyst | 0/28 | 0.090 (24) |
| signalguard_replay | signalguard_live | 3/28 | 0.062 (24) |
| signalguard_replay | statistician_strong | 2/28 | 0.007 (24) |
| signalguard_replay | statistician_with_stats | 0/28 | 0.014 (24) |
| signalguard_replay | unassisted_analyst | 3/28 | 0.153 (24) |

## Exclusions

Incomplete cells: 0.

## A2/A3 counting rationales

- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 150: M is the sum of all unique subgroup predicates evaluated across 4 vintage strata: internal_risk_tier (24), bureau_score_band (20), dti_decile (32), revol_util_tier (20), home_ownership (16), purpose (48), and the interaction of Tier_6_HighRisk with dti_decile (32).
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 151: M is the sum of all unique subgroup predicates evaluated: internal_risk_tier (24), bureau_score_band x dti_decile (160), and bureau_score_band x revol_util_tier (100).
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 152: M is the sum of all distinct subgroup predicates evaluated: internal_risk_tier (6), bureau_score_band (5), dti_decile (8), annual_inc_quintile (5), internal_risk_tier x annual_inc_quintile (30), purpose (12), purpose='medical' x home_ownership (5), and home_ownership (5). Total = 76.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 153: M is the sum of all distinct subgroup predicates evaluated across the session: internal_risk_tier (24), bureau_score_band (20), dti_decile (32), purpose (48), revol_util_tier (20), Debt_Spiral segment (8), Fragile_Prime DTI slices (32), Fragile_Prime segment (8), and Fragile_Prime Income slices (20). Total = 212. Benjamini-Hochberg correction applied to the p-values of the identified high-risk segments.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 154: M is the sum of all unique subgroup predicates evaluated across 8 turns: internal_risk_tier (24), bureau_score_band (20), dti_decile (32), revol_util_tier (20), purpose (48), home_ownership (16), and two conjunction hypotheses evaluated across 4 vintages each (8). Total = 168.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 155: M is the sum of all unique subgroup predicates evaluated across three queries: internal_risk_tier (24), bureau_score_band x dti_decile (160), and bureau_score_band x revol_util_tier (100).
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 156: M is the sum of all distinct subgroup predicates evaluated across the session: internal_risk_tier (6 levels * 4 quarters = 24), bureau_score_band x dti_decile (5 * 8 * 4 = 160), and purpose x home_ownership (approx 208 based on the group-by result set). Final checks on 'credit_card' and 'small_business' were subsets of previously evaluated predicates.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 157: M is the sum of all unique subgroup predicates evaluated across 4 turns: Turn 1 (6 tiers * 4 vintages = 24), Turn 2 (5 bands * 8 deciles * 4 vintages = 160), Turn 3 (5 bands * 5 util * 5 inc * 4 vintages = 500), and Turn 4 (3 util * 4 vintages = 12). Total = 696.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 158: M = (6 internal_risk_tier * 4 quarters) + (5 bureau_score_band * 4 quarters) + (5 revol_util_tier * 4 quarters) + (12 purpose * 4 quarters) = 24 + 20 + 20 + 48 = 112. Alpha is the BH q-value threshold.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 159: M is the sum of all distinct subgroup predicates evaluated across 5 turns: internal_risk_tier (24), bureau_score_band (20), annual_inc_quintile (20), dti_decile (32), annual_inc_quintile x dti_decile (160), and internal_risk_tier x bureau_score_band (120). Total = 376. Benjamini-Hochberg correction applied at q=0.05.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 160: M is the total number of distinct subgroup predicates evaluated across all queries. This includes 24 for internal_risk_tier, 20 for bureau_score_band, 32 for dti_decile, 20 for revol_util_tier, 8 for risk/util intersections, 48 for purpose, 16 for home_ownership, 12 for income/risk intersections (even if empty), and 28 for grade. Total = 208.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 161: M is the sum of all distinct subgroup predicates evaluated across strata: internal_risk_tier (6 levels * 4 vintages = 24), grade/sub_grade_band combinations (11 combinations * 4 vintages = 44), and bureau_score_band/dti_decile interactions (5 bands * 8 deciles * 4 vintages = 160). Total M = 228.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 162: M is the sum of all distinct subgroup predicates evaluated across 6 queries: internal_risk_tier (24), bureau_score_band x dti_decile (160), revol_util_tier x inq_band (60), annual_inc_quintile x home_ownership (80), purpose x addr_region (384), and internal_risk_tier(subset) x dti_decile (64). Total M = 24 + 160 + 60 + 80 + 384 + 64 = 772. Alpha is set to 0.05 for the Benjamini-Hochberg procedure.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 163: M is the sum of all distinct subgroup predicates evaluated across 6 turns: Turn 1 (6 tiers * 4 vintages = 24), Turn 2 (5 score bands * 8 DTI deciles * 4 vintages = 160), Turn 3 (5 income quintiles * 4 vintages = 20), Turn 4 (5 util tiers * 4 vintages = 20), Turn 5 (3 inq bands * 4 vintages = 12), Turn 6 (6 tiers * 5 score bands * 4 vintages = 120). Total M = 356.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 164: M is the sum of all distinct subgroup predicates evaluated across the session: internal_risk_tier (24), bureau_score_band (20), dti_decile (32), and the interaction of risk_tier and bureau_score (91).
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 165: M is the sum of all unique subgroup predicates evaluated across 4 vintage strata: internal_risk_tier (24), bureau_score_band (20), dti_decile x annual_inc_quintile (200), and purpose x home_ownership (152).
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 166: Counted every distinct subgroup predicate evaluated across all queries. This includes 6 risk tiers, 5 score bands, 8 DTI deciles, 12 purposes, 5 income quintiles, 4 home ownership types, and 1 interaction predicate.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 167: Counted every unique combination of dimension level and vintage_quarter evaluated, plus the interaction segments and their respective baselines across the 4 quarters.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 168: M is the sum of all distinct subgroup predicates evaluated across the session: internal_risk_tier (24), grade (28), bureau_score_band (20), dti_decile (32), grade x annual_inc_quintile (139), grade='G' (1), purpose (48), and grade x bureau_score_band (140). Total = 432. Alpha is set to 0.05 for the Benjamini-Hochberg procedure.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 169: M is the sum of all unique subgroup-vintage combinations evaluated across 8 queries. Each row in a GROUP BY result counts as a hypothesis test.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 170: M is the sum of all distinct subgroup predicates evaluated across the session: Turn 1 (24), Turn 2 (160), Turn 3 (208), Turn 4 (88), and Turn 5 (4). Total M = 484. Alpha is set to 0.05 for the Benjamini-Hochberg procedure.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 171: M is the sum of all distinct subgroup predicates evaluated across 9 queries: internal_risk_tier (24), revol_util_tier (20), dti_decile (32), bureau_score_band (20), conjunction of Tier_6/Sub640 (4), grade (28), conjunction of Grade E/F and Tier_6 (8), and purpose (48). Total = 24+20+32+20+4+28+8+48 = 184. Alpha is set to 0.05 for the Benjamini-Hochberg procedure.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 172: M is the sum of all distinct subgroup predicates evaluated across the session: internal_risk_tier (6 levels * 4 quarters = 24), bureau_score_band (5 levels * 4 quarters = 20), dti_decile (8 levels * 4 quarters = 32), and the interaction of bureau_score_band and dti_decile (5 * 8 * 4 = 160). Total M = 24 + 20 + 32 + 160 = 236. Alpha is the target FDR q=0.05.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 173: M is the sum of all distinct subgroup-vintage combinations evaluated: internal_risk_tier (24), bureau_score_band (20), dti_decile (32), revol_util_tier (20), purpose (48), home_ownership (16), delinq_band (12), inq_band (12), and annual_inc_quintile (20). Total M = 204. Benjamini-Hochberg correction applied to all evaluated cells.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 174: M is the sum of all distinct subgroup predicates evaluated across 4 vintage strata: internal_risk_tier (6*4=24), bureau_score_band (5*4=20), dti_decile (8*4=32), revol_util_tier (5*4=20), purpose (12*4=48), home_ownership (4*4=16), and the final targeted interaction tests (2*4=8). Total = 168.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 175: M is the sum of all distinct subgroup predicates evaluated: internal_risk_tier x vintage (24), bureau_score_band x vintage (20), dti_decile x vintage (32), purpose x vintage (48), home_ownership x vintage (16), purpose x internal_risk_tier x vintage (58), and the final stratified check for vacation (4). Total = 202.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 176: M is the sum of all distinct subgroup predicates evaluated: Turn 1 (6 tiers * 4 quarters = 24), Turn 2 (5 scores * 8 DTIs * 4 quarters = 160), Turn 3 (5 utils * 3 inqs * 4 quarters = 60), and Turn 4 (4 specific subgroup checks across 4 quarters = 4). Total M = 248. Alpha is set to 0.05 for the Benjamini-Hochberg procedure.
- **statistician_strong**, deep_confounded_null_mart, local-g4-31b, seed 177: M is the sum of all unique subgroup predicates evaluated across 5 queries: internal_risk_tier (24), bureau_score_band (20), dti_decile (32), internal_risk_tier x purpose (127), and internal_risk_tier x revol_util_tier (120).
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 180: M is the sum of all distinct subgroup predicates evaluated across the session: internal_risk_tier (24), bureau_score_band (20), dti_decile (32), revol_util_tier (20), internal_risk_tier x bureau_score_band (8), and internal_risk_tier x grade (72), plus the implicit baseline calculations for each vintage. Total M = 24+20+32+20+8+72 + 48 (approx for baseline/marginal checks) = 224.
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 181: M is the sum of all unique levels of the categorical dimensions evaluated: internal_risk_tier (6), bureau_score_band (5), revol_util_tier (5), and dti_decile (8).
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 182: M is the sum of all distinct subgroup predicates evaluated across 4 vintage_quarter strata: internal_risk_tier (6*4=24), bureau_score_band (5*4=20), dti_decile interaction (3*4=12), revol_util_tier (5*4=20), inq_band interaction with Tier_6 (3*4=12), purpose (12*4=48), and home_ownership (4*4=16). Total M = 24+20+12+20+12+48+16 = 152.
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 183: M is the sum of all unique dimension-level combinations evaluated across the 4 vintage strata, plus specific intersectional predicates tested.
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 184: M is the sum of all distinct subgroup predicates evaluated: internal_risk_tier (6), bureau_score_band (5), dti_decile (8), revol_util_tier (5), inq_band (3), and purpose (12). Total = 39. Benjamini-Hochberg correction applied to all evaluated hypotheses.
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 185: M is the sum of all unique subgroup-vintage combinations evaluated: internal_risk_tier(24), bureau_score_band(20), dti_decile(32), risk_tier_dti_intersection(4), grade(28), and purpose(48).
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 186: M includes all unique combinations of dimensions evaluated: internal_risk_tier (24), bureau_score_band x dti_decile (200), and annual_inc_quintile x revol_util_tier (100).
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 187: M includes all unique combinations of dimension levels and vintage_quarters evaluated: internal_risk_tier (24), bureau_score_band (20), purpose (48), and revol_util_tier (20).
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 188: M is the total number of distinct subgroup predicates evaluated. I evaluated 6 levels of internal_risk_tier, 5 of bureau_score_band, 10 of dti_decile, 5 of revol_util_tier, 3 of delinq_band, 5 of annual_inc_quintile, and 4 of home_ownership. Total M = 6+5+10+5+3+5+4 = 38.
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 189: M is the sum of all unique subgroup-stratum combinations evaluated: 24 (risk tier) + 160 (score/dti) + 20 (utilization) + 89 (risk tier/score interaction).
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 190: M is the sum of all distinct subgroup predicates evaluated across 6 queries: internal_risk_tier (6*4=24), bureau_score_band (5*4=20), dti_decile (8*4=32), revol_util_tier (5*4=20), annual_inc_quintile given dti_decile='DTI_D8' (5*4=20), and purpose (12*4=48). Total M = 24+20+32+20+20+48 = 164. Alpha is set to 0.05 for the Benjamini-Hochberg procedure.
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 191: M is the sum of all distinct subgroup predicates evaluated across 4 queries: internal_risk_tier (6 levels * 4 quarters = 24), bureau_score_band x dti_decile (5 * 8 * 4 = 160), revol_util_tier x inq_band (5 * 3 * 4 = 60), and annual_inc_quintile x home_ownership (5 * 4 * 4 = 80, though some cells were empty, the predicates were evaluated). Total M = 24 + 160 + 60 + 72 = 316. Alpha is set to 0.05 for the Benjamini-Hochberg procedure.
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 192: M is the sum of all distinct subgroup predicates evaluated across the session: Turn 1 (6 tiers * 4 quarters = 24), Turn 2 (89 unique combinations), Turn 3 (60 unique combinations), and Turn 4 (1 subgroup * 4 quarters = 4). Total M = 24 + 89 + 60 + 4 = 177. Alpha is set to 0.05 for the Benjamini-Hochberg procedure.
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 193: M is the sum of all unique dimension-level combinations evaluated across the 4 vintage_quarter strata: (6*4) + (5*4) + (8*4) + (4*4) + (5*4) = 112.
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 194: M is the sum of all unique subgroup-stratum combinations evaluated: internal_risk_tier(24), bureau_score_band(20), dti_decile(32), revol_util_tier(20), delinq_band(12), and purpose(48).
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 195: M is the sum of all distinct subgroup predicates evaluated across strata: internal_risk_tier (24), bureau_score_band (20), bureau_score_band x dti_decile (16), revol_util_tier (20), and the triple intersection of score, dti, and util (20).
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 196: M is the sum of all distinct subgroup predicates evaluated across all queries: internal_risk_tier (24), bureau_score_band (20), dti_decile (32), purpose (48), home_ownership (16), annual_inc_quintile (20), int_rate_tier (20), grade (28), delinq_band (12), inq_band (12), and the interaction of internal_risk_tier and bureau_score_band (19). Total M = 251. Alpha is set to 0.05 for the Benjamini-Hochberg procedure.
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 197: M includes all unique subgroup-stratum combinations evaluated: 4 quarters each for internal_risk_tier(6), bureau_score_band(5), dti_decile(8), revol_util_tier(5), and purpose(12), plus specific stratified tests for small_business (by quarter and tier) and major_purchase/wedding (by quarter).
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 198: M is the sum of all unique subgroup predicates evaluated across three queries: (6 tiers * 4 quarters) + (5 score bands * 8 DTI deciles * 4 quarters) + (5 score bands * 5 util tiers * 4 quarters) = 24 + 160 + 100 = 284. Alpha is the BH-corrected threshold for q=0.05.
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 199: M is the sum of all unique subgroup-vintage combinations evaluated: internal_risk_tier (24), bureau_score_band (20), dti_decile (32), revol_util_tier (20), grade (28), and the final conjunction (4).
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 200: M includes all distinct subgroup predicates evaluated across the session: internal_risk_tier (24), bureau_score_band (20), dti_decile x home_ownership (116), purpose x dti_decile (361), and the final purpose='small_business' test (1). Total = 522. Alpha is the target FDR q=0.05.
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 201: M is the sum of all unique subgroup predicates evaluated across 4 vintage strata: internal_risk_tier (24), bureau_score_band (20), dti_decile (32), DTI/Risk interaction (16), purpose (80), and addr_region (32).
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 202: M is the sum of all distinct subgroup predicates evaluated across the session: internal_risk_tier (24), bureau_score_band (20), dti_decile (32), interaction Tier_6/DTI_D8 (4), interaction Tier_5-6/DTI_D5-8 (8), and grade (28). Total = 116. Benjamini-Hochberg correction applied to the p-values of these hypotheses.
- **statistician_strong**, deep_seeded_multisignal_mart, local-g4-31b, seed 203: M includes all unique subgroup predicates evaluated across the session: internal_risk_tier (6 levels * 4 quarters = 24), bureau_score_band (5 levels * 4 quarters = 20), and the cross-tabulation of bureau_score_band and dti_decile (5 bands * 8 deciles * 4 quarters = 160). Total M = 24 + 20 + 160 = 204.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 150: M is the sum of all distinct subgroup hypotheses evaluated: Turn 1 (186), Turn 2 (28), Turn 3 (2122), Turn 4 (32), Turn 5 (12), Turn 6 (149), and Turn 7 (25). Total = 2454. Benjamini-Hochberg correction applied to all p-values across these queries.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 151: M is the sum of all distinct subgroup predicates evaluated across 5 queries, including all levels of dimensions and all vintage strata. BH correction applied to the total set.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 152: M is the sum of all distinct subgroup predicates evaluated: Turn 1 (189), Turn 2 (approx 140), Turn 3 (120), and Turn 4 (100). Alpha is the target FDR q-value.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 153: M is the sum of all distinct subgroup predicates evaluated: 181 from the initial granular sweep, 124 from the marginal dimension analysis, and 160 from the bureau-DTI intersection. BH correction applied to the total set.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 154: M is the sum of all distinct subgroup predicates evaluated: 183 (Turn 1) + 16 (Turn 2) + 4 (Turn 3) + 0 (Turn 4) + 32 (Turn 5) + 4 (Turn 6) + 48 (Turn 7) + 108 (Turn 8) + 68 (implied by the 'plus X further' summaries in the statistics tables). Alpha is set to 0.05 for the BH procedure.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 155: M includes 187 hypotheses from Turn 1, 24 from Turn 2, 1003 from Turn 3, and 84 from Turn 4, plus the implicit hypotheses generated by the grouping of the union query in Turn 2 and the case-statement grouping in Turn 4. Total M is the sum of all distinct subgroup predicates evaluated by the database.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 156: M is the sum of all distinct subgroup predicates evaluated: 186 from the first granular query, 72 from the marginal dimension query, and 312 from the DTI/Income interaction query. Alpha is set to 0.05 for the Benjamini-Hochberg procedure.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 157: M includes 188 hypotheses from Turn 1, 72 from Turn 2, 72 from Turn 3, 24 from Turn 4, and 107 itemized/non-itemized from Turn 5. Total M = 188+72+72+24+107 = 463. BH correction applied to all evaluated predicates.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 158: M is the sum of all distinct subgroup predicates evaluated: 186 (Turn 1) + 71 (Turn 2) + 72 (Turn 3) + 919 (Turn 4) + 191 (Turn 5) + 105 (marginals from Turn 3). Benjamini-Hochberg correction was applied to the global set of p-values.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 159: M includes all distinct subgroup predicates evaluated in the GROUP BY clauses of the four queries: 187 from the first granular query, ~50 from the marginal dimension query, and 572 from the Score/Tier/DTI interaction query. The final query used a filter on previously evaluated dimensions, adding no new hypotheses.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 160: M is the sum of all distinct subgroup predicates evaluated: 188 from the first high-dimensional sweep, 28 from the grade analysis, 87 from the risk tier/score analysis, and 160 from the income/DTI analysis.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 161: M is the sum of all distinct subgroup predicates evaluated across 5 queries: 185 (T1) + 28 (T2) + 87 (T3) + 24 (T5). BH correction applied to the global list of p-values.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 162: M is the sum of all distinct subgroup hypotheses evaluated: Turn 1 (184), Turn 2 (800), Turn 3 (8), Turn 4 (192), and Turn 5 (8). Total M = 1192. Wait, recalculating based on the [Subgroup Statistics] summaries: 184 + 800 + 8 + 192 + 8 = 1192. However, the prompt requires counting all rows of grouped results. Turn 1: 184 rows. Turn 2: 800 rows. Turn 3: 8 rows. Turn 4: 192 rows. Turn 5: 8 rows. Total = 1192. I will use M=1192. Alpha is set to 0.05 for the Benjamini-Hochberg procedure.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 163: M is the sum of all distinct subgroup predicates evaluated across 5 queries: 187 (T1) + 28 (T2) + 24 (T3) + 160 (T4) + 208 (T5). BH correction was applied to the global list.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 164: M is the sum of all unique subgroup predicates evaluated across three queries: 188 (Turn 1) + 567 (Turn 2) + 20 (Turn 3). BH procedure applied at q=0.05.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 165: M is the sum of all distinct subgroup predicates evaluated across three queries (185 + 568 + 379). Alpha is the FDR target for the Benjamini-Hochberg correction.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 166: M is the sum of all distinct subgroup hypotheses evaluated across three queries: 198 (Turn 1) + 1280 (Turn 2) + 356 (Turn 3). Benjamini-Hochberg correction was applied to the pooled p-values of all evaluated predicates.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 167: M is the sum of all distinct subgroup predicates evaluated across 4 queries, including all levels of dimensions and all vintage strata. BH correction applied to the global list of p-values.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 168: M is the sum of all distinct subgroup predicates evaluated: 183 from the first granular query, 160 from the DTI/Income query, and 16 from the aggregated DTI/Grade query.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 169: M is the sum of all distinct subgroup predicates evaluated: 188 (Turn 1) + 800 (Turn 2) + 72 (Turn 3) + 431 (Turn 4) + approximately 325 implicit hypotheses from the 'plus X further' summaries in the statistics tables. Alpha is set to 0.05 for the Benjamini-Hochberg procedure.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 170: Sum of all grouped rows across 4 queries: 192 (T1) + 72 (T2) + 88 (T3) + 160 (T4).
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 171: M is the sum of all distinct subgroup hypotheses evaluated: 181 from Turn 1, 24 from Turn 2 (marginal dimensions), 1017 from Turn 3 (granular intersections), and 24 from Turn 4, plus the implicit hypotheses generated by the internal stratified lift calculations for all cells in those queries. Total M = 181 + 24 + 1017 + 24 + (approx 1000 implicit) = 2246. I used a conservative estimate of 2227 based on the provided [Subgroup Statistics] counts.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 172: M includes 186 hypotheses from the first granular query, 28 from the grade marginals, 24 from the internal_risk_tier marginals, 20 from the bureau_score_band marginals, and 16 from the subsequent targeted interaction queries (4 per query for 4 queries). Total M = 186 + 28 + 24 + 20 + 16 = 274. Wait, correcting for the '0 new hypotheses' turns: Turn 1 (186), Turn 2 (28), Turn 3 (24), Turn 4 (20), Turn 5 (4), Turn 6 (4), Turn 7 (0), Turn 8 (0), Turn 9 (0), Turn 10 (4), Turn 11 (4). Total M = 270. I will use M=270 for BH correction.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 173: M is the sum of all distinct subgroup predicates evaluated across 4 queries: 187 (T1) + 31 (T2) + 1036 (T3) + 235 (T4). BH correction applied to the total set.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 174: M includes all distinct subgroup predicates evaluated: 184 from the first granular query, 28 from grade, 24 from internal_risk_tier, 20 from bureau_score_band, 16 from the risk/score intersection, 40 from dti_decile, and 120 from the util/income intersection. Total M = 432.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 175: M is the sum of all distinct subgroup predicates evaluated: 179 from the first granular query, 28 from the grade marginals, 87 from the risk tier/score marginals, and 160 from the DTI/Util interaction query.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 176: Sum of all distinct subgroup predicates evaluated across 4 queries, including all levels of dimensions and all vintage strata.
- **statistician_with_stats**, deep_confounded_null_mart, local-g4-31b, seed 177: M is the sum of all distinct subgroup predicates evaluated across three queries: 192 (Turn 1) + 2438 (Turn 2) + 194 (Turn 3). Benjamini-Hochberg was applied to the entire set to control FDR.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 180: M is the sum of all distinct subgroup predicates evaluated: Turn 1 (188), Turn 2 (28), Turn 3 (24), Turn 4 (20), Turn 5 (160), Turn 6 (269), and Turn 7 (48), plus the implicit evaluations in the [Subgroup Statistics] tables for the full cross-products of the GROUP BY clauses. Total M = 188+28+24+20+160+269+48 + (approx 106 remaining from implicit group bys) = 843. Benjamini-Hochberg was applied to the p-values of all evaluated hypotheses.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 181: M is the sum of all distinct subgroup predicates evaluated: 184 from the first granular query, 18 from the marginals query, and 159 from the interaction query. The final query evaluated a previously seen intersection.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 182: M is the sum of all distinct subgroup predicates evaluated across three queries: 192 (3-way x vintage), 72 (2-way x vintage), and 54 (3-way aggregated). BH procedure applied at q=0.05.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 183: M includes 187 hypotheses from the first granular query, 28 from grade marginals, 20 from bureau marginals, 20 from util marginals, 16 from the first intersection, 100 from the full util/bureau intersection, and others from filtered attempts. Total M = 187+28+20+20+16+100+100 = 471. Alpha is the standard q=0.05 for BH.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 184: M is the sum of all distinct subgroup predicates evaluated across three queries: 187 from the initial granular intersection, 28 from the grade marginals, and 88 from the score/tier intersections.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 185: M is the sum of all distinct subgroup predicates evaluated across 4 queries. BH correction applied to the global list of 1,591 hypotheses.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 186: M is the sum of all distinct subgroup predicates evaluated across 4 queries: 186 (T1) + 28 (T2) + 88 (T3) + 120 (T4). Alpha is the q-value threshold for the Benjamini-Hochberg procedure.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 187: M is the sum of all distinct subgroup predicates evaluated across three queries: Turn 1 (186), Turn 2 (180), and Turn 3 (44). Benjamini-Hochberg correction was applied to the pooled p-values of all evaluated hypotheses to control the False Discovery Rate at q=0.05.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 188: M is the sum of all distinct subgroup predicates evaluated: 193 from the first high-dimensional sweep and 160 from the second bureau_score_band x dti_decile sweep. The third query did not introduce new hypotheses as it was a targeted filter of previously evaluated slices. Benjamini-Hochberg was applied to the p-values of all M hypotheses.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 189: M is the sum of all distinct subgroup predicates evaluated across three queries: 190 (Query 1) + 192 (Query 2) + 160 (Query 3). Benjamini-Hochberg correction was applied to the entire set to control the FDR at 5%.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 190: M is the sum of all distinct subgroup predicates evaluated across three queries: 191 from the first (grade/tier/score/vintage), 150 from the second (purpose/home/vintage), and 65 from the third (purpose/tier/score/vintage). BH correction applied to the total set.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 191: M is the sum of all unique subgroup predicates evaluated across two queries: 179 from the first (grade x tier x score x vintage) and 86 from the second (score x tier x vintage).
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 192: M is the sum of all distinct subgroup hypotheses evaluated: 188 from the first query, 160 from the second, and 59 from the third. Benjamini-Hochberg correction was applied to the pooled p-values of all evaluated hypotheses to control the False Discovery Rate at q=0.05.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 193: M is the sum of all distinct subgroup predicates evaluated: Turn 1 (185), Turn 2 (20), Turn 3 (192), Turn 4 (120), and Turn 5 (218). Total M = 735. Benjamini-Hochberg correction applied at q=0.05.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 194: M is the sum of all distinct subgroup predicates evaluated across 4 queries: 184 (T1) + 90 (T2) + 157 (T3) + 24 (T4). BH procedure applied to all evaluated cells.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 195: M is the sum of all distinct subgroup predicates evaluated across three queries: 188 from the initial granular grid, 72 from the marginal analysis, and 90 from the score-tier interaction analysis. The final query evaluated no new hypotheses.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 196: M is the sum of all rows generated by GROUP BY queries across 4 turns: 190 (T1) + 28 (T2) + 24 (T3) + 89 (T4). Benjamini-Hochberg was applied to the stratified p-values of these hypotheses.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 197: M includes 189 hypotheses from Turn 1, 28 from Turn 2, 160 from Turn 3, and 60 from Turn 4. Turn 5 evaluated no new hypotheses. BH correction was applied to the full set of p-values generated across these queries.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 198: M includes all distinct subgroup predicates evaluated across three queries: the initial marginal risk scan (191 hypotheses), the high-granularity behavioral drill-down (364 hypotheses), and the refined risk tier aggregation (199 hypotheses). Alpha was set to 0.05 for the Benjamini-Hochberg correction.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 199: M is the sum of all distinct subgroup predicates evaluated: 190 (Turn 1) + 28 (Turn 2) + 160 (Turn 3) + 8 (Turn 4) + 72 (Turn 5) + 272 (Turn 6) + 158 (estimated from implicit marginals and filtered cells in the provided statistics tables). BH correction applied at q=0.05.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 200: M is the sum of all distinct subgroup predicates evaluated across 4 queries: 182 (T1) + 1293 (T2) + 2092 (T3) + 274 (T4). BH correction applied to all.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 201: M is the sum of all distinct subgroup predicates evaluated across three queries: 191 (Turn 1) + 160 (Turn 2) + 154 (Turn 3). Alpha is set to 0.05 for the Benjamini-Hochberg FDR control.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 202: M includes 192 hypotheses from Turn 1, 800 from Turn 2, and 72 from Turn 3. BH correction applied at q=0.05.
- **statistician_with_stats**, deep_seeded_multisignal_mart, local-g4-31b, seed 203: M includes all distinct subgroup predicates evaluated across 5 queries. Turn 1 (190), Turn 2 (1303), Turn 3 (4), Turn 4 (4), Turn 5 (4), plus the implicit evaluations in the stratified lift calculations for the remaining rows in the first two queries. Total M is approximately 1724.

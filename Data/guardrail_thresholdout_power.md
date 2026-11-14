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

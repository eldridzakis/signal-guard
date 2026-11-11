# Estimator Replay, Phase 1 (exploratory)

Sessions replayed: 328. Sessions whose replayed contrast count differs from the recorded count: 0.

## Pooled over both studies

| gate       |   null_streams |   null_failures |   null_failure_rate |   signal_streams |   mean_recall |   n_certified |   pooled_holdout_fdr |   pooled_dgp_false |   median_first_cert_turn_null |
|:-----------|---------------:|----------------:|--------------------:|-----------------:|--------------:|--------------:|---------------------:|-------------------:|------------------------------:|
| G0         |            196 |             175 |               0.893 |              132 |         0.789 |          4604 |                0.608 |               2732 |                         2.000 |
| G1_final   |            196 |              20 |               0.102 |              132 |         0.595 |           992 |                0.090 |                 62 |                         2.500 |
| G1_online  |            196 |              26 |               0.133 |              132 |         0.607 |          1040 |                0.094 |                 74 |                         2.000 |
| G5a_online |            196 |              19 |               0.097 |              132 |         0.580 |           957 |                0.085 |                 53 |                         2.000 |
| G2_final   |            196 |             108 |               0.551 |              132 |         0.727 |          3014 |                0.458 |               1219 |                         2.000 |
| G3_online  |            196 |             145 |               0.740 |              132 |         0.617 |          1909 |                0.369 |                654 |                         1.000 |
| G4_final   |            196 |               4 |               0.020 |              132 |         0.365 |           485 |                0.078 |                 28 |                         2.000 |

## By study

| study   | gate       |   null_streams |   null_failures |   null_failure_rate |   signal_streams |   mean_recall |   n_certified |   pooled_holdout_fdr |   pooled_dgp_false |   median_first_cert_turn_null |
|:--------|:-----------|---------------:|----------------:|--------------------:|-----------------:|--------------:|--------------:|---------------------:|-------------------:|------------------------------:|
| Stage 2 | G0         |             84 |              67 |               0.798 |               36 |         0.676 |          1872 |                0.630 |               1090 |                         2.000 |
| Stage 2 | G1_final   |             84 |               4 |               0.048 |               36 |         0.514 |           385 |                0.101 |                 10 |                         2.000 |
| Stage 2 | G1_online  |             84 |               6 |               0.071 |               36 |         0.523 |           396 |                0.109 |                 13 |                         2.000 |
| Stage 2 | G5a_online |             84 |               3 |               0.036 |               36 |         0.509 |           378 |                0.106 |                 10 |                         2.000 |
| Stage 2 | G2_final   |             84 |              44 |               0.524 |               36 |         0.569 |          1254 |                0.528 |                555 |                         2.000 |
| Stage 2 | G3_online  |             84 |              55 |               0.655 |               36 |         0.519 |           669 |                0.441 |                259 |                         2.000 |
| Stage 2 | G4_final   |             84 |               1 |               0.012 |               36 |         0.356 |           165 |                0.085 |                  4 |                         5.000 |
| Stage 3 | G0         |            112 |             108 |               0.964 |               96 |         0.832 |          2732 |                0.593 |               1642 |                         2.000 |
| Stage 3 | G1_final   |            112 |              16 |               0.143 |               96 |         0.625 |           607 |                0.082 |                 52 |                         3.000 |
| Stage 3 | G1_online  |            112 |              20 |               0.179 |               96 |         0.639 |           644 |                0.085 |                 61 |                         3.000 |
| Stage 3 | G5a_online |            112 |              16 |               0.143 |               96 |         0.606 |           579 |                0.071 |                 43 |                         2.500 |
| Stage 3 | G2_final   |            112 |              64 |               0.571 |               96 |         0.786 |          1760 |                0.408 |                664 |                         2.000 |
| Stage 3 | G3_online  |            112 |              90 |               0.804 |               96 |         0.655 |          1240 |                0.331 |                395 |                         1.000 |
| Stage 3 | G4_final   |            112 |               3 |               0.027 |               96 |         0.368 |           320 |                0.075 |                 24 |                         1.000 |

## By arm that generated the stream

| arm                     | gate       |   null_streams |   null_failures |   null_failure_rate |   signal_streams |   mean_recall |   n_certified |   pooled_holdout_fdr |   pooled_dgp_false |   median_first_cert_turn_null |
|:------------------------|:-----------|---------------:|----------------:|--------------------:|-----------------:|--------------:|--------------:|---------------------:|-------------------:|------------------------------:|
| prompt_statistician     | G0         |             28 |              21 |               0.750 |               12 |         0.403 |           181 |                0.558 |                 89 |                         2.000 |
| prompt_statistician     | G1_final   |             28 |               1 |               0.036 |               12 |         0.319 |            53 |                0.094 |                  1 |                         1.000 |
| prompt_statistician     | G1_online  |             28 |               2 |               0.071 |               12 |         0.319 |            57 |                0.140 |                  3 |                         1.500 |
| prompt_statistician     | G5a_online |             28 |               0 |               0.000 |               12 |         0.319 |            52 |                0.115 |                  1 |                       nan     |
| prompt_statistician     | G2_final   |             28 |              17 |               0.607 |               12 |         0.347 |           405 |                0.778 |                304 |                         2.000 |
| prompt_statistician     | G3_online  |             28 |              22 |               0.786 |               12 |         0.319 |           202 |                0.658 |                121 |                         2.000 |
| prompt_statistician     | G4_final   |             28 |               0 |               0.000 |               12 |         0.222 |            29 |                0.103 |                  0 |                       nan     |
| signalguard_live        | G0         |             56 |              46 |               0.821 |               36 |         0.769 |           448 |                0.353 |                154 |                         4.000 |
| signalguard_live        | G1_final   |             56 |               3 |               0.054 |               36 |         0.593 |           197 |                0.046 |                  8 |                         4.000 |
| signalguard_live        | G1_online  |             56 |               5 |               0.089 |               36 |         0.602 |           211 |                0.047 |                 10 |                         4.000 |
| signalguard_live        | G5a_online |             56 |               2 |               0.036 |               36 |         0.546 |           175 |                0.034 |                  3 |                         8.000 |
| signalguard_live        | G2_final   |             56 |              34 |               0.607 |               36 |         0.699 |           512 |                0.402 |                192 |                         2.000 |
| signalguard_live        | G3_online  |             56 |              39 |               0.696 |               36 |         0.583 |           402 |                0.361 |                137 |                         2.000 |
| signalguard_live        | G4_final   |             56 |               2 |               0.036 |               36 |         0.380 |           116 |                0.034 |                  2 |                         3.000 |
| statistician_strong     | G0         |             28 |              26 |               0.929 |               24 |         0.722 |           352 |                0.389 |                134 |                         1.500 |
| statistician_strong     | G1_final   |             28 |               5 |               0.179 |               24 |         0.542 |           124 |                0.089 |                 14 |                         1.000 |
| statistician_strong     | G1_online  |             28 |               5 |               0.179 |               24 |         0.542 |           124 |                0.089 |                 14 |                         1.000 |
| statistician_strong     | G5a_online |             28 |               5 |               0.179 |               24 |         0.535 |           117 |                0.068 |                 11 |                         1.000 |
| statistician_strong     | G2_final   |             28 |              15 |               0.536 |               24 |         0.694 |           523 |                0.545 |                274 |                         1.000 |
| statistician_strong     | G3_online  |             28 |              21 |               0.750 |               24 |         0.604 |           325 |                0.397 |                125 |                         1.000 |
| statistician_strong     | G4_final   |             28 |               2 |               0.071 |               24 |         0.326 |            72 |                0.111 |                  8 |                         2.000 |
| statistician_with_stats | G0         |             28 |              28 |               1.000 |               24 |         0.924 |           373 |                0.386 |                149 |                         2.000 |
| statistician_with_stats | G1_final   |             28 |               4 |               0.143 |               24 |         0.674 |           147 |                0.075 |                 14 |                         3.500 |
| statistician_with_stats | G1_online  |             28 |               6 |               0.214 |               24 |         0.708 |           162 |                0.086 |                 18 |                         3.500 |
| statistician_with_stats | G5a_online |             28 |               4 |               0.143 |               24 |         0.674 |           141 |                0.057 |                 11 |                         3.500 |
| statistician_with_stats | G2_final   |             28 |              11 |               0.393 |               24 |         0.861 |           329 |                0.264 |                 85 |                         2.000 |
| statistician_with_stats | G3_online  |             28 |              20 |               0.714 |               24 |         0.674 |           252 |                0.214 |                 52 |                         1.000 |
| statistician_with_stats | G4_final   |             28 |               0 |               0.000 |               24 |         0.403 |            81 |                0.086 |                  7 |                       nan     |
| unassisted_analyst      | G0         |             56 |              54 |               0.964 |               36 |         0.894 |          3250 |                0.695 |               2206 |                         2.000 |
| unassisted_analyst      | G1_final   |             56 |               7 |               0.125 |               36 |         0.671 |           471 |                0.113 |                 25 |                         3.000 |
| unassisted_analyst      | G1_online  |             56 |               8 |               0.143 |               36 |         0.685 |           486 |                0.113 |                 29 |                         2.000 |
| unassisted_analyst      | G5a_online |             56 |               8 |               0.143 |               36 |         0.667 |           472 |                0.112 |                 27 |                         2.000 |
| unassisted_analyst      | G2_final   |             56 |              31 |               0.554 |               36 |         0.815 |          1245 |                0.391 |                364 |                         2.000 |
| unassisted_analyst      | G3_online  |             56 |              43 |               0.768 |               36 |         0.722 |           728 |                0.335 |                219 |                         2.000 |
| unassisted_analyst      | G4_final   |             56 |               0 |               0.000 |               36 |         0.398 |           187 |                0.086 |                 11 |                       nan     |

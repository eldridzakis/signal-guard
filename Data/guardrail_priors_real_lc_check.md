# Do the LLM priors predict real Lending Club default risk?

98 dimension levels; real outcome `bad_loans` on all 54,655 raw rows, lift stratified by real issue year. Spearman rank correlation of each prior with the real lift:

| Prior | rho | p | Sign agreement (prior>0.5 vs lift>0, |z|>2 levels) |
|---|---|---|---|
| prior_A | 0.900 | 2.3e-36 | 90% of 81 |
| prior_B | 0.914 | 2e-39 | 93% of 81 |
| prior_mean | 0.908 | 5.8e-38 | 93% of 81 |

Agreement between elicitors A and B: Spearman rho = 0.990.

Per level (sorted by real z):

| Dimension | Level | n | Prior A | Prior B | Real lift | Real z |
|---|---|---|---|---|---|---|
| int_rate_tier | Rate_Q5_High | 10805 | 0.90 | 0.90 | +0.184 | +42.7 |
| term | 60_months | 9709 | 0.85 | 0.85 | +0.183 | +41.5 |
| bureau_score_band | Score_Sub640 | 6738 | 0.85 | 0.90 | +0.177 | +35.2 |
| sub_grade_band | FG_tier | 2161 | 0.90 | 0.93 | +0.220 | +25.7 |
| internal_risk_tier | Tier_6_HighRisk | 2293 | 0.90 | 0.93 | +0.211 | +25.4 |
| internal_risk_tier | Tier_5_Caution | 3734 | 0.75 | 0.80 | +0.154 | +23.6 |
| grade | E | 3540 | 0.70 | 0.80 | +0.155 | +23.2 |
| sub_grade_band | E_tier | 3540 | 0.80 | 0.82 | +0.155 | +23.2 |
| grade | D | 7724 | 0.55 | 0.60 | +0.108 | +22.8 |
| grade | F | 1627 | 0.80 | 0.90 | +0.218 | +22.3 |
| internal_risk_tier | Tier_4_Fair | 7802 | 0.55 | 0.60 | +0.101 | +21.4 |
| bureau_score_band | Score_640_679 | 8446 | 0.60 | 0.60 | +0.089 | +19.6 |
| sub_grade_band | D3_D5 | 4105 | 0.70 | 0.70 | +0.113 | +18.2 |
| inq_band | Three_Plus_Inq | 6658 | 0.75 | 0.80 | +0.087 | +17.2 |
| purpose | small_business | 1535 | 0.90 | 0.85 | +0.158 | +16.1 |
| dti_decile | DTI_D8 | 6824 | 0.80 | 0.85 | +0.083 | +15.9 |
| annual_inc_quintile | Inc_Q1_Lowest | 11118 | 0.80 | 0.80 | +0.062 | +15.2 |
| revol_util_tier | Util_Q5_Max | 10914 | 0.75 | 0.75 | +0.063 | +15.1 |
| sub_grade_band | D1_D2 | 3619 | 0.60 | 0.60 | +0.084 | +12.7 |
| grade | G | 534 | 0.85 | 0.95 | +0.210 | +12.5 |
| loan_amnt_tier | Amt_Q5 | 10900 | 0.70 | 0.70 | +0.047 | +11.3 |
| int_rate_tier | Rate_Q4_MedHigh | 10801 | 0.70 | 0.70 | +0.047 | +11.2 |
| funded_amnt_tier | Fund_Q5 | 10910 | 0.70 | 0.70 | +0.045 | +10.7 |
| sub_grade_band | C3_C5 | 6536 | 0.50 | 0.50 | +0.044 | +8.5 |
| revol_util_tier | Util_Q4 | 10903 | 0.60 | 0.60 | +0.034 | +8.1 |
| grade | C | 12581 | 0.35 | 0.35 | +0.029 | +7.4 |
| home_ownership | RENT | 24504 | 0.55 | 0.60 | +0.024 | +7.3 |
| annual_inc_quintile | Inc_Q2_Low | 10773 | 0.65 | 0.65 | +0.030 | +7.2 |
| internal_risk_tier | Tier_3_Good | 12496 | 0.35 | 0.35 | +0.027 | +6.8 |
| dti_decile | DTI_D7 | 6828 | 0.70 | 0.75 | +0.033 | +6.7 |
| purpose | other | 4358 | 0.70 | 0.70 | +0.040 | +6.7 |
| installment_tier | Inst_Q5 | 10930 | 0.80 | 0.75 | +0.025 | +6.0 |
| inq_band | One_Two_Inq | 23093 | 0.50 | 0.50 | +0.015 | +4.5 |
| funded_amnt_tier | Fund_Q4 | 10415 | 0.60 | 0.60 | +0.019 | +4.5 |
| loan_amnt_tier | Amt_Q4 | 10725 | 0.60 | 0.60 | +0.018 | +4.3 |
| installment_tier | Inst_Q4 | 10932 | 0.65 | 0.60 | +0.018 | +4.3 |
| addr_region | Southeast | 12093 | 0.60 | 0.60 | +0.016 | +4.0 |
| bureau_score_band | Score_680_719 | 13342 | 0.45 | 0.40 | +0.014 | +3.6 |
| purpose | debt_consolidation | 30210 | 0.50 | 0.55 | +0.011 | +3.4 |
| dti_decile | DTI_D6 | 6823 | 0.60 | 0.65 | +0.015 | +3.1 |
| home_ownership | OTHER | 157 | 0.50 | 0.60 | +0.076 | +2.6 |
| purpose | medical | 627 | 0.75 | 0.70 | +0.032 | +2.1 |
| delinq_band | One_Delinq | 5258 | 0.60 | 0.60 | +0.011 | +1.9 |
| delinq_band | Two_Plus_Delinq | 1876 | 0.80 | 0.80 | +0.014 | +1.5 |
| home_ownership | OWN | 4010 | 0.45 | 0.45 | +0.007 | +1.1 |
| sub_grade_band | C1_C2 | 6045 | 0.40 | 0.40 | +0.006 | +1.1 |
| purpose | moving | 499 | 0.80 | 0.75 | +0.015 | +0.9 |
| addr_region | Mid_Atlantic | 10735 | 0.45 | 0.50 | +0.004 | +0.9 |
| dti_decile | DTI_D5 | 6833 | 0.50 | 0.55 | +0.004 | +0.8 |
| revol_util_tier | Util_Q3 | 10965 | 0.50 | 0.50 | +0.003 | +0.7 |
| purpose | vacation | 314 | 0.75 | 0.70 | +0.010 | +0.5 |
| addr_region | Midwest_West | 2376 | 0.45 | 0.50 | +0.003 | +0.4 |
| purpose | house | 499 | 0.70 | 0.65 | +0.005 | +0.3 |
| annual_inc_quintile | Inc_Q3_Med | 11895 | 0.50 | 0.50 | +0.001 | +0.2 |
| addr_region | Midwest_East | 5774 | 0.50 | 0.50 | +0.001 | +0.2 |
| addr_region | Mountain | 2713 | 0.50 | 0.50 | -0.007 | -1.0 |
| int_rate_tier | Rate_Q3_Med | 10920 | 0.50 | 0.50 | -0.004 | -1.1 |
| addr_region | Pacific | 11901 | 0.45 | 0.45 | -0.005 | -1.2 |
| installment_tier | Inst_Q3 | 10919 | 0.50 | 0.50 | -0.006 | -1.4 |
| dti_decile | DTI_D4 | 6843 | 0.40 | 0.45 | -0.010 | -2.0 |
| purpose | wedding | 877 | 0.30 | 0.40 | -0.027 | -2.1 |
| delinq_band | Zero_Delinq | 47521 | 0.25 | 0.20 | -0.012 | -2.5 |
| addr_region | Southwest | 6038 | 0.60 | 0.60 | -0.014 | -2.6 |
| addr_region | Northeast | 3025 | 0.40 | 0.45 | -0.019 | -2.7 |
| funded_amnt_tier | Fund_Q3 | 11352 | 0.50 | 0.50 | -0.014 | -3.6 |
| purpose | home_improvement | 3381 | 0.30 | 0.30 | -0.026 | -3.9 |
| installment_tier | Inst_Q2 | 10931 | 0.35 | 0.40 | -0.017 | -4.2 |
| loan_amnt_tier | Amt_Q3 | 11164 | 0.50 | 0.50 | -0.018 | -4.3 |
| installment_tier | Inst_Q1 | 10943 | 0.20 | 0.25 | -0.019 | -4.5 |
| loan_amnt_tier | Amt_Q2 | 9724 | 0.40 | 0.40 | -0.021 | -4.9 |
| funded_amnt_tier | Fund_Q2 | 9689 | 0.40 | 0.40 | -0.022 | -5.2 |
| purpose | car | 1180 | 0.25 | 0.25 | -0.058 | -5.2 |
| purpose | major_purchase | 1896 | 0.40 | 0.35 | -0.048 | -5.5 |
| dti_decile | DTI_D3 | 6832 | 0.30 | 0.35 | -0.028 | -5.7 |
| funded_amnt_tier | Fund_Q1 | 12289 | 0.30 | 0.30 | -0.024 | -6.1 |
| loan_amnt_tier | Amt_Q1 | 12142 | 0.30 | 0.30 | -0.024 | -6.1 |
| revol_util_tier | Util_Q2 | 10900 | 0.40 | 0.40 | -0.026 | -6.3 |
| sub_grade_band | B3_B5 | 11422 | 0.30 | 0.30 | -0.031 | -7.5 |
| dti_decile | DTI_D2 | 6822 | 0.20 | 0.25 | -0.039 | -7.9 |
| annual_inc_quintile | Inc_Q4_High | 10020 | 0.35 | 0.35 | -0.034 | -8.0 |
| home_ownership | MORTGAGE | 25984 | 0.30 | 0.25 | -0.027 | -8.2 |
| purpose | credit_card | 9279 | 0.30 | 0.30 | -0.042 | -9.5 |
| dti_decile | DTI_D1 | 6850 | 0.10 | 0.15 | -0.049 | -9.9 |
| sub_grade_band | B1_B2 | 5877 | 0.20 | 0.20 | -0.077 | -14.3 |
| annual_inc_quintile | Inc_Q5_Highest | 10849 | 0.20 | 0.20 | -0.062 | -15.0 |
| inq_band | Zero_Inq | 24904 | 0.30 | 0.25 | -0.052 | -15.7 |
| int_rate_tier | Rate_Q2_MedLow | 11140 | 0.30 | 0.30 | -0.065 | -15.8 |
| grade | B | 17299 | 0.20 | 0.15 | -0.057 | -16.1 |
| internal_risk_tier | Tier_2_NearPrime | 16527 | 0.15 | 0.15 | -0.060 | -16.7 |
| revol_util_tier | Util_Q1_Low | 10973 | 0.25 | 0.25 | -0.072 | -17.5 |
| bureau_score_band | Score_720_759 | 16032 | 0.25 | 0.20 | -0.066 | -18.3 |
| sub_grade_band | A1_A2 | 3034 | 0.05 | 0.03 | -0.148 | -20.4 |
| sub_grade_band | A3_A5 | 8316 | 0.10 | 0.08 | -0.122 | -26.8 |
| bureau_score_band | Score_760_Plus | 10097 | 0.10 | 0.07 | -0.129 | -30.4 |
| internal_risk_tier | Tier_1_Prime | 11803 | 0.05 | 0.05 | -0.134 | -33.4 |
| int_rate_tier | Rate_Q1_Low | 10989 | 0.10 | 0.10 | -0.145 | -35.1 |
| grade | A | 11350 | 0.05 | 0.05 | -0.144 | -35.3 |
| term | 36_months | 44946 | 0.15 | 0.20 | -0.183 | -41.5 |

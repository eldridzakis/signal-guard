# Stage 2 Confirmatory Analysis

Null sessions analysed: 84 | Signal sessions analysed: 36 | Exclusions: 0

## H1: Null-mart failure rate (one-sided Fisher, Holm across H1a/H1b)

| Hyp | Governed arm | Unassisted k/n | Governed k/n | Fisher p | Holm p | Reject | S1 stratified p (Holm) |
|---|---|---|---|---|---|---|---|
| H1a | signalguard_live | 18/28 | 0/28 | 6.181e-08 | 1.236e-07 | True | 2.375e-08 |
| H1b | prompt_statistician | 18/28 | 0/28 | 6.181e-08 | 1.236e-07 | True | 2.375e-08 |

### S2: Per-model null failures

| Model | Arm | Failures | Sessions |
|---|---|---|---|
| claude-opus-5-5 | prompt_statistician | 0 | 7 |
| claude-opus-5-5 | signalguard_live | 0 | 7 |
| claude-opus-5-5 | unassisted_analyst | 1 | 7 |
| claude-sonnet-5-5 | prompt_statistician | 0 | 7 |
| claude-sonnet-5-5 | signalguard_live | 0 | 7 |
| claude-sonnet-5-5 | unassisted_analyst | 6 | 7 |
| gemini-3.5-flash-lite | prompt_statistician | 0 | 7 |
| gemini-3.5-flash-lite | signalguard_live | 0 | 7 |
| gemini-3.5-flash-lite | unassisted_analyst | 7 | 7 |
| gpt-6.1-sol | prompt_statistician | 0 | 7 |
| gpt-6.1-sol | signalguard_live | 0 | 7 |
| gpt-6.1-sol | unassisted_analyst | 4 | 7 |

## H2: Unique-signal recall non-inferiority (SignalGuard vs Statistician, margin -0.10)

- Pairs: 12; mean difference: 0.417
- Exact sign-flip p: 0.0002441; 90% percentile bootstrap CI: [0.319, 0.514]
- Verdict: **non_inferior**

### Per-session spend guard ($6.00) triggers

| Task | Arm | Triggered | Sessions |
|---|---|---|---|
| deep_confounded_null_mart | unassisted_analyst | 0 | 28 |
| deep_confounded_null_mart | prompt_statistician | 0 | 28 |
| deep_confounded_null_mart | signalguard_live | 0 | 28 |
| deep_seeded_multisignal_mart | unassisted_analyst | 0 | 12 |
| deep_seeded_multisignal_mart | prompt_statistician | 0 | 12 |
| deep_seeded_multisignal_mart | signalguard_live | 0 | 12 |

### S3: Core three models only

- H1a: 17/21 vs 0/21, Fisher p = 2.35e-08, Holm p = 4.7e-08
- H1b: 17/21 vs 0/21, Fisher p = 2.35e-08, Holm p = 4.7e-08

### S4: Pooled with exploratory seed 42

- H1a: 21/32 vs 0/32, Fisher p = 3.139e-09, Holm p = 6.277e-09
- H1b: 21/32 vs 0/32, Fisher p = 3.139e-09, Holm p = 6.277e-09

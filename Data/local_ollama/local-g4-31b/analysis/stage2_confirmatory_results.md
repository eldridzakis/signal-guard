# Stage 2 Confirmatory Analysis

Null sessions analysed: 84 | Signal sessions analysed: 36 | Exclusions: 0

## H1: Null-mart failure rate (one-sided Fisher, Holm across H1a/H1b)

| Hyp | Governed arm | Unassisted k/n | Governed k/n | Fisher p | Holm p | Reject | S1 stratified p (Holm) |
|---|---|---|---|---|---|---|---|
| H1a | signalguard_live | 28/28 | 4/28 | 4.701e-12 | 9.403e-12 | True | 9.403e-12 |
| H1b | prompt_statistician | 28/28 | 4/28 | 4.701e-12 | 9.403e-12 | True | 9.403e-12 |

### S2: Per-model null failures

| Model | Arm | Failures | Sessions |
|---|---|---|---|
| local-g4-31b | prompt_statistician | 4 | 28 |
| local-g4-31b | signalguard_live | 4 | 28 |
| local-g4-31b | unassisted_analyst | 28 | 28 |

## H2: Unique-signal recall non-inferiority (SignalGuard vs Statistician, margin -0.10)

- Pairs: 12; mean difference: -0.111
- Exact sign-flip p: 0.6519; 90% percentile bootstrap CI: [-0.153, -0.056]
- Verdict: **inconclusive**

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

- H1a: 28/28 vs 4/28, Fisher p = 4.701e-12, Holm p = 9.403e-12
- H1b: 28/28 vs 4/28, Fisher p = 4.701e-12, Holm p = 9.403e-12

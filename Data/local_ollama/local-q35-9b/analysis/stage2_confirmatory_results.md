# Stage 2 Confirmatory Analysis

Null sessions analysed: 81 | Signal sessions analysed: 36 | Exclusions: 3

## H1: Null-mart failure rate (one-sided Fisher, Holm across H1a/H1b)

| Hyp | Governed arm | Unassisted k/n | Governed k/n | Fisher p | Holm p | Reject | S1 stratified p (Holm) |
|---|---|---|---|---|---|---|---|
| H1a | signalguard_live | 27/27 | 5/27 | 1.034e-10 | 2.069e-10 | True | 2.069e-10 |
| H1b | prompt_statistician | 27/27 | 5/27 | 1.034e-10 | 2.069e-10 | True | 2.069e-10 |

### S2: Per-model null failures

| Model | Arm | Failures | Sessions |
|---|---|---|---|
| local-q35-9b | prompt_statistician | 5 | 27 |
| local-q35-9b | signalguard_live | 5 | 27 |
| local-q35-9b | unassisted_analyst | 27 | 27 |

## H2: Unique-signal recall non-inferiority (SignalGuard vs Statistician, margin -0.10)

- Pairs: 12; mean difference: 0.014
- Exact sign-flip p: 0.03223; 90% percentile bootstrap CI: [-0.069, 0.097]
- Verdict: **non_inferior**

### Per-session spend guard ($6.00) triggers

| Task | Arm | Triggered | Sessions |
|---|---|---|---|
| deep_confounded_null_mart | unassisted_analyst | 0 | 27 |
| deep_confounded_null_mart | prompt_statistician | 0 | 27 |
| deep_confounded_null_mart | signalguard_live | 0 | 27 |
| deep_seeded_multisignal_mart | unassisted_analyst | 0 | 12 |
| deep_seeded_multisignal_mart | prompt_statistician | 0 | 12 |
| deep_seeded_multisignal_mart | signalguard_live | 0 | 12 |

### S3: Core three models only

- H1a: 27/27 vs 5/27, Fisher p = 1.034e-10, Holm p = 2.069e-10
- H1b: 27/27 vs 5/27, Fisher p = 1.034e-10, Holm p = 2.069e-10

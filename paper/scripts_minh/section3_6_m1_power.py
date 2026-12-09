"""
Post-hoc power of the Study 2 safety test M1 (Section 3.6) of
"Multiplicity Amnesia and Paralysis in LLM Data Agents".

M1: one-sided Fisher exact test that A3's null-mart failure rate exceeds A4's,
with 28 sessions per arm. A4's failure rate is fixed at its observed value,
4/28. Power is computed exactly by enumerating all (x3, x4) outcomes:

    power = sum P(X3 = x3) P(X4 = x4) 1[Fisher p(x3, x4) <= alpha]

The script reports
  * the smallest A3 failure rate (on a 0.01 grid) giving 80% power at
    alpha = 0.05 and at alpha = 0.05/3 (the most stringent Holm level in the
    three-test M family);
  * the power at the observed A3 rate, 6/28.
Paper (Section 3.6): about 48%, about 54%, and about 9%.

Requires: numpy, scipy.
"""
import numpy as np
from scipy.stats import binom, fisher_exact

N = 28
P4 = 4 / 28


def pvalue_table(n):
    P = np.empty((n + 1, n + 1))
    for a in range(n + 1):
        for b in range(n + 1):
            P[a, b] = fisher_exact([[a, n - a], [b, n - b]], alternative="greater")[1]
    return P


def power(p3, p4, alpha, n, P):
    w3 = binom.pmf(np.arange(n + 1), n, p3)
    w4 = binom.pmf(np.arange(n + 1), n, p4)
    return float(np.outer(w3, w4)[P <= alpha].sum())


def main():
    P = pvalue_table(N)
    for alpha, label in [(0.05, "alpha = 0.05"), (0.05 / 3, "alpha = 0.05/3 (Holm)")]:
        for p3 in np.round(np.arange(0.15, 0.80, 0.01), 2):
            if power(p3, P4, alpha, N, P) >= 0.80:
                print(f"{label:<24} 80% power needs an A3 failure rate of at least {p3:.2f}")
                break
    print(f"{'Observed 6/28':<24} power = {power(6 / 28, P4, 0.05, N, P):.3f}")


if __name__ == "__main__":
    main()

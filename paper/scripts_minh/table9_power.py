"""
Exact power calculation for Table 9 (Appendix E) of
"Multiplicity Amnesia and Paralysis in LLM Data Agents".

Test:   R1, one-sided Fisher exact test that the A1 (unassisted) null-mart
        failure rate exceeds the A4 (SignalGuard) failure rate.
Design: n = 36 null-mart sessions per arm.

Power is computed exactly, without simulation, by enumerating every possible
outcome of the experiment:

    X1 ~ Binomial(n, p1)   number of A1 sessions that fail
    X4 ~ Binomial(n, p4)   number of A4 sessions that fail

    Power = sum over x1 = 0..n and x4 = 0..n of
            P(X1 = x1) * P(X4 = x4) * 1[ Fisher p-value(x1, x4) <= alpha ]

The Fisher p-value is the one-sided p-value for the 2x2 table

                 failed      not failed
        A1         x1          n - x1
        A4         x4          n - x4

with the alternative that A1's failure rate is greater than A4's.
Two significance levels are reported: alpha = 0.05, and alpha = 0.025, which
is the most stringent Holm level when R1 and R2 form a family of two tests.

Requires: numpy, scipy.
"""

import numpy as np
from scipy.stats import binom, fisher_exact

N_PER_ARM = 36

# (scenario, assumed A1 failure rate, assumed A4 failure rate)
SCENARIOS = [
    ("As in Studies 1 and 2",  0.64, 0.14),  # Study 1 A1 = 18/28 = 0.643; Study 2 A4 = 4/28 = 0.143
    ("Moderate amnesia",       0.50, 0.14),
    ("Smaller amnesia",        0.40, 0.14),
    ("As in free exploration", 0.27, 0.07),  # free exploration: 4/15 = 0.27 unassisted, 1/15 = 0.07 SignalGuard
]
ALPHAS = [0.05, 0.025]


def fisher_pvalue_table(n):
    """One-sided Fisher p-value for every possible pair (x1, x4)."""
    P = np.empty((n + 1, n + 1))
    for x1 in range(n + 1):
        for x4 in range(n + 1):
            table = [[x1, n - x1], [x4, n - x4]]
            P[x1, x4] = fisher_exact(table, alternative="greater")[1]
    return P


def exact_power(p1, p4, alpha, n, P):
    """Probability that the test rejects, summed over all (x1, x4) outcomes."""
    w1 = binom.pmf(np.arange(n + 1), n, p1)   # P(X1 = x1)
    w4 = binom.pmf(np.arange(n + 1), n, p4)   # P(X4 = x4)
    joint = np.outer(w1, w4)                  # P(X1 = x1, X4 = x4); arms independent
    return float(joint[P <= alpha].sum())


def main():
    n = N_PER_ARM
    P = fisher_pvalue_table(n)

    print(f"Table 9: exact power of R1, one-sided Fisher test, n = {n} per arm\n")
    print(f"{'Scenario':<24}{'A1 vs. A4':<16}{'alpha=0.05':>12}{'alpha=0.025':>13}")
    for name, p1, p4 in SCENARIOS:
        powers = [exact_power(p1, p4, a, n, P) for a in ALPHAS]
        print(f"{name:<24}{f'{p1:.2f} vs. {p4:.2f}':<16}"
              f"{powers[0]:>12.4f}{powers[1]:>13.4f}")

    # Worked example: what one rejection looks like
    print("\nWorked example (scenario 1, alpha = 0.05):")
    x4 = 5
    x1_min = next(x1 for x1 in range(n + 1) if P[x1, x4] <= 0.05)
    print(f"  If A4 has {x4} failures out of {n}, A1 needs at least "
          f"{x1_min} failures for Fisher p <= 0.05 "
          f"(p = {P[x1_min, x4]:.4f}; with {x1_min - 1} failures, "
          f"p = {P[x1_min - 1, x4]:.4f}).")
    w1 = binom.pmf(np.arange(n + 1), n, 0.64)
    print(f"  P(A1 has >= {x1_min} failures | p1 = 0.64) = "
          f"{w1[x1_min:].sum():.4f}")

    # Sanity check: the true type I error at the boundary p1 = p4 stays below alpha
    print("\nType I error check (p1 = p4, alpha = 0.05):")
    for p in [0.07, 0.14, 0.30, 0.50]:
        print(f"  p1 = p4 = {p:.2f}: rejection rate = {exact_power(p, p, 0.05, n, P):.4f}")


if __name__ == "__main__":
    main()

"""
Table 1 (Study 1 confirmatory outcomes) and the Study 1 sensitivity tests in
Section 3.3 of "Multiplicity Amnesia and Paralysis in LLM Data Agents".

What this script reproduces from the counts in the paper:
  * 95% Wilson intervals for null failures, pooled holdout FDR and
    unique-signal recall;
  * the one-sided Fisher exact tests for H1a/H1b and their Holm adjustment;
  * sensitivity analyses S3 (without Opus) and S4 (pooled with seed 42).

Counts that the paper does not print directly were recovered from the reported
percentages, and the exact match of every Wilson interval confirms them:
  * recall = signals recovered / (12 sessions x 6 planted signals = 72);
  * pooled holdout FDR = non-replicating findings / all findings in the arm
    (unassisted: 55 of 105; statistician: 0 of 12; SignalGuard: 3 of 77).

Not reproducible here (needs session-level data from the repository):
exact DGP FDR, decision-time Bonferroni pass fraction, and S1 (the
model-stratified exact test).

Requires: numpy, scipy.
"""
import numpy as np
from scipy.stats import fisher_exact

Z = 1.959963984540054  # two-sided 95%


def wilson(k, n):
    """95% Wilson score interval for k successes out of n, in percent."""
    p = k / n
    d = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / d
    half = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def fisher_greater(a, n1, b, n2):
    """One-sided Fisher p-value that group 1's rate (a/n1) exceeds group 2's (b/n2)."""
    return fisher_exact([[a, n1 - a], [b, n2 - b]], alternative="greater")[1]


def check(label, computed, reported, tol):
    ok = abs(computed - reported) <= tol
    print(f"  {label:<44} computed {computed:>10.4g}   paper {reported:>8}   {'OK' if ok else 'MISMATCH'}")
    return ok


def main():
    all_ok = True
    arms = {  # arm: (null failures k/28, FDR k/n, recall k/72)
        "unassisted_analyst":  ((18, 28), (55, 105), (36, 72)),
        "prompt_statistician": ((0, 28),  (0, 12),   (10, 72)),
        "signalguard_live":    ((0, 28),  (3, 77),   (40, 72)),
    }
    paper = {
        "unassisted_analyst":  ((64.3, 45.8, 79.3), (52.4, 42.9, 61.7), (50.0, 38.7, 61.3)),
        "prompt_statistician": ((0.0, 0.0, 12.1),   (0.0, 0.0, 24.2),   (13.9, 7.7, 23.7)),
        "signalguard_live":    ((0.0, 0.0, 12.1),   (3.9, 1.3, 10.8),   (55.6, 44.1, 66.5)),
    }
    print("Table 1: rates and 95% Wilson intervals (percent)")
    for arm, counts in arms.items():
        print(f" {arm}")
        for name, (k, n), (rate, lo, hi) in zip(["null failures", "pooled holdout FDR", "unique-signal recall"],
                                                counts, paper[arm]):
            wlo, whi = wilson(k, n)
            all_ok &= check(f"{name} {k}/{n}: rate", 100 * k / n, rate, 0.05)
            all_ok &= check(f"{name} {k}/{n}: lower", wlo, lo, 0.05)
            all_ok &= check(f"{name} {k}/{n}: upper", whi, hi, 0.05)

    print("\nTable 1: one-sided Fisher tests against unassisted_analyst (H1a, H1b)")
    p = fisher_greater(18, 28, 0, 28)        # identical for both governed arms (0/28)
    holm = min(1.0, 2 * p)                   # Holm over two tests with equal p-values
    all_ok &= check("Fisher p (18/28 vs. 0/28)", p, 6.2e-8, 0.05e-8)
    all_ok &= check("Holm-adjusted p", holm, 1.2e-7, 0.05e-7)

    print("\nSection 3.3: sensitivity analyses")
    all_ok &= check("S3 without Opus (17/21 vs. 0/21)", fisher_greater(17, 21, 0, 21), 2.4e-8, 0.05e-8)
    all_ok &= check("S4 pooled with seed 42 (21/32 vs. 0/32)", fisher_greater(21, 32, 0, 32), 3.1e-9, 0.05e-9)

    print("\nAll checks passed." if all_ok else "\nSome checks FAILED.")


if __name__ == "__main__":
    main()

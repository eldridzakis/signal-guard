"""
Table 3 (Study 2 outcomes by arm) of
"Multiplicity Amnesia and Paralysis in LLM Data Agents".

Reproduces the rates and 95% Wilson intervals for null failures (k of 28) and
unique-signal recall. Recall counts were recovered from the reported
percentages (24 multi-signal sessions x 6 planted signals = 144 for A1 to A3;
A4 has 23 analysable sessions, so 138), and the exact match of every Wilson
interval confirms them.

Not reproducible here (needs session-level data): pooled holdout FDR and the
number of findings.

Requires: numpy.
"""
import numpy as np

Z = 1.959963984540054


def wilson(k, n):
    p = k / n
    d = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / d
    half = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


# arm: ((null failures k, n), (paper rate, lo, hi), (recall k, n), (paper rate, lo, hi))
ROWS = {
    "A1 unassisted_analyst":       ((21, 28), (75.0, 56.6, 87.3), (83, 144),  (57.6, 49.5, 65.4)),
    "A2 statistician_strong":      ((3, 28),  (10.7, 3.7, 27.2),  (62, 144),  (43.1, 35.3, 51.2)),
    "A3 statistician_with_stats":  ((6, 28),  (21.4, 10.2, 39.5), (100, 144), (69.4, 61.5, 76.4)),
    "A4 signalguard_live":         ((4, 28),  (14.3, 5.7, 31.5),  (79, 138),  (57.2, 48.9, 65.2)),
}


def main():
    all_ok = True
    print(f"{'Arm':<28}{'Measure':<16}{'Computed':>26}{'Paper':>26}")
    for arm, (nf, pnf, rc, prc) in ROWS.items():
        for measure, (k, n), (rate, lo, hi) in [("null failures", nf, pnf), ("recall", rc, prc)]:
            r = 100 * k / n
            wlo, whi = wilson(k, n)
            ok = all(abs(a - b) <= 0.05 for a, b in [(r, rate), (wlo, lo), (whi, hi)])
            all_ok &= ok
            print(f"{arm:<28}{measure:<16}{f'{r:.1f} [{wlo:.1f}, {whi:.1f}]':>26}"
                  f"{f'{rate} [{lo}, {hi}]':>26}  {'OK' if ok else 'MISMATCH'}")
    print("\nAll checks passed." if all_ok else "\nSome checks FAILED.")


if __name__ == "__main__":
    main()

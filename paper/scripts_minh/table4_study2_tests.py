"""
Table 4 (Study 2 pre-registered tests) of
"Multiplicity Amnesia and Paralysis in LLM Data Agents".

Reproduces:
  * R1: one-sided Fisher test, A1 null failures (21/28) > A4 (4/28);
  * M1: one-sided Fisher test, A3 null failures (6/28) > A4 (4/28);
  * the Holm adjustment over the M family (M1, M2, M3).

M2 and M3 are paired sign-flip permutation tests over model-seed pairs and
need the per-pair recall differences from the repository, so their raw
p-values (0.99 and 0.056) are taken from the paper as inputs to the Holm step.

Requires: scipy.
"""
from scipy.stats import fisher_exact


def fisher_greater(a, n1, b, n2):
    return fisher_exact([[a, n1 - a], [b, n2 - b]], alternative="greater")[1]


def holm(pvalues):
    """Holm step-down adjusted p-values (dict in, dict out)."""
    order = sorted(pvalues, key=pvalues.get)
    m, running, adjusted = len(order), 0.0, {}
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        adjusted[name] = running
    return adjusted


def main():
    r1 = fisher_greater(21, 28, 4, 28)
    m1 = fisher_greater(6, 28, 4, 28)
    raw = {"M1": m1, "M2": 0.99, "M3": 0.056}   # M2, M3 raw p-values as reported
    adj = holm(raw)

    rows = [
        ("R1  A1 > A4, null failures (21/28 vs. 4/28)", r1, None, "4.6e-06", "-"),
        ("M1  A3 > A4, null failures (6/28 vs. 4/28)", m1, adj["M1"], "0.36", "0.73"),
        ("M2  A4 > A3, recall (raw p from paper)", raw["M2"], adj["M2"], "0.99", "0.99"),
        ("M3  A4 > A2, recall (raw p from paper)", raw["M3"], adj["M3"], "0.056", "0.17"),
    ]
    print(f"{'Test':<48}{'p':>10}{'Holm p':>10}   {'paper p (Holm)':>16}")
    for name, p, h, pp, ph in rows:
        hs = "-" if h is None else f"{h:.2f}"
        print(f"{name:<48}{p:>10.2g}{hs:>10}   {pp + ' (' + ph + ')':>16}")
    ok = (abs(r1 - 4.6e-6) < 0.05e-6 and round(m1, 2) == 0.36 and round(adj["M1"], 2) == 0.73
          and round(adj["M2"], 2) == 0.99 and round(adj["M3"], 2) == 0.17)
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")


if __name__ == "__main__":
    main()

"""Offline guardrail candidates evaluated against standard multiple-testing baselines.

See paper/guardrail_offline_protocol.md. This module holds pure functions only: the rule that
chooses planted levels from frozen priors, and (later) the selection procedures themselves.
"""

import re
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .online_fdr import LORDPlusPlusController, SAFFRONController

# Dimensions whose columns are permuted independently within each vintage quarter, so a lift
# planted on one of their levels is not entangled with grade or with another planted level.
INDEPENDENT_DIMENSIONS: Tuple[str, ...] = (
    "purpose", "inq_band", "delinq_band", "addr_region",
    "dti_decile", "home_ownership", "term", "revol_util_tier",
)

# The six textbook signals of deep_seeded_multisignal_mart, as (dimension, level).
TEXTBOOK_LEVELS: Tuple[Tuple[str, str], ...] = (
    ("purpose", "small_business"), ("inq_band", "Three_Plus_Inq"),
    ("delinq_band", "Two_Plus_Delinq"), ("addr_region", "Southwest"),
    ("dti_decile", "DTI_D8"), ("grade", "F"), ("grade", "G"),
)

# The textbook lifts, assigned in selection order so every signal mart has the same effect sizes.
PLANTED_LIFTS: Tuple[float, ...] = (0.068, 0.055, 0.048, 0.046, 0.036, 0.035)

# Textbook cells cover 7.1%-12.5% of rows; allow half the smallest to twice the largest so new
# signals have comparable power without being forced onto the very same few levels.
PREVALENCE_BAND: Tuple[float, float] = (0.035, 0.25)

PLANTING_RNG_SEED = 20261112


def eligible_levels(prevalence: Mapping[str, Mapping[str, float]]) -> Dict[str, List[str]]:
    """Levels that may host a new planted signal: independent dimension, in band, not textbook."""
    textbook = set(TEXTBOOK_LEVELS)
    lo, hi = PREVALENCE_BAND
    out: Dict[str, List[str]] = {}
    for dim in INDEPENDENT_DIMENSIONS:
        levels = sorted(
            lvl for lvl, share in prevalence.get(dim, {}).items()
            if lo <= share <= hi and (dim, lvl) not in textbook
        )
        if levels:
            out[dim] = levels
    return out


def select_planted_levels(
    kind: str,
    prevalence: Mapping[str, Mapping[str, float]],
    priors: Mapping[str, Mapping[str, float]],
) -> List[Tuple[str, str, float]]:
    """Chooses six (dimension, level, lift) signals, at most one per dimension.

    kind="implausible": in each eligible dimension take the level with the lowest prior, then keep
    the six dimensions whose chosen level has the lowest prior (ties broken by name).
    kind="random": draw six dimensions, then one level in each, with PLANTING_RNG_SEED.
    """
    elig = eligible_levels(prevalence)
    n = len(PLANTED_LIFTS)
    if len(elig) < n:
        raise ValueError(f"only {len(elig)} eligible dimensions, need {n}")
    if kind == "implausible":
        per_dim = []
        for dim, levels in elig.items():
            lvl = min(levels, key=lambda l: (float(priors[dim][l]), l))
            per_dim.append((float(priors[dim][lvl]), dim, lvl))
        chosen = [(d, l) for _, d, l in sorted(per_dim)[:n]]
    elif kind == "random":
        rng = np.random.default_rng(PLANTING_RNG_SEED)
        dims = sorted(elig)
        picked = [dims[i] for i in rng.choice(len(dims), size=n, replace=False)]
        chosen = [(d, elig[d][int(rng.integers(len(elig[d])))]) for d in picked]
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return [(d, l, lift) for (d, l), lift in zip(chosen, PLANTED_LIFTS)]


# =============================================================================
# Selection procedures. Pure functions: p-values and weights in, selected indices out.
# =============================================================================

WEIGHT_CLIP: Tuple[float, float] = (0.2, 5.0)


def atom_weights(
    priors: Mapping[str, Mapping[str, float]], kappa: float, clip: Tuple[float, float] = WEIGHT_CLIP
) -> Dict[Tuple[str, str], float]:
    """Weight per (dimension, level): clip((prior / (1 - prior)) ** kappa)."""
    lo, hi = clip
    out: Dict[Tuple[str, str], float] = {}
    for dim, levels in priors.items():
        for lvl, prior in levels.items():
            p = float(prior)
            if not 0.0 < p < 1.0:
                raise ValueError(f"prior for {dim}={lvl} must be in (0, 1), got {p}")
            out[(dim, lvl)] = float(np.clip((p / (1.0 - p)) ** kappa, lo, hi))
    return out


_EQ_ATOM_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*'((?:[^']|'')*)'\s*$")


_AND_TOKEN_RE = re.compile(r"'(?:[^']|'')*'|\(|\)|\s+AND\s+", re.IGNORECASE)


def _and_atoms(sql_filter: str) -> List[str]:
    """Top-level AND-conjuncts; splits neither inside quoted literals nor inside parentheses."""
    atoms: List[str] = []
    depth = 0
    last = 0
    for m in _AND_TOKEN_RE.finditer(sql_filter):
        tok = m.group(0)
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
        elif tok[0] != "'" and depth == 0:
            atoms.append(sql_filter[last:m.start()])
            last = m.end()
    atoms.append(sql_filter[last:])
    return [a.strip() for a in atoms if a.strip()]


def contrast_weight(sql_filter: str, atom_w: Mapping[Tuple[str, str], float]) -> float:
    """Geometric mean of the atom weights of a conjunctive filter.

    Equality atoms dim = 'level' take atom_w[(dim, level)] (dimension name case-insensitive; 1.0 if absent).
    Any other atom, such as an IN-list, contributes 1.0.
    """
    logs: List[float] = []
    for atom in _and_atoms(sql_filter):
        m = _EQ_ATOM_RE.match(atom)
        if m:
            w = atom_w.get((m.group(1).lower(), m.group(2).replace("''", "'")), 1.0)
        else:
            w = 1.0
        logs.append(float(np.log(w)))
    return float(np.exp(np.mean(logs))) if logs else 1.0


def _renormalise_weights(w: np.ndarray, clip: Tuple[float, float]) -> np.ndarray:
    """Clips weights and rescales them to mean 1 (the Genovese-Roeder-Wasserman condition).

    Solves mean(clip(c * w)) = 1 for the scale c. This is the fixed point of repeated clip-and-renormalise,
    reached exactly rather than by iterating. Equal weights return exactly ones.
    """
    lo, hi = clip
    if not lo <= 1.0 <= hi:
        raise ValueError(f"clip {clip} must contain 1 so that mean-1 weights exist")
    w = np.asarray(w, dtype=float)
    if w.size == 0 or np.all(w == w.flat[0]):
        return np.ones_like(w)
    lo_c, hi_c = -50.0, 50.0  # search log(c)
    for _ in range(100):
        mid = 0.5 * (lo_c + hi_c)
        if np.clip(np.exp(mid) * w, lo, hi).mean() < 1.0:
            lo_c = mid
        else:
            hi_c = mid
    return np.clip(np.exp(0.5 * (lo_c + hi_c)) * w, lo, hi)


def bh_select(p: Sequence[float], q: float) -> np.ndarray:
    """Benjamini-Hochberg: sorted indices rejected at level q, denominator len(p)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=int)
    order = np.argsort(p, kind="stable")
    ok = np.where(p[order] <= q * np.arange(1, m + 1) / m)[0]
    if ok.size == 0:
        return np.array([], dtype=int)
    return np.sort(order[: int(ok.max()) + 1])


def weighted_bh(
    p: Sequence[float], w: Sequence[float], q: float, clip: Tuple[float, float] = WEIGHT_CLIP
) -> np.ndarray:
    """Weighted BH (Genovese, Roeder & Wasserman 2006). Sorted indices rejected at level q.

    Weights are clipped and renormalised to mean 1 over the hypotheses. Then k_hat is the largest k
    with at least k indices satisfying p_i <= q * w_i * k / m, and every p_i <= q * w_i * k_hat / m is rejected.
    With equal weights this is plain BH.
    """
    p = np.asarray(p, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=int)
    w = _renormalise_weights(np.asarray(w, dtype=float), clip)
    # p_i <= q * w_i * k / m  is  p_i / w_i <= q * k / m, so the count for each k is a sorted search
    ratio = np.sort(p / w)
    ks = np.arange(1, m + 1)
    counts = np.searchsorted(ratio, (q * ks) / m, side="right")
    ok = np.where(counts >= ks)[0]
    if ok.size == 0:
        return np.array([], dtype=int)
    k_hat = float(ks[ok.max()])
    return np.where(p <= q * w * k_hat / m)[0]


def prior_ordered_lord(p: Sequence[float], priors_for_contrasts: Sequence[float], alpha: float) -> List[int]:
    """LORD++ fed in order of descending prior weight (stable). Returns the selected original indices, sorted."""
    p = np.asarray(p, dtype=float)
    w = np.asarray(priors_for_contrasts, dtype=float)
    if p.shape != w.shape:
        raise ValueError("p and priors_for_contrasts must have the same length")
    ctrl = LORDPlusPlusController(alpha=alpha)
    selected: List[int] = []
    for i in np.argsort(-w, kind="stable"):
        if ctrl.test_p_value(float(p[i]))["rejected"]:
            selected.append(int(i))
    return sorted(selected)


def saffron_select(p: Sequence[float], alpha: float, lambda_cand: float = 0.5) -> List[int]:
    """SAFFRON over a stream, as SAFFRONController.test_p_value, with candidate counts from prefix sums.

    Same integer counts, gamma indices and summation order as the controller, so the rejections are identical;
    the controller re-sums its candidate history at every step, which is quadratic on long streams.
    Returns the rejected original indices, sorted.
    """
    p = np.asarray(p, dtype=float)
    ctrl = SAFFRONController(alpha=alpha, lambda_cand=lambda_cand)
    w0, lam = ctrl.w0, float(lambda_cand)
    prefix = np.concatenate([[0], np.cumsum(p <= lam)]).astype(int)  # prefix[i] = candidates among steps 1..i
    discoveries: List[int] = []
    selected: List[int] = []
    for t in range(1, len(p) + 1):
        c_0_t = int(prefix[t - 1])
        k_0 = max(1, t - c_0_t)
        ctrl._ensure_gamma(k_0)
        term1 = w0 * ctrl.gamma[k_0 - 1]
        term2 = 0.0
        term3 = 0.0
        if discoveries:
            tau_1 = discoveries[0]
            if tau_1 < t:
                c_1_t = int(prefix[t - 1] - prefix[tau_1])
                k_1 = max(1, t - tau_1 - c_1_t)
                ctrl._ensure_gamma(k_1)
                term2 = ((1.0 - lam) * alpha - w0) * ctrl.gamma[k_1 - 1]
            for tau_j in discoveries[1:]:
                if tau_j < t:
                    c_j_t = int(prefix[t - 1] - prefix[tau_j])
                    k_j = max(1, t - tau_j - c_j_t)
                    ctrl._ensure_gamma(k_j)
                    term3 += (1.0 - lam) * alpha * ctrl.gamma[k_j - 1]
        alpha_t = min(lam, term1 + term2 + term3)
        if p[t - 1] <= alpha_t:
            discoveries.append(t)
            selected.append(t - 1)
    return selected


def _codes(values: np.ndarray) -> Tuple[np.ndarray, int]:
    """Integer codes 0..k-1 for a categorical array, and k."""
    uniq, inv = np.unique(np.asarray(values).astype(str), return_inverse=True)
    return inv.reshape(-1), len(uniq)


def _contingency(a: np.ndarray, ka: int, b: np.ndarray, kb: int) -> np.ndarray:
    """Contingency table of two code arrays."""
    return np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(float)


def _cramers_v(tab: np.ndarray) -> float:
    """Cramer's V from a contingency table (no bias correction); 0.0 if either margin has a single level."""
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return 0.0
    expected = tab.sum(axis=1, keepdims=True) * tab.sum(axis=0, keepdims=True) / tab.sum()
    chi2 = float(((tab - expected) ** 2 / expected).sum())
    n = float(tab.sum())
    return float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))


def screening_split(n: int, rng_seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Random half A (screening, sorted) and its complement B (sorted) of range(n)."""
    perm = np.random.default_rng(rng_seed).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


def cmh_lift_p(codes: np.ndarray, n_strata: int, y: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    """(stratified lift, two-sided p) of the CMH statistic of _compute_cmh_stratified_stats, from bincount sums.

    codes are integer stratum codes per row (0..n_strata-1). The lift is the inverse-variance weighted
    difference of stratum rates, as in the tracker; (0.0, 1.0) when no stratum has both groups.
    """
    m = mask.astype(float)
    n1 = np.bincount(codes, weights=m, minlength=n_strata)
    n0 = np.bincount(codes, minlength=n_strata).astype(float) - n1
    s1 = np.bincount(codes, weights=m * y, minlength=n_strata)
    s0 = np.bincount(codes, weights=y, minlength=n_strata) - s1
    ok = (n1 > 0) & (n0 > 0)
    if not ok.any():
        return 0.0, 1.0
    n1, n0, s1, s0 = n1[ok], n0[ok], s1[ok], s0[ok]
    p_pool = (s1 + s0) / (n1 + n0)
    var = np.maximum(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n0), 1e-9)
    w = 1.0 / var
    den = float(w.sum())
    lift = float((w * (s1 / n1 - s0 / n0)).sum() / den)
    z = lift / max(float(np.sqrt(1.0 / den)), 1e-12)
    return lift, float(2.0 * (1.0 - stats.norm.cdf(abs(z))))


def discover_strata(
    train_df: pd.DataFrame,
    y: np.ndarray,
    candidates: Sequence[str],
    tested_dims: Sequence[str],
    rng_seed: int,
    max_strata: int = 2,
    alpha_outcome: float = 0.01,
    min_mean_v: float = 0.05,
    min_cell: int = 30,
) -> List[str]:
    """Chooses up to max_strata stratifying columns, screened on a random half of the rows.

    A candidate qualifies if (i) its chi-square association with the outcome has p <= alpha_outcome and (ii) its
    mean Cramer's V with the tested dimensions (excluding itself) is >= min_mean_v. Qualifiers are ranked by outcome
    p-value. A second stratifier is added only if every observed cell of the cross-product has >= min_cell screening
    rows.
    """
    n = len(train_df)
    idx, _ = screening_split(n, rng_seed)
    y_s = np.asarray(y)[idx]
    ky, ny = _codes(y_s)
    codes = {d: _codes(train_df[d].values[idx]) for d in set(candidates) | set(tested_dims)}

    scored: List[Tuple[float, str]] = []
    for c in candidates:
        ca, ka = codes[c]
        if ka < 2:
            continue
        tab_y = _contingency(ca, ka, ky, ny)
        p_out = float(stats.chi2_contingency(tab_y, correction=False)[1])
        others = [d for d in tested_dims if d != c]
        if not others:
            continue
        mean_v = float(np.mean([_cramers_v(_contingency(ca, ka, codes[d][0], codes[d][1])) for d in others]))
        if p_out <= alpha_outcome and mean_v >= min_mean_v:
            scored.append((p_out, c))
    scored.sort()
    chosen: List[str] = []
    for _, c in scored:
        if len(chosen) >= max_strata:
            break
        if not chosen:
            chosen.append(c)
            continue
        cross = _contingency(codes[chosen[0]][0], codes[chosen[0]][1], codes[c][0], codes[c][1])
        if cross[cross > 0].min() >= min_cell:
            chosen.append(c)
    return chosen

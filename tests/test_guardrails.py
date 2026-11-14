"""Tests for signalguard/guardrails.py (offline guardrail evaluation)."""

import json
from pathlib import Path

import pytest

from signalguard.guardrails import (
    INDEPENDENT_DIMENSIONS, PLANTED_LIFTS, TEXTBOOK_LEVELS, eligible_levels, select_planted_levels,
)

SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "Data/guardrail_schema_dump.json").read_text())
PREV = SCHEMA["prevalence"]


def _flat_priors(value=0.5):
    return {d: {l: value for l in levels} for d, levels in PREV.items()}


def test_eligible_levels_exclude_textbook_and_out_of_band():
    elig = eligible_levels(PREV)
    assert set(elig) <= set(INDEPENDENT_DIMENSIONS)
    for dim, levels in elig.items():
        for lvl in levels:
            assert (dim, lvl) not in TEXTBOOK_LEVELS
            assert 0.035 <= PREV[dim][lvl] <= 0.25


@pytest.mark.parametrize("kind", ["implausible", "random"])
def test_selection_is_six_distinct_dimensions_with_textbook_lifts(kind):
    chosen = select_planted_levels(kind, PREV, _flat_priors())
    assert [lift for _, _, lift in chosen] == list(PLANTED_LIFTS)
    assert len({d for d, _, _ in chosen}) == 6
    elig = eligible_levels(PREV)
    assert all(lvl in elig[d] for d, lvl, _ in chosen)


def test_random_selection_ignores_priors_and_is_deterministic():
    a = select_planted_levels("random", PREV, _flat_priors(0.1))
    b = select_planted_levels("random", PREV, _flat_priors(0.9))
    assert a == b


def test_implausible_takes_lowest_prior_levels():
    priors = _flat_priors(0.9)
    priors["addr_region"]["Mountain"] = 0.01
    priors["dti_decile"]["DTI_D2"] = 0.02
    chosen = select_planted_levels("implausible", PREV, priors)
    assert chosen[0][:2] == ("addr_region", "Mountain")
    assert chosen[1][:2] == ("dti_decile", "DTI_D2")


# ---------------------------------------------------------------------------- selection procedures
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from signalguard.guardrails import (  # noqa: E402
    atom_weights, bh_select, contrast_weight, discover_strata, prior_ordered_lord, weighted_bh,
)


def test_weighted_bh_with_equal_weights_is_plain_bh():
    rng = np.random.default_rng(3)
    for _ in range(200):
        m = int(rng.integers(1, 40))
        p = rng.uniform(size=m) ** rng.uniform(1, 4)
        assert np.array_equal(weighted_bh(p, np.ones(m), 0.05), bh_select(p, 0.05))


def test_weighted_bh_upweights_a_prior_favoured_hypothesis():
    p = np.array([0.03, 0.04, 0.5, 0.6])
    assert set(bh_select(p, 0.05)) == set()
    assert set(weighted_bh(p, np.array([5.0, 0.2, 0.2, 0.2]), 0.05)) == {0}


def test_contrast_weight_is_geometric_mean_of_equality_atoms():
    aw = atom_weights({"purpose": {"small_business": 0.9, "car": 0.05}}, kappa=1.0)
    assert contrast_weight("purpose = 'small_business'", aw) == pytest.approx(5.0)
    assert contrast_weight("PURPOSE = 'car' AND vintage_quarter = '2024_Q1'", aw) == pytest.approx(0.2 ** 0.5)
    assert contrast_weight("purpose = 'car' AND grade IN ('F', 'G')", aw) == pytest.approx(0.2 ** 0.5)


def test_prior_ordered_lord_feeds_high_prior_first_and_returns_original_indices():
    p = [0.001, 0.5, 0.0001, 0.2]
    assert prior_ordered_lord(p, [1.0, 3.0, 2.0, 0.5], 0.05) == [0, 2]


def test_discover_strata_finds_the_driver_not_a_noise_column():
    rng = np.random.default_rng(7)
    n = 4000
    driver = rng.choice(["x", "y", "z"], size=n)
    dim = np.where(rng.uniform(size=n) < 0.8, driver, rng.choice(["x", "y", "z"], size=n))
    noise = rng.choice(["u", "v"], size=n)
    y = (rng.uniform(size=n) < np.where(driver == "x", 0.3, 0.1)).astype(int)
    df = pd.DataFrame({"driver": driver, "dim": dim, "noise": noise})
    assert discover_strata(df, y, ["driver", "noise"], tested_dims=["dim"], rng_seed=1) == ["driver"]


def test_saffron_select_matches_the_controller_exactly():
    from signalguard.guardrails import saffron_select
    from signalguard.online_fdr import SAFFRONController

    rng = np.random.default_rng(9)
    for alpha in (0.01, 0.2):
        p = rng.uniform(size=900) ** 3
        ctrl = SAFFRONController(alpha=alpha, lambda_cand=0.5)
        expected = [i for i in range(len(p)) if ctrl.test_p_value(float(p[i]))["rejected"]]
        assert saffron_select(p, alpha) == expected

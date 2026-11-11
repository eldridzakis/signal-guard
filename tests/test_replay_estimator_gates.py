"""Unit tests for the exploratory estimator replay harness (scripts/replay_estimator_gates.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import replay_estimator_gates as R  # noqa: E402
from signalguard.deep_exploration_benchmark import UnredactedSQLSessionTracker, build_deep_exploration_warehouse  # noqa: E402
from signalguard.threshold import estimate_effective_tests_from_correlation  # noqa: E402


@pytest.fixture(scope="module")
def wh():
    w = build_deep_exploration_warehouse("deep_confounded_null_mart", seed=42)
    yield w
    w.close()


def test_li_ji_matches_tracker(wh):
    tr = UnredactedSQLSessionTracker(wh, arm="signalguard_live")
    tr.execute_query("SELECT grade, purpose, COUNT(*) n, AVG(default_flag) r FROM train_mart GROUP BY grade, purpose", turn=1)
    assert len(tr.mask_matrix) > 20
    assert R.li_ji_from_R(R.corr_matrix(tr.mask_matrix)) == pytest.approx(tr.m_eff_liji, rel=1e-5)


def test_cheverud_running_matches_library():
    rng = np.random.default_rng(1)
    masks = [rng.random(400) < rng.uniform(0.05, 0.6) for _ in range(30)]
    Rm = R.corr_matrix(masks)
    ref = [estimate_effective_tests_from_correlation(Rm[:k, :k])["M_eff"] for k in range(1, 31)]
    assert np.allclose(R.cheverud_running(Rm), ref, atol=1e-8)


def test_bh_q_matches_standard_bh_when_denominator_is_m():
    p = np.array([0.001, 0.02, 0.03, 0.2, 0.5])
    q = R.bh_q(p, len(p))
    expected = np.minimum.accumulate((p * 5 / np.arange(1, 6))[::-1])[::-1]
    assert np.allclose(q, np.minimum(1, expected))
    assert np.all(R.bh_q(p, 2.0) <= q + 1e-12)  # smaller denominator is more lenient


def test_stratified_g_test_single_stratum_equals_g_test():
    rng = np.random.default_rng(2)
    mask = rng.random(2000) < 0.3
    y = (rng.random(2000) < np.where(mask, 0.25, 0.15)).astype(int)
    p = R.stratified_g_test(mask, y, np.zeros(2000))
    tab = np.array([[np.sum(~mask & (y == 0)), np.sum(~mask & (y == 1))], [np.sum(mask & (y == 0)), np.sum(mask & (y == 1))]])
    g, p_ref, _, _ = stats.chi2_contingency(tab, correction=False, lambda_="log-likelihood")
    assert p == pytest.approx(p_ref, rel=1e-6)


def test_stratified_g_test_ignores_composition_effects():
    """A subgroup concentrated in a high-rate stratum, with no within-stratum effect, is not significant."""
    rng = np.random.default_rng(3)
    strata = np.repeat([0, 1], 4000)
    mask = np.where(strata == 1, rng.random(8000) < 0.6, rng.random(8000) < 0.1)
    y = (rng.random(8000) < np.where(strata == 1, 0.25, 0.10)).astype(int)
    unstrat = stats.chi2_contingency(np.array([[np.sum(~mask & (y == 0)), np.sum(~mask & (y == 1))],
                                               [np.sum(mask & (y == 0)), np.sum(mask & (y == 1))]]), correction=False)[1]
    assert unstrat < 1e-6
    assert R.stratified_g_test(mask, y, strata) > 0.01


def test_extract_sql_precedence():
    assert R.extract_sql("text\n```sql\nSELECT 1\n```") == "SELECT 1"
    assert R.extract_sql("SELECT grade FROM train_mart") == "SELECT grade FROM train_mart"
    assert R.extract_sql("no query here") == ""

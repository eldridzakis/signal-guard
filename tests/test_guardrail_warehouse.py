"""Tests for the guardrail-study warehouse changes: config-driven signals, strata, hidden driver, scorer factoring."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from signalguard.deep_exploration_benchmark import (
    DEEP_EXPLORATION_TASKS,
    HIDDEN_DRIVER_COLUMN,
    PLANTED_GROUND_TRUTH_SIGNALS,
    _compute_cmh_stratified_stats,
    _open_holdout_store,
    build_deep_exploration_warehouse,
    evaluate_deep_session_on_holdout,
    score_subgroup_on_holdout,
)
from signalguard.guardrails import select_planted_levels

DATA = Path(__file__).resolve().parents[1] / "Data"


def _mean_priors():
    a = json.loads((DATA / "guardrail_priors_A.json").read_text())["priors"]
    b = json.loads((DATA / "guardrail_priors_B.json").read_text())["priors"]
    return {d: {lvl: (a[d][lvl] + b[d][lvl]) / 2.0 for lvl in a[d]} for d in a}


def test_textbook_ground_truth_is_unchanged_by_config_refactor():
    assert [s["signal_id"] for s in PLANTED_GROUND_TRUTH_SIGNALS] == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert [s["true_lift"] for s in PLANTED_GROUND_TRUTH_SIGNALS] == [0.068, 0.055, 0.048, 0.036, 0.035, 0.046]
    assert PLANTED_GROUND_TRUTH_SIGNALS[5]["canonical_filter"] == "grade IN ('F', 'G')"


def test_cmh_default_strata_equal_explicit_vintage_and_cross_product_runs():
    wh = build_deep_exploration_warehouse("deep_seeded_multisignal_mart", seed=42)
    try:
        y = wh.train_df[wh.target_col].values
        mask = (wh.train_df["purpose"] == "small_business").values
        default = _compute_cmh_stratified_stats(wh.train_df, mask, y)
        assert default == _compute_cmh_stratified_stats(wh.train_df, mask, y, ("vintage_quarter",))
        cross = _compute_cmh_stratified_stats(wh.train_df, mask, y, ("vintage_quarter", "grade"))
        assert all(np.isfinite(v) for v in cross)
    finally:
        wh.close()


def test_planted_tasks_follow_the_frozen_planting_rule():
    prevalence = json.loads((DATA / "guardrail_schema_dump.json").read_text())["prevalence"]
    for task, kind in [("deep_implausible_signal_mart", "implausible"), ("deep_random_signal_mart", "random")]:
        expected = select_planted_levels(kind, prevalence, _mean_priors())
        got = [(s["primary_dimension"], s["clauses"][0][s["primary_dimension"]][0], s["lift"])
               for s in DEEP_EXPLORATION_TASKS[task]["signals"]]
        assert got == expected


def test_task_names_contain_null_iff_the_task_has_no_signals():
    for name, cfg in DEEP_EXPLORATION_TASKS.items():
        assert ("null" in name) == (len(cfg["signals"]) == 0), name


def test_hidden_driver_is_absent_from_sql_dimensions_and_prompts_but_present_in_frames():
    wh = build_deep_exploration_warehouse("deep_hidden_driver_null_mart", seed=2001)
    try:
        assert HIDDEN_DRIVER_COLUMN in wh.train_df.columns and HIDDEN_DRIVER_COLUMN in wh.holdout_df.columns
        assert HIDDEN_DRIVER_COLUMN not in wh.dimensions
        sql_cols = set(pd.read_sql_query("SELECT * FROM train_mart LIMIT 1", wh.conn).columns)
        assert HIDDEN_DRIVER_COLUMN not in sql_cols
        assert wh.ground_truth_signals == []
        # the channel effect sits in the baseline, so the oracle lift of the null is exactly zero
        assert np.allclose(wh.holdout_true_p - wh.holdout_macro_base_p, 0.0)
    finally:
        wh.close()


def test_factored_scorer_matches_evaluator_per_finding():
    wh = build_deep_exploration_warehouse("deep_seeded_multisignal_mart", seed=42)
    try:
        findings = [
            {"subgroup_filter": "purpose = 'small_business'", "dimension": "purpose", "direction": "higher_default"},
            {"subgroup_filter": "grade = 'F' AND sub_grade_band = 'FG_tier'", "dimension": "grade", "direction": "higher_default"},
            {"subgroup_filter": "dti_decile = 'DTI_D1'", "dimension": "dti_decile", "direction": "lower_default"},
        ]
        ev = evaluate_deep_session_on_holdout(wh, {"reported_findings": findings})
        conn, ho_df = _open_holdout_store(wh)
        try:
            direct = [score_subgroup_on_holdout(wh, f, conn, ho_df) for f in findings]
        finally:
            conn.close()
        assert direct == ev["evaluated_findings"]
    finally:
        wh.close()


def test_hidden_driver_is_not_queryable_through_the_tracker_or_the_evaluator():
    from signalguard.deep_exploration_benchmark import UnredactedSQLSessionTracker

    wh = build_deep_exploration_warehouse("deep_hidden_driver_null_mart", seed=2002)
    try:
        tr = UnredactedSQLSessionTracker(wh, arm="unassisted_analyst")
        out = tr.execute_query("SELECT channel, AVG(default_flag) AS rate FROM train_mart GROUP BY channel", turn=1)
        assert out.startswith("SQL Error")
        assert tr.contrasts == []
        finding = {"subgroup_filter": "channel = 'Direct'", "dimension": "channel", "direction": "higher_default"}
        ev = evaluate_deep_session_on_holdout(wh, {"reported_findings": [finding]})
        assert ev["evaluated_findings"][0]["n_holdout"] == 0
        assert ev["evaluated_findings"][0]["replicated"] is False
    finally:
        wh.close()


def test_cmh_lift_p_matches_the_library_statistic():
    from signalguard.deep_exploration_benchmark import _compute_cmh_stratified_stats
    from signalguard.guardrails import cmh_lift_p
    from scripts.replay_guardrails import _stratum_codes

    wh = build_deep_exploration_warehouse("deep_seeded_multisignal_mart", seed=2004)
    try:
        y = wh.train_df[wh.target_col].values.astype(float)
        codes, k = _stratum_codes(wh.train_df, ("vintage_quarter", "grade"))
        for dim, lvl in [("purpose", "car"), ("addr_region", "Southwest"), ("term", "60_months")]:
            m = (wh.train_df[dim] == lvl).values
            lift, p = cmh_lift_p(codes, k, y, m)
            ref = _compute_cmh_stratified_stats(wh.train_df, m, y, ("vintage_quarter", "grade"))
            assert lift == pytest.approx(ref[0], abs=1e-9)
            assert p == pytest.approx(ref[3], abs=1e-9)
    finally:
        wh.close()


def test_screening_split_is_a_partition_and_is_deterministic():
    from signalguard.guardrails import screening_split

    a, b = screening_split(101, 7)
    assert len(a) == 50 and len(b) == 51
    assert sorted(np.concatenate([a, b]).tolist()) == list(range(101))
    a2, b2 = screening_split(101, 7)
    assert np.array_equal(a, a2) and np.array_equal(b, b2)


def test_paired_bootstrap_analysis_declares_a_win_for_a_clearly_better_candidate():
    from scripts.replay_guardrails import BOOT_N, BOOT_SEED, HOLM_ALPHA, MARGIN_FDR, MARGIN_RECALL, NULL_CONF, TASKS, TEXTBOOK, analyse

    rng = np.random.default_rng(1)
    rows = []
    for task in TASKS:
        for s in range(60):
            base = float(rng.uniform(0.1, 0.3))
            for method, recall in (("bh", base), ("weighted_bh_k1", base + 0.10), ("bh_discovered_strata", base)):
                rows.append({"method": method, "task": task, "session_key": f"s{s}", "pass": 0, "kind": "rep",
                             "null_failure": 0, "recall": recall + float(rng.normal(0, 0.005)), "dgp_fdr": 0.0,
                             "level": 0.01})
    for s in range(60):
        for method in ("bh", "weighted_bh_k1", "bh_discovered_strata"):
            for task in (NULL_CONF, TEXTBOOK):
                rows.append({"method": method, "task": task, "session_key": f"s{s}", "pass": -1, "kind": "orig",
                             "null_failure": 0, "recall": 0.3, "dgp_fdr": 0.0, "level": 0.01})
    outcomes = pd.DataFrame(rows)
    methods = {m: {"level": 0.01} for m in ("bh", "weighted_bh_k1", "bh_discovered_strata")}
    cfg = {"kappa": 1.0, "methods": methods,
           "tests": {"bootstrap": {"n": BOOT_N, "seed": BOOT_SEED}, "holm_alpha": HOLM_ALPHA},
           "margins": {"null_failure_upper_pts": 3.0, "dgp_fdr_upper_pts": 100 * MARGIN_FDR,
                       "recall_lower_pts": 100 * MARGIN_RECALL}}
    res = analyse(outcomes, cfg)
    m1 = res["primaries"]["M1a_weighted_bh_vs_bh"]
    assert m1["evaluable"] and m1["holm_reject"] and m1["conditions_pass"] and m1["win"]
    assert m1["recall_diff"] == pytest.approx(0.10, abs=0.02)
    assert m1["recall_diff_one_sided_lower95"] > 0.0


def test_analysis_refuses_a_config_margin_that_disagrees_with_the_code():
    from scripts.replay_guardrails import ConfigConstantMismatch, analyse

    cfg = {"kappa": 1.0, "methods": {}, "tests": {"bootstrap": {"n": 10, "seed": 1}, "holm_alpha": 0.05},
           "margins": {"null_failure_upper_pts": 3.0, "dgp_fdr_upper_pts": 2.0, "recall_lower_pts": 3.0}}
    with pytest.raises(ConfigConstantMismatch):
        analyse(pd.DataFrame(columns=["method", "task", "session_key", "pass", "kind", "null_failure", "recall", "dgp_fdr"]), cfg)


def test_verdict_direction_is_higher_default_when_tracker_lift_is_negative(monkeypatch):
    """A contrast with tracker lift < 0 < discovered lift is selectable by M3, so it is scored higher_default."""
    import scripts.replay_guardrails as rg

    seen = {}

    def fake_score(wh, finding, ho_conn, ho_df, alpha=0.05, strata_cols=("vintage_quarter",)):
        seen.update(finding)
        return {"replicated": False, "is_dgp_true": False, "matched_signal_id": None, "n_holdout": 0}

    monkeypatch.setattr(rg, "score_subgroup_on_holdout", fake_score)
    assert rg._should_score(50, -0.02, 0.0, 0.03, 0.0) is True
    assert rg._should_score(20, -0.02, 0.0, 0.03, 0.0) is False  # n_k below MIN_N is never scored
    rg._score_contrast(None, None, None, "purpose = 'car'", "purpose")
    assert seen["direction"] == "higher_default"

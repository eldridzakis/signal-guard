"""Tests for the frozen Stage 3 Module A analysis (scripts/analyze_stage3_confirmatory.py).

Covers: per-family complete-cell rule (§8.3), pilot seed 99 and out-of-plan exclusion, Holm over
{M1, M2, M3}, Monte Carlo sign-flip reproducibility with the fixed generator seed, all-zero
differences, §9 interpretation rows, and an end-to-end CLI run on synthetic data.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_stage3_confirmatory as S3


def _row(model: str, task: str, seed: int, arm: str, n_reported: int = 0, recall: float = 0.0,
         status: str = "ok") -> Dict:
    return {
        "session_key": f"{model}__{task}__seed{seed}__{arm}__turns18",
        "model_requested": model, "task_name": task, "seed": seed, "arm": arm,
        "session_status": status, "code_git_sha": "abc123", "code_git_dirty": False,
        "n_reported": n_reported, "n_false_discoveries": n_reported if task == S3.NULL_TASK else 0,
        "exact_dgp_fdr": 1.0 if (task == S3.NULL_TASK and n_reported) else 0.0,
        "decision_time_bonf_pass_frac": 0.5, "m_evaluated": 100, "self_reported_M": 50.0,
        "counting_rationale": f"rationale {arm}", "unique_signal_recall": recall,
        "n_unique_signals_recovered": int(round(recall * 6)),
    }


def make_plan_df(null_fail: Optional[Dict[str, int]] = None, recall: Optional[Dict[str, float]] = None) -> pd.DataFrame:
    """Full Module A plan. null_fail[arm] = number of failures per model (first k seeds fail)."""
    null_fail = null_fail or {S3.A1: 5, S3.A2: 0, S3.A3: 1, S3.A4: 0}
    recall = recall or {S3.A1: 0.5, S3.A2: 1 / 6, S3.A3: 2 / 6, S3.A4: 4 / 6}
    rows: List[Dict] = []
    for m in S3.ALL_MODELS:
        for i, s in enumerate(S3.NULL_SEEDS):
            for arm in S3.ARMS:
                rows.append(_row(m, S3.NULL_TASK, s, arm, n_reported=2 if i < null_fail[arm] else 0))
    for m in S3.CORE_MODELS:
        for s in S3.SIGNAL_SEEDS:
            for arm in S3.ARMS:
                rows.append(_row(m, S3.SIGNAL_TASK, s, arm, n_reported=3, recall=recall[arm]))
    return pd.DataFrame(rows)


def _set_status(df: pd.DataFrame, model: str, task: str, seed: int, arm: str, status: str) -> pd.DataFrame:
    df = df.copy()
    mask = (df["model_requested"] == model) & (df["task_name"] == task) & (df["seed"] == seed) & (df["arm"] == arm)
    assert mask.sum() == 1
    df.loc[mask, "session_status"] = status
    return df


@pytest.fixture(scope="module")
def full_res():
    return S3.run_analysis(make_plan_df())


# =============================================================================
# Complete-cell rule (§8.3)
# =============================================================================

def test_full_plan_cell_counts(full_res):
    assert full_res["n_null_family_cells"] == 28
    assert full_res["n_signal_family_cells"] == 24
    t = full_res["tests"]
    assert t["R1"]["higher_k_n"] == [20, 28] and t["R1"]["lower_k_n"] == [0, 28]
    assert t["M1"]["higher_k_n"] == [4, 28]
    assert t["M2"]["n_pairs"] == 24 and t["M3"]["n_pairs"] == 24


def test_excluded_a2_signal_session_removes_cell_from_m2_m3_only():
    m, s = "gpt-6.1-sol", 48
    df = _set_status(make_plan_df(), m, S3.SIGNAL_TASK, s, S3.A2, "excluded_unparseable")
    res = S3.run_analysis(df)
    assert res["tests"]["M2"]["n_pairs"] == 23  # M2 does not use A2 but shares the §8.3 cell set
    assert res["tests"]["M3"]["n_pairs"] == 23
    assert (m, s) not in {(p["model"], p["seed"]) for p in res["tests"]["M2"]["pairs"]}
    assert res["tests"]["R1"]["n_cells"] == 28
    assert res["tests"]["M1"]["higher_k_n"][1] == 28


def test_excluded_a2_null_session_does_not_touch_r1_m1():
    df = _set_status(make_plan_df(), "claude-opus-5-5", S3.NULL_TASK, 50, S3.A2, "excluded_unparseable")
    res = S3.run_analysis(df)
    assert res["tests"]["R1"]["n_cells"] == 28
    assert res["tests"]["M2"]["n_pairs"] == 24


def test_excluded_a3_null_session_removes_cell_from_r1_and_m1():
    m, s = "claude-sonnet-5-5", 50  # seed 50 is a failing A1 seed in the default plan
    df = _set_status(make_plan_df(), m, S3.NULL_TASK, s, S3.A3, "infrastructure_failure")
    res = S3.run_analysis(df)
    t = res["tests"]
    assert t["R1"]["n_cells"] == 27
    assert t["R1"]["higher_k_n"] == [19, 27] and t["R1"]["lower_k_n"] == [0, 27]
    assert t["M1"]["higher_k_n"] == [3, 27] and t["M1"]["lower_k_n"][1] == 27
    assert t["M2"]["n_pairs"] == 24
    blocked = [c for c in res["cell_reports"]["null_R1_M1"] if not c["complete"]]
    assert len(blocked) == 1 and S3.A3 in blocked[0]["blocking_arms"]


def test_missing_session_counts_as_incomplete():
    df = make_plan_df()
    df = df[~((df["model_requested"] == "gpt-6.1-sol") & (df["task_name"] == S3.NULL_TASK)
              & (df["seed"] == 56) & (df["arm"] == S3.A4))]
    res = S3.run_analysis(df)
    assert res["tests"]["R1"]["n_cells"] == 27
    assert any("missing" in c["blocking_arms"] for c in res["cell_reports"]["null_R1_M1"])


def test_dirty_code_session_is_excluded():
    df = make_plan_df()
    mask = (df["model_requested"] == "gpt-6.1-sol") & (df["task_name"] == S3.NULL_TASK) & (df["seed"] == 51) & (df["arm"] == S3.A1)
    df.loc[mask, "code_git_dirty"] = True
    res = S3.run_analysis(df)
    assert res["tests"]["R1"]["n_cells"] == 27
    assert "excluded_dirty_code" in {e["exclusion_reason"] for e in res["exclusions"]}


# =============================================================================
# Plan filtering
# =============================================================================

def test_pilot_seed_99_and_out_of_plan_rows_are_dropped(full_res):
    base = make_plan_df()
    extra = pd.DataFrame([
        _row("claude-sonnet-5-5", S3.NULL_TASK, 99, S3.A1, n_reported=0),      # pilot: would lower A1 rate
        _row("claude-sonnet-5-5", S3.SIGNAL_TASK, 99, S3.A4, recall=0.0),     # pilot signal
        _row("claude-opus-5-5", S3.SIGNAL_TASK, 47, S3.A4, recall=1.0),       # Opus not in signal plan
        _row("claude-sonnet-5-5", S3.NULL_TASK, 43, S3.A1, n_reported=0),     # Stage 2 seed
        _row("claude-sonnet-5-5", S3.NULL_TASK, 50, "prompt_statistician"),   # Stage 2 arm
        _row("claude-sonnet-5-5", "deep_confounded_null_mart_narrow", 50, S3.A1),  # Module B
    ])
    res = S3.run_analysis(pd.concat([base, extra], ignore_index=True))
    for name in ("R1", "M1", "M2", "M3"):
        assert res["tests"][name]["p_raw"] == pytest.approx(full_res["tests"][name]["p_raw"])
    reasons = sorted(e["exclusion_reason"] for e in res["exclusions"])
    assert reasons == sorted(["pilot_seed_99_excluded", "pilot_seed_99_excluded", "out_of_plan_model",
                              "out_of_plan_seed", "out_of_plan_arm", "out_of_plan_task"])
    assert res["descriptive"]["null_failures_by_arm"][0]["sessions"] == 28


def test_duplicate_keeps_last_record():
    df = make_plan_df()
    dup = _row("gpt-6.1-sol", S3.NULL_TASK, 56, S3.A4, n_reported=4)  # A4 failure supersedes earlier row
    res = S3.run_analysis(pd.concat([df, pd.DataFrame([dup])], ignore_index=True))
    assert res["tests"]["R1"]["lower_k_n"] == [1, 28]
    assert "superseded_duplicate" in {e["exclusion_reason"] for e in res["exclusions"]}


def test_failure_log_only_sessions_reported():
    df = make_plan_df()
    df = df[~((df["model_requested"] == "gpt-6.1-sol") & (df["task_name"] == S3.SIGNAL_TASK)
              & (df["seed"] == 47) & (df["arm"] == S3.A3))]
    failures = pd.DataFrame([
        {"model_requested": "gpt-6.1-sol", "task_name": S3.SIGNAL_TASK, "seed": 47, "arm": S3.A3, "error_type": "HTTPError"},
        {"model_requested": "gpt-6.1-sol", "task_name": S3.SIGNAL_TASK, "seed": 99, "arm": S3.A3, "error_type": "HTTPError"},
    ])
    res = S3.run_analysis(df, failures)
    reasons = [e["exclusion_reason"] for e in res["exclusions"]]
    assert reasons == ["infrastructure_failure:HTTPError"]
    assert res["tests"]["M2"]["n_pairs"] == 23


# =============================================================================
# Holm and tests
# =============================================================================

def test_holm_ordering_and_r1_unadjusted(full_res):
    t = full_res["tests"]
    raw = {k: t[k]["p_raw"] for k in ("M1", "M2", "M3")}
    order = sorted(raw, key=raw.get)
    expected, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (3 - i) * raw[k]))
        expected[k] = running
    for k in raw:
        assert t[k]["p_adjusted"] == pytest.approx(expected[k])
        assert t[k]["reject"] == (expected[k] < 0.05)
    adj = [t[k]["p_adjusted"] for k in order]
    assert adj == sorted(adj)
    assert t["R1"]["p_adjusted"] == t["R1"]["p_raw"] and t["R1"]["reject"]


def test_holm_step_down_example():
    adj = S3.holm_adjust({"M1": 0.04, "M2": 0.01, "M3": 0.03})
    assert adj["M2"] == pytest.approx(0.03)
    assert adj["M3"] == pytest.approx(0.06)
    assert adj["M1"] == pytest.approx(0.06)  # monotone: max(0.06, 0.04)


def test_fisher_matches_scipy(full_res):
    from scipy.stats import fisher_exact
    _, p = fisher_exact([[20, 8], [0, 28]], alternative="greater")
    assert full_res["tests"]["R1"]["p_raw"] == pytest.approx(p)


def test_sign_flip_reproducible_with_fixed_seed():
    rng = np.random.default_rng(1)
    d = rng.choice([-1 / 6, 0, 1 / 6, 2 / 6], size=24)
    a = S3.sign_flip_mc_p(d)
    b = S3.sign_flip_mc_p(d)
    assert a == b
    assert a["B"] == 200_000
    assert a["p"] == pytest.approx((1 + a["n_exceed"]) / (1 + 200_000))
    p_hat = a["n_exceed"] / 200_000
    assert a["mc_se"] == pytest.approx(np.sqrt(p_hat * (1 - p_hat) / 200_000))
    # Independently reproducible: M2 and M3 each use a fresh generator with seed 20261106.
    res = S3.run_analysis(make_plan_df())
    res2 = S3.run_analysis(make_plan_df())
    assert res["tests"]["M2"]["p_raw"] == res2["tests"]["M2"]["p_raw"]


def test_sign_flip_close_to_exact_for_small_n():
    from scripts.analyze_stage2_confirmatory import sign_flip_exact_p
    d = np.array([0.5, 1 / 6, -1 / 6, 2 / 6, 0.0, 1 / 6, 0.5, -2 / 6, 1 / 6, 0.0])
    mc = S3.sign_flip_mc_p(d)
    assert mc["p"] == pytest.approx(sign_flip_exact_p(d), abs=5 * mc["mc_se"] + 1e-5)


def test_all_zero_differences():
    res = S3.run_analysis(make_plan_df(recall={S3.A1: 0.5, S3.A2: 0.5, S3.A3: 0.5, S3.A4: 0.5}))
    for name in ("M2", "M3"):
        t = res["tests"][name]
        assert t["mean_difference"] == 0.0
        assert t["p_raw"] == 1.0 and t["mc_se"] == 0.0 and not t["reject"]
    ci = res["ledger_ci"]
    assert ci["ci"] == [0.0, 0.0] and ci["within_pm_0_10"]
    sf = S3.sign_flip_mc_p(np.zeros(24))
    assert sf["p"] == 1.0


def test_strong_effects_reject(full_res):
    t = full_res["tests"]
    assert t["M2"]["mean_difference"] == pytest.approx(2 / 6)
    assert t["M2"]["p_raw"] == pytest.approx(1 / 200_001)
    assert t["M2"]["reject"] and t["M3"]["reject"]


# =============================================================================
# §9 interpretation and descriptives
# =============================================================================

def test_interpretation_attributable_to_statistics():
    res = S3.run_analysis(make_plan_df(null_fail={S3.A1: 5, S3.A2: 0, S3.A3: 0, S3.A4: 0},
                                       recall={S3.A1: 0.5, S3.A2: 0.5, S3.A3: 0.5, S3.A4: 0.5}))
    rows = " ".join(res["interpretation"])
    assert "attributable to giving the agent computed statistics" in rows
    assert "M3 not rejected" in rows
    assert "R1 rejected" in rows


def test_interpretation_a3_unsafe_flag_row():
    res = S3.run_analysis(make_plan_df(null_fail={S3.A1: 5, S3.A2: 0, S3.A3: 1, S3.A4: 0},
                                       recall={S3.A1: 0.5, S3.A2: 0.5, S3.A3: 0.5, S3.A4: 0.5}))
    # A3 4/28 failures: M1 not rejected at Holm (p ~ 0.056 raw), CI within +/-0.10, A3 > 2.
    assert not res["tests"]["M1"]["reject"]
    rows = " ".join(res["interpretation"])
    assert "Neither rejected, CI within +/-0.10, but A3 has >= 3/28 null failures (4/28)" in rows
    assert "attributable to giving the agent computed statistics" not in rows
    assert res["descriptive"]["a2_a3_failure_flag"]["triggered"]
    assert res["descriptive"]["a2_a3_failure_flag"]["arms"] == [S3.A3]


def test_descriptives_present(full_res):
    d = full_res["descriptive"]
    assert [r["arm"] for r in d["null_failures_by_arm"]] == list(S3.ARMS)
    assert d["a3_self_reported_vs_evaluated"]["n_sessions"] == 28 + 24
    assert d["a3_self_reported_vs_evaluated"]["median_ratio"] == pytest.approx(0.5)
    assert {r["arm"] for r in d["counting_rationales"]} == {S3.A2, S3.A3}
    sec = {r["arm"]: r for r in full_res["secondary_endpoints"]}
    assert sec[S3.A4]["sessions"] == 52


def test_table_s3_1_shape(full_res):
    tab = S3.table_s3_1(full_res)
    assert list(tab["test"]) == ["R1", "M1", "M2", "M3"]
    assert np.isnan(tab.loc[0, "p_holm"])
    assert "| R1 |" in S3.table_s3_1_markdown(tab)


def test_cli_end_to_end(tmp_path):
    csv = tmp_path / "per_session.csv"
    make_plan_df().to_csv(csv, index=False)
    out = tmp_path / "out"
    S3.main(["--per-session-csv", str(csv), "--failure-log", str(tmp_path / "none.jsonl"),
             "--replay-csv", str(tmp_path / "none.csv"), "--out-dir", str(out)])
    for name in ("stage3_confirmatory_results.json", "stage3_confirmatory_results.md",
                 "stage3_table_s3_1.csv", "stage3_table_s3_1.md", "fig_s3_1_stage3_module_a.png"):
        assert (out / name).exists()

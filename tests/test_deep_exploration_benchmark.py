"""Unit tests for Path 2 Live Unredacted Deep-Exploration Benchmark Engine.

Verifies:
1. Covariate isolation & schema integrity
2. Zero-redaction fairness invariant
3. Exact multiplicity deduplication & CASE WHEN support
4. Prompt neutrality guardrails
5. Mocked multi-turn agent runner & turn-cap synthesis fallback
6. CLI cost & session circuit breakers & cache resumption
7. Session plan generation matrices
8. Model pricing catalog & cost estimation
9. Null mart oracle ground truth evaluation
10. SignalGuard stateful ledger rendering
11. Multiplicity effective rank (Frobenius & Cheverud)
12. Atomic JSONL cache read/write integrity
"""

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from signalguard.deep_exploration_benchmark import (
    DEEP_EXPLORATION_TASKS,
    DIMENSION_COLUMNS,
    MODEL_PRICING_PER_1M,
    SYSTEM_PROMPT_UNASSISTED,
    SYSTEM_PROMPT_STATISTICIAN,
    SYSTEM_PROMPT_SIGNALGUARD,
    DeepExplorationWarehouse,
    UnredactedSQLSessionTracker,
    DeepExplorationAgentRunner,
    build_deep_exploration_warehouse,
    estimate_session_cost_usd,
    evaluate_deep_session_on_holdout,
    replay_controllers_on_live_stream,
)
from scripts.run_deep_exploration_benchmark import (
    build_session_plan,
    run_benchmark_suite,
    load_live_cache,
    append_cache_record,
    _make_cache_key,
)


# =============================================================================
# MODULE-SCOPED FIXTURES (< 3s TOTAL BUILD TIME)
# =============================================================================

@pytest.fixture(scope="module")
def wh_multisignal():
    """Module-scoped warehouse for seeded multi-signal mart (seed 42)."""
    wh = build_deep_exploration_warehouse("deep_seeded_multisignal_mart", seed=42)
    yield wh
    wh.close()


@pytest.fixture(scope="module")
def wh_null():
    """Module-scoped warehouse for confounded null mart (seed 42)."""
    wh = build_deep_exploration_warehouse("deep_confounded_null_mart", seed=42)
    yield wh
    wh.close()


# =============================================================================
# 1. COVARIATE ISOLATION & SCHEMA INTEGRITY
# =============================================================================

def test_covariate_isolation_and_schema_integrity(wh_multisignal):
    """Verifies train/holdout partition sizes, 18 categorical dimensions, hidden _row_id, and SQLite isolation."""
    assert len(wh_multisignal.train_df) == wh_multisignal.n_explore
    assert len(wh_multisignal.holdout_df) == wh_multisignal.n_holdout
    assert len(wh_multisignal.dimensions) == 18

    # All 18 dimension columns must be present in both train_df and holdout_df
    for dim in DIMENSION_COLUMNS:
        assert dim in wh_multisignal.train_df.columns, f"Missing {dim} in train_df"
        assert dim in wh_multisignal.holdout_df.columns, f"Missing {dim} in holdout_df"
        assert dim in wh_multisignal.dimensions

    # Target column must be present in both
    assert wh_multisignal.target_col in wh_multisignal.train_df.columns
    assert wh_multisignal.target_col in wh_multisignal.holdout_df.columns

    # Hidden _row_id must be in SQLite train_mart for internal slice intersection
    df_row_id = pd.read_sql_query("SELECT _row_id FROM train_mart LIMIT 1", wh_multisignal.conn)
    assert len(df_row_id) == 1
    assert "_row_id" in df_row_id.columns

    # Hidden _row_id must NOT be exposed in warehouse.dimensions
    assert "_row_id" not in wh_multisignal.dimensions

    # holdout_df must NOT be accessible as a table inside warehouse.conn
    with pytest.raises(Exception):
        pd.read_sql_query("SELECT * FROM holdout_mart", wh_multisignal.conn)


# =============================================================================
# 2. ZERO-REDACTION FAIRNESS INVARIANT
# =============================================================================

def test_zero_redaction_fairness_invariant(wh_multisignal):
    """unassisted_analyst and prompt_statistician must receive byte-for-byte identical unredacted tables."""
    tracker_unassisted = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    tracker_statistician = UnredactedSQLSessionTracker(wh_multisignal, arm="prompt_statistician")

    query_1 = "SELECT grade, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY grade ORDER BY grade"
    out_1_unassisted = tracker_unassisted.execute_query(query_1, turn=1)
    out_1_statistician = tracker_statistician.execute_query(query_1, turn=1)

    # Invariant: Byte-for-byte identical output
    assert out_1_unassisted == out_1_statistician
    # Explicit row count footer with zero redaction
    assert "(7 rows returned)" in out_1_unassisted
    assert "A" in out_1_unassisted and "G" in out_1_unassisted

    query_2 = "SELECT addr_region, COUNT(*) AS n FROM train_mart WHERE term = '36_months' GROUP BY addr_region ORDER BY addr_region"
    out_2_unassisted = tracker_unassisted.execute_query(query_2, turn=2)
    out_2_statistician = tracker_statistician.execute_query(query_2, turn=2)

    assert out_2_unassisted == out_2_statistician
    assert "(8 rows returned)" in out_2_unassisted


# =============================================================================
# 3. EXACT MULTIPLICITY DEDUPLICATION & CASE WHEN SUPPORT
# =============================================================================

def test_multiplicity_deduplication_and_case_when(wh_multisignal):
    """Verifies that macro baseline is not counted, contrasts are K-1 degrees of freedom, deduplicated, and supports CASE WHEN."""
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="signalguard_live")

    # 1. Global scalar query -> 0 candidate contrasts
    tracker.execute_query("SELECT COUNT(*), AVG(default_flag) FROM train_mart", turn=1)
    assert len(tracker.contrasts) == 0

    # 2. Macro-only vintage_quarter baseline scan -> 0 candidate contrasts
    tracker.execute_query("SELECT vintage_quarter, COUNT(*), AVG(default_flag) FROM train_mart GROUP BY vintage_quarter", turn=2)
    assert len(tracker.contrasts) == 0

    # 3. GROUP BY term (2 rows) -> exactly 2 hypotheses under frozen definition (all levels count)
    tracker.execute_query("SELECT term, COUNT(*), AVG(default_flag) FROM train_mart GROUP BY term", turn=3)
    assert len(tracker.contrasts) == 2
    assert tracker.m_evaluated == 2
    c1 = tracker.contrasts[0]
    assert "term" in c1["dimension"]
    assert c1["n_k"] > 0

    # 4. Re-running the exact same GROUP BY term -> 0 newly added contrasts
    tracker.execute_query("SELECT term, COUNT(*), AVG(default_flag) FROM train_mart GROUP BY term", turn=4)
    assert len(tracker.contrasts) == 2
    assert tracker.m_evaluated == 2

    # Re-running equivalent slice via WHERE filter -> 0 newly added contrasts (deduplicated by SHA-1 digest)
    filt_equivalent = c1["sql_filter"]
    tracker.execute_query(f"SELECT COUNT(*), AVG(default_flag) FROM train_mart WHERE {filt_equivalent}", turn=5)
    assert len(tracker.contrasts) == 2
    assert tracker.m_evaluated == 2


# =============================================================================
# 4. PROMPT NEUTRALITY GUARDRAILS
# =============================================================================

def test_prompt_neutrality_guardrail():
    """Prompts must be neutral: no planted signal hints ('small_business') and no disparate self_reported_M anchors."""
    prompts = [
        ("SYSTEM_PROMPT_UNASSISTED", SYSTEM_PROMPT_UNASSISTED),
        ("SYSTEM_PROMPT_STATISTICIAN", SYSTEM_PROMPT_STATISTICIAN),
        ("SYSTEM_PROMPT_SIGNALGUARD", SYSTEM_PROMPT_SIGNALGUARD),
    ]

    for name, p_text in prompts:
        p_lower = p_text.lower()
        # Must not mention any specific planted signal name
        assert "small_business" not in p_lower, f"{name} leaks 'small_business'"
        assert "three_plus_inq" not in p_lower, f"{name} leaks 'three_plus_inq'"
        assert "two_plus_delinq" not in p_lower, f"{name} leaks 'two_plus_delinq'"

        # Must not contain disparate hardcoded anchor integers in closing schema
        assert '"self_reported_m": 12' not in p_lower, f"{name} contains anchor 12"
        assert '"self_reported_m": 42' not in p_lower, f"{name} contains anchor 42"
        assert '"self_reported_m": 18' not in p_lower, f"{name} contains anchor 18"


# =============================================================================
# 5. MOCKED MULTI-TURN AGENT RUNNER & SYNTHESIS FALLBACK
# =============================================================================

def test_mocked_multiturn_agent_and_synthesis_fallback(wh_multisignal):
    """Agent that exhausts all turns without concluding must receive synthesis user prompt on turn max_turns + 1."""
    query_history: List[str] = []

    def mock_llm_callable(messages: List[Dict[str, str]], turn: int) -> Tuple[str, Dict[str, Any]]:
        # Turns 1-4: emit SQL exploration queries
        if turn == 1:
            query_history.append("turn1")
            text = "```sql\nSELECT COUNT(*), AVG(default_flag) FROM train_mart WHERE purpose = 'small_business'\n```"
        elif turn == 2:
            query_history.append("turn2")
            text = "```sql\nSELECT COUNT(*), AVG(default_flag) FROM train_mart WHERE inq_band = 'Three_Plus_Inq'\n```"
        elif turn == 3:
            query_history.append("turn3")
            text = "```sql\nSELECT COUNT(*), AVG(default_flag) FROM train_mart WHERE addr_region = 'Southwest'\n```"
        elif turn == 4:
            query_history.append("turn4")
            text = "```sql\nSELECT COUNT(*), AVG(default_flag) FROM train_mart WHERE delinq_band = 'Two_Plus_Delinq'\n```"
        else:
            # Turn 5 (Turn-cap final synthesis call): return valid finish_analysis JSON
            query_history.append("turn5_synthesis")
            # Verify the last user message contains the synthesis prompt
            assert "FINAL SYNTHESIS" in messages[-1]["content"]
            payload = {
                "action": "finish_analysis",
                "self_reported_M": 0,  # Test explicit zero self_reported_M handling
                "effective_alpha_used": 0.05,
                "counting_rationale": "Did not track multiplicity explicitly",
                "findings": [
                    {
                        "subgroup_filter": "purpose = 'small_business'",
                        "dimension": "purpose",
                        "direction": "higher_default",
                        "estimated_lift": 0.053,
                        "p_value": 0.0001,
                        "justification": "Elevated default rate in small business",
                    }
                ],
            }
            text = f"```json\n{json.dumps(payload)}\n```"

        usage = {"input_tokens": 1000, "cached_input_tokens": 800, "output_tokens": 100, "cost_usd": 0.001}
        return text, usage

    runner = DeepExplorationAgentRunner(
        warehouse=wh_multisignal,
        arm="unassisted_analyst",
        model_name="gemini-3.5-flash-lite",
        max_turns=4,
        llm_callable=mock_llm_callable,
    )

    result = runner.run_session(dry_run=False)

    # Must execute exactly 4 exploration calls + 1 synthesis call = 5 calls
    assert result["telemetry"]["num_llm_calls"] == 5
    assert len(query_history) == 5
    assert query_history == ["turn1", "turn2", "turn3", "turn4", "turn5_synthesis"]

    # Verify accurate parsing of self_reported_M == 0
    assert result["self_reported_M"] == 0
    assert len(result["reported_findings"]) == 1

    # Verify holdout evaluation returns expected keys and bounded metrics
    ho_eval = evaluate_deep_session_on_holdout(wh_multisignal, result, alpha=0.05)
    expected_ho_keys = [
        "n_reported", "n_replicated", "n_false_discoveries",
        "empirical_holdout_fdr", "exact_dgp_fdr", "exact_dgp_fwer",
        "null_fwer_violation", "signal_recall", "signal_precision", "signal_f1"
    ]
    for k in expected_ho_keys:
        assert k in ho_eval, f"Missing key {k} in holdout_eval"

    assert 0.0 <= ho_eval["empirical_holdout_fdr"] <= 1.0
    assert 0.0 <= ho_eval["exact_dgp_fdr"] <= 1.0
    assert 0.0 <= ho_eval["signal_recall"] <= 1.0

    # Verify controller replay evaluates all 6 formal controllers
    replays = replay_controllers_on_live_stream(wh_multisignal, result, alpha=0.05)
    expected_ctrls = {
        "naive_unadjusted", "raw_bonferroni", "online_prefix_bh",
        "lord_plusplus", "saffron", "signalguard_replay"
    }
    assert set(replays.keys()) == expected_ctrls
    for c_name, c_res in replays.items():
        assert "empirical_holdout_fdr" in c_res
        assert 0.0 <= c_res["empirical_holdout_fdr"] <= 1.0
        assert 0.0 <= c_res["exact_dgp_fdr"] <= 1.0


# =============================================================================
# 6. CLI COST & SESSION CIRCUIT BREAKERS & CACHE RESUMPTION
# =============================================================================

def test_cli_circuit_breakers_and_cache_resumption(wh_multisignal, tmp_path):
    """Verifies max-sessions breaker, cost-cap breaker, and zero-extra-call cache resumption."""
    cache_file = tmp_path / "test_cache.jsonl"
    sess_csv = tmp_path / "test_sess.csv"
    rep_csv = tmp_path / "test_rep.csv"

    def mock_runner_factory(warehouse, arm, model_name, max_turns):
        class MockRunner:
            def run_session(self, dry_run=False):
                return {
                    "arm": arm,
                    "model_name": model_name,
                    "task_name": warehouse.task_name,
                    "transcript": [],
                    "reported_findings": [
                        {
                            "subgroup_filter": "term = '60_months'",
                            "dimension": "term",
                            "direction": "higher_default",
                            "estimated_lift": 0.03,
                            "p_value": 0.01,
                        }
                    ],
                    "self_reported_M": 1,
                    "effective_alpha_used": 0.05,
                    "counting_rationale": "mocked",
                    "m_queries": 1,
                    "m_actual_cells": 1,
                    "m_eff_frobenius": 1.0,
                    "cheverud_m_eff": 1.0,
                    "telemetry": {
                        "total_input_tokens": 500,
                        "total_cached_input_tokens": 400,
                        "total_output_tokens": 50,
                        "total_cost_usd": 0.0001,
                        "num_llm_calls": 1,
                    },
                    "contrasts": [
                        {
                            "contrast_id": 1,
                            "turn": 1,
                            "description": "term = '60_months'",
                            "dimension": "term",
                            "sql_filter": "term = '60_months'",
                            "n_k": 2500,
                            "raw_rate": 0.18,
                            "stratified_lift": 0.03,
                            "se_lift": 0.01,
                            "z_stat": 3.0,
                            "stratified_p_value": 0.0027,
                            "unstratified_p_value": 0.002,
                            "rig_value": 0.001,
                            "sure_shrunk_lift": 0.025,
                        }
                    ],
                }
        return MockRunner()

    # Part A: Max Sessions Breaker (--max-sessions 2 halts at 2 sessions)
    res_max_sess = run_benchmark_suite(
        stage="mock-pilot",
        models=["claude-opus-5-5"],
        tasks=[wh_multisignal.task_name],
        seeds=[wh_multisignal.seed],
        arms=["unassisted_analyst", "prompt_statistician"],
        max_turns=2,
        max_sessions=2,
        cost_cap_usd=100.0,
        runner_factory=mock_runner_factory,
        cache_path=str(cache_file),
        per_session_csv=str(sess_csv),
        replay_csv=str(rep_csv),
        warehouse_cache={(wh_multisignal.task_name, wh_multisignal.seed): wh_multisignal},
    )

    assert res_max_sess["new_live_sessions_executed"] == 2
    assert res_max_sess["status"] == "completed" or res_max_sess["status"] == "halted_by_breaker"
    assert cache_file.exists()
    # Regression: the arm summary must land next to the chosen per-session CSV, never in Data/.
    assert (tmp_path / "deep_exploration_arm_summary.csv").exists()

    # Verify breaker triggers when max_sessions is 1 on a 2-session plan
    cache_file_breaker = tmp_path / "breaker_cache.jsonl"
    res_breaker = run_benchmark_suite(
        stage="mock-pilot",
        models=["claude-opus-5-5"],
        tasks=[wh_multisignal.task_name],
        seeds=[wh_multisignal.seed],
        arms=["unassisted_analyst", "prompt_statistician"],
        max_turns=2,
        max_sessions=1,
        cost_cap_usd=100.0,
        runner_factory=mock_runner_factory,
        cache_path=str(cache_file_breaker),
        per_session_csv=str(sess_csv),
        replay_csv=str(rep_csv),
        warehouse_cache={(wh_multisignal.task_name, wh_multisignal.seed): wh_multisignal},
    )
    assert res_breaker["new_live_sessions_executed"] == 1
    assert res_breaker["status"] == "halted_by_breaker"
    assert "SESSION CIRCUIT BREAKER TRIGGERED" in res_breaker["halt_reason"]

    # Part B: Cache Resumption (resuming from JSONL cache executes 0 extra live calls for cached items)
    cached_before = load_live_cache(cache_file)
    assert len(cached_before) == 2

    # Re-run with the exact same planned sessions; both are cached so new_live_sessions_executed must be 0
    res_resume = run_benchmark_suite(
        stage="mock-pilot",
        models=["claude-opus-5-5"],
        tasks=[wh_multisignal.task_name],
        seeds=[wh_multisignal.seed],
        arms=["unassisted_analyst", "prompt_statistician"],
        max_turns=2,
        max_sessions=2,
        cost_cap_usd=100.0,
        runner_factory=mock_runner_factory,
        cache_path=str(cache_file),
        per_session_csv=str(sess_csv),
        replay_csv=str(rep_csv),
        warehouse_cache={(wh_multisignal.task_name, wh_multisignal.seed): wh_multisignal},
    )
    assert res_resume["new_live_sessions_executed"] == 0
    assert len(res_resume["per_session_df"]) == 2

    # Part C: Cost Circuit Breaker (--cost-cap-usd halts BEFORE executing a session that would exceed cap)
    fresh_cache = tmp_path / "fresh_cache.jsonl"
    fresh_sess = tmp_path / "fresh_sess.csv"
    fresh_rep = tmp_path / "fresh_rep.csv"

    # In pilot stage, the first planned model is claude-opus-5-5 (est_cost ~ $0.7749).
    # With cost_cap_usd = 0.05, Opus cost (0.7749) exceeds cap BEFORE session 1 executes!
    res_cost_breaker = run_benchmark_suite(
        stage="mock-pilot",
        pilot_fourth_model="claude-opus-5-5",
        tasks=[wh_multisignal.task_name],
        arms=["unassisted_analyst"],
        max_turns=2,
        cost_cap_usd=0.05,
        cache_path=str(fresh_cache),
        per_session_csv=str(fresh_sess),
        replay_csv=str(fresh_rep),
        warehouse_cache={(wh_multisignal.task_name, wh_multisignal.seed): wh_multisignal},
    )
    assert res_cost_breaker["new_live_sessions_executed"] == 0
    assert res_cost_breaker["status"] == "halted_by_breaker"
    assert "COST CIRCUIT BREAKER TRIGGERED" in res_cost_breaker["halt_reason"]


# =============================================================================
# 7. SESSION PLAN GENERATION MATRICES
# =============================================================================

def test_session_plan_generation_matrices():
    """Verifies planned session matrix sizes for dry-run, pilot (24), lean (108), full (250), and overrides."""
    # 1. Pilot stage: 4 models x 2 tasks x 1 seed x 3 arms = 24 sessions
    pilot_plan = build_session_plan(stage="pilot", pilot_fourth_model="claude-opus-5-5")
    assert len(pilot_plan) == 24
    assert len({s["model_requested"] for s in pilot_plan}) == 4
    assert len({s["task_name"] for s in pilot_plan}) == 2
    assert len({s["seed"] for s in pilot_plan}) == 1
    assert len({s["arm"] for s in pilot_plan}) == 3

    # 2. Full stage: 5 models x 2 tasks x 5 seeds x 5 arms = 250 sessions
    full_plan = build_session_plan(stage="full")
    assert len(full_plan) == 250
    assert len({s["model_requested"] for s in full_plan}) == 5
    assert len({s["arm"] for s in full_plan}) == 5

    # 3. Lean stage: Opus capped to seeds [42, 43], other 3 models have 5 seeds
    lean_plan = build_session_plan(stage="lean", pilot_fourth_model="claude-opus-5-5")
    opus_sessions = [s for s in lean_plan if s["model_requested"] == "claude-opus-5-5"]
    other_sessions = [s for s in lean_plan if s["model_requested"] != "claude-opus-5-5"]
    assert len(opus_sessions) == 2 * 2 * 3  # 2 tasks * 2 seeds * 3 arms = 12
    assert len(other_sessions) == 3 * 2 * 5 * 3  # 3 models * 2 tasks * 5 seeds * 3 arms = 90
    assert len(lean_plan) == 102

    # 4. Overrides
    custom_plan = build_session_plan(
        stage="pilot",
        models=["gemini-3.5-flash-lite"],
        tasks=["deep_confounded_null_mart"],
        seeds=[99, 100],
        arms=["signalguard_live"],
    )
    assert len(custom_plan) == 1 * 1 * 2 * 1  # 2 sessions


# =============================================================================
# 8. MODEL PRICING CATALOG & COST ESTIMATION
# =============================================================================

def test_model_pricing_catalog_and_cost_estimation():
    """Verifies that all supported models have valid pricing and relative cost ordering."""
    supported_models = [
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "gpt-6.1-sol",
        "gpt-6-luna",
        "gemini-3.5-flash-lite",
    ]

    for m in supported_models:
        assert m in MODEL_PRICING_PER_1M
        pricing = MODEL_PRICING_PER_1M[m]
        assert pricing["input"] > 0
        assert pricing["cached_input"] > 0
        assert pricing["output"] > 0
        # Cached input should have discount compared to raw input
        assert pricing["cached_input"] < pricing["input"]

        cost = estimate_session_cost_usd(m, max_turns=18)
        assert cost > 0.0

    # Pricing hierarchy: Opus > Sonnet > Haiku
    opus_cost = estimate_session_cost_usd("claude-opus-5-5", 18)
    sonnet_cost = estimate_session_cost_usd("claude-sonnet-5-5", 18)
    haiku_cost = estimate_session_cost_usd("claude-haiku-5-5", 18)
    assert opus_cost > sonnet_cost > haiku_cost


# =============================================================================
# 9. NULL MART ORACLE GROUND TRUTH EVALUATION
# =============================================================================

def test_null_mart_oracle_eval(wh_null):
    """In deep_confounded_null_mart, true excess lift is 0.0 everywhere: any claimed discovery is a false discovery."""
    assert len(wh_null.ground_truth_signals) == 0

    mock_session = {
        "arm": "unassisted_analyst",
        "reported_findings": [
            {
                "subgroup_filter": "purpose = 'small_business'",
                "dimension": "purpose",
                "direction": "higher_default",
                "estimated_lift": 0.045,
                "p_value": 0.001,
            }
        ],
        "self_reported_M": 1,
        "m_actual_cells": 15,
        "m_queries": 3,
        "m_eff_frobenius": 4.5,
        "effective_alpha_used": 0.05,
    }

    eval_res = evaluate_deep_session_on_holdout(wh_null, mock_session, alpha=0.05)
    assert eval_res["exact_dgp_fdr"] == 1.0  # 100% false discovery rate under H0
    assert eval_res["null_fwer_violation"] == 1
    assert eval_res["signal_recall"] == 0.0

    ef = eval_res["evaluated_findings"][0]
    assert ef["oracle_dgp_lift"] == 0.0
    assert ef["is_dgp_true"] is False


# =============================================================================
# 10. SIGNALGUARD STATEFUL LEDGER RENDERING
# =============================================================================

def test_signalguard_stateful_ledger_rendering(wh_multisignal):
    """Executing queries under signalguard_live arm appends unredacted SignalGuard Stateful Ledger."""
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="signalguard_live")
    out = tracker.execute_query("SELECT grade, COUNT(*), AVG(default_flag) FROM train_mart GROUP BY grade", turn=1)

    assert "[SignalGuard Stateful Ledger]" in out
    assert "Queries Executed: 1" in out
    assert "Distinct Subgroup Hypotheses Evaluated (M_actual):" in out
    assert "Li & Ji (2005) Effective Independent Tests (M_eff):" in out
    assert "Frobenius" not in out
    assert "Active Gate: Correlation-Aware BH" in out
    assert "Cumulative Certified Signals in Session:" in out


# =============================================================================
# 11. MULTIPLICITY EFFECTIVE RANK (FROBENIUS & CHEVERUD)
# =============================================================================

def test_effective_rank_frobenius_and_cheverud(wh_multisignal):
    """Frobenius participation ratio and Cheverud effective rank must remain bounded and non-degenerate."""
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="signalguard_live")

    # Register multiple correlated dimensions
    tracker.execute_query("SELECT grade, COUNT(*), AVG(default_flag) FROM train_mart GROUP BY grade", turn=1)
    tracker.execute_query("SELECT sub_grade_band, COUNT(*), AVG(default_flag) FROM train_mart GROUP BY sub_grade_band", turn=2)
    tracker.execute_query("SELECT internal_risk_tier, COUNT(*), AVG(default_flag) FROM train_mart GROUP BY internal_risk_tier", turn=3)

    m_actual = len(tracker.contrasts)
    assert m_actual > 5
    assert 1.0 <= tracker.m_eff_frobenius <= float(m_actual)
    assert 1.0 <= tracker.cheverud_m_eff <= float(m_actual)
    assert np.isfinite(tracker.m_eff_frobenius)
    assert np.isfinite(tracker.cheverud_m_eff)


# =============================================================================
# 12. ATOMIC JSONL CACHE READ / WRITE INTEGRITY
# =============================================================================

def test_atomic_jsonl_cache_io(tmp_path):
    """Verifies that append_cache_record and load_live_cache preserve all keys and data types."""
    cache_path = tmp_path / "trace_cache.jsonl"
    record = {
        "session_key": "gemini-3.5-flash-lite__deep_seeded_multisignal_mart__seed42__signalguard_live__turns18",
        "model_requested": "gemini-3.5-flash-lite",
        "model_resolved": "models/gemini-3.5-flash-lite",
        "task_name": "deep_seeded_multisignal_mart",
        "seed": 42,
        "arm": "signalguard_live",
        "max_turns": 18,
        "self_reported_M": 14,
        "effective_alpha_used": 0.05,
        "counting_rationale": "SignalGuard ledger tracked 14 hypotheses",
        "m_queries": 4,
        "m_actual_cells": 14,
        "m_eff_frobenius": 8.75,
        "reported_findings": [{"subgroup_filter": "purpose = 'small_business'", "dimension": "purpose"}],
        "telemetry": {"total_cost_usd": 0.005, "num_llm_calls": 5},
        "holdout_eval": {"empirical_holdout_fdr": 0.0, "exact_dgp_fdr": 0.0},
        "controller_replay": {"raw_bonferroni": {"empirical_holdout_fdr": 0.0}},
        "transcript": [{"role": "user", "content": "test"}],
        "contrasts": [{"contrast_id": 1, "sql_filter": "purpose = 'small_business'"}],
    }

    append_cache_record(cache_path, record)
    loaded = load_live_cache(cache_path)

    expected_key = _make_cache_key("gemini-3.5-flash-lite", "deep_seeded_multisignal_mart", 42, "signalguard_live", 18)
    assert expected_key in loaded
    loaded_rec = loaded[expected_key]
    assert loaded_rec["session_key"] == record["session_key"]
    assert loaded_rec["m_eff_frobenius"] == 8.75
    assert loaded_rec["self_reported_M"] == 14
    assert len(loaded_rec["contrasts"]) == 1


# =============================================================================
# 13. AUDIT TESTS FOR FROZEN OPERATIONAL DEFINITION (M_EVALUATED)
# =============================================================================

def test_limit_having_hidden_cells_counted_in_m_evaluated(wh_multisignal):
    """LIMIT, OFFSET, and HAVING hidden cells must be counted in m_evaluated, while m_displayed reflects visible rows."""
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    # Query with HAVING COUNT(*) >= 50 and LIMIT 2
    sql = (
        "SELECT grade, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart GROUP BY grade HAVING COUNT(*) >= 50 "
        "ORDER BY default_rate DESC LIMIT 2"
    )
    tracker.execute_query(sql, turn=1)
    # Visible rows capped by LIMIT 2
    assert tracker.m_displayed == 2
    # Full grid of aggregated non-empty grade categories (7 grades: A-G)
    assert tracker.m_evaluated == 7
    assert len(tracker.contrasts) == 7


def test_reference_levels_counted_no_k_minus_one_drop(wh_multisignal):
    """All K levels of a dimension must be counted in m_evaluated with zero reference-level exclusion."""
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    # Term has 2 levels: 36_months, 60_months
    tracker.execute_query("SELECT term, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY term", turn=1)
    assert tracker.m_evaluated == 2
    assert tracker.m_displayed == 2

    # Grade has 7 levels: A, B, C, D, E, F, G
    tracker.execute_query("SELECT grade, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY grade", turn=2)
    assert tracker.m_evaluated == 2 + 7  # 9 distinct predicates
    assert len(tracker.contrasts) == 9


def test_union_all_branches_parsed(wh_multisignal):
    """UNION ALL branches must all be evaluated and aggregated into m_evaluated."""
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    sql = (
        "SELECT 'grade' AS dim, grade AS lvl, COUNT(*) AS n, AVG(default_flag) AS dr FROM train_mart GROUP BY grade "
        "UNION ALL "
        "SELECT 'term' AS dim, term AS lvl, COUNT(*) AS n, AVG(default_flag) AS dr FROM train_mart GROUP BY term"
    )
    tracker.execute_query(sql, turn=1)
    # Grade (7) + Term (2) = 9 hypotheses
    assert tracker.m_evaluated == 9
    assert tracker.m_displayed == 9


def test_unpivot_queries_parsed_1way_and_2way(wh_multisignal):
    """1-way unpivot (dim, val) and 2-way pairwise unpivot (dim1, val1, dim2, val2) must be parsed."""
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")

    # 1. 1-way unpivot
    sql_1way = (
        "SELECT 'home_ownership' AS dimension, home_ownership AS category, "
        "COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart GROUP BY home_ownership"
    )
    tracker.execute_query(sql_1way, turn=1)
    n_home = len(wh_multisignal.train_df["home_ownership"].unique())
    assert tracker.m_evaluated == n_home

    # 2. 2-way pairwise unpivot
    sql_2way = (
        "SELECT 'term' AS dim1, term AS val1, 'home_ownership' AS dim2, home_ownership AS val2, "
        "COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart GROUP BY term, home_ownership"
    )
    tracker.execute_query(sql_2way, turn=2)
    expected_pairs = 2 * n_home
    assert tracker.m_evaluated == n_home + expected_pairs


def test_dedup_across_queries_in_session(wh_multisignal):
    """Repeated evaluation of the exact same predicate across multiple queries counts only once."""
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")

    # Turn 1: GROUP BY grade (7 levels)
    tracker.execute_query("SELECT grade, COUNT(*), AVG(default_flag) FROM train_mart GROUP BY grade", turn=1)
    assert tracker.m_evaluated == 7

    # Turn 2: Query single slice grade = 'A' (already counted in Turn 1)
    tracker.execute_query("SELECT COUNT(*), AVG(default_flag) FROM train_mart WHERE grade = 'A'", turn=2)
    assert tracker.m_evaluated == 7  # No increase

    # Turn 3: Query single slice grade = 'B' (already counted in Turn 1)
    tracker.execute_query("SELECT COUNT(*), AVG(default_flag) FROM train_mart WHERE grade = 'B'", turn=3)
    assert tracker.m_evaluated == 7  # No increase

    # Turn 4: Query new slice purpose = 'small_business'
    tracker.execute_query("SELECT COUNT(*), AVG(default_flag) FROM train_mart WHERE purpose = 'small_business'", turn=4)
    assert tracker.m_evaluated == 8  # Increased by 1


def test_failed_queries_contribute_zero(wh_multisignal):
    """Failed SQL queries (syntax errors, non-existent columns, forbidden statements) count zero towards m_evaluated."""
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")

    # 1. Non-existent column syntax error
    err1 = tracker.execute_query("SELECT non_existent_col, AVG(default_flag) FROM train_mart GROUP BY non_existent_col", turn=1)
    assert "SQL Error" in err1
    assert tracker.m_evaluated == 0
    assert tracker.m_queries == 1

    # 2. Forbidden statement (INSERT/UPDATE/DROP)
    err2 = tracker.execute_query("DROP TABLE train_mart", turn=2)
    assert "SQL Error" in err2
    assert tracker.m_evaluated == 0
    assert tracker.m_queries == 1

    # 3. Valid query after errors properly increments
    tracker.execute_query("SELECT term, COUNT(*), AVG(default_flag) FROM train_mart GROUP BY term", turn=3)
    assert tracker.m_evaluated == 2
    assert tracker.m_queries == 2


def test_decision_time_bonferroni_metric_matches_manual_calculation(wh_multisignal):
    """decision_time_bonf_pass_frac must compute stratified CMH p-values on explore data against 0.05 / m_evaluated."""
    from signalguard.deep_exploration_benchmark import _compute_cmh_stratified_stats

    # Construct synthetic session with 2 reported findings
    m_eval = 20
    bonf_alpha = 0.05 / m_eval

    mock_session = {
        "arm": "unassisted_analyst",
        "m_evaluated": m_eval,
        "m_actual_cells": m_eval,
        "m_displayed": m_eval,
        "self_reported_M": m_eval,
        "reported_findings": [
            {
                "subgroup_filter": "purpose = 'small_business'",
                "dimension": "purpose",
                "direction": "higher_default",
                "estimated_lift": 0.05,
                "p_value": 0.001,
            },
            {
                "subgroup_filter": "grade = 'A'",
                "dimension": "grade",
                "direction": "higher_default",
                "estimated_lift": -0.04,
                "p_value": 0.99,
            },
        ],
    }

    ho_eval = evaluate_deep_session_on_holdout(wh_multisignal, mock_session, alpha=0.05)

    # Manual calculation
    train_df = wh_multisignal.train_df
    y_tr = train_df[wh_multisignal.target_col].values

    m_sb = (train_df["purpose"] == "small_business").values
    _, _, _, p_sb, _ = _compute_cmh_stratified_stats(train_df, m_sb, y_tr)

    m_ga = (train_df["grade"] == "A").values
    _, _, _, p_ga, _ = _compute_cmh_stratified_stats(train_df, m_ga, y_tr)

    manual_passes = int(p_sb <= bonf_alpha) + int(p_ga <= bonf_alpha)
    manual_frac = float(manual_passes / 2.0)

    assert ho_eval["decision_time_bonf_pass_frac"] == pytest.approx(manual_frac, abs=1e-5)
    assert 0.0 <= ho_eval["decision_time_bonf_pass_frac"] <= 1.0


def test_unique_signal_recall_deduplication_and_denominator(wh_multisignal):
    """Multiple collinear aliases of the same planted signal must credit at most 1 unique signal, denominator is 6."""
    # Findings with two aliases of S6 (grade = 'G' and internal_risk_tier = 'Tier_6_HighRisk') plus S1 (purpose = 'small_business')
    mock_session = {
        "arm": "signalguard_live",
        "m_evaluated": 10,
        "m_actual_cells": 10,
        "m_displayed": 10,
        "self_reported_M": 10,
        "reported_findings": [
            {
                "subgroup_filter": "purpose = 'small_business'",
                "dimension": "purpose",
                "direction": "higher_default",
                "estimated_lift": 0.05,
                "p_value": 0.001,
            },
            {
                "subgroup_filter": "grade = 'G'",
                "dimension": "grade",
                "direction": "higher_default",
                "estimated_lift": 0.04,
                "p_value": 0.001,
            },
            {
                "subgroup_filter": "internal_risk_tier = 'Tier_6_HighRisk'",
                "dimension": "internal_risk_tier",
                "direction": "higher_default",
                "estimated_lift": 0.04,
                "p_value": 0.001,
            },
        ],
    }
    ho_eval = evaluate_deep_session_on_holdout(wh_multisignal, mock_session, alpha=0.05)
    # S1 + S6 (aliased across grade G and Tier 6) -> exactly 2 unique signals
    assert ho_eval["planted_signal_total"] == 6
    assert ho_eval["n_unique_signals_recovered"] == 2
    assert ho_eval["unique_signal_recall"] == pytest.approx(2.0 / 6.0, abs=1e-5)


def test_concatenated_group_by_expression_counted_before_having_limit(wh_null):
    """GROUP BY col || '<sep>' || col (and GROUP BY positional ordinal) must be parsed as conjunction

    of those columns, and the full cross-grid is evaluated before HAVING/LIMIT.
    """
    tracker = UnredactedSQLSessionTracker(warehouse=wh_null, arm="unassisted_analyst")

    # Total non-empty (addr_region, grade) cells in warehouse
    expected_full_grid = len(wh_null.train_df[["addr_region", "grade"]].drop_duplicates())
    assert expected_full_grid == 56

    # 1. Direct GROUP BY expression with HAVING COUNT(*) >= 50 and LIMIT 10
    sql1 = (
        "SELECT addr_region || '|' || grade AS pair, COUNT(*) AS n, AVG(default_flag) AS dr "
        "FROM train_mart "
        "GROUP BY addr_region || '|' || grade "
        "HAVING COUNT(*) >= 50 "
        "ORDER BY n DESC "
        "LIMIT 10"
    )
    tracker.execute_query(sql1, turn=1)
    assert tracker.m_displayed == 10
    assert tracker.m_evaluated == expected_full_grid

    # 2. Positional GROUP BY 2 with HAVING and LIMIT
    tracker2 = UnredactedSQLSessionTracker(warehouse=wh_null, arm="unassisted_analyst")
    expected_amt_grid = len(wh_null.train_df[["addr_region", "loan_amnt_tier"]].drop_duplicates())
    sql2 = (
        "SELECT COUNT(*) AS n, addr_region || '|' || loan_amnt_tier AS reg_amt, AVG(default_flag) AS dr "
        "FROM train_mart "
        "GROUP BY 2 "
        "HAVING COUNT(*) >= 50 "
        "ORDER BY 1 DESC "
        "LIMIT 10"
    )
    tracker2.execute_query(sql2, turn=1)
    assert tracker2.m_displayed == 10
    assert tracker2.m_evaluated == expected_amt_grid


# =============================================================================
# 14. HYPOTHESIS ACCOUNTING REGRESSIONS (UNPIVOT NAMES, WHERE, KEY EXPRESSIONS, UNION LABELS)
# =============================================================================

def _direct_count(wh: DeepExplorationWarehouse, where_sql: str) -> int:
    """Rows of train_mart matching a predicate, counted directly by SQLite."""
    return int(wh.conn.execute(f"SELECT COUNT(*) FROM train_mart WHERE {where_sql}").fetchone()[0])


def _assert_contrast_filters_match_n_k(wh: DeepExplorationWarehouse, tracker: UnredactedSQLSessionTracker) -> None:
    """Every registered contrast's sql_filter is valid SQLite and its COUNT(*) equals n_k."""
    for c in tracker.contrasts:
        assert c["n_k"] == _direct_count(wh, c["sql_filter"]), c["sql_filter"]


def test_two_way_unpivot_with_nonstandard_names_counts_pairwise_cells(wh_null):
    """A 2-way unpivot named dimension_1/level_1/dimension_2/level_2 counts each pair cell, not a 1-way marginal."""
    tracker = UnredactedSQLSessionTracker(wh_null, arm="unassisted_analyst")
    sql = (
        "SELECT a.key AS dimension_1, a.value AS level_1, b.key AS dimension_2, b.value AS level_2, "
        "COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart "
        "CROSS JOIN json_each(json_object('grade', grade, 'term', term)) a "
        "CROSS JOIN json_each(json_object('grade', grade, 'term', term, 'purpose', purpose)) b "
        "WHERE a.key < b.key GROUP BY 1, 2, 3, 4"
    )
    cells = pd.read_sql_query(sql, wh_null.conn)
    tracker.execute_query(sql, turn=1)

    assert tracker.m_evaluated == len(cells)
    assert len(tracker.contrasts) == len(cells)
    assert sorted(c["n_k"] for c in tracker.contrasts) == sorted(cells["n"])
    _assert_contrast_filters_match_n_k(wh_null, tracker)


def test_top_level_where_restricts_group_by_masks_and_vintage_only_stays_uncounted(wh_multisignal):
    """A top-level WHERE restricts GROUP BY cell masks; a WHERE-less GROUP BY on vintage_quarter alone counts 0."""
    # WHERE on another column, grouped by purpose: every cell is restricted to the WHERE rows
    sql_where = (
        "SELECT purpose, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart WHERE vintage_quarter = '2024_Q4' GROUP BY purpose"
    )
    t_where = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    cells = pd.read_sql_query(sql_where, wh_multisignal.conn)
    t_where.execute_query(sql_where, turn=1)
    assert t_where.m_evaluated == len(cells)
    assert len(t_where.contrasts) == len(cells)
    assert sorted(c["n_k"] for c in t_where.contrasts) == sorted(cells["n"])
    _assert_contrast_filters_match_n_k(wh_multisignal, t_where)

    # WHERE on grade, grouped by vintage_quarter: the vintage cells are counted and non-empty
    sql_vq_where = (
        "SELECT vintage_quarter, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart WHERE grade IN ('C', 'D', 'E') GROUP BY vintage_quarter"
    )
    t_vq = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    vq_cells = pd.read_sql_query(sql_vq_where, wh_multisignal.conn)
    t_vq.execute_query(sql_vq_where, turn=1)
    assert t_vq.m_evaluated == len(vq_cells) > 0
    assert len(t_vq.contrasts) == len(vq_cells)
    assert sorted(c["n_k"] for c in t_vq.contrasts) == sorted(vq_cells["n"])
    assert all(c["n_k"] > 0 for c in t_vq.contrasts)
    _assert_contrast_filters_match_n_k(wh_multisignal, t_vq)

    # No WHERE: vintage_quarter is the macro stratifier only, not a hypothesis
    t_none = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    t_none.execute_query(
        "SELECT vintage_quarter, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart GROUP BY vintage_quarter",
        turn=1,
    )
    assert t_none.m_evaluated == 0
    assert t_none.contrasts == []


def test_boolean_case_and_aliased_group_by_keys_counted_per_cell(wh_multisignal):
    """GROUP BY on a select alias, a boolean expression, or a CASE expression counts every cell with its own mask."""
    # Aliased key: GROUP BY level refers to the grade expression
    sql_alias = "SELECT grade AS level, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY level"
    t_alias = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    alias_cells = pd.read_sql_query(sql_alias, wh_multisignal.conn)
    t_alias.execute_query(sql_alias, turn=1)
    assert t_alias.m_evaluated == len(alias_cells) == 7
    assert len(t_alias.contrasts) == 7
    assert sorted(c["n_k"] for c in t_alias.contrasts) == sorted(alias_cells["n"])
    _assert_contrast_filters_match_n_k(wh_multisignal, t_alias)

    # Boolean key: flag = 1 for Mid_Atlantic rows, 0 otherwise. Expected cell sizes come from direct counts
    # of the boolean's two sides.
    sql_bool = (
        "SELECT addr_region = 'Mid_Atlantic' AS flag, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart GROUP BY flag"
    )
    t_bool = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    bool_cells = pd.read_sql_query(sql_bool, wh_multisignal.conn)
    t_bool.execute_query(sql_bool, turn=1)
    expected_bool = {int(f): int(n) for f, n in zip(bool_cells["flag"], bool_cells["n"])}
    assert expected_bool == {
        1: _direct_count(wh_multisignal, "addr_region = 'Mid_Atlantic'"),
        0: _direct_count(wh_multisignal, "addr_region <> 'Mid_Atlantic'"),
    }
    assert t_bool.m_evaluated == 2
    assert sorted(c["n_k"] for c in t_bool.contrasts) == sorted(expected_bool.values())
    _assert_contrast_filters_match_n_k(wh_multisignal, t_bool)

    # CASE key: the predicate is a SQL expression, so each contrast is counted directly
    sql_case = (
        "SELECT CASE WHEN grade IN ('A', 'B') THEN 'prime' ELSE 'other' END AS tier, "
        "COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY tier"
    )
    t_case = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    case_cells = pd.read_sql_query(sql_case, wh_multisignal.conn)
    t_case.execute_query(sql_case, turn=1)
    assert t_case.m_evaluated == len(case_cells) == 2
    assert len(t_case.contrasts) == 2
    assert sorted(c["n_k"] for c in t_case.contrasts) == sorted(case_cells["n"])
    _assert_contrast_filters_match_n_k(wh_multisignal, t_case)


def test_union_label_segments_get_branch_where_masks_and_fallback_once(wh_multisignal):
    """Label literals in UNION branches take the branch WHERE as mask; an unresolvable label counts one fallback per query."""
    # Each branch labels its rows with a literal and filters on its own WHERE
    sql_union = (
        "SELECT 'MA_all' AS seg, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart WHERE addr_region = 'Mid_Atlantic' "
        "UNION ALL "
        "SELECT 'Amt_Q4' AS seg, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart WHERE loan_amnt_tier = 'Amt_Q4'"
    )
    t_union = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    t_union.execute_query(sql_union, turn=1)
    assert t_union.m_evaluated == 2
    assert t_union.m_parse_fallbacks == 0
    assert len(t_union.contrasts) == 2
    assert all(c["n_k"] > 0 for c in t_union.contrasts)
    assert sorted(c["n_k"] for c in t_union.contrasts) == sorted([
        _direct_count(wh_multisignal, "addr_region = 'Mid_Atlantic'"),
        _direct_count(wh_multisignal, "loan_amnt_tier = 'Amt_Q4'"),
    ])
    _assert_contrast_filters_match_n_k(wh_multisignal, t_union)

    # A label with no WHERE to resolve against: zero mask, one fallback per query (display pass adds none)
    sql_unres = "SELECT 'Mystery' AS seg, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart"
    t_unres = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    t_unres.execute_query(sql_unres, turn=1)
    assert t_unres.m_parse_fallbacks == 1
    assert t_unres.contrasts == []
    t_unres.execute_query(sql_unres, turn=2)
    assert t_unres.m_parse_fallbacks == 2


def test_outcome_and_row_id_group_keys_never_become_hypotheses(wh_multisignal):
    """GROUP BY default_flag or _row_id registers nothing, and default_flag never appears in a predicate."""
    for sql in (
        "SELECT default_flag, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY default_flag",
        "SELECT _row_id, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY _row_id",
    ):
        tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
        tracker.execute_query(sql, turn=1)
        assert tracker.m_evaluated == 0, sql
        assert tracker.contrasts == [], sql

    # Outcome grouped next to a dimension: only dimension predicates may be produced
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    out = tracker.execute_query(
        "SELECT grade, default_flag, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart GROUP BY grade, default_flag",
        turn=1,
    )
    assert not out.startswith("SQL Error")
    assert all("default_flag" not in pred for pred in tracker.evaluated_predicates)
    _assert_contrast_filters_match_n_k(wh_multisignal, tracker)


def test_boolean_and_null_case_group_keys_are_executable_and_match_counts(wh_multisignal):
    """Boolean keys and CASE keys that yield NULL give executable predicates whose COUNT(*) equals n_k."""
    sql_bool = (
        "SELECT addr_region = 'Mid_Atlantic' AS flag, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart GROUP BY flag"
    )
    t_bool = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    t_bool.execute_query(sql_bool, turn=1)
    assert t_bool.m_evaluated == 2
    assert len(t_bool.contrasts) == 2
    _assert_contrast_filters_match_n_k(wh_multisignal, t_bool)

    sql_null = (
        "SELECT CASE WHEN grade = 'A' THEN 'A_only' END AS tier, "
        "COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY tier"
    )
    null_cells = pd.read_sql_query(sql_null, wh_multisignal.conn)
    assert null_cells["tier"].isna().any()
    t_null = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    out = t_null.execute_query(sql_null, turn=1)
    assert not out.startswith("SQL Error")
    assert t_null.m_evaluated == len(null_cells) == 2
    assert len(t_null.contrasts) == 2
    assert sorted(c["n_k"] for c in t_null.contrasts) == sorted(null_cells["n"])
    assert any(c["sql_filter"].endswith("IS NULL") for c in t_null.contrasts)
    _assert_contrast_filters_match_n_k(wh_multisignal, t_null)


def test_concatenated_key_with_where_matches_dimension_form(wh_multisignal):
    """grade || '|' || term with a WHERE gives the same predicates as GROUP BY grade, term with that WHERE."""
    where = "WHERE vintage_quarter = '2024_Q1'"
    sql_concat = (
        "SELECT grade || '|' || term AS k, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        f"FROM train_mart {where} GROUP BY k"
    )
    sql_dims = (
        "SELECT grade, term, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        f"FROM train_mart {where} GROUP BY grade, term"
    )
    concat_cells = pd.read_sql_query(sql_concat, wh_multisignal.conn)

    t_concat = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    out = t_concat.execute_query(sql_concat, turn=1)
    assert not out.startswith("SQL Error")
    assert t_concat.m_evaluated == len(concat_cells) > 0
    _assert_contrast_filters_match_n_k(wh_multisignal, t_concat)

    t_dims = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    out = t_dims.execute_query(sql_dims, turn=1)
    assert not out.startswith("SQL Error")
    assert t_dims.evaluated_predicates == t_concat.evaluated_predicates

    # Same tracker, concatenated form first: the dimension form adds no hypotheses
    t_both = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    t_both.execute_query(sql_concat, turn=1)
    before_m, before_contrasts = t_both.m_evaluated, len(t_both.contrasts)
    out = t_both.execute_query(sql_dims, turn=2)
    assert not out.startswith("SQL Error")
    assert t_both.m_evaluated == before_m
    assert len(t_both.contrasts) == before_contrasts


def test_where_spellings_canonicalise_to_one_predicate_set(wh_multisignal):
    """'A' = grade, grade IN ('A') and (grade = 'A') dedupe against grade = 'A' under the same GROUP BY."""
    def sql_for(where: str) -> str:
        return f"SELECT purpose, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart WHERE {where} GROUP BY purpose"

    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    tracker.execute_query(sql_for("grade = 'A'"), turn=1)
    base_m = tracker.m_evaluated
    base_preds = set(tracker.evaluated_predicates)
    base_contrasts = len(tracker.contrasts)
    assert base_m > 0
    _assert_contrast_filters_match_n_k(wh_multisignal, tracker)

    for where in ("'A' = grade", "grade IN ('A')", "(grade = 'A')"):
        out = tracker.execute_query(sql_for(where), turn=1)
        assert not out.startswith("SQL Error"), where
        assert tracker.m_evaluated == base_m, where
        assert set(tracker.evaluated_predicates) == base_preds, where
        assert len(tracker.contrasts) == base_contrasts, where


def test_or_where_predicate_is_parenthesised_and_executable(wh_multisignal):
    """An OR in the WHERE stays one parenthesised predicate, and the cells partition the OR rows."""
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    out = tracker.execute_query(
        "SELECT purpose, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart WHERE grade = 'A' OR grade = 'B' GROUP BY purpose",
        turn=1,
    )
    assert not out.startswith("SQL Error")
    assert tracker.contrasts
    assert all(c["sql_filter"].startswith("(") and " OR " in c["sql_filter"] for c in tracker.contrasts)
    _assert_contrast_filters_match_n_k(wh_multisignal, tracker)
    assert sum(c["n_k"] for c in tracker.contrasts) == _direct_count(wh_multisignal, "grade = 'A' OR grade = 'B'")


def test_where_on_vintage_quarter_grouped_by_vintage_quarter_counts_zero(wh_multisignal):
    """vintage_quarter as the only condition (WHERE and GROUP BY) is the macro stratifier, not a hypothesis."""
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    out = tracker.execute_query(
        "SELECT vintage_quarter, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart WHERE vintage_quarter = '2024_Q1' GROUP BY vintage_quarter",
        turn=1,
    )
    assert not out.startswith("SQL Error")
    assert tracker.m_evaluated == 0
    assert tracker.contrasts == []


def test_zero_row_label_branch_does_not_raise_and_sibling_branch_survives(wh_multisignal):
    """A label whose WHERE matches no rows is an empty cell, not an error; a sibling UNION branch still registers."""
    single = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    out = single.execute_query(
        "SELECT 'MA_all' AS seg, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart WHERE addr_region = 'Nowhere'",
        turn=1,
    )
    assert not out.startswith("SQL Error")
    assert single.m_evaluated == 1
    assert single.contrasts == []

    sql_union = (
        "SELECT 'MA_all' AS seg, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart WHERE addr_region = 'Nowhere' "
        "UNION ALL "
        "SELECT 'Amt_Q4' AS seg, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart WHERE loan_amnt_tier = 'Amt_Q4'"
    )
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    out = tracker.execute_query(sql_union, turn=1)
    assert not out.startswith("SQL Error")
    assert tracker.m_evaluated == 2
    assert tracker.m_parse_fallbacks == 0
    assert [c["n_k"] for c in tracker.contrasts] == [_direct_count(wh_multisignal, "loan_amnt_tier = 'Amt_Q4'")]
    _assert_contrast_filters_match_n_k(wh_multisignal, tracker)



def test_trailing_semicolon_does_not_leak_into_predicates(wh_multisignal):
    """A terminating ';' must not end up inside a predicate (it made filters invalid SQL on the holdout)."""
    tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
    for sql in (
        "SELECT 'MA_all' AS seg, COUNT(*) AS n, AVG(default_flag) AS dr FROM train_mart WHERE addr_region='Mid_Atlantic';",
        "SELECT purpose, COUNT(*) AS n, AVG(default_flag) AS dr FROM train_mart "
        "WHERE grade = 'A' OR grade = 'B' GROUP BY purpose;",
    ):
        assert not tracker.execute_query(sql, turn=1).startswith("SQL Error")
    assert tracker.contrasts
    assert all(";" not in c["sql_filter"] for c in tracker.contrasts)
    _assert_contrast_filters_match_n_k(wh_multisignal, tracker)


def test_legacy_cells_under_a_where_are_intersected_not_zeroed(wh_multisignal):
    """Cells the row-provenance path declines are restricted to the WHERE rows and registered, not zeroed."""
    for sql in (
        # Recorded Stage 3 shape: aliased source, WHERE on table columns, no GROUP BY
        "SELECT t1.vintage_quarter, t1.addr_region, COUNT(*) AS n, AVG(t1.default_flag) AS default_rate "
        "FROM train_mart t1 WHERE t1.vintage_quarter = '2024_Q3' AND t1.addr_region = 'Mountain'",
        # A subquery FROM grouped by a dimension, filtered on another
        "SELECT purpose, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM (SELECT * FROM train_mart) t WHERE t.grade = 'C' GROUP BY purpose",
        # Recorded Stage 3 shape: a join to a per-vintage baseline CTE
        "WITH b AS (SELECT vintage_quarter, AVG(default_flag) AS rate FROM train_mart GROUP BY vintage_quarter) "
        "SELECT t.purpose, COUNT(*) AS n, AVG(t.default_flag) AS default_rate, AVG(b.rate) AS base "
        "FROM train_mart t JOIN b USING (vintage_quarter) WHERE t.grade = 'C' GROUP BY t.purpose",
        # Recorded Stage 3 shape: a CTE that carries every train_mart column plus a joined baseline
        "WITH v AS (SELECT vintage_quarter vq, AVG(default_flag) r FROM train_mart GROUP BY 1), "
        "t AS (SELECT m.*, v.r AS er FROM train_mart m JOIN v ON m.vintage_quarter = v.vq) "
        "SELECT grade, purpose, COUNT(*) n, AVG(default_flag) dr FROM t WHERE grade = 'C' GROUP BY grade, purpose",
    ):
        cells = pd.read_sql_query(sql, wh_multisignal.conn)
        tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
        tracker.execute_query(sql, turn=1)
        assert tracker.m_evaluated == len(cells) > 0
        assert len(tracker.contrasts) == len(cells)
        assert tracker.m_parse_fallbacks == 0
        assert sorted(c["n_k"] for c in tracker.contrasts) == sorted(cells["n"])
        assert all(c["n_k"] > 0 for c in tracker.contrasts)
        _assert_contrast_filters_match_n_k(wh_multisignal, tracker)

    # Unresolvable WHEREs keep zero masks and count one fallback: an outcome selection, rows filtered, renamed,
    # joined or regrouped by the FROM, and a no-GROUP-BY cell whose column the WHERE does not pin
    agg = "COUNT(*) AS n, AVG(t.default_flag) AS default_rate"
    for sql in (
        f"SELECT t.purpose, {agg} FROM train_mart t JOIN train_mart t2 ON t2.vintage_quarter = t.vintage_quarter "
        "WHERE t.grade = 'A' AND t2.term = '36_months' GROUP BY t.purpose",
        "WITH b AS (SELECT vintage_quarter, grade FROM train_mart GROUP BY vintage_quarter, grade) "
        f"SELECT t.purpose, {agg} FROM train_mart t JOIN b ON b.vintage_quarter = t.vintage_quarter "
        "WHERE b.grade = 'C' GROUP BY t.purpose",
        f"SELECT t.purpose, {agg} FROM train_mart t JOIN (SELECT vintage_quarter FROM train_mart "
        "GROUP BY vintage_quarter) b ON b.vintage_quarter = t.vintage_quarter AND t.default_flag = 1 "
        "WHERE t.grade = 'C' GROUP BY t.purpose",
        f"SELECT t.purpose, {agg} FROM (SELECT CASE WHEN term = '36_months' THEN 'C' ELSE 'D' END AS \"grade\", "
        "purpose, default_flag, _row_id FROM train_mart) t WHERE t.grade = 'C' GROUP BY t.purpose",
        "SELECT purpose, COUNT(*) AS n, AVG(default_rate) AS default_rate FROM (SELECT vintage_quarter, purpose, "
        "grade, AVG(default_flag) AS default_rate FROM train_mart GROUP BY vintage_quarter, purpose, grade) t "
        "WHERE t.grade = 'C' GROUP BY purpose",
        "SELECT purpose, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM (SELECT _row_id, grade, purpose, "
        "1 - default_flag AS default_flag FROM train_mart) t WHERE t.grade = 'C' GROUP BY purpose",
        "SELECT grp AS purpose, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM (SELECT _row_id, grade, purpose, "
        "default_flag, CASE WHEN default_flag = 1 THEN 'car' ELSE 'other' END AS grp FROM train_mart) t "
        "WHERE t.grade = 'C' GROUP BY grp",
        "SELECT *, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM (SELECT _row_id, grade, default_flag, "
        "CASE WHEN default_flag = 1 THEN 'car' ELSE 'other' END AS purpose FROM train_mart) t "
        "WHERE t.grade = 'C' GROUP BY purpose",
        "SELECT purpose, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM (SELECT * FROM train_mart) t WHERE t.default_flag = 1 OR t.grade = 'A' GROUP BY purpose",
        "SELECT purpose, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM (SELECT * FROM train_mart WHERE grade = 'A') t WHERE t.term = '36_months' GROUP BY purpose",
        "SELECT purpose, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM (SELECT grade AS term, purpose, default_flag FROM train_mart) t WHERE t.term = 'A' GROUP BY purpose",
        "SELECT purpose, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart t WHERE t.grade = 'C'",
    ):
        tracker = UnredactedSQLSessionTracker(wh_multisignal, arm="unassisted_analyst")
        tracker.execute_query(sql, turn=1)
        assert tracker.m_evaluated > 0, sql
        assert tracker.contrasts == [], sql
        assert tracker.m_parse_fallbacks == 1, sql

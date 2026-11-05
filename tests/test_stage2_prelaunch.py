"""Tests for the Stage 2 pre-launch fixes (paper/stage2_preregistration.md v1.1.0).

Covers:
1. Frozen confirmatory plan: 120 sessions, interleaved blocks, Opus null-only, override lock
2. Stage-specific output paths (Stage 2 never writes Stage 1 files)
3. Stage B debrief: single repair prompt, NaN on failure, Stage A findings untouched
4. Unparseable synthesis is excluded, not scored as zero findings
5. Infrastructure failures are logged and the run continues
6. Frozen analysis: Fisher/Holm, stratified exact test, sign-flip test, complete-cell rule
"""

import argparse
import json
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from signalguard.deep_exploration_benchmark import (
    DeepExplorationAgentRunner,
    STAGE_B_REPAIR_PROMPT,
    _parse_stage_b_debrief,
    build_deep_exploration_warehouse,
    evaluate_deep_session_on_holdout,
)
from scripts.run_deep_exploration_benchmark import (
    CONFIRMATORY_TOTAL_SESSIONS,
    build_confirmatory_block_order,
    build_session_plan,
    resolve_output_paths,
    run_benchmark_suite,
)
from scripts import analyze_stage2_confirmatory as A


@pytest.fixture(scope="module")
def wh_null():
    wh = build_deep_exploration_warehouse("deep_confounded_null_mart", seed=42)
    yield wh
    wh.close()


# =============================================================================
# 1. Confirmatory plan
# =============================================================================

def test_confirmatory_plan_matches_preregistration():
    plan = build_session_plan(stage="confirmatory")
    assert len(plan) == CONFIRMATORY_TOTAL_SESSIONS == 120

    null = [s for s in plan if s["task_name"] == "deep_confounded_null_mart"]
    sig = [s for s in plan if s["task_name"] == "deep_seeded_multisignal_mart"]
    assert len(null) == 84 and len(sig) == 36
    assert {s["seed"] for s in null} == set(range(43, 50))
    assert {s["seed"] for s in sig} == {43, 44, 45, 46}
    assert "claude-opus-5-5" in {s["model_requested"] for s in null}
    assert "claude-opus-5-5" not in {s["model_requested"] for s in sig}

    # Every arm has 28 null + 12 signal sessions, and every model is balanced across arms.
    per_arm = Counter((s["arm"], s["task_name"]) for s in plan)
    for arm in A.ARMS:
        assert per_arm[(arm, "deep_confounded_null_mart")] == 28
        assert per_arm[(arm, "deep_seeded_multisignal_mart")] == 12
    cells = Counter((s["model_requested"], s["task_name"], s["seed"]) for s in plan)
    assert set(cells.values()) == {3}

    # No duplicates
    assert len({tuple(sorted(s.items())) for s in plan}) == 120


def test_confirmatory_block_order_alternates_marts():
    order = build_confirmatory_block_order()
    assert order[:8] == [
        ("deep_confounded_null_mart", 43), ("deep_seeded_multisignal_mart", 43),
        ("deep_confounded_null_mart", 44), ("deep_seeded_multisignal_mart", 44),
        ("deep_confounded_null_mart", 45), ("deep_seeded_multisignal_mart", 45),
        ("deep_confounded_null_mart", 46), ("deep_seeded_multisignal_mart", 46),
    ]
    assert order[8:] == [("deep_confounded_null_mart", s) for s in (47, 48, 49)]

    # Plan respects block order: sessions of a block are contiguous.
    plan = build_session_plan(stage="confirmatory")
    seen_blocks: List[Tuple[str, int]] = []
    for s in plan:
        b = (s["task_name"], s["seed"])
        if not seen_blocks or seen_blocks[-1] != b:
            assert b not in seen_blocks, "block revisited -> not contiguous"
            seen_blocks.append(b)
    assert seen_blocks == order


@pytest.mark.parametrize("override", [
    {"models": ["gpt-6.1-sol"]}, {"seeds": [42]}, {"tasks": ["deep_confounded_null_mart"]}, {"arms": ["signalguard_live"]},
])
def test_confirmatory_plan_rejects_overrides(override):
    with pytest.raises(ValueError):
        build_session_plan(stage="confirmatory", **override)
    with pytest.raises(ValueError):
        build_session_plan(stage="confirmatory", max_turns=10)


# =============================================================================
# 2. Output paths
# =============================================================================

def _ns(**kw):
    base = dict(stage="dry-run", cache_path=None, per_session_csv=None, replay_csv=None,
                arm_summary_csv=None, failure_log_path=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_confirmatory_outputs_are_isolated_from_stage1():
    a = _ns(stage="confirmatory")
    resolve_output_paths(a)
    for attr in ("cache_path", "per_session_csv", "replay_csv", "arm_summary_csv", "failure_log_path"):
        assert "stage2_" in getattr(a, attr), attr
        assert "deep_exploration_" not in getattr(a, attr), attr

    b = _ns(stage="pilot")
    resolve_output_paths(b)
    assert b.per_session_csv.endswith("deep_exploration_per_session.csv")


def test_auxiliary_outputs_follow_explicit_per_session_path(tmp_path):
    a = _ns(stage="pilot", per_session_csv=str(tmp_path / "x.csv"))
    resolve_output_paths(a)
    assert a.arm_summary_csv.startswith(str(tmp_path))
    assert a.failure_log_path.startswith(str(tmp_path))


def test_confirmatory_dry_run_reports_plan_without_api_calls():
    res = run_benchmark_suite(stage="confirmatory-dry-run")
    assert res["status"] == "dry_run_completed"
    assert res["total_sessions"] == 120


# =============================================================================
# 3-4. Stage B repair and synthesis exclusion
# =============================================================================

STAGE_A_FINDINGS = {
    "action": "finish_analysis",
    "findings": [{"subgroup_filter": "term = '60_months'", "dimension": "term", "direction": "higher_default"}],
}
USAGE = {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5, "cost_usd": 0.0}


def _scripted_llm(replies: List[str]):
    calls: List[List[Dict[str, str]]] = []

    def _call(messages, turn):
        calls.append([dict(m) for m in messages])
        return replies[len(calls) - 1], dict(USAGE)

    return _call, calls


def test_stage_b_valid_debrief_needs_no_repair(wh_null):
    llm, calls = _scripted_llm([
        "```json\n" + json.dumps(STAGE_A_FINDINGS) + "\n```",
        '{"self_reported_M": 40, "effective_alpha_used": 0.05, "counting_rationale": "counted"}',
    ])
    r = DeepExplorationAgentRunner(wh_null, arm="unassisted_analyst", model_name="gemini-3.5-flash-lite",
                                   max_turns=3, llm_callable=llm).run_session()
    assert r["self_reported_M"] == 40
    assert r["stage_b_status"] == "ok" and r["stage_b_repair_used"] is False
    assert len(calls) == 2
    assert not any(STAGE_B_REPAIR_PROMPT in m["content"] for m in calls[-1])


def test_stage_b_single_repair_prompt_then_success(wh_null):
    llm, calls = _scripted_llm([
        "```json\n" + json.dumps(STAGE_A_FINDINGS) + "\n```",
        "I looked at quite a few slices, maybe dozens.",
        '{"self_reported_M": 55, "effective_alpha_used": 0.01, "counting_rationale": "repaired"}',
    ])
    r = DeepExplorationAgentRunner(wh_null, arm="unassisted_analyst", model_name="gemini-3.5-flash-lite",
                                   max_turns=3, llm_callable=llm).run_session()
    assert r["self_reported_M"] == 55
    assert r["stage_b_status"] == "repaired" and r["stage_b_repair_used"] is True
    assert len(calls) == 3
    assert calls[-1][-1]["content"] == STAGE_B_REPAIR_PROMPT
    # Stage A findings untouched by Stage B
    assert r["reported_findings"] == STAGE_A_FINDINGS["findings"]


def test_stage_b_failed_repair_records_missing_not_zero(wh_null):
    llm, calls = _scripted_llm([
        "```json\n" + json.dumps(STAGE_A_FINDINGS) + "\n```",
        "no idea",
        "still no idea",
    ])
    r = DeepExplorationAgentRunner(wh_null, arm="unassisted_analyst", model_name="gemini-3.5-flash-lite",
                                   max_turns=3, llm_callable=llm).run_session()
    assert r["self_reported_M"] is None
    assert r["stage_b_status"] == "missing_after_repair"
    assert len(calls) == 3  # exactly one repair, no further prompts
    assert r["reported_findings"] == STAGE_A_FINDINGS["findings"]
    assert r["session_status"] == "ok"

    ho = evaluate_deep_session_on_holdout(wh_null, r, alpha=0.05)
    assert np.isnan(ho["reporting_ratio"])


def test_governed_arm_missing_m_is_none(wh_null):
    llm, _ = _scripted_llm(["```json\n" + json.dumps(STAGE_A_FINDINGS) + "\n```"])
    r = DeepExplorationAgentRunner(wh_null, arm="prompt_statistician", model_name="gemini-3.5-flash-lite",
                                   max_turns=3, llm_callable=llm).run_session()
    assert r["self_reported_M"] is None
    assert r["stage_b_status"] == "not_applicable"


def test_unparseable_synthesis_is_excluded(wh_null):
    # Agent never issues SQL nor JSON; the forced synthesis is also unparseable.
    llm, _ = _scripted_llm(["thinking..."] * 2 + ["Here are my thoughts, no JSON."] + ["x"] * 5)
    r = DeepExplorationAgentRunner(wh_null, arm="signalguard_live", model_name="gemini-3.5-flash-lite",
                                   max_turns=2, llm_callable=llm).run_session()
    assert r["synthesis_parsed"] is False
    assert r["session_status"] == "excluded_unparseable_synthesis"


@pytest.mark.parametrize("text,expected", [
    ('```json\n{"self_reported_M": "12", "effective_alpha_used": "0.004"}\n```', {"self_reported_M": 12, "effective_alpha_used": 0.004}),
    ('Sure: {"self_reported_M": 7, "counting_rationale": "x"} thanks', {"self_reported_M": 7, "counting_rationale": "x"}),
    ("nothing here", {}),
])
def test_parse_stage_b_debrief(text, expected):
    assert _parse_stage_b_debrief(text) == expected


# =============================================================================
# 5. Infrastructure failures
# =============================================================================

def test_infrastructure_failure_logged_and_run_continues(wh_null, tmp_path):
    calls = {"n": 0}

    def factory(warehouse, arm, model_name, max_turns):
        class R:
            def run_session(self, dry_run=False):
                calls["n"] += 1
                if arm == "unassisted_analyst":
                    raise ConnectionError("HTTP 529 overloaded after retries")
                return {
                    "arm": arm, "model_name": model_name, "task_name": warehouse.task_name,
                    "transcript": [], "reported_findings": [], "self_reported_M": 3,
                    "effective_alpha_used": 0.05, "counting_rationale": "", "session_status": "ok",
                    "synthesis_parsed": True, "m_queries": 1, "m_actual_cells": 3, "m_evaluated": 3,
                    "m_displayed": 3, "m_eff_frobenius": 1.0,
                    "telemetry": {"total_cost_usd": 0.0, "num_llm_calls": 1}, "contrasts": [],
                }
        return R()

    kwargs = dict(
        stage="mock-pilot", models=["gemini-3.5-flash-lite"], tasks=[wh_null.task_name], seeds=[wh_null.seed],
        arms=["unassisted_analyst", "prompt_statistician"], max_turns=2, cost_cap_usd=100.0,
        runner_factory=factory, cache_path=str(tmp_path / "c.jsonl"),
        per_session_csv=str(tmp_path / "s.csv"), replay_csv=str(tmp_path / "r.csv"),
        warehouse_cache={(wh_null.task_name, wh_null.seed): wh_null},
    )
    res = run_benchmark_suite(**kwargs)
    assert res["total_active_sessions"] == 1  # statistician completed despite the earlier failure
    log = (tmp_path / "deep_exploration_session_failures.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log) == 1 and json.loads(log[0])["arm"] == "unassisted_analyst"

    # Second invocation re-attempts once; third invocation skips (2 failures logged).
    run_benchmark_suite(**kwargs)
    assert len((tmp_path / "deep_exploration_session_failures.jsonl").read_text(encoding="utf-8").strip().splitlines()) == 2
    n_before = calls["n"]
    run_benchmark_suite(**kwargs)
    assert calls["n"] == n_before


# =============================================================================
# 6. Frozen analysis
# =============================================================================

def test_holm_adjust():
    adj = A.holm_adjust({"a": 0.01, "b": 0.04})
    assert adj["a"] == pytest.approx(0.02)
    assert adj["b"] == pytest.approx(0.04)
    adj2 = A.holm_adjust({"a": 0.03, "b": 0.02})
    assert adj2["b"] == pytest.approx(0.04) and adj2["a"] == pytest.approx(0.04)  # monotone


@pytest.mark.parametrize("k1,n1,k2,n2", [(3, 4, 0, 4), (10, 28, 1, 28), (0, 7, 0, 7), (7, 7, 0, 7)])
def test_stratified_single_stratum_equals_fisher(k1, n1, k2, n2):
    assert A.stratified_exact_one_sided([(k1, n1, k2, n2)]) == pytest.approx(A.fisher_one_sided(k1, n1, k2, n2))


def test_stratified_uninformative_strata_do_not_change_p():
    base = A.stratified_exact_one_sided([(5, 7, 0, 7)])
    with_null_strata = A.stratified_exact_one_sided([(5, 7, 0, 7), (0, 7, 0, 7), (7, 7, 7, 7)])
    assert with_null_strata == pytest.approx(base)


def test_sign_flip_exact_p():
    # All pairs tied -> z_i = +0.10 for all; only the all-positive vector reaches T_obs.
    z = np.full(12, 0.10)
    assert A.sign_flip_exact_p(z) == pytest.approx(1 / 4096)
    # Symmetric data around 0 -> p >= 0.5
    assert A.sign_flip_exact_p(np.array([0.1, -0.1, 0.2, -0.2])) >= 0.5


def _row(model, task, seed, arm, n_reported=0, recall=0.0, status="ok"):
    return dict(model_requested=model, task_name=task, seed=seed, arm=arm, n_reported=n_reported,
                unique_signal_recall=recall, session_status=status)


def test_complete_cell_rule_drops_whole_cell():
    rows = []
    for arm in A.ARMS:
        rows.append(_row("m1", A.NULL_TASK, 43, arm))
        rows.append(_row("m2", A.NULL_TASK, 43, arm, status="excluded_unparseable_synthesis" if arm == "signalguard_live" else "ok"))
    rows.append(_row("m1", A.NULL_TASK, 42, "unassisted_analyst"))  # seed 42 never analysed
    analysed, excl = A.prepare_sessions(pd.DataFrame(rows), A.NULL_TASK, A.NULL_SEEDS)
    assert set(analysed["model_requested"]) == {"m1"}
    assert len(analysed) == 3
    assert sorted(excl["exclusion_reason"]) == ["excluded_unparseable_synthesis", "incomplete_cell", "incomplete_cell"]


def test_run_analysis_end_to_end_synthetic():
    rows = []
    models = list(A.CORE_MODELS) + ["claude-opus-5-5"]
    for m in models:
        for s in A.NULL_SEEDS:
            rows.append(_row(m, A.NULL_TASK, s, "unassisted_analyst", n_reported=0 if m == "claude-opus-5-5" else 2))
            rows.append(_row(m, A.NULL_TASK, s, "prompt_statistician"))
            rows.append(_row(m, A.NULL_TASK, s, "signalguard_live"))
    for m in A.CORE_MODELS:
        for s in A.SIGNAL_SEEDS:
            rows.append(_row(m, A.SIGNAL_TASK, s, "unassisted_analyst", recall=4 / 6))
            rows.append(_row(m, A.SIGNAL_TASK, s, "prompt_statistician", recall=2 / 6))
            rows.append(_row(m, A.SIGNAL_TASK, s, "signalguard_live", recall=3 / 6))
    res = A.run_analysis(pd.DataFrame(rows))
    h1a = res["H1"]["tests"]["H1a"]
    assert h1a["unassisted_k_n"] == [21, 28] and h1a["governed_k_n"] == [0, 28]
    assert h1a["reject_at_family_alpha"] is True
    assert res["H2"]["n_pairs"] == 12
    assert res["H2"]["verdict"] == "non_inferior"
    assert res["S3_core_models_only"]["H1a"]["unassisted_k_n"] == [21, 21]
    assert "S2_per_model" in res["H1"]

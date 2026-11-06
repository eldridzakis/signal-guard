"""Tests for the Stage 3 Module A build (paper/stage3_preregistration.md §4.2, §6, §8.1, §12).

Covers:
1. Frozen Stage 2 arms are unchanged (A1/A4 prompts and schemas pinned by hash)
2. A2 statistician_strong: raw output identical to A1; strong prompt content
3. A3 statistician_with_stats: table numbers equal A4 ledger numbers; no multiplicity fields;
   20-row cap ordered by p; prompt differs from A2 only by the table paragraph
4. Runner selects the right prompt per arm; dry-run sessions complete for the new arms
5. Frozen Stage 3 plan (208 sessions, interleaved blocks, overrides rejected) and pilot plan
6. Output isolation (Data/stage3_*, Data/stage3_pilot_*)
7. Provider-quota pause (§8.1): no failure logged, provider paused after 2 consecutive 429s
"""

import hashlib
import json
import re
import urllib.error
from typing import Dict, List

import pytest

from signalguard.deep_exploration_benchmark import (
    NEUTRAL_CLOSING_SCHEMA,
    STAGE2_FROZEN_HYPOTHESIS_DEFINITION,
    SYSTEM_PROMPT_SIGNALGUARD,
    SYSTEM_PROMPT_STATISTICIAN,
    SYSTEM_PROMPT_STATISTICIAN_STRONG,
    SYSTEM_PROMPT_STATISTICIAN_WITH_STATS,
    SYSTEM_PROMPT_UNASSISTED,
    UNASSISTED_CLOSING_SCHEMA,
    DeepExplorationAgentRunner,
    UnredactedSQLSessionTracker,
    build_deep_exploration_warehouse,
)
from scripts.run_deep_exploration_benchmark import (
    STAGE3_ARMS,
    STAGE3_COST_CAP_USD,
    STAGE3_TOTAL_SESSIONS,
    build_session_plan,
    build_stage3_block_order,
    is_quota_exhaustion_error,
    provider_for_model,
    resolve_output_paths,
    run_benchmark_suite,
)

NULL_TASK = "deep_confounded_null_mart"
SIGNAL_TASK = "deep_seeded_multisignal_mart"

QUERIES = [
    "SELECT grade, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY grade",
    "SELECT purpose, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY purpose",
    "SELECT grade, COUNT(*) AS n, AVG(default_flag) AS r FROM train_mart GROUP BY grade",  # repeat: 0 new
    "SELECT inq_band, term, COUNT(*) AS n, AVG(default_flag) AS r FROM train_mart GROUP BY inq_band, term",
]


@pytest.fixture(scope="module")
def wh_signal():
    wh = build_deep_exploration_warehouse(SIGNAL_TASK, seed=42)
    yield wh
    wh.close()


def _fmt(template: str, wh) -> str:
    return template.format(
        dimensions=", ".join(wh.dimensions), target_col=wh.target_col, primary_control=wh.primary_control
    )


def _table_rows(text: str, n_cols: int) -> Dict[str, List[str]]:
    """Parses '| filter | ... |' rows with exactly n_cols cells (header and rule rows excluded)."""
    rows = {}
    for line in text.splitlines():
        if not line.startswith("| ") or line.startswith("|---") or line.startswith("| Subgroup Filter"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == n_cols:
            rows[cells[0]] = cells
    return rows


# =============================================================================
# 1. Frozen Stage 2 arms
# =============================================================================

FROZEN_SHA256 = {
    "SYSTEM_PROMPT_UNASSISTED": "1630ad22be94e8157fb0429314de01c5bbad3c9b4d6d86906261fc47a0829c6a",
    "SYSTEM_PROMPT_SIGNALGUARD": "c42279a4fa6bc7ed99819f0936f6857182820620b0052ebfa9f41e502cfef217",
    "SYSTEM_PROMPT_STATISTICIAN": "6862ef470834854f617a5498c6f940cdbf27bdbf1a2c65a608e117fdee4c28fd",
    "UNASSISTED_CLOSING_SCHEMA": "c416e66cc40fa6cbe51a58f7249961c580bd7854870b7392bfb75434a7e9a3b1",
    "NEUTRAL_CLOSING_SCHEMA": "0162f6d9584646e0f9c220ef82e1b20b1bf5bfe6edbb6df2a585abe7264126b1",
}


@pytest.mark.parametrize("name,value", [
    ("SYSTEM_PROMPT_UNASSISTED", SYSTEM_PROMPT_UNASSISTED),
    ("SYSTEM_PROMPT_SIGNALGUARD", SYSTEM_PROMPT_SIGNALGUARD),
    ("SYSTEM_PROMPT_STATISTICIAN", SYSTEM_PROMPT_STATISTICIAN),
    ("UNASSISTED_CLOSING_SCHEMA", UNASSISTED_CLOSING_SCHEMA),
    ("NEUTRAL_CLOSING_SCHEMA", NEUTRAL_CLOSING_SCHEMA),
])
def test_stage2_frozen_prompts_unchanged(name, value):
    """A1 and A4 must be byte-identical to the Stage 2 frozen commit (64c6f29)."""
    assert hashlib.sha256(value.encode()).hexdigest() == FROZEN_SHA256[name]


# =============================================================================
# 2. A2 statistician_strong
# =============================================================================

def test_a2_output_identical_to_unassisted(wh_signal):
    a1 = UnredactedSQLSessionTracker(wh_signal, arm="unassisted_analyst")
    a2 = UnredactedSQLSessionTracker(wh_signal, arm="statistician_strong")
    for turn, q in enumerate(QUERIES, 1):
        assert a1.execute_query(q, turn=turn) == a2.execute_query(q, turn=turn)


def test_strong_prompt_contains_procedure(wh_signal):
    p = _fmt(SYSTEM_PROMPT_STATISTICIAN_STRONG, wh_signal)
    assert STAGE2_FROZEN_HYPOTHESIS_DEFINITION in p  # verbatim Stage 2 §3 definition
    assert "Benjamini-Hochberg procedure at q = 0.05 over ALL hypotheses" in p
    assert "vintage_quarter" in p and "Cochran-Mantel-Haenszel" in p
    assert "numbered running list" in p
    assert "Both kinds of error count" in p
    assert '"self_reported_M"' in p and '"findings"' in p  # neutral closing schema, unescaped
    assert "{" in p and "{{" not in p
    for leak in ("SignalGuard", "M_eff", "q_eff", "CERTIFIED", "[Subgroup Statistics]"):
        assert leak not in p


def test_strong_prompt_definition_matches_stage2_preregistration():
    from pathlib import Path
    prereg = (Path(__file__).resolve().parents[1] / "paper" / "stage2_preregistration.md").read_text(encoding="utf-8")
    assert STAGE2_FROZEN_HYPOTHESIS_DEFINITION in prereg


# =============================================================================
# 3. A3 statistician_with_stats
# =============================================================================

def test_a3_numbers_equal_a4_ledger(wh_signal):
    a3 = UnredactedSQLSessionTracker(wh_signal, arm="statistician_with_stats")
    a4 = UnredactedSQLSessionTracker(wh_signal, arm="signalguard_live")
    a1 = UnredactedSQLSessionTracker(wh_signal, arm="unassisted_analyst")
    n_compared = 0
    for turn, q in enumerate(QUERIES, 1):
        out1, out3, out4 = (t.execute_query(q, turn=turn) for t in (a1, a3, a4))
        # The raw SQL body is shared; A3 only appends its table.
        assert out3.startswith(out1) and out4.startswith(out1)
        rows3 = _table_rows(out3[len(out1):], 5)
        rows4 = _table_rows(out4[len(out1):], 7)
        assert set(rows3) == set(rows4)  # fewer than 20 new hypotheses per query here
        for filt, cells in rows3.items():
            assert cells == rows4[filt][:5]  # filter, N_k, lift, SURE lift, p_strat
            n_compared += 1
    assert n_compared >= 15
    # Same tracker code path: identical contrast streams.
    strip = lambda cs: [{k: c[k] for k in ("sql_filter", "n_k", "stratified_lift", "sure_shrunk_lift", "stratified_p_value")} for c in cs]
    assert strip(a3.contrasts) == strip(a4.contrasts)


def test_a3_output_has_no_multiplicity_fields(wh_signal):
    a1 = UnredactedSQLSessionTracker(wh_signal, arm="unassisted_analyst")
    a3 = UnredactedSQLSessionTracker(wh_signal, arm="statistician_with_stats")
    for turn, q in enumerate(QUERIES, 1):
        extra = a3.execute_query(q, turn=turn)[len(a1.execute_query(q, turn=turn)):]
        assert "[Subgroup Statistics]" in extra
        for banned in ("M_actual", "M_eff", "q_eff", "CERTIFIED", "REJECTED", "Gate", "gate",
                       "Cumulative", "alpha", "SignalGuard", "Queries Executed", "Ledger", "certified"):
            assert banned not in extra, (banned, extra)


def test_a3_repeat_query_reports_zero_new(wh_signal):
    a3 = UnredactedSQLSessionTracker(wh_signal, arm="statistician_with_stats")
    a3.execute_query(QUERIES[0], turn=1)
    out = a3.execute_query(QUERIES[2], turn=2)
    assert "Current query evaluated 0 new subgroup hypotheses" in out


def test_a3_caps_at_20_rows_ordered_by_p(wh_signal):
    a1 = UnredactedSQLSessionTracker(wh_signal, arm="unassisted_analyst")
    a3 = UnredactedSQLSessionTracker(wh_signal, arm="statistician_with_stats")
    q = ("SELECT grade, purpose, term, COUNT(*) AS n, AVG(default_flag) AS r "
         "FROM train_mart GROUP BY grade, purpose, term")
    extra = a3.execute_query(q, turn=1)[len(a1.execute_query(q, turn=1)):]
    n_new = len(a3.contrasts)
    assert n_new > 20
    rows = [l for l in extra.splitlines() if l.startswith("| ") and not l.startswith("| Subgroup Filter")]
    assert len(rows) == 20
    assert "Current Query Subgroups (new subgroups only, ordered by smallest p_strat):" in extra
    assert f"... plus {n_new - 20} further new hypotheses not itemised." in extra
    shown = [r.strip().strip("|").split("|")[0].strip() for r in rows]
    expected = [c["sql_filter"] for c in sorted(a3.contrasts, key=lambda c: c["stratified_p_value"])[:20]]
    assert shown == expected


def test_a3_prompt_is_a2_plus_table_paragraph(wh_signal):
    p2 = _fmt(SYSTEM_PROMPT_STATISTICIAN_STRONG, wh_signal)
    p3 = _fmt(SYSTEM_PROMPT_STATISTICIAN_WITH_STATS, wh_signal)
    head = p2.split("\nExploration Instructions:")[0]
    tail = p2[len(head):]
    assert p3.startswith(head) and p3.endswith(tail)
    para = p3[len(head):len(p3) - len(tail)]
    assert "[Subgroup Statistics]" in para and "does not count hypotheses or correct for multiplicity" in para
    for leak in ("SignalGuard", "M_eff", "q_eff", "CERTIFIED"):
        assert leak not in p3


# =============================================================================
# 4. Runner wiring
# =============================================================================

@pytest.mark.parametrize("arm,template", [
    ("statistician_strong", SYSTEM_PROMPT_STATISTICIAN_STRONG),
    ("statistician_with_stats", SYSTEM_PROMPT_STATISTICIAN_WITH_STATS),
    ("unassisted_analyst", SYSTEM_PROMPT_UNASSISTED),
    ("signalguard_live", SYSTEM_PROMPT_SIGNALGUARD),
])
def test_runner_uses_arm_prompt_and_neutral_schema(wh_signal, arm, template):
    seen = {}

    def llm(messages, turn):
        seen.setdefault("system", messages[0]["content"])
        if turn == 1:
            return "```sql\nSELECT grade, COUNT(*) AS n, AVG(default_flag) AS r FROM train_mart GROUP BY grade\n```", {"cost_usd": 0.0}
        seen["tool_output"] = messages[-1]["content"]
        return ('```json\n{"action": "finish_analysis", "self_reported_M": 7, "effective_alpha_used": 0.05, '
                '"counting_rationale": "x", "findings": []}\n```'), {"cost_usd": 0.0}

    r = DeepExplorationAgentRunner(warehouse=wh_signal, arm=arm, model_name="claude-sonnet-5-5",
                                   max_turns=3, llm_callable=llm, elicit_m_posthoc_for_unassisted=False)
    res = r.run_session()
    assert seen["system"] == _fmt(template, wh_signal)
    assert res["session_status"] == "ok"
    assert ("[Subgroup Statistics]" in seen["tool_output"]) == (arm == "statistician_with_stats")
    assert ("[SignalGuard Stateful Ledger]" in seen["tool_output"]) == (arm == "signalguard_live")


@pytest.mark.parametrize("arm", ["statistician_strong", "statistician_with_stats"])
def test_dry_run_session_completes_for_new_arms(wh_signal, arm):
    res = DeepExplorationAgentRunner(warehouse=wh_signal, arm=arm, model_name="claude-sonnet-5-5", max_turns=18).run_session(dry_run=True)
    assert res["session_status"] == "ok" and res["arm"] == arm
    assert res["self_reported_M"] is not None


# =============================================================================
# 5. Frozen Stage 3 plan and pilot plan
# =============================================================================

def test_stage3_plan_matches_preregistration():
    plan = build_session_plan(stage="stage3")
    assert len(plan) == STAGE3_TOTAL_SESSIONS == 208
    null = [s for s in plan if s["task_name"] == NULL_TASK]
    sig = [s for s in plan if s["task_name"] == SIGNAL_TASK]
    assert len(null) == 112 and len(sig) == 96
    assert {s["seed"] for s in null} == set(range(50, 57))
    assert {s["seed"] for s in sig} == set(range(47, 55))
    assert "claude-opus-5-5" in {s["model_requested"] for s in null}
    assert "claude-opus-5-5" not in {s["model_requested"] for s in sig}
    assert {s["arm"] for s in plan} == set(STAGE3_ARMS) == {
        "unassisted_analyst", "statistician_strong", "statistician_with_stats", "signalguard_live"}
    assert all(s["max_turns"] == 18 for s in plan)
    keys = [(s["model_requested"], s["task_name"], s["seed"], s["arm"]) for s in plan]
    assert len(set(keys)) == len(keys)
    assert STAGE3_COST_CAP_USD == 52.00


def test_stage3_block_order_interleaves():
    order = build_stage3_block_order()
    assert order[:4] == [(NULL_TASK, 50), (SIGNAL_TASK, 47), (NULL_TASK, 51), (SIGNAL_TASK, 48)]
    assert order[-3:] == [(NULL_TASK, 56), (SIGNAL_TASK, 53), (SIGNAL_TASK, 54)]
    # Every block is complete (all models x arms) before the next starts.
    plan = build_session_plan(stage="stage3")
    blocks = []
    for s in plan:
        b = (s["task_name"], s["seed"])
        if not blocks or blocks[-1] != b:
            blocks.append(b)
    assert blocks == order


@pytest.mark.parametrize("override", [
    {"models": ["claude-sonnet-5-5"]}, {"tasks": [NULL_TASK]}, {"seeds": [50]}, {"arms": ["signalguard_live"]},
])
@pytest.mark.parametrize("stage", ["stage3", "stage3-dry-run", "stage3-pilot"])
def test_stage3_rejects_overrides(stage, override):
    with pytest.raises(ValueError):
        build_session_plan(stage=stage, **override)


def test_stage3_rejects_other_max_turns():
    with pytest.raises(ValueError):
        build_session_plan(stage="stage3", max_turns=12)


def test_stage3_pilot_plan():
    plan = build_session_plan(stage="stage3-pilot")
    assert len(plan) == 14
    assert {s["seed"] for s in plan} == {99}
    assert {s["arm"] for s in plan} == {"statistician_strong", "statistician_with_stats"}
    assert "claude-opus-5-5" not in {s["model_requested"] for s in plan if s["task_name"] == SIGNAL_TASK}


# =============================================================================
# 6. Output isolation
# =============================================================================

def _paths(stage):
    import argparse
    ns = argparse.Namespace(stage=stage, cache_path=None, per_session_csv=None, replay_csv=None,
                            arm_summary_csv=None, failure_log_path=None)
    resolve_output_paths(ns)
    return ns


def test_stage3_outputs_isolated():
    s3, pilot, s2 = _paths("stage3"), _paths("stage3-pilot"), _paths("confirmatory")
    for attr in ("cache_path", "per_session_csv", "replay_csv", "arm_summary_csv", "failure_log_path", "quota_log_path"):
        name = re.split(r"[\\/]", getattr(s3, attr))[-1]
        assert name.startswith("stage3_") and not name.startswith("stage3_pilot_")
        assert re.split(r"[\\/]", getattr(pilot, attr))[-1].startswith("stage3_pilot_")
    for attr in ("cache_path", "per_session_csv", "replay_csv", "arm_summary_csv", "failure_log_path"):
        assert getattr(s3, attr) != getattr(s2, attr)
    assert _paths("stage3-dry-run").cache_path == s3.cache_path


def test_stage3_dry_run_no_api_calls():
    res = run_benchmark_suite(stage="stage3-dry-run")
    assert res["status"] == "dry_run_completed" and res["total_sessions"] == 208


def test_dry_run_flag_maps_to_stage3_dry_run():
    res = run_benchmark_suite(stage="stage3", dry_run=True)
    assert res["status"] == "dry_run_completed" and res["total_sessions"] == 208


# =============================================================================
# 7. Provider-quota pause (§8.1)
# =============================================================================

def test_provider_mapping():
    assert provider_for_model("claude-opus-5-5") == "anthropic"
    assert provider_for_model("gpt-6.1-sol") == "openai"
    assert provider_for_model("gemini-3.5-flash-lite") == "google"


def _http(code):
    return urllib.error.HTTPError("https://x", code, "err", {}, None)


def test_is_quota_exhaustion_error():
    assert is_quota_exhaustion_error(_http(429))
    assert not is_quota_exhaustion_error(_http(503))
    assert not is_quota_exhaustion_error(ConnectionError("x"))
    try:
        try:
            raise _http(429)
        except urllib.error.HTTPError as e:
            raise RuntimeError("wrapped") from e
    except RuntimeError as wrapped:
        assert is_quota_exhaustion_error(wrapped)


def test_quota_pause_logs_no_failure_and_pauses_provider(tmp_path):
    calls: List[str] = []

    def factory(warehouse, arm, model_name, max_turns):
        class R:
            partial_cost_usd = 0.01

            def run_session(self, dry_run=False):
                calls.append(model_name)
                if "gemini" in model_name:
                    raise _http(429)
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
        stage="stage3-pilot", allow_dirty=True, runner_factory=factory,
        cache_path=str(tmp_path / "c.jsonl"), per_session_csv=str(tmp_path / "s.csv"),
        replay_csv=str(tmp_path / "r.csv"), cost_estimator=lambda m, t: 0.0,
    )
    res = run_benchmark_suite(**kwargs)
    # 14 pilot sessions; 4 Gemini. First two Gemini attempts hit 429 -> paused; the other 2 skipped.
    assert calls.count("gemini-3.5-flash-lite") == 2
    assert res["total_active_sessions"] == 10
    assert not (tmp_path / "stage3_pilot_session_failures.jsonl").exists()
    qlog = [json.loads(l) for l in (tmp_path / "stage3_pilot_quota_pauses.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [q["consecutive_quota_errors"] for q in qlog] == [1, 2]
    assert all(q["provider"] == "google" for q in qlog)
    # Partial spend of quota-hit attempts still counts toward the cap.
    assert res["cumulative_measured_cost_usd"] == pytest.approx(0.02)

    # A manual re-run resumes the provider: cached sessions are not re-run, Gemini is retried.
    calls.clear()
    res2 = run_benchmark_suite(**kwargs)
    assert calls == ["gemini-3.5-flash-lite"] * 2
    assert res2["cumulative_measured_cost_usd"] == pytest.approx(0.04)


def test_quota_streak_resets_on_success(tmp_path):
    seq = iter([429, None, 429, None, None, None, None, None, None, None, None, None, None, None])
    calls: List[str] = []

    def factory(warehouse, arm, model_name, max_turns):
        class R:
            partial_cost_usd = 0.0

            def run_session(self, dry_run=False):
                calls.append(model_name)
                code = next(seq) if "gemini" in model_name else None
                if code:
                    raise _http(code)
                return {
                    "arm": arm, "model_name": model_name, "task_name": warehouse.task_name,
                    "transcript": [], "reported_findings": [], "session_status": "ok",
                    "self_reported_M": 1, "telemetry": {"total_cost_usd": 0.0}, "contrasts": [],
                }
        return R()

    run_benchmark_suite(
        stage="stage3-pilot", allow_dirty=True, runner_factory=factory,
        cache_path=str(tmp_path / "c.jsonl"), per_session_csv=str(tmp_path / "s.csv"),
        replay_csv=str(tmp_path / "r.csv"), cost_estimator=lambda m, t: 0.0,
    )
    # 429, ok, 429, ok: never two in a row, so all four Gemini sessions are attempted.
    assert calls.count("gemini-3.5-flash-lite") == 4


def test_non_quota_failure_still_logged_in_stage3_pilot(tmp_path):
    def factory(warehouse, arm, model_name, max_turns):
        class R:
            partial_cost_usd = 0.0

            def run_session(self, dry_run=False):
                if "gemini" in model_name:
                    raise _http(503)
                return {"arm": arm, "model_name": model_name, "task_name": warehouse.task_name,
                        "transcript": [], "reported_findings": [], "session_status": "ok",
                        "self_reported_M": 1, "telemetry": {"total_cost_usd": 0.0}, "contrasts": []}
        return R()

    run_benchmark_suite(
        stage="stage3-pilot", allow_dirty=True, runner_factory=factory,
        cache_path=str(tmp_path / "c.jsonl"), per_session_csv=str(tmp_path / "s.csv"),
        replay_csv=str(tmp_path / "r.csv"), cost_estimator=lambda m, t: 0.0,
    )
    log = (tmp_path / "stage3_pilot_session_failures.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log) == 4
    assert not (tmp_path / "stage3_pilot_quota_pauses.jsonl").exists()


def test_a3_header_carries_no_count(wh_signal):
    a1 = UnredactedSQLSessionTracker(wh_signal, arm="unassisted_analyst")
    a3 = UnredactedSQLSessionTracker(wh_signal, arm="statistician_with_stats")
    extra = a3.execute_query(QUERIES[0], turn=1)[len(a1.execute_query(QUERIES[0], turn=1)):]
    header = [l for l in extra.splitlines() if l.startswith("Current Query")][0]
    assert not re.search(r"\d", header)
    assert "further new hypotheses" not in extra  # < 20 rows: no remainder line


def test_stage3_cap_cannot_be_raised():
    with pytest.raises(ValueError):
        run_benchmark_suite(stage="stage3-dry-run", cost_cap_usd=60.0)
    with pytest.raises(ValueError):
        run_benchmark_suite(stage="stage3-pilot", cost_cap_usd=7.0, allow_dirty=True)
    assert run_benchmark_suite(stage="stage3-dry-run", cost_cap_usd=40.0)["status"] == "dry_run_completed"


def test_stage3_pilot_dry_run_flag_rejected():
    with pytest.raises(ValueError):
        run_benchmark_suite(stage="stage3-pilot", dry_run=True)


def test_stage3_live_refuses_allow_dirty():
    with pytest.raises(RuntimeError):
        run_benchmark_suite(stage="stage3", allow_dirty=True)

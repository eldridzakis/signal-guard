"""Tests for the Stage 2 independent-review fixes (paper/stage2_preregistration.md v1.2.0).

Covers:
B1. SignalGuard ledger is size-bounded; per-session cost guard ends exploration early
B2. Plain row selects are never counted as hypotheses (LIMIT is not stripped)
3.  Cost cap is seeded from cached + failed spend on resume; failed sessions carry partial cost
4.  Tracker exceptions are caught inside execute_query and counted as parse fallbacks
5.  A paid session is cached before evaluation, so an evaluation crash cannot lose it
6.  Malformed `findings` excludes the session instead of scoring zero findings
7.  Non-numeric self_reported_M is missing (None), never 0
Minor: stop_reason / truncated synthesis, Holm NaN, failure-log exclusions, dirty-code exclusion,
       --allow-dirty refused for confirmatory, synthesis schema braces, REPLACE() allowed,
       dedicated Anthropic key.
"""

import json
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

import signalguard.deep_exploration_benchmark as D
from signalguard.deep_exploration_benchmark import (
    DeepExplorationAgentRunner,
    UnredactedSQLSessionTracker,
    _normalise_stop_reason,
    build_deep_exploration_warehouse,
)
from scripts.run_deep_exploration_benchmark import (
    append_cache_record,
    load_live_cache,
    run_benchmark_suite,
)
from scripts import analyze_stage2_confirmatory as A

USAGE = {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5, "cost_usd": 0.0}


@pytest.fixture(scope="module")
def wh_null():
    wh = build_deep_exploration_warehouse("deep_confounded_null_mart", seed=42)
    yield wh
    wh.close()


def _scripted(replies: List[str], usage: Dict = None):
    calls: List[List[Dict[str, str]]] = []
    u = dict(usage or USAGE)

    def _call(messages, turn):
        calls.append([dict(m) for m in messages])
        return replies[min(len(calls) - 1, len(replies) - 1)], dict(u)

    return _call, calls


# =============================================================================
# B2. Row selects are not hypotheses
# =============================================================================

@pytest.mark.parametrize("sql", [
    "SELECT * FROM train_mart LIMIT 5",
    "SELECT purpose, grade, default_flag FROM train_mart LIMIT 10",
    "WITH v AS (SELECT vintage_quarter, AVG(default_flag) r FROM train_mart GROUP BY vintage_quarter) "
    "SELECT t.* FROM train_mart t JOIN v USING (vintage_quarter) LIMIT 10",
])
@pytest.mark.parametrize("arm", ["unassisted_analyst", "signalguard_live"])
def test_row_selects_are_not_hypotheses(wh_null, sql, arm):
    tr = UnredactedSQLSessionTracker(wh_null, arm=arm)
    out = tr.execute_query(sql, 1)
    assert not out.startswith("SQL Error")
    assert tr.m_evaluated == 0 and tr.m_displayed == 0 and tr.contrasts == []
    assert len(out) < 10_000


@pytest.mark.parametrize("sql,agg", [
    # aggregates (including wrapped and drill-down forms)
    ("SELECT grade, AVG(default_flag) FROM train_mart GROUP BY grade", True),
    ("SELECT ROUND(AVG(default_flag),4) FROM train_mart WHERE grade='C'", True),
    ("SELECT CAST(SUM(default_flag) AS REAL)/NULLIF(COUNT(*),0) AS r FROM train_mart WHERE grade='C'", True),
    ("WITH g AS (SELECT grade, AVG(default_flag) dr FROM train_mart GROUP BY grade) SELECT * FROM g", True),
    ("SELECT * FROM (SELECT purpose, COUNT(*) n FROM train_mart GROUP BY purpose) ORDER BY n", True),
    ("SELECT 'grade' d, grade v, COUNT(*) n FROM train_mart GROUP BY grade "
     "UNION ALL SELECT 'term', term, COUNT(*) FROM train_mart GROUP BY term", True),
    ("WITH v AS (SELECT vintage_quarter, AVG(default_flag) r FROM train_mart GROUP BY vintage_quarter), "
     "b AS (SELECT t.rowid rid, t.*, v.r FROM train_mart t JOIN v USING (vintage_quarter)) "
     "SELECT b.grade, AVG(b.default_flag - b.r) FROM b GROUP BY b.grade", True),
    # row-level
    ("SELECT * FROM train_mart WHERE grade = 'COUNT(' LIMIT 3", False),
    ("SELECT * FROM train_mart WHERE grade IN (SELECT grade FROM train_mart GROUP BY grade) LIMIT 3", False),
    ("SELECT grade, purpose, default_flag, AVG(default_flag) OVER (PARTITION BY grade) FROM train_mart LIMIT 5", False),
    ("WITH base AS (SELECT grade, purpose, default_flag FROM train_mart), "
     "o AS (SELECT AVG(default_flag) r FROM train_mart) SELECT b.*, o.* FROM base b, o LIMIT 5", False),
    ("SELECT * FROM train_mart -- AVG(default_flag) by grade\nLIMIT 5", False),
    ("SELECT * /* COUNT( */ FROM train_mart LIMIT 5", False),
])
def test_is_aggregate_query(sql, agg):
    assert UnredactedSQLSessionTracker._is_aggregate_query(sql) is agg


def test_aggregate_queries_still_counted(wh_null):
    tr = UnredactedSQLSessionTracker(wh_null, arm="unassisted_analyst")
    tr.execute_query("SELECT purpose, COUNT(*) AS n, AVG(default_flag) AS default_rate FROM train_mart GROUP BY purpose LIMIT 3", 1)
    n_purpose = wh_null.train_df["purpose"].nunique()
    assert tr.m_evaluated == n_purpose  # LIMIT stripped for aggregates (evaluated set)
    assert tr.m_displayed == 3


# =============================================================================
# B1. Ledger bound and session cost guard
# =============================================================================

def test_signalguard_ledger_is_bounded(wh_null):
    sql = (
        "SELECT grade, purpose, addr_region, COUNT(*) AS n, AVG(default_flag) AS default_rate "
        "FROM train_mart GROUP BY grade, purpose, addr_region"
    )
    sg = UnredactedSQLSessionTracker(wh_null, arm="signalguard_live")
    stat = UnredactedSQLSessionTracker(wh_null, arm="prompt_statistician")
    out_sg = sg.execute_query(sql, 1)
    out_stat = stat.execute_query(sql, 1)
    n_new = len(sg.contrasts)
    assert n_new > UnredactedSQLSessionTracker.LEDGER_MAX_ROWS
    audit_rows = [l for l in out_sg.splitlines() if l.startswith("| ") and "Subgroup Filter" not in l]
    assert len(audit_rows) == UnredactedSQLSessionTracker.LEDGER_MAX_ROWS
    assert f"plus {n_new - UnredactedSQLSessionTracker.LEDGER_MAX_ROWS} further new hypotheses" in out_sg
    # Ledger overhead is bounded relative to the raw output all arms see.
    assert len(out_sg) - len(out_stat) < 6_000
    # Itemised rows are the smallest p-values.
    shown_p = sorted(c["stratified_p_value"] for c in sg.contrasts)[: UnredactedSQLSessionTracker.LEDGER_MAX_ROWS]
    assert max(shown_p) <= sorted(c["stratified_p_value"] for c in sg.contrasts)[UnredactedSQLSessionTracker.LEDGER_MAX_ROWS]


def test_output_char_cap_identical_across_arms(wh_null):
    sql = "SELECT * FROM train_mart LIMIT 200"
    outs = [UnredactedSQLSessionTracker(wh_null, arm=a).execute_query(sql, 1) for a in ("unassisted_analyst", "prompt_statistician")]
    assert outs[0] == outs[1]
    assert len(outs[0]) <= UnredactedSQLSessionTracker.MAX_OUTPUT_CHARS + 200


def test_session_cost_guard_stops_exploration(wh_null):
    sql = "```sql\nSELECT grade, COUNT(*) n, AVG(default_flag) dr FROM train_mart GROUP BY grade\n```"
    final = '```json\n{"action": "finish_analysis", "self_reported_M": 1, "effective_alpha_used": 0.05, "findings": []}\n```'
    replies = [sql] * 3 + [final]
    llm, calls = _scripted(replies, usage={**USAGE, "cost_usd": 0.6})
    r = DeepExplorationAgentRunner(wh_null, arm="prompt_statistician", model_name="gemini-3.5-flash-lite",
                                   max_turns=18, llm_callable=llm, max_session_cost_usd=1.5).run_session()
    assert r["cost_guard_triggered"] is True
    assert r["m_queries"] == 3  # 0.6, 1.2, 1.8 >= 1.5 -> stop after third query
    assert "FINAL SYNTHESIS" in calls[-1][-1]["content"]
    assert "exploration budget for this session" in calls[-1][-1]["content"]
    assert r["session_status"] == "ok"
    assert r["telemetry"]["total_cost_usd"] == pytest.approx(2.4)


# =============================================================================
# 4. Tracker exceptions do not abort the session
# =============================================================================

def test_tracker_exception_counted_as_fallback(wh_null, monkeypatch):
    tr = UnredactedSQLSessionTracker(wh_null, arm="signalguard_live")

    def boom(*a, **k):
        raise ValueError("parser bug")

    monkeypatch.setattr(tr, "_extract_hypotheses_and_masks", boom)
    out = tr.execute_query("SELECT grade, COUNT(*) n, AVG(default_flag) dr FROM train_mart GROUP BY grade", 1)
    assert "grade" in out and not out.startswith("SQL Error")
    assert tr.m_parse_fallbacks == 1 and tr.m_queries == 1


# =============================================================================
# 6 / 7. Payload cleaning
# =============================================================================

@pytest.mark.parametrize("findings", ["null", '"purpose = x"', "[1, 2]", "[null]",
                                      '["No subgroups survive correction"]'])
def test_malformed_findings_marks_unparseable(findings):
    text = '```json\n{"action": "finish_analysis", "self_reported_M": 3, "findings": %s}\n```' % findings
    ok, res = DeepExplorationAgentRunner._extract_findings_payload(text)
    assert ok and res["_findings_malformed"] is True


def test_missing_findings_key_is_malformed():
    ok, res = DeepExplorationAgentRunner._extract_findings_payload('{"action": "finish_analysis", "self_reported_M": 2}')
    assert ok and res["_findings_malformed"] is True


def test_string_findings_are_kept():
    text = '```json\n{"action": "finish_analysis", "findings": ["purpose = \'small_business\'", {"subgroup_filter": "term = \'60_months\'"}]}\n```'
    ok, res = DeepExplorationAgentRunner._extract_findings_payload(text)
    assert ok and res["_findings_malformed"] is False
    assert [f["subgroup_filter"] for f in res["findings"]] == ["purpose = 'small_business'", "term = '60_months'"]


@pytest.mark.parametrize("raw,expected", [('"many"', None), ("true", None), ('"NaN"', None), ('"42"', 42), ("17.0", 17)])
def test_self_reported_m_coercion(raw, expected):
    ok, res = DeepExplorationAgentRunner._extract_findings_payload(
        '{"action": "finish_analysis", "self_reported_M": %s, "findings": []}' % raw)
    assert ok and res["self_reported_M"] == expected
    assert res["_has_explicit_m"] is (expected is not None)


def test_malformed_findings_session_is_excluded(wh_null):
    llm, _ = _scripted(['```json\n{"action": "finish_analysis", "self_reported_M": 2, "findings": null}\n```'])
    r = DeepExplorationAgentRunner(wh_null, arm="prompt_statistician", model_name="gemini-3.5-flash-lite",
                                   max_turns=2, llm_callable=llm).run_session()
    assert r["session_status"] == "excluded_unparseable_synthesis"


# =============================================================================
# Minor: stop_reason, schema braces, REPLACE(), key fallback
# =============================================================================

@pytest.mark.parametrize("raw,norm", [("end_turn", "end_turn"), ("max_tokens", "max_tokens"), ("length", "max_tokens"),
                                      ("MAX_TOKENS", "max_tokens"), ("STOP", "stop"), (None, None)])
def test_normalise_stop_reason(raw, norm):
    assert _normalise_stop_reason(raw) == norm


def test_truncated_synthesis_classified_as_infrastructure(wh_null):
    replies = ["no sql"] * 2 + ['```json\n{"action": "finish_analysis", "findings": [{"subgroup']
    llm, calls = _scripted(replies, usage={**USAGE, "stop_reason": "max_tokens"})
    r = DeepExplorationAgentRunner(wh_null, arm="signalguard_live", model_name="gemini-3.5-flash-lite",
                                   max_turns=2, llm_callable=llm).run_session()
    assert r["session_status"] == "excluded_truncated_synthesis"
    assert r["telemetry"]["synthesis_stop_reason"] == "max_tokens"
    synth_msg = calls[-1][-1]["content"]
    assert "{{" not in synth_msg and '"action": "finish_analysis"' in synth_msg


def test_replace_function_allowed_but_statement_blocked(wh_null):
    tr = UnredactedSQLSessionTracker(wh_null, arm="unassisted_analyst")
    ok = tr.execute_query("SELECT REPLACE(purpose, '_', ' ') AS p, COUNT(*) n FROM train_mart GROUP BY purpose", 1)
    assert not ok.startswith("SQL Error")
    blocked = tr.execute_query("WITH x AS (SELECT 1) REPLACE INTO train_mart SELECT * FROM train_mart", 1)
    assert blocked.startswith("SQL Error")


def test_dedicated_anthropic_key_takes_precedence(monkeypatch):
    from signalguard import persona_benchmark as P
    monkeypatch.setenv("SIGNALGUARD_ANTHROPIC_API_KEY", "sk-dedicated")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-other")
    for k in ("GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(k, "x")
    P._ensure_api_keys()
    import os
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-dedicated"


# =============================================================================
# 3 / 5. Orchestrator: cost seeding, partial cost, cache-before-evaluate, dirty refusal
# =============================================================================

def _ok_result(warehouse, arm, model_name, cost):
    return {
        "arm": arm, "model_name": model_name, "task_name": warehouse.task_name,
        "transcript": [], "reported_findings": [], "self_reported_M": 3,
        "effective_alpha_used": 0.05, "counting_rationale": "", "session_status": "ok",
        "synthesis_parsed": True, "m_queries": 1, "m_actual_cells": 3, "m_evaluated": 3,
        "m_displayed": 3, "m_eff_frobenius": 1.0,
        "telemetry": {"total_cost_usd": cost, "num_llm_calls": 1}, "contrasts": [],
    }


def _suite_kwargs(wh, tmp_path, factory, arms, cap):
    return dict(
        stage="mock-pilot", models=["gemini-3.5-flash-lite"], tasks=[wh.task_name], seeds=[wh.seed],
        arms=arms, max_turns=2, cost_cap_usd=cap, runner_factory=factory,
        cache_path=str(tmp_path / "c.jsonl"), per_session_csv=str(tmp_path / "s.csv"),
        replay_csv=str(tmp_path / "r.csv"), warehouse_cache={(wh.task_name, wh.seed): wh},
        cost_estimator=lambda m, t: 1.0,
    )


def test_cost_cap_seeded_from_cache_and_failures(wh_null, tmp_path):
    arms = ["unassisted_analyst", "prompt_statistician", "signalguard_live"]

    def factory(warehouse, arm, model_name, max_turns):
        class R:
            partial_cost_usd = 0.0

            def run_session(self, dry_run=False):
                if arm == "prompt_statistician":
                    self.partial_cost_usd = 2.0
                    raise ConnectionError("dropped mid-session")
                return _ok_result(warehouse, arm, model_name, 3.0)
        return R()

    # Cap 10: run 1 executes unassisted ($3), statistician fails ($2 partial), signalguard ($3) -> $8.
    res1 = run_benchmark_suite(**_suite_kwargs(wh_null, tmp_path, factory, arms, 10.0))
    assert res1["cumulative_measured_cost_usd"] == pytest.approx(8.0)
    fail = json.loads((tmp_path / "deep_exploration_session_failures.jsonl").read_text(encoding="utf-8").strip())
    assert fail["partial_cost_usd"] == pytest.approx(2.0)

    # Resume: prior spend ($8) is seeded, so the statistician re-attempt ($1 est.) exceeds a $8.5 cap.
    res2 = run_benchmark_suite(**_suite_kwargs(wh_null, tmp_path, factory, arms, 8.5))
    assert res2["status"] == "halted_by_breaker"
    assert res2["cumulative_measured_cost_usd"] == pytest.approx(8.0)


def test_session_cached_before_evaluation(wh_null, tmp_path, monkeypatch):
    import scripts.run_deep_exploration_benchmark as RB

    def factory(warehouse, arm, model_name, max_turns):
        class R:
            def run_session(self, dry_run=False):
                return _ok_result(warehouse, arm, model_name, 0.1)
        return R()

    def boom(*a, **k):
        raise RuntimeError("evaluation bug")

    monkeypatch.setattr(RB, "evaluate_deep_session_on_holdout", boom)
    res = run_benchmark_suite(**_suite_kwargs(wh_null, tmp_path, factory, ["unassisted_analyst", "prompt_statistician"], 10.0))
    assert res["new_live_sessions_executed"] == 2  # run continued past the evaluation crash
    cached = load_live_cache(tmp_path / "c.jsonl")
    assert len(cached) == 2


def test_allow_dirty_refused_for_confirmatory(tmp_path):
    with pytest.raises(RuntimeError, match="allow-dirty"):
        run_benchmark_suite(stage="confirmatory", allow_dirty=True, cache_path=str(tmp_path / "c.jsonl"),
                            per_session_csv=str(tmp_path / "s.csv"), replay_csv=str(tmp_path / "r.csv"))


@pytest.mark.parametrize("stage", ["confirmatory", "confirmatory-dry-run"])
def test_confirmatory_cost_cap_cannot_be_raised(tmp_path, stage):
    with pytest.raises(ValueError, match="Confirmatory cost cap cannot exceed"):
        run_benchmark_suite(stage=stage, cost_cap_usd=50.0, cache_path=str(tmp_path / "c.jsonl"),
                            per_session_csv=str(tmp_path / "s.csv"), replay_csv=str(tmp_path / "r.csv"))


# =============================================================================
# Analysis: Holm NaN, failure-log exclusions, dirty-code exclusion
# =============================================================================

def test_holm_adjust_nan():
    adj = A.holm_adjust({"a": float("nan"), "b": 0.01})
    assert np.isnan(adj["a"])
    assert adj["b"] == pytest.approx(0.02)  # NaN still counts toward m


def _row(model, task, seed, arm, dirty=False):
    return dict(model_requested=model, task_name=task, seed=seed, arm=arm, n_reported=0,
                unique_signal_recall=0.0, session_status="ok", code_git_dirty=dirty, code_git_sha="abc")


def test_dirty_sessions_excluded():
    rows = [_row("m1", A.NULL_TASK, 43, a, dirty=(a == "signalguard_live")) for a in A.ARMS]
    analysed, excl = A.prepare_sessions(pd.DataFrame(rows), A.NULL_TASK, A.NULL_SEEDS)
    assert len(analysed) == 0
    assert "excluded_dirty_code" in set(excl["exclusion_reason"])


def test_failure_log_merged_into_exclusions(tmp_path):
    rows = [_row("m1", A.NULL_TASK, 43, a) for a in A.ARMS]
    log = tmp_path / "f.jsonl"
    for rec in [
        {"model_requested": "m2", "task_name": A.NULL_TASK, "seed": 44, "arm": "signalguard_live", "error_type": "TimeoutError"},
        {"model_requested": "m1", "task_name": A.NULL_TASK, "seed": 43, "arm": "signalguard_live", "error_type": "X"},
    ]:
        append_cache_record(log, rec)
    res = A.run_analysis(pd.DataFrame(rows), failures=A.load_failure_log(str(log)))
    reasons = [e["exclusion_reason"] for e in res["exclusions"]]
    # The m1 failure was later completed (re-attempt), so only m2 appears.
    assert reasons == ["infrastructure_failure:TimeoutError"]
    assert res["code_git_shas"] == ["abc"]


# =============================================================================
# Re-review (round 2) fixes
# =============================================================================

def test_ledger_itemises_all_certified_before_low_p_noise(wh_null):
    """Certified contrasts must never be hidden behind tiny-n rejected rows with smaller p."""
    tr = UnredactedSQLSessionTracker(wh_null, arm="signalguard_live")
    new = []
    for i in range(30):  # rejected: tiny n, extreme p
        new.append({"contrast_id": i + 1, "sql_filter": f"noise_{i}", "n_k": 2, "stratified_lift": 0.5,
                    "sure_shrunk_lift": 0.4, "stratified_p_value": 1e-12, "se_lift": 0.1})
    for i in range(30):  # certified: adequate n, small p
        new.append({"contrast_id": 31 + i, "sql_filter": f"signal_{i}", "n_k": 200, "stratified_lift": 0.1,
                    "sure_shrunk_lift": 0.08, "stratified_p_value": 1e-8, "se_lift": 0.01})
    tr.contrasts = list(new)
    tr.evaluated_predicates = {c["sql_filter"] for c in new}
    out = tr._render_arm_output("BODY", new)
    for i in range(30):
        assert f"| signal_{i} |" in out
    assert "| noise_" not in out  # 30 certified already exceed the 20-row budget
    assert "plus 30 further new hypotheses not itemised (0 certified, 30 rejected as noise)" in out


def test_render_failure_falls_back_to_shared_body(wh_null, monkeypatch):
    tr = UnredactedSQLSessionTracker(wh_null, arm="signalguard_live")
    plain = UnredactedSQLSessionTracker(wh_null, arm="prompt_statistician")
    monkeypatch.setattr(tr, "_render_arm_output", lambda *a, **k: (_ for _ in ()).throw(ValueError("x")))
    sql = "SELECT grade, COUNT(*) n, AVG(default_flag) dr FROM train_mart GROUP BY grade"
    assert tr.execute_query(sql, 1) == plain.execute_query(sql, 1)
    assert tr.m_parse_fallbacks == 1


class _Resp:
    def __init__(self, payload):
        self._b = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_post_json_401_is_fatal_and_not_retried(monkeypatch):
    import urllib.error
    calls = {"n": 0}

    def fake_urlopen(req, timeout=None):
        calls["n"] += 1
        raise urllib.error.HTTPError(req.full_url, 401, "unauthorized", {}, None)

    monkeypatch.setattr(D.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(D.FatalLLMConfigError):
        D._post_json_with_retry("https://x/y?key=secret", {}, {}, retry_codes=(500,), backoff_s=0.0)
    assert calls["n"] == 1


def test_gemini_partless_max_tokens_reply_is_not_retried(monkeypatch, wh_null):
    calls = {"n": 0}

    def fake_urlopen(req, timeout=None):
        calls["n"] += 1
        return _Resp({"candidates": [{"finishReason": "MAX_TOKENS", "content": {"role": "model"}}],
                      "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 4096}})

    monkeypatch.setattr(D.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    r = DeepExplorationAgentRunner(wh_null, arm="prompt_statistician", model_name="gemini-3.5-flash-lite", max_turns=1)
    text, usage = r._call_llm([{"role": "user", "content": "hi"}], 1)
    assert calls["n"] == 1  # billed reply parsed once, never re-sent
    assert text == "" and usage["stop_reason"] == "max_tokens" and usage["cost_usd"] > 0


def test_fatal_config_error_aborts_run(wh_null, tmp_path):
    def factory(warehouse, arm, model_name, max_turns):
        class R:
            def run_session(self, dry_run=False):
                raise D.FatalLLMConfigError("HTTP 401")
        return R()

    with pytest.raises(D.FatalLLMConfigError):
        run_benchmark_suite(**_suite_kwargs(wh_null, tmp_path, factory, ["unassisted_analyst"], 10.0))
    assert not (tmp_path / "deep_exploration_session_failures.jsonl").exists()


def test_evaluation_failure_is_logged_for_exclusion_report(wh_null, tmp_path, monkeypatch):
    import scripts.run_deep_exploration_benchmark as RB

    def factory(warehouse, arm, model_name, max_turns):
        class R:
            def run_session(self, dry_run=False):
                return _ok_result(warehouse, arm, model_name, 0.1)
        return R()

    monkeypatch.setattr(RB, "evaluate_deep_session_on_holdout", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bug")))
    run_benchmark_suite(**_suite_kwargs(wh_null, tmp_path, factory, ["unassisted_analyst"], 10.0))
    rec = json.loads((tmp_path / "deep_exploration_session_failures.jsonl").read_text(encoding="utf-8").strip())
    assert rec["error_type"] == "EvaluationError_RuntimeError" and rec["partial_cost_usd"] == 0.0


def test_analysis_reports_cost_guard_by_arm():
    rows = []
    for a in A.ARMS:
        r = _row("m1", A.NULL_TASK, 43, a)
        r["cost_guard_triggered"] = a == "signalguard_live"
        rows.append(r)
    res = A.run_analysis(pd.DataFrame(rows))
    g = {(x["task"], x["arm"]): x for x in res["cost_guard_by_arm"]}
    assert g[(A.NULL_TASK, "signalguard_live")]["guard_triggered"] == 1
    assert g[(A.NULL_TASK, "unassisted_analyst")]["guard_triggered"] == 0
    assert "spend guard" in A.format_markdown(res)


def test_null_session_without_n_reported_is_not_counted_as_clean():
    rows = [_row("m1", A.NULL_TASK, 43, a) for a in A.ARMS]
    rows[0]["n_reported"] = np.nan
    with pytest.raises(ValueError, match="n_reported"):
        A.run_analysis(pd.DataFrame(rows))


def test_stage1_rows_go_through_the_same_exclusions():
    main = [_row("m1", A.NULL_TASK, 43, a) for a in A.ARMS]
    # seed-42 rows: m1 has a dirty signalguard session (its cell is incomplete, so dropped); m2 is a clean cell
    stage1 = [_row("m1", A.NULL_TASK, 42, a, dirty=(a == "signalguard_live")) for a in A.ARMS]
    stage1 += [_row("m2", A.NULL_TASK, 42, a) for a in A.ARMS]
    stage1[-3]["n_reported"] = 1  # m2 unassisted reports a finding
    res = A.run_analysis(pd.DataFrame(main), stage1_df=pd.DataFrame(stage1))
    # pooled unassisted: 1 of 2 (m1 at seed 43 has none; m2 at seed 42 has one), not 1 of 3 with the dirty cell
    assert res["S4_pooled_with_seed42"]["H1a"]["unassisted_k_n"] == [1, 2]

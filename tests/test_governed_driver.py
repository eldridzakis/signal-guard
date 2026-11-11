"""Unit and integration tests for driver-level code-interpreter governance.

Tests:
1. Read-only SQL enforcement (blocking DROP, DELETE, INSERT, UPDATE, ALTER, PRAGMA).
2. 50-iteration SQLite for-loop M_raw and M_eff tracking with correlation discounting.
3. Early-turn winner invalidation by retrospective session gate.
4. GovernedDataFrameSandbox binary and continuous slice evaluation.
5. Small-cell rejection enforcement (n_slice < 40).
6. Multi-threaded concurrent execution safety with ThreadPoolExecutor.
"""

from concurrent.futures import ThreadPoolExecutor
import sqlite3
import numpy as np
import pandas as pd
import pytest

from signalguard.governed_driver import GovernedSQLConnection, GovernedDataFrameSandbox
from signalguard.mcp_server import NoiseGateSessionLedger


def test_read_only_sql_blocking():
    """Mutating statements (DROP, DELETE, INSERT, UPDATE, ALTER, PRAGMA) must be blocked."""
    df = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "cat": ["A", "A", "B", "B"],
        "y": [0, 1, 0, 1],
    })
    gov = GovernedSQLConnection(tables={"mart": df}, target_col="y", block_writes=True)

    mutating_statements = [
        "DROP TABLE mart;",
        "DELETE FROM mart WHERE id = 1;",
        "INSERT INTO mart (id, cat, y) VALUES (5, 'C', 1);",
        "UPDATE mart SET y = 1 WHERE id = 1;",
        "ALTER TABLE mart ADD COLUMN z INT;",
        "PRAGMA table_info(mart);",
        "TRUNCATE TABLE mart;",
    ]

    for stmt in mutating_statements:
        with pytest.raises(PermissionError):
            gov.query_df(stmt)

    # Safe SELECT query executes cleanly
    res = gov.query_df("SELECT cat, COUNT(*) as n_k, SUM(y) as sum_y FROM mart GROUP BY cat")
    assert len(res) == 2
    assert "cat" in res.columns
    last_audit = gov.audit_last_query()
    assert last_audit is not None
    assert last_audit["turn"] == 1
    assert "observed_rig" in last_audit


def test_50_iteration_loop_m_eff_tracking():
    """50-iteration loop over correlated dimensions must accumulate M_raw == 50 and M_eff < M_raw."""
    rng = np.random.default_rng(42)
    n = 2000

    # Create correlated feature blocks
    base_signal = rng.standard_normal(n)
    col_a = (base_signal + 0.2 * rng.standard_normal(n) > 0).astype(int)
    col_b = (base_signal + 0.2 * rng.standard_normal(n) > 0).astype(int)
    col_c = (base_signal + 0.2 * rng.standard_normal(n) > 0).astype(int)
    col_d = (base_signal + 0.2 * rng.standard_normal(n) > 0).astype(int)
    y = rng.choice([0, 1], size=n, p=[0.8, 0.2])

    df = pd.DataFrame({
        "col_a": col_a,
        "col_b": col_b,
        "col_c": col_c,
        "col_d": col_d,
        "y": y,
    })

    ledger = NoiseGateSessionLedger()
    gov = GovernedSQLConnection(
        tables={"features": df},
        target_col="y",
        dimensions=["col_a", "col_b", "col_c", "col_d"],
        ledger=ledger,
        session_id="test_50_loop",
    )

    columns = ["col_a", "col_b", "col_c", "col_d"]
    # Run 50 queries cycling through correlated columns with various WHERE strata
    for i in range(50):
        col = columns[i % len(columns)]
        stratum_col = columns[(i + 1) % len(columns)]
        sql = (
            f"SELECT {col} AS contrast_group, COUNT(*) AS n_k, SUM(y) AS sum_y "
            f"FROM features WHERE {stratum_col} = 1 GROUP BY {col}"
        )
        gov.query_df(sql)

    budget = gov.get_budget_status()
    assert budget["M_raw"] == 50
    assert budget["M_eff"] < 50.0, f"Expected M_eff < 50 due to correlated features, got {budget['M_eff']}"
    assert budget["redundancy_ratio"] < 1.0


def test_early_turn_winner_invalidation_after_subsequent_null_queries():
    """A marginal slice passing gate at m=1 must be invalidated retrospectively after 50 null queries."""
    rng = np.random.default_rng(0)
    n = 3000

    # Build dataset where feature_0 has a weak marginal effect clearing alpha/1 at m=1
    # but well below alpha/51 after 50 more queries
    f0 = rng.choice([0, 1], size=n, p=[0.5, 0.5])
    # Mild lift: P(y=1|f0=1) = 0.218 vs P(y=1|f0=0) = 0.20 -> p ~ 0.03
    y = np.where(f0 == 1, rng.binomial(1, 0.218, size=n), rng.binomial(1, 0.20, size=n))

    df_dict = {"f0": f0, "y": y}
    for idx in range(1, 52):
        df_dict[f"noise_{idx}"] = rng.choice([0, 1], size=n, p=[0.5, 0.5])

    df = pd.DataFrame(df_dict)
    gov = GovernedSQLConnection(
        tables={"mart": df},
        target_col="y",
        alpha=0.05,
        session_id="early_turn_invalidation",
    )

    # Turn 1: Evaluate marginal feature f0
    q1 = "SELECT f0 AS contrast_group, COUNT(*) AS n_k, SUM(y) AS sum_y FROM mart GROUP BY f0"
    df1, audit1 = gov.execute_audited(q1)

    # At m=1, the weak effect clears the single-test threshold
    assert audit1["online_verdict"] == "VERIFIED_SIGNAL", (
        f"Expected VERIFIED_SIGNAL at m=1, got {audit1['online_verdict']} (rig={audit1['observed_rig']:.5f})"
    )

    # Now execute 50 subsequent null queries
    for idx in range(1, 51):
        q_null = f"SELECT noise_{idx} AS contrast_group, COUNT(*) AS n_k, SUM(y) AS sum_y FROM mart GROUP BY noise_{idx}"
        gov.query_df(q_null)

    status = gov.get_budget_status()
    assert status["M_raw"] == 51

    # Retrospective verification must invalidate the turn 1 winner!
    verified_retrospective = gov.get_verified_discoveries(retrospective_session_consistent=True)
    turn1_entry = next(e for e in gov.audit_log if e["turn"] == 1)

    assert turn1_entry["online_verdict"] == "VERIFIED_SIGNAL"
    assert turn1_entry["session_final_verdict"] in ("REJECT_SPURIOUS_NOISE", "BORDERLINE_WARNING")
    assert turn1_entry not in verified_retrospective

    # Online-only access still reflects online verdict
    verified_online = gov.get_verified_discoveries(retrospective_session_consistent=False)
    assert turn1_entry in verified_online


def test_final_binary_gate_uses_the_contrast_target_distribution():
    df = pd.DataFrame({
        "g": ["A"] * 500 + ["B"] * 500 + ["outside"] * 1000,
        "active": [1] * 1000 + [0] * 1000,
        "y": [1] * 42 + [0] * 458 + [1] * 58 + [0] * 442 + [1] * 300 + [0] * 700,
    })
    gov = GovernedSQLConnection(tables={"mart": df}, target_col="y")
    _, sql_audit = gov.execute_audited(
        "SELECT g, COUNT(*) AS n, SUM(y) AS sum_y FROM mart WHERE active = 1 GROUP BY g"
    )
    sandbox = GovernedDataFrameSandbox(df=df, target_col="y")
    slice_audit = sandbox.test_slice(df["g"] == "A", slice_name="g = 'A'", stratum_mask=df["active"] == 1)

    for audit, verified in ((sql_audit, gov.get_verified_discoveries), (slice_audit, sandbox.get_verified_discoveries)):
        assert audit["online_verdict"] == "BORDERLINE_WARNING"
        assert verified() == []
        assert audit["session_final_verdict"] == audit["online_verdict"]
        assert audit["tau_sig_final"] == pytest.approx(audit["bonferroni_significance_gate"])


@pytest.mark.parametrize("summary", ["AVG(y) AS mean_y", "SUM(y) AS sum_y"])
def test_continuous_query_without_variance_is_not_evaluated(summary):
    df = pd.DataFrame({
        "g": ["A"] * 100 + ["B"] * 100,
        "y": [90.0, 110.0] * 50 + [90.01, 110.01] * 50,
    })
    gov = GovernedSQLConnection(tables={"mart": df}, target_col="y", target_type="continuous")
    select = "SELECT g, COUNT(*) AS n"
    group_by = " FROM mart GROUP BY g"

    result, audit = gov.execute_audited(f"{select}, {summary}{group_by}")
    assert len(result) == 2
    assert audit["verdict"] == audit["online_verdict"] == audit["session_final_verdict"] == "NOT_EVALUATED"
    assert "standard deviation" in audit["reason"]
    assert gov.get_budget_status()["M_raw"] == 0
    assert gov.get_verified_discoveries() == []

    _, evaluated = gov.execute_audited(f"{select}, AVG(y) AS mean_y, AVG(y * y) AS mean_y2{group_by}")
    assert evaluated["verdict"] == "REJECT_SPURIOUS_NOISE"
    assert gov.get_budget_status()["M_raw"] == 1


def test_governed_dataframe_sandbox_binary_and_continuous():
    """GovernedDataFrameSandbox evaluates binary and continuous contrasts with full telemetry."""
    rng = np.random.default_rng(777)
    n = 2000

    # 1. Binary target test
    x1 = rng.choice(["A", "B", "C"], size=n)
    x2 = rng.choice(["low", "med", "high"], size=n)
    # Strong signal in x1 == 'A'
    p_vec = np.where(x1 == "A", 0.45, 0.15)
    y_bin = rng.binomial(1, p_vec)

    df_bin = pd.DataFrame({"x1": x1, "x2": x2, "y": y_bin})
    sandbox_bin = GovernedDataFrameSandbox(
        df=df_bin, target_col="y", target_type="binary", dimensions=["x1", "x2"], alpha=0.05
    )

    mask_signal = df_bin["x1"] == "A"
    res_bin = sandbox_bin.test_slice(mask_signal, slice_name="x1 == 'A'")

    assert res_bin["online_verdict"] == "VERIFIED_SIGNAL"
    assert res_bin["observed_rig"] > 0.01
    assert res_bin["n_slice"] == int(mask_signal.sum())
    assert res_bin["n_total"] == n
    assert len(sandbox_bin.get_verified_discoveries()) == 1
    assert sandbox_bin.audit_last_query() is not None
    assert sandbox_bin.audit_last_query()["slice_name"] == "x1 == 'A'"

    # 2. Continuous target test
    shift_vec = np.where(x1 == "B", 5.0, 0.0)
    y_cont = rng.standard_normal(n) + shift_vec
    df_cont = pd.DataFrame({"x1": x1, "x2": x2, "score": y_cont})

    sandbox_cont = GovernedDataFrameSandbox(
        df=df_cont, target_col="score", target_type="continuous", dimensions=["x1", "x2"], alpha=0.05
    )

    mask_cont = df_cont["x1"] == "B"
    res_cont = sandbox_cont.test_slice(mask_cont, slice_name="x1 == 'B'")

    assert res_cont["online_verdict"] == "VERIFIED_SIGNAL"
    assert res_cont["observed_rig"] > 0.05
    assert len(sandbox_cont.get_verified_discoveries()) == 1


def test_small_cell_rejection():
    """Slices with cell count < 40 must be rejected with REJECT_SMALL_SAMPLE."""
    rng = np.random.default_rng(999)
    n = 2000

    # Build sparse slice: only 25 positive rows out of 2000
    mask_sparse = np.zeros(n, dtype=bool)
    mask_sparse[:25] = True  # n_slice = 25 < 40

    # Even with 100% target rate in the slice
    y = np.zeros(n, dtype=int)
    y[mask_sparse] = 1

    df = pd.DataFrame({"target": y, "col": rng.choice(["A", "B"], size=n)})
    sandbox = GovernedDataFrameSandbox(
        df=df, target_col="target", target_type="binary", min_cell_count=40
    )

    res = sandbox.test_slice(mask_sparse, slice_name="sparse_trap (n=25)")
    assert res["small_cell"] is True
    assert res["verdict"] == "REJECT_SMALL_SAMPLE"
    assert res["online_verdict"] == "REJECT_SMALL_SAMPLE"
    assert len(sandbox.get_verified_discoveries()) == 0

    # GovernedSQLConnection small cell verification
    df_sql = pd.DataFrame({
        "group_col": ["sparse_grp"] * 20 + ["bulk_grp"] * 1980,
        "y": [1] * 20 + [0] * 1980,
    })
    gov = GovernedSQLConnection(tables={"t": df_sql}, target_col="y", min_cell_count=40)
    sql = "SELECT group_col, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY group_col"
    df_res, audit = gov.execute_audited(sql)

    assert audit["small_cell"] is True
    assert audit["verdict"] == "REJECT_SMALL_SAMPLE"
    assert len(gov.get_verified_discoveries()) == 0


def test_multithreaded_concurrent_execution_safety():
    """Concurrent threads executing queries against GovernedSQLConnection must log exact M_raw count."""
    rng = np.random.default_rng(555)
    n = 1500
    df = pd.DataFrame({
        "cat": rng.choice(["grp1", "grp2", "grp3"], size=n),
        "y": rng.choice([0, 1], size=n),
    })

    gov = GovernedSQLConnection(
        tables={"concurrent_mart": df},
        target_col="y",
        session_id="concurrent_session",
    )

    n_queries = 40
    sql_queries = [
        f"SELECT cat, COUNT(*) as n_k, SUM(y) as sum_y FROM concurrent_mart WHERE cat != 'grp3' GROUP BY cat -- query_{i}"
        for i in range(n_queries)
    ]

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(gov.query_df, sql_queries))

    assert len(results) == n_queries
    budget = gov.get_budget_status()
    assert budget["M_raw"] == n_queries
    assert len(gov.audit_log) == n_queries

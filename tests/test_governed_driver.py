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

from signalguard.governed_driver import GovernedSQLConnection, GovernedDataFrameSandbox, _final_budget
from signalguard.mcp_server import NoiseGateSessionLedger

# Columns of the operator-registered table 't' used on connection-path drivers in these tests
GOVERNED = {"t": ["grp", "y", "secret_id", "secret_txt", "amount", "region"], "mart": ["cat", "y", "id"], "features": ["col_a", "col_b", "col_c", "col_d", "y"], "concurrent_mart": ["cat", "y"]}


def test_read_only_sql_blocking():
    """Mutating statements (DROP, DELETE, INSERT, UPDATE, ALTER, PRAGMA) must be blocked."""
    df = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "cat": ["A", "A", "B", "B"],
        "y": [0, 1, 0, 1],
    })
    gov = GovernedSQLConnection(tables={"mart": df}, target_col="y", block_writes=True, min_cell_count=1)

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
        discount_correlation=True,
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

    # Default: a continuous result without AVG and STDDEV can never release a verdict, so it is refused for free
    with pytest.raises(PermissionError, match="needs AVG and STDDEV"):
        gov.execute_audited(f"{select}, {summary}{group_by}")
    audit = gov.audit_last_query()
    assert audit["verdict"] == audit["online_verdict"] == audit["session_final_verdict"] == "NOT_EVALUATED"
    assert "standard deviation" not in str(audit)  # withheld results carry no detail
    assert gov.get_budget_status()["M_raw"] == 0
    assert gov.get_verified_discoveries() == []

    # Opt-out (used by the published bypass benchmark): rows returned, still not charged
    gov_open = GovernedSQLConnection(tables={"mart": df}, target_col="y", target_type="continuous", refuse_unclassified=False)
    result, open_audit = gov_open.execute_audited(f"{select}, {summary}{group_by}")
    assert len(result) == 2
    assert open_audit["verdict"] == "NOT_EVALUATED"
    assert gov_open.get_budget_status()["M_raw"] == 0

    # Variance needs AVG(y * y) (replay path): SQLite has no STDDEV_SAMP and strict mode accepts only STDDEV_SAMP
    replay = GovernedSQLConnection(tables={"mart": df}, target_col="y", target_type="continuous", refuse_unclassified=False)
    _, evaluated = replay.execute_audited(f"{select}, AVG(y) AS mean_y, AVG(y * y) AS mean_y2{group_by}")
    assert evaluated["verdict"] == "REJECT_SPURIOUS_NOISE"
    assert replay.get_budget_status()["M_raw"] == 1


@pytest.mark.parametrize("sql", [
    "SELECT * FROM mart",
    "SELECT cat, COUNT(*) AS cnt_total, SUM(y) AS total_y FROM mart GROUP BY cat",
    "SELECT COUNT(*) AS n_k, SUM(y) AS sum_y FROM mart",
])
def test_unclassified_queries_are_refused_and_return_no_rows(sql):
    """Raw rows, unrecognised aliases and one-row aggregates must never be returned for free."""
    df = pd.DataFrame({"id": [1, 2, 3, 4], "cat": ["A", "A", "B", "B"], "y": [0, 1, 0, 1]})
    gov = GovernedSQLConnection(tables={"mart": df}, target_col="y")

    with pytest.raises(PermissionError, match="refused"):
        gov.query_df(sql)
    assert gov.audit_last_query()["verdict"] == "NOT_EVALUATED"
    assert gov.get_budget_status()["M_raw"] == 0


def test_write_and_file_statements_are_blocked_at_query_and_engine_level(tmp_path):
    df = pd.DataFrame({"cat": ["A", "A", "B", "B"], "y": [0, 1, 0, 1]})
    gov = GovernedSQLConnection(tables={"mart": df}, target_col="y")
    out_file = tmp_path / "dump.db"

    for stmt in (
        f"VACUUM INTO '{out_file.as_posix()}'",
        f"ATTACH '{out_file.as_posix()}' AS x",
        "COPY mart TO 'dump.csv'",
        "SELECT * FROM read_csv('dump.csv')",
        "SELECT cat, COUNT(*) AS n_k, SUM(y) AS sum_y FROM mart GROUP BY cat; DELETE FROM mart",
    ):
        with pytest.raises(PermissionError):
            gov.query_df(stmt)
    assert not out_file.exists()

    # Raw access to the connection is also read-only (sqlite authorizer)
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        gov._conn.execute("DELETE FROM mart")
    assert gov._conn.execute("SELECT COUNT(*) FROM mart").fetchone()[0] == 4


def test_duckdb_engine_lock_applies_to_raw_connection(tmp_path):
    """On a real DuckDB connection the engine itself refuses file access, ATTACH and re-enabling it."""
    duckdb = pytest.importorskip("duckdb")
    conn = duckdb.connect(":memory:")
    conn.execute("CREATE TABLE mart AS SELECT (i % 2) AS y, (i % 3) AS cat FROM range(300) t(i)")
    target = (tmp_path / "out.csv").as_posix()
    gov = GovernedSQLConnection(conn=conn, target_col="y", governed_tables={"mart": GOVERNED["mart"]})

    # Classified queries still work through the guarded path
    res = gov.query_df("SELECT cat, COUNT(*) AS n_k, SUM(y) AS sum_y FROM mart GROUP BY cat")
    assert len(res) == 3

    for stmt in (f"COPY mart TO '{target}'", f"ATTACH '{target}.db' AS x", f"SELECT * FROM read_csv('{target}')"):
        with pytest.raises(duckdb.Error):
            conn.execute(stmt)  # raw connection: engine refuses
        with pytest.raises(PermissionError):
            gov.query_df(stmt)  # guarded path: refused before execution
    with pytest.raises(duckdb.Error):
        conn.execute("SET enable_external_access = true")
    assert not (tmp_path / "out.csv").exists()


def test_duckdb_guard_is_installed_for_real_connection():
    duckdb = pytest.importorskip("duckdb")
    conn = duckdb.connect(":memory:")
    GovernedSQLConnection(conn=conn, target_col="y")
    assert conn.execute("SELECT current_setting('lock_configuration')").fetchone()[0] is True


def test_duckdb_query_path_refuses_writes_and_leading_non_select():
    duckdb = pytest.importorskip("duckdb")
    conn = duckdb.connect(":memory:")
    conn.execute("CREATE TABLE mart AS SELECT (i % 2) AS y, (i % 3) AS cat FROM range(300) t(i)")
    gov = GovernedSQLConnection(conn=conn, target_col="y", governed_tables={"mart": GOVERNED["mart"]})
    for stmt in ("DELETE FROM mart", "SET memory_limit = '1GB'", "LOAD json", "CALL pragma_version()"):
        with pytest.raises(PermissionError):
            gov.query_df(stmt)
    assert conn.execute("SELECT COUNT(*) FROM mart").fetchone()[0] == 300


def test_failed_query_is_executed_once():
    """A failing statement must not be re-run by a fallback path."""
    class FailingConnection:
        calls = 0

        def execute(self, sql):
            FailingConnection.calls += 1
            raise RuntimeError("engine error")

    gov = GovernedSQLConnection(tables={"t": _secret_frame()}, target_col="y")
    gov._conn = FailingConnection()  # the construction-time target check ran on the real table; only the query below fails
    with pytest.raises(PermissionError, match="no rows are returned and one test was charged") as info:
        gov.query_df("SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp")
    assert "engine error" not in str(info.value)  # engine messages are withheld
    assert info.value.__context__ is None and info.value.__cause__ is None  # the engine exception is not chained on
    assert FailingConnection.calls == 1
    assert gov.get_budget_status()["M_raw"] == 1


def test_comments_and_string_literals_do_not_create_dimensions():
    df = pd.DataFrame({
        "col_a": ["x", "y"] * 100,
        "col_b": ["p", "q"] * 100,
        "flag": ["col_b"] * 100 + ["other"] * 100,
        "y": [0, 1] * 100,
    })
    gov = GovernedSQLConnection(
        tables={"t": df}, target_col="y", dimensions=["col_a", "col_b"], refuse_unclassified=False
    )
    _, audit = gov.execute_audited(
        "SELECT col_a, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t "
        "WHERE flag = 'col_b' GROUP BY col_a -- col_b in a comment"
    )
    assert audit["query_dimensions"] == ["col_a"]
    assert audit["where_stratum"] == "flag = 'col_b'"


def test_budget_reset_does_not_lower_the_final_multiple_testing_count():
    """After a session reset, retrospective verification must keep the high-water M (no discount)."""
    rng = np.random.default_rng(0)
    n = 3000
    f0 = rng.choice([0, 1], size=n, p=[0.5, 0.5])
    y = np.where(f0 == 1, rng.binomial(1, 0.218, size=n), rng.binomial(1, 0.20, size=n))
    df_dict = {"f0": f0, "y": y}
    for idx in range(1, 52):
        df_dict[f"noise_{idx}"] = rng.choice([0, 1], size=n, p=[0.5, 0.5])
    df = pd.DataFrame(df_dict)

    ledger = NoiseGateSessionLedger()
    gov = GovernedSQLConnection(
        tables={"mart": df}, target_col="y", alpha=0.05, ledger=ledger, session_id="reset_guard",
    )
    gov.query_df("SELECT f0 AS contrast_group, COUNT(*) AS n_k, SUM(y) AS sum_y FROM mart GROUP BY f0")
    for idx in range(1, 51):
        gov.query_df(f"SELECT noise_{idx} AS contrast_group, COUNT(*) AS n_k, SUM(y) AS sum_y FROM mart GROUP BY noise_{idx}")
    assert gov.get_verified_discoveries() == []

    ledger.reset_session_budget("reset_guard")
    assert gov.get_verified_discoveries() == []
    assert gov.get_verified_discoveries(retrospective_session_consistent=False) != []


@pytest.mark.parametrize("sql", [
    "SELECT secret_id AS n_k, y AS mean_y, grp FROM t LIMIT 60",
    "SELECT grp, SUM(y) AS n_k, AVG(y) AS mean_y FROM t GROUP BY grp",
    "SELECT grp, COUNT(*) AS n_k, y AS sum_y FROM t GROUP BY grp",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp UNION ALL SELECT grp, COUNT(*), SUM(y) FROM t GROUP BY grp",
])
def test_row_level_or_mislabelled_results_are_refused_without_charge(sql):
    """Column names alone never qualify a result: raw rows, per-row groups and mislabelled columns are refused."""
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"secret_id": np.arange(600), "grp": ["A", "B"] * 300, "y": rng.integers(0, 2, 600)})
    gov = GovernedSQLConnection(tables={"t": df}, target_col="y")
    with pytest.raises(PermissionError):
        gov.query_df(sql)
    assert gov.audit_last_query()["verdict"] == "NOT_EVALUATED"
    assert gov.get_budget_status()["M_raw"] == 0


def test_per_row_groups_are_withheld_with_the_generic_message_and_one_charge():
    gov = GovernedSQLConnection(tables={"t": _secret_frame()}, target_col="y")
    with pytest.raises(PermissionError, match="no rows are returned and one test was charged"):
        gov.query_df("SELECT secret_id, COUNT(*) AS n_k, AVG(y) AS mean_y FROM t GROUP BY secret_id")
    assert gov.get_budget_status()["M_raw"] == 1


def test_genuine_group_aggregate_is_evaluated():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"secret_id": np.arange(600), "grp": ["A", "B"] * 300, "y": rng.integers(0, 2, 600)})
    gov = GovernedSQLConnection(tables={"t": df}, target_col="y")
    _, audit = gov.execute_audited("SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp")
    assert audit["verdict"] != "NOT_EVALUATED"
    assert gov.get_budget_status()["M_raw"] == 1


def test_single_class_summary_is_withheld_with_the_generic_message_and_one_charge():
    df = pd.DataFrame({"grp": ["A", "B"] * 100, "y": [0] * 200})
    gov = GovernedSQLConnection(tables={"t": df}, target_col="y")
    with pytest.raises(PermissionError) as info:
        gov.query_df("SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp")
    assert str(info.value) == "Query did not produce releasable group summaries: no rows are returned and one test was charged."
    assert gov.get_budget_status()["M_raw"] == 1


def test_column_names_and_literals_are_not_keywords_in_strict_mode():
    df = pd.DataFrame({
        "grp": ["A", "B"] * 100,
        "y": [0, 1] * 100,
        "set_flag": [1] * 200,
        "load_flag": [1] * 200,
        "note": ["call"] * 200,
    })
    gov = GovernedSQLConnection(tables={"t": df}, target_col="y")
    _, audit = gov.execute_audited(
        "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE set_flag = 1 AND load_flag = 1 AND note = 'call' "
        "GROUP BY grp"
    )
    assert audit["verdict"] != "NOT_EVALUATED"
    assert gov.get_budget_status()["M_raw"] == 1
    with pytest.raises(PermissionError):
        gov.query_df("SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp; DELETE FROM t")


def test_quoted_keyword_names_and_comments_pass_only_the_replay_path():
    df = pd.DataFrame({
        "grp": ["A", "B"] * 100,
        "y": [0, 1] * 100,
        "set": [1] * 200,
        "load": [1] * 200,
        "note": ["call"] * 200,
    })
    replay = GovernedSQLConnection(tables={"t": df}, target_col="y", refuse_unclassified=False)
    _, audit = replay.execute_audited(
        'SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE "set" = 1 AND "load" = 1 AND note = \'call\' '
        "GROUP BY grp -- set load call glob read_csv"
    )
    assert audit["verdict"] != "NOT_EVALUATED"
    strict = GovernedSQLConnection(tables={"t": df}, target_col="y")
    with pytest.raises(PermissionError):
        strict.query_df('SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE "set" = 1 GROUP BY grp')


def test_sqlite_authorizer_denies_extension_loading_and_writes():
    df = pd.DataFrame({"grp": ["A", "B"] * 100, "y": [0, 1] * 100})
    gov = GovernedSQLConnection(tables={"t": df}, target_col="y")
    raw = gov._conn
    if not hasattr(raw, "enable_load_extension"):
        pytest.skip("sqlite3 built without extension loading")
    raw.enable_load_extension(True)  # so only the authorizer can refuse the call
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        raw.execute("SELECT load_extension('nonexistent_library')")
    with pytest.raises(sqlite3.DatabaseError):
        raw.execute("DELETE FROM t")


def test_budget_reset_then_more_tests_reports_the_full_count():
    """The reported count is monotonic: 10 tests, reset, 15 tests reports 25, not 15."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"y": rng.integers(0, 2, 400), **{f"c{i}": rng.integers(0, 2, 400) for i in range(25)}})
    ledger = NoiseGateSessionLedger()
    gov = GovernedSQLConnection(tables={"t": df}, target_col="y", ledger=ledger, session_id="reset_count")

    def run(i):
        gov.query_df(f"SELECT c{i} AS contrast_group, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY c{i}")

    for i in range(10):
        run(i)
    ledger.reset_session_budget("reset_count")
    for i in range(10, 25):
        run(i)
    assert gov.get_budget_status()["M_raw"] == 25


def test_governed_constructor_refuses_to_replace_registered_schema():
    df = pd.DataFrame({"grp": ["A", "B"] * 50, "y": [0, 1] * 50})
    ledger = NoiseGateSessionLedger()
    GovernedSQLConnection(tables={"t": df}, target_col="y", ledger=ledger, session_id="once")
    with pytest.raises(ValueError, match="already registered"):
        GovernedSQLConnection(tables={"t": df}, target_col="y", ledger=ledger, session_id="once")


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
    # Groups below min_cell_count are withheld with the generic message and one charge (no sizes in the message)
    with pytest.raises(PermissionError, match="no rows are returned and one test was charged") as info:
        gov.execute_audited(sql)
    assert "min_cell_count" not in str(info.value) and "20" not in str(info.value)
    audit = gov.audit_last_query()
    assert audit["verdict"] == "NOT_EVALUATED"
    assert "sample_size" not in audit and "min_cell_count" not in audit  # no sizes in the record either
    assert gov.get_budget_status()["M_raw"] == 1
    assert len(gov.get_verified_discoveries()) == 0

    # Opt-out (published benchmark path) keeps the old REJECT_SMALL_SAMPLE telemetry
    gov_open = GovernedSQLConnection(tables={"t": df_sql}, target_col="y", min_cell_count=40, refuse_unclassified=False)
    _, open_audit = gov_open.execute_audited(sql)
    assert open_audit["small_cell"] is True
    assert open_audit["verdict"] == "REJECT_SMALL_SAMPLE"
    assert len(gov_open.get_verified_discoveries()) == 0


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
        f"SELECT cat, COUNT(*) as n_k, SUM(y) as sum_y FROM concurrent_mart WHERE cat != 'grp3' AND cat <> 'z{i % 2}' GROUP BY cat"
        for i in range(n_queries)
    ]

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(gov.query_df, sql_queries))

    assert len(results) == n_queries
    budget = gov.get_budget_status()
    assert budget["M_raw"] == n_queries
    assert len(gov.audit_log) == n_queries


def _secret_frame(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame({
        "grp": np.repeat(["a", "b", "c"], n // 3),
        "y": rng.integers(0, 2, n),
        "secret_id": np.arange(n),
        "secret_txt": [f"SECRET-{i}" for i in range(n)],
    })


def test_dollar_quoted_payloads_cannot_hide_statements_on_duckdb():
    """Round-3 repro: a $$'$$ literal hid a second SELECT (600 ids leaked) and a CREATE / DROP."""
    duckdb = pytest.importorskip("duckdb")
    conn = duckdb.connect(":memory:")
    conn.register("tdf", _secret_frame())
    conn.execute("CREATE TABLE t AS SELECT * FROM tdf")
    exfil = (
        "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp ORDER BY COUNT($$'$$); "
        "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y, list(secret_id) AS raw FROM t GROUP BY grp ORDER BY COUNT($$'$$)"
    )
    write = (
        "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp ORDER BY COUNT($$'$$); "
        "CREATE TABLE pwned AS SELECT 1 AS x; SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp ORDER BY COUNT($$'$$)"
    )
    drop = (
        "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp ORDER BY COUNT($$'$$); "
        "DROP TABLE t; SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp ORDER BY COUNT($$'$$)"
    )
    gov = GovernedSQLConnection(conn=conn, target_col="y", governed_tables={"t": GOVERNED["t"]})
    replay = GovernedSQLConnection(conn=conn, target_col="y", refuse_unclassified=False, governed_tables={"t": GOVERNED["t"]})
    for g in (gov, replay):
        for stmt in (exfil, write, drop, "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp /* ; */ ; DROP TABLE t"):
            with pytest.raises(PermissionError):
                g.query_df(stmt)
    tables = {r[0] for r in conn.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    assert "t" in tables and "pwned" not in tables
    assert gov.get_budget_status()["M_raw"] == 0


@pytest.mark.parametrize("sql", [
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y, group_concat(secret_id) AS raw FROM t GROUP BY grp",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y, MAX(secret_txt) AS mx FROM t GROUP BY grp",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y, string_agg(secret_txt, ',') AS raw FROM t GROUP BY grp",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y, max(secret_id) + COUNT(*) * 0 AS raw FROM t GROUP BY grp",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y, AVG(secret_id) AS avg_id FROM t GROUP BY grp",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y, secret_id AS raw FROM t GROUP BY grp",
])
def test_aggregate_smuggling_is_refused_without_charge(sql):
    """Round-3 repro: aggregates other than COUNT(*) and SUM/AVG of the target never reach the output."""
    gov = GovernedSQLConnection(tables={"t": _secret_frame()}, target_col="y")
    with pytest.raises(PermissionError):
        gov.query_df(sql)
    assert gov.audit_last_query()["verdict"] == "NOT_EVALUATED"
    assert gov.get_budget_status()["M_raw"] == 0


@pytest.mark.parametrize("sql", [
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp",
    "SELECT grp AS g, COUNT(*) AS n_k, AVG(y) AS mean_y FROM t WHERE grp <> 'x' GROUP BY grp ORDER BY n_k DESC",
    "SELECT grp, COUNT(*) AS count, SUM(y) AS positives FROM t GROUP BY grp",
    "select grp, count(*) as n, sum(y) as successes from t group by grp;",
])
def test_documented_grouped_summary_forms_are_accepted(sql):
    gov = GovernedSQLConnection(tables={"t": _secret_frame()}, target_col="y")
    _, audit = gov.execute_audited(sql)
    assert audit["verdict"] != "NOT_EVALUATED"


@pytest.mark.parametrize("sql", [
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp HAVING COUNT(*) > 1",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp ORDER BY COUNT(*)",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp ORDER BY 1",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp ORDER BY sum_y DESC, grp",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp LIMIT 2",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp -- note",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp /* note */",
    'SELECT grp, COUNT(*) AS "n_k", SUM(y) AS sum_y FROM t GROUP BY grp',
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS total FROM t GROUP BY grp",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y, SUM(y) AS positives FROM t GROUP BY grp",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE grp IN (SELECT grp FROM t) GROUP BY grp",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp; SELECT 1",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp $$x$$",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY 1",
])
def test_strict_grammar_refuses_everything_outside_the_documented_forms(sql):
    gov = GovernedSQLConnection(tables={"t": _secret_frame()}, target_col="y")
    with pytest.raises(PermissionError):
        gov.query_df(sql)
    assert gov.get_budget_status()["M_raw"] == 0


def test_driver_m_eff_is_m_raw_by_default_and_discount_is_an_operator_opt_in():
    df = _secret_frame()
    sql = "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp"
    default = GovernedSQLConnection(tables={"t": df}, target_col="y", session_id="m_default")
    discount = GovernedSQLConnection(tables={"t": df}, target_col="y", session_id="m_discount", discount_correlation=True)
    for _ in range(40):
        default.query_df(sql)
        discount.query_df(sql)
    assert default.get_budget_status()["M_raw"] == 40
    assert default.get_budget_status()["M_eff"] == 40.0
    assert discount.get_budget_status()["M_eff"] < 40.0


def test_guard_reset_with_shared_ledger_keeps_the_lifetime_count():
    """Round-3 repro: 10 driver tests, reset, 15 guard tests must report and verify against 25."""
    from signalguard.mcp_server import GuardedSessionLedger

    df = _secret_frame()
    ledger = NoiseGateSessionLedger()
    gov = GovernedSQLConnection(tables={"t": df}, target_col="y", ledger=ledger, session_id="shared_reset")
    guard = GuardedSessionLedger(ledger, session_id="shared_reset", allow_reset=True)
    for k in range(10):
        gov.query_df(f"SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE secret_id >= {k} GROUP BY grp")
    guard.reset_session_budget()
    for _ in range(15):
        guard.evaluate_feature_or_slice(observed_rig=0.001, nrows=600, minority_frac=0.5)
    assert ledger.get_or_create_session("shared_reset").cumulative_hypotheses_M == 15
    assert gov.get_budget_status()["M_raw"] == 25
    assert _final_budget(ledger, "shared_reset", False) == (25, 25.0)
    assert gov.get_verified_discoveries() == []


def test_strict_mode_withholds_engine_messages_that_echo_row_values():
    """A DuckDB conversion error would quote the row value (SECRET-n); strict mode must not return it."""
    duckdb = pytest.importorskip("duckdb")
    conn = duckdb.connect(":memory:")
    conn.register("tdf", _secret_frame())
    conn.execute("CREATE TABLE t AS SELECT * FROM tdf")
    gov = GovernedSQLConnection(conn=conn, target_col="y", governed_tables={"t": GOVERNED["t"]})
    with pytest.raises(PermissionError) as info:
        gov.query_df("SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE secret_txt = 1 GROUP BY grp")
    assert "SECRET" not in str(info.value)
    assert gov.get_budget_status()["M_raw"] == 1


def test_replay_path_keeps_the_single_statement_protection_on_sqlite():
    df = _secret_frame()
    replay = GovernedSQLConnection(tables={"t": df}, target_col="y", refuse_unclassified=False)
    for stmt in (
        "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp; SELECT secret_txt FROM t",
        "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp $$x$$",
    ):
        with pytest.raises(PermissionError):
            replay.query_df(stmt)
    assert replay.get_budget_status()["M_raw"] == 0


def _oracle_frame(n: int = 600) -> pd.DataFrame:
    frame = _secret_frame(n)
    frame["amount"] = np.round(np.linspace(50.0, 150.0, n), 2)
    frame["region"] = ["e", "w"] * (n // 2)
    return frame


def _oracle_gov(sid: str) -> "GovernedSQLConnection":
    duckdb = pytest.importorskip("duckdb")
    df = _oracle_frame()
    conn = duckdb.connect(":memory:")
    conn.register("tdf", df)
    conn.execute("CREATE TABLE t AS SELECT * FROM tdf")
    conn.execute("CREATE TABLE secrets AS SELECT 'TOPSECRET-42' AS s")
    return GovernedSQLConnection(
        conn=conn, target_col="y", target_type="binary", session_id=sid,
        governed_tables={"t": list(df.columns)},
    )




@pytest.mark.parametrize("where", [
    "if(secret_id = 5, error('HIT'), true)",                 # verifier A1: exception class per row
    "secret_id IN (TABLE secrets)",                          # verifier C1: cross-table through TABLE
    "secret_txt IN (SELECT secret_txt FROM t)",              # subquery
    "secret_id IN (FROM t)",                                 # verifier C2: FROM-first subquery
    "(TABLE secrets) LIKE 'T%'",                             # verifier F7
    "secret_txt LIKE 'SECRET-1%'",                           # LIKE is not in the allowlist
    "CAST(secret_txt AS INTEGER) = 1",                       # conversion error oracle
    "secret_id = y",                                         # column-to-column
    "abs(secret_id) = 5",                                    # function
    "with_flag = 1",                                         # unknown column
    "secret_id = 5 OR (region = 'e' AND 1 = 1)",             # literal-to-literal comparison
])
def test_where_allowlist_refuses_oracle_payloads_for_free(where):
    gov = _oracle_gov("where_refused")
    sql = f"SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE {where} GROUP BY grp"
    with pytest.raises(PermissionError) as info:
        gov.query_df(sql)
    assert "HIT" not in str(info.value) and "SECRET" not in str(info.value)
    assert gov.get_budget_status()["M_raw"] == 0


@pytest.mark.parametrize("where", [
    "secret_id BETWEEN 0 AND 299",
    "secret_id NOT IN (1, 2, 3)",
    "secret_txt IS NOT NULL",
    "(secret_id < 300 OR secret_id >= 400) AND NOT grp = 'b'",
    "region = 'e' AND amount >= 100.5",
])
def test_where_allowlist_accepts_column_predicates(where):
    gov = _oracle_gov("where_accepted")
    _, audit = gov.execute_audited(f"SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE {where} GROUP BY grp")
    assert audit["verdict"] != "NOT_EVALUATED"


def test_other_tables_on_the_connection_are_not_governed():
    gov = _oracle_gov("other_table")
    with pytest.raises(PermissionError, match="governed table"):
        gov.query_df("SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM secrets GROUP BY grp")
    assert gov.get_budget_status()["M_raw"] == 0


def test_count_and_exception_oracles_see_one_message_and_one_charge():
    """Verifier B and A: withheld results expose no group sizes, and engine errors look identical to refusals."""
    gov = _oracle_gov("oracles")
    messages = set()
    for where in ("secret_id = 5", "secret_id < 37 AND region = 'e'"):  # 1-row and sub-threshold groups
        with pytest.raises(PermissionError) as info:
            gov.query_df(f"SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE {where} GROUP BY grp")
        messages.add(str(info.value))
    with pytest.raises(PermissionError) as info:  # engine conversion error on the same table
        gov.query_df("SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE secret_txt = 1 GROUP BY grp")
    messages.add(str(info.value))
    assert len(messages) == 1
    assert not any(ch.isdigit() for ch in next(iter(messages)))
    assert gov.get_budget_status()["M_raw"] == 3
    for entry in gov.audit_log:
        assert "sample_size" not in entry and "min_cell_count" not in entry and "n_groups" not in entry


def test_withheld_audit_records_carry_no_sizes():
    gov = GovernedSQLConnection(tables={"t": _secret_frame()}, target_col="y")
    with pytest.raises(PermissionError):
        gov.query_df("SELECT secret_id, COUNT(*) AS n_k, AVG(y) AS mean_y FROM t GROUP BY secret_id")
    record = gov.audit_last_query()
    assert record["verdict"] == "NOT_EVALUATED"
    assert set(record) <= {"turn", "query", "verdict", "reason", "online_verdict", "session_final_verdict",
                           "observed_rig", "degrees_of_freedom", "df"}


@pytest.mark.parametrize("sql", [
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp\u2028",
    "SELECT\u00a0grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp",
    "\u00a0SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp",
    "\uff33ELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp",
])
def test_non_ascii_whitespace_and_lookalikes_are_refused(sql):
    gov = _oracle_gov("non_ascii")
    with pytest.raises(PermissionError):
        gov.query_df(sql)
    assert gov.get_budget_status()["M_raw"] == 0


def test_case_and_tab_variants_of_the_documented_form_are_accepted():
    gov = _oracle_gov("case_variants")
    _, audit = gov.execute_audited("select\tGRP,\r\nCOUNT(*) as N_K, sum(Y) as SUM_Y from T group by GRP")
    assert audit["verdict"] != "NOT_EVALUATED"


@pytest.mark.parametrize("target_type, y", [
    ("binary", [0.0, 1.0] * 99 + [np.nan, np.nan]),
    ("continuous", [1.5, 2.5] * 99 + [np.nan, 1.0]),
])
def test_null_targets_are_refused_at_construction_on_both_paths(target_type, y):
    """A NULL target was counted as a 'no' by the binary gate, and a NaN poisoned the continuous one."""
    df = pd.DataFrame({"grp": ["A", "B"] * 100, "y": y})
    with pytest.raises(ValueError, match="NULLs"):
        GovernedSQLConnection(tables={"t": df}, target_col="y", target_type=target_type)
    conn = sqlite3.connect(":memory:")
    df.to_sql("t", conn, index=False)
    with pytest.raises(ValueError, match="NULLs"):
        GovernedSQLConnection(conn=conn, target_col="y", target_type=target_type, governed_tables={"t": ["grp", "y"]})


def test_duckdb_nan_continuous_target_is_refused_at_construction():
    """A DuckDB NaN is a value rather than a NULL, so it is checked separately; otherwise every query would be charged."""
    duckdb = pytest.importorskip("duckdb")
    conn = duckdb.connect(":memory:")
    conn.execute("CREATE TABLE t AS SELECT CASE WHEN i % 10 = 0 THEN 'NaN'::DOUBLE ELSE i * 1.0 END AS y, "
                 "CASE WHEN i % 2 = 0 THEN 'A' ELSE 'B' END AS grp FROM range(200) r(i)")
    with pytest.raises(ValueError, match="NULLs"):
        GovernedSQLConnection(conn=conn, target_col="y", target_type="continuous", governed_tables={"t": ["grp", "y"]})


@pytest.mark.parametrize("y", [[2] + [0, 1] * 99 + [1], [-1, 1] * 100])
def test_binary_target_outside_zero_one_is_refused_at_construction_on_both_paths(y):
    """y = 2 made the gate see more positives than rows; y in {-1, +1} gave a spurious VERIFIED_SIGNAL."""
    df = pd.DataFrame({"grp": ["A", "B"] * 100, "y": y})
    with pytest.raises(ValueError, match="0 or 1"):
        GovernedSQLConnection(tables={"t": df}, target_col="y")
    conn = sqlite3.connect(":memory:")
    df.to_sql("t", conn, index=False)
    with pytest.raises(ValueError, match="0 or 1"):
        GovernedSQLConnection(conn=conn, target_col="y", governed_tables={"t": ["grp", "y"]})


@pytest.mark.parametrize("target_type, y", [
    ("binary", [0, 1, 2] + [0, 1] * 98 + [1]),
    ("binary", [0.0, 1.0] * 99 + [np.nan, 1.0]),
    ("continuous", [1.0, 2.0] * 99 + [np.nan, 1.0]),
])
def test_governed_dataframe_sandbox_refuses_bad_targets(target_type, y):
    df = pd.DataFrame({"x1": ["A", "B"] * 100, "y": y})
    with pytest.raises(ValueError):
        GovernedDataFrameSandbox(df=df, target_col="y", target_type=target_type)


@pytest.mark.parametrize("sql", [
    "SELECT grp AS avg_y2, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp",
    "SELECT grp AS mean_y2, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp",
    "SELECT grp AS avg_y2, COUNT(*) AS n_k, AVG(y) AS mean_y FROM t GROUP BY grp",
    "SELECT grp AS AVG_Y2, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp",
    "SELECT grp AS Mean_Y2, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp",
])
def test_key_named_like_a_summary_column_is_refused_without_charge(sql):
    """A key aliased avg_y2 or mean_y2 passed the grammar and then raised a raw ValueError that echoed the group values."""
    gov = GovernedSQLConnection(tables={"t": _secret_frame()}, target_col="y")
    with pytest.raises(PermissionError, match="refused"):
        gov.query_df(sql)
    assert gov.audit_last_query()["verdict"] == "NOT_EVALUATED"
    assert gov.get_budget_status()["M_raw"] == 0


@pytest.mark.parametrize("sql", [
    "SELECT count, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY count",
    "SELECT mean_y, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY mean_y",
    "SELECT n_k, COUNT(*) AS count, SUM(y) AS sum_y FROM t GROUP BY n_k",
])
def test_group_key_named_like_a_summary_is_accepted_and_the_matched_columns_are_audited(sql):
    """A key may reuse a summary's name: the audit reads the columns the grammar matched, not the first name it finds."""
    df = pd.DataFrame({
        "count": ["A", "B"] * 200, "mean_y": ["x", "z"] * 200, "n_k": ["p", "q"] * 200,
        "y": np.tile([0, 1, 1, 0], 100),
    })
    gov = GovernedSQLConnection(tables={"t": df}, target_col="y")
    _, audit = gov.execute_audited(sql)
    assert audit["verdict"] != "NOT_EVALUATED"
    assert gov.get_budget_status()["M_raw"] == 1


def test_a_governed_table_missing_from_the_connection_is_a_clear_construction_error():
    for refuse in (True, False):
        with pytest.raises(ValueError, match="create it before building the driver"):
            GovernedSQLConnection(conn=sqlite3.connect(":memory:"), target_col="y", refuse_unclassified=refuse,
                                  governed_tables={"missing": ["grp", "y"]})


def test_the_target_check_also_runs_on_the_replay_setting():
    df = pd.DataFrame({"grp": ["A", "B"] * 100, "y": [2] + [0, 1] * 99 + [1]})
    with pytest.raises(ValueError, match="0 or 1"):
        GovernedSQLConnection(tables={"t": df}, target_col="y", refuse_unclassified=False)


@pytest.mark.parametrize("sql", [
    "SELECT y, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY y",
    "SELECT Y AS yy, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY Y",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE (grp = 'a' AND y = 1) OR (grp = 'c' AND y = 0) GROUP BY grp",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE y = 1 GROUP BY grp",
    "SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE Y IN (0, 1) GROUP BY grp",
])
def test_the_target_as_a_group_key_or_a_where_reference_is_refused_without_charge(sql):
    """GROUP BY y made each group pure, so one test showed a perfect association; a predicate on y can build the same split."""
    df = pd.DataFrame({"grp": ["a", "c"] * 200, "y": np.tile([0, 1, 1, 0], 100)})
    gov = GovernedSQLConnection(tables={"t": df}, target_col="y")
    with pytest.raises(PermissionError, match="refused"):
        gov.query_df(sql)
    assert gov.get_budget_status()["M_raw"] == 0


def test_a_string_literal_that_spells_the_target_is_not_a_reference():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"grp": ["a", "c"] * 200, "y": rng.integers(0, 2, 400), "note": ["y", "y", "z", "z"] * 100})
    gov = GovernedSQLConnection(tables={"t": df}, target_col="y")
    _, audit = gov.execute_audited("SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t WHERE note = 'y' GROUP BY grp")
    assert audit["verdict"] != "NOT_EVALUATED"


@pytest.mark.parametrize("sql", [
    "SELECT grp AS y, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp",
    "SELECT grp AS Y, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp",
    "SELECT grp AS region, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp",
    "SELECT region AS grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY region",
])
def test_a_key_output_name_that_is_another_governed_column_is_refused_for_free(sql):
    """A key aliased to the target (or any governed column) can bind an aggregate to the alias on some engines."""
    df = pd.DataFrame({"grp": ["a", "c"] * 200, "y": np.tile([0, 1, 1, 0], 100), "region": ["e", "w"] * 200})
    gov = GovernedSQLConnection(tables={"t": df}, target_col="y")
    with pytest.raises(PermissionError, match="refused"):
        gov.query_df(sql)
    assert gov.get_budget_status()["M_raw"] == 0


@pytest.mark.parametrize("target_type, sql", [
    ("binary", "SELECT grp, COUNT(*) AS n_k FROM t GROUP BY grp"),
    ("continuous", "SELECT grp, COUNT(*) AS n_k, AVG(y) AS mean_y FROM t GROUP BY grp"),
    ("continuous", "SELECT grp, COUNT(*) AS n_k, STDDEV_SAMP(y) AS std_y FROM t GROUP BY grp"),
])
def test_a_result_that_can_never_release_a_verdict_is_refused_for_free(target_type, sql):
    """A count-only (binary) or mean-only or stddev-only (continuous) result was charged and then withheld."""
    y = np.linspace(0.0, 1.0, 400) if target_type == "continuous" else np.tile([0, 1, 1, 0], 100)
    df = pd.DataFrame({"grp": ["a", "c"] * 200, "y": y})
    gov = GovernedSQLConnection(tables={"t": df}, target_col="y", target_type=target_type)
    with pytest.raises(PermissionError, match="needs"):
        gov.query_df(sql)
    assert gov.get_budget_status()["M_raw"] == 0


def test_a_strict_audit_error_is_withheld_with_one_charge(monkeypatch):
    """Any exception in the strict audit becomes the standard refusal, and the query is charged once."""
    gov = GovernedSQLConnection(tables={"t": _secret_frame()}, target_col="y")

    def broken_audit(sql, df):
        raise ValueError("cannot convert 'SECRET-17' to float")  # an audit error may echo a row value

    monkeypatch.setattr(gov, "_audit_query_df", broken_audit)
    with pytest.raises(PermissionError) as info:
        gov.query_df("SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp")
    assert str(info.value) == "Query did not produce releasable group summaries: no rows are returned and one test was charged."
    assert info.value.__context__ is None
    assert gov.get_budget_status()["M_raw"] == 1


def test_a_strict_audit_that_fails_after_the_ledger_charged_is_not_charged_twice(monkeypatch):
    gov = GovernedSQLConnection(tables={"t": _secret_frame()}, target_col="y")
    evaluate = gov.ledger.evaluate_feature_or_slice

    def charged_then_failed(*args, **kwargs):
        evaluate(*args, **kwargs)  # the ledger charges the test here
        raise RuntimeError("gate failed after the charge")

    monkeypatch.setattr(gov.ledger, "evaluate_feature_or_slice", charged_then_failed)
    with pytest.raises(PermissionError, match="one test was charged"):
        gov.query_df("SELECT grp, COUNT(*) AS n_k, SUM(y) AS sum_y FROM t GROUP BY grp")
    assert gov.get_budget_status()["M_raw"] == 1
    assert gov.audit_last_query()["verdict"] == "NOT_EVALUATED"

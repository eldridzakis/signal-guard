"""Tests for SignalGuard MCP server CLI entry point and schema preloading."""

import json
import sqlite3
import numpy as np
import pandas as pd
import pytest

from signalguard.mcp_server import GLOBAL_LEDGER, HAS_MCP, main


def test_main_check_flag(capsys):
    """Tests that --check prints status JSON and returns 0 without running stdio loop."""
    code = main(["--check"])
    assert code == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert payload["status"] == "ok"
    assert payload["package"] == "signalguard"
    assert payload["version"] == "1.2.0"
    assert payload["has_mcp_sdk"] == bool(HAS_MCP)
    assert isinstance(payload["preloaded_sessions"], list)


def test_main_csv_preload(tmp_path, capsys):
    """Tests that --csv preloads R_schema into GLOBAL_LEDGER excluding target_col."""
    # Create temporary CSV dataset
    df = pd.DataFrame({
        "feature_a": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5] * 4,
        "feature_b": ["cat", "dog", "cat", "dog", "cat", "dog", "cat", "dog", "cat", "dog"] * 4,
        "y": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1] * 4,
    })
    csv_file = tmp_path / "sample_features.csv"
    df.to_csv(csv_file, index=False)

    session_id = "demo_csv_session"
    code = main([
        "--csv", str(csv_file),
        "--target-col", "y",
        "--session-id", session_id,
        "--check",
    ])
    assert code == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert session_id in payload["preloaded_sessions"]

    session = GLOBAL_LEDGER.get_or_create_session(session_id)
    assert session.schema_corr_matrix is not None
    dims = list(session.schema_corr_matrix.columns)
    assert "feature_a" in dims
    assert "feature_b" in dims
    assert "y" not in dims
    assert session.target_name == "y"


def test_main_sqlite_preload(tmp_path, capsys):
    """Tests that --sqlite-db and --table preload R_schema into GLOBAL_LEDGER."""
    db_file = tmp_path / "warehouse.db"
    conn = sqlite3.connect(str(db_file))
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE mart (col_alpha REAL, col_beta TEXT, y INTEGER)")
    rows = [
        (float(i), "high" if i % 2 == 0 else "low", i % 2)
        for i in range(40)
    ]
    cursor.executemany("INSERT INTO mart VALUES (?, ?, ?)", rows)
    conn.commit()
    conn.close()

    session_id = "sql_demo_session"
    code = main([
        "--sqlite-db", str(db_file),
        "--table", "mart",
        "--target-col", "y",
        "--session-id", session_id,
        "--check",
    ])
    assert code == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert session_id in payload["preloaded_sessions"]

    session = GLOBAL_LEDGER.get_or_create_session(session_id)
    assert session.schema_corr_matrix is not None
    dims = list(session.schema_corr_matrix.columns)
    assert "col_alpha" in dims
    assert "col_beta" in dims
    assert "y" not in dims


def test_main_missing_mcp_sdk_returns_error_code(monkeypatch, capsys):
    """Tests that running without --check when HAS_MCP is False writes to stderr and exits 1."""
    import signalguard.mcp_server as mcp_mod
    monkeypatch.setattr(mcp_mod, "HAS_MCP", False)

    code = main([])
    assert code == 1

    captured = capsys.readouterr()
    assert "Error: The 'mcp' package is required to run the MCP server." in captured.err

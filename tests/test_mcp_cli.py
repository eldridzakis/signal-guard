"""Tests for the SignalGuard MCP server CLI entry point."""

import json
import os

import pytest

from signalguard.mcp_server import HAS_MCP, main


def test_main_check_flag(capsys):
    """Tests that --check prints status JSON and returns 0 without running stdio loop."""
    code = main(["--check"])
    assert code == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert payload["status"] == "ok"
    assert payload["package"] == "signalguard"
    assert payload["version"] == "2.0.0"
    assert payload["has_mcp_sdk"] == bool(HAS_MCP)


def test_main_missing_mcp_sdk_returns_error_code(monkeypatch, capsys):
    """Tests that running without --check when HAS_MCP is False writes to stderr and exits 1."""
    import signalguard.mcp_server as mcp_mod
    monkeypatch.setattr(mcp_mod, "HAS_MCP", False)

    code = main([])
    assert code == 1

    captured = capsys.readouterr()
    assert "Error: The 'mcp' package is required to run the MCP server." in captured.err


def test_main_check_reports_operator_policy_defaults(capsys):
    """Without flags the agent is bound to alpha 0.05, the default session, no reset and no file audit."""
    assert main(["--check"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["alpha"] == 0.05
    assert payload["session_id"] == "default"
    assert payload["allow_reset"] is False
    assert payload["data_root"] is None


def test_main_check_reports_operator_policy_flags(tmp_path, capsys):
    """Operator-set alpha, session, reset and data root are reported by --check."""
    assert main([
        "--check", "--alpha", "0.01", "--session-id", "run_x", "--allow-reset", "--data-root", str(tmp_path),
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["alpha"] == 0.01
    assert payload["session_id"] == "run_x"
    assert payload["allow_reset"] is True
    assert payload["data_root"] == os.path.realpath(str(tmp_path))


def test_removed_agent_options_are_no_longer_accepted(capsys):
    """The agent discount and schema registration flags, and the R_schema preloads, were removed with the discount."""
    for flag in (["--discount-correlation"], ["--allow-schema-registration"], ["--csv", "x.csv"]):
        with pytest.raises(SystemExit) as exc:
            main(["--check", *flag])
        assert exc.value.code == 2


@pytest.mark.parametrize("alpha", ["0.2", "0", "-0.1"])
def test_main_rejects_alpha_outside_operator_range(alpha, capsys):
    """alpha must satisfy 0 < alpha <= 0.05; anything else is a usage error (exit 2)."""
    with pytest.raises(SystemExit) as exc:
        main(["--check", "--alpha", alpha])
    assert exc.value.code == 2
    assert "alpha must satisfy 0 < alpha <= 0.05" in capsys.readouterr().err

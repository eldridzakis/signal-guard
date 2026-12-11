"""Tests for scripts/replay_equal_safety.py (failed SQL executions are counted, not silently dropped)."""

import scripts.replay_equal_safety as S


def test_raising_sql_executions_are_counted(monkeypatch):
    class FakeTracker:
        def __init__(self, wh, arm):
            self.contrasts, self.mask_matrix = [], None

        def execute_query(self, sql, turn):
            if "bad" in sql:
                raise RuntimeError("SQL error")

    monkeypatch.setattr(S, "UnredactedSQLSessionTracker", FakeTracker)
    monkeypatch.setattr(S.R, "extract_sql", lambda content: content)
    rec = {"transcript": [
        {"role": "assistant", "content": "bad one"},
        {"role": "assistant", "content": "fine"},
        {"role": "user", "content": "bad but not from the assistant"},
        {"role": "assistant", "content": "bad two"},
    ]}
    df, n_failed = S.session_candidates(None, rec, "sid")
    assert df.empty
    assert n_failed == 2

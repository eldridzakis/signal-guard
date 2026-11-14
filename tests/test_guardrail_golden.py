"""Golden parity with committed HEAD: existing guardrail tasks and transcript replays match HEAD.

tests/fixtures/guardrail_golden.json was written by tests/fixtures/make_guardrail_golden.py on a HEAD worktree.
Here the same values are recomputed on the working tree. Warehouses are compared as canonical JSON (exact floats,
NaN as NaN); transcript floats are compared within tolerance (see _assert_same).
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"


def _load_generator():
    spec = importlib.util.spec_from_file_location("make_guardrail_golden", FIXTURES / "make_guardrail_golden.py")
    mod = importlib.util.module_from_spec(spec)
    prev, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # keep tests/fixtures free of __pycache__
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = prev
    return mod


@pytest.fixture(scope="module")
def gen():
    return _load_generator()


@pytest.fixture(scope="module")
def golden():
    return json.loads((FIXTURES / "guardrail_golden.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def current(gen):
    return gen.compute(REPO)


def test_inputs_are_the_committed_bytes(golden, current):
    assert current["inputs"] == golden["inputs"]


@pytest.mark.parametrize("key", ["deep_confounded_null_mart|seed=42", "deep_confounded_null_mart|seed=2001",
                                 "deep_seeded_multisignal_mart|seed=42", "deep_seeded_multisignal_mart|seed=2001"])
def test_warehouse_frames_truth_and_ground_truth_match_head(gen, golden, current, key):
    expected, actual = golden["warehouses"][key], current["warehouses"][key]
    assert set(actual) == set(expected)
    for field in sorted(expected):
        assert gen.dumps(actual[field]) == gen.dumps(expected[field]), f"{key}: field {field!r} differs from HEAD"


def test_transcripts_selected_are_the_same_sessions(golden, current):
    assert [t["session_key"] for t in current["transcripts"]] == [t["session_key"] for t in golden["transcripts"]]


# Transcript floats are not bit-stable across OS/CPU: rig_value moves in the last bits (libm log), and M_eff comes from a
# float32 correlation matrix and eigvalsh, which moves ~1e-5 relative between BLAS/LAPACK builds (float64 shifts it too).
# So floats get 1e-10, except the M_eff chain (q_eff, m_eff_frobenius) at 1e-4. Everything else stays exact.
M_EFF_FIELDS = {"m_eff_frobenius", "q_eff"}


def _assert_same(actual, expected, path, field=None):
    if isinstance(expected, dict):
        assert set(actual) == set(expected), f"{path}: keys differ from HEAD"
        for k in expected:
            _assert_same(actual[k], expected[k], f"{path}.{k}", k)
    elif isinstance(expected, list):
        assert len(actual) == len(expected), f"{path}: {len(actual)} entries vs {len(expected)} at HEAD"
        for i, (a, e) in enumerate(zip(actual, expected)):
            _assert_same(a, e, f"{path}[{i}]", field)
    elif isinstance(expected, float):
        rel = 1e-4 if field in M_EFF_FIELDS else 1e-10
        assert actual == pytest.approx(expected, rel=rel, abs=1e-12, nan_ok=True), f"{path}: {actual!r} vs HEAD {expected!r}"
    else:
        assert actual == expected, f"{path}: {actual!r} vs HEAD {expected!r}"


@pytest.mark.parametrize("idx", range(5))
def test_transcript_replay_and_holdout_evaluation_match_head(golden, current, idx):
    expected, actual = golden["transcripts"][idx], current["transcripts"][idx]
    name = expected["session_key"]
    for field in ("task_name", "seed", "arm", "m_queries"):
        assert actual[field] == expected[field], f"{name}: {field} differs from HEAD"
    _assert_same(actual["contrasts"], expected["contrasts"], f"{name}.contrasts")
    _assert_same(actual["evaluate"], expected["evaluate"], f"{name}.evaluate")


def test_transcript_tolerance_admits_last_bit_noise_and_rejects_real_changes():
    base = {"n_k": 10, "stratified_p_value": 0.5, "q_eff": 0.5, "m_eff_frobenius": 75.0}
    _assert_same({**base, "stratified_p_value": 0.5 * (1 + 1e-12)}, base, "x")  # libm-level noise passes
    _assert_same({**base, "q_eff": 0.5 * (1 + 1e-5), "m_eff_frobenius": 75.0 * (1 + 1e-5)}, base, "x")  # M_eff noise
    for changed in ({"stratified_p_value": 0.5 * (1 + 1e-6)}, {"q_eff": 0.5 * (1 + 1e-3)}, {"n_k": 11}):
        with pytest.raises(AssertionError):
            _assert_same({**base, **changed}, base, "x")

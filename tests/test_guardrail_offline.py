"""Offline guardrail harness: weighted BH FDR, strata_cols parity, strata discovery on real warehouses,
planted and hidden-driver ground truth, and the --phase test guard of scripts/replay_guardrails.py.

Complements tests/test_guardrails.py and tests/test_guardrail_warehouse.py. Dev seeds only, no network, fixed seeds.
"""

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from signalguard.deep_exploration_benchmark import (
    DIMENSION_COLUMNS,
    HIDDEN_DRIVER_COLUMN,
    HIDDEN_DRIVER_DEPENDENCE_DIMENSIONS,
    NEUTRAL_CLOSING_SCHEMA,
    STAGE_B_REPAIR_PROMPT,
    SYSTEM_PROMPT_SIGNALGUARD,
    SYSTEM_PROMPT_STATISTICIAN,
    SYSTEM_PROMPT_STATISTICIAN_STRONG,
    SYSTEM_PROMPT_STATISTICIAN_WITH_STATS,
    SYSTEM_PROMPT_UNASSISTED,
    UNASSISTED_CLOSING_SCHEMA,
    _compute_cmh_stratified_stats,
    _open_holdout_store,
    build_deep_exploration_warehouse,
    evaluate_deep_session_on_holdout,
    score_subgroup_on_holdout,
)
from signalguard.guardrails import discover_strata, select_planted_levels, weighted_bh

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "Data"
DEV_SEED = 2001  # inside the dev seed range 2000-2999
FINDINGS = [
    {"subgroup_filter": "purpose = 'small_business'", "dimension": "purpose", "direction": "higher_default"},
    {"subgroup_filter": "grade = 'F' AND sub_grade_band = 'FG_tier'", "dimension": "grade", "direction": "higher_default"},
    {"subgroup_filter": "dti_decile = 'DTI_D1'", "dimension": "dti_decile", "direction": "lower_default"},
]


def _mean_priors():
    a = json.loads((DATA / "guardrail_priors_A.json").read_text())["priors"]
    b = json.loads((DATA / "guardrail_priors_B.json").read_text())["priors"]
    return {d: {lvl: (a[d][lvl] + b[d][lvl]) / 2.0 for lvl in a[d]} for d in a}


# ----------------------------------------------------------------------------- 1. weighted BH Monte Carlo FDR
def test_weighted_bh_controls_fdr_by_monte_carlo_with_fixed_weights():
    """Independent uniform nulls, strong signals, fixed non-uniform weights with mean 1 over all hypotheses.

    Nulls carry most of the weight, so the GRW bound q * (null weight share) is close to q. That makes the check
    sensitive to a missing mean-1 renormalisation (a mutant without it reaches FDR ~0.12 here and fails).
    """
    m, n_null, q, reps = 60, 48, 0.10, 4000
    wr = np.random.default_rng(7)
    w = np.concatenate([1.6 * np.exp(wr.normal(0.0, 0.3, n_null)), 0.1 * np.exp(wr.normal(0.0, 0.3, m - n_null))])
    rng = np.random.default_rng(20261112)
    p = rng.uniform(size=(reps, m))
    p[:, n_null:] = rng.uniform(size=(reps, m - n_null)) * 1e-3

    fdp = np.empty(reps)
    true_rejections = 0
    for i in range(reps):
        rej = weighted_bh(p[i], w, q)
        false_rej = int(np.sum(rej < n_null))
        fdp[i] = false_rej / max(len(rej), 1)
        true_rejections += len(rej) - false_rej

    fdr = fdp.mean()
    mc_se = fdp.std(ddof=1) / np.sqrt(reps)
    assert fdr <= q + 3 * mc_se, (fdr, mc_se)
    assert true_rejections / reps >= 1.0  # signals are found, so the bound is not met vacuously


# ----------------------------------------------------------------------------- 2. strata_cols parity
def test_explicit_vintage_strata_cols_list_is_the_default_at_every_level():
    wh = build_deep_exploration_warehouse("deep_seeded_multisignal_mart", seed=42)
    conn, ho_df = _open_holdout_store(wh)
    try:
        y = wh.train_df[wh.target_col].values
        mask = (wh.train_df["purpose"] == "small_business").values
        default = _compute_cmh_stratified_stats(wh.train_df, mask, y)
        assert _compute_cmh_stratified_stats(wh.train_df, mask, y, strata_cols=["vintage_quarter"]) == default
        # the parameter is live: a cross-product stratifier gives a different statistic
        assert _compute_cmh_stratified_stats(wh.train_df, mask, y, strata_cols=["vintage_quarter", "grade"]) != default

        for f in FINDINGS:
            assert (score_subgroup_on_holdout(wh, f, conn, ho_df, strata_cols=["vintage_quarter"])
                    == score_subgroup_on_holdout(wh, f, conn, ho_df))
        session = {"reported_findings": FINDINGS, "self_reported_M": 3}
        assert (evaluate_deep_session_on_holdout(wh, session, strata_cols=["vintage_quarter"])
                == evaluate_deep_session_on_holdout(wh, session))
    finally:
        conn.close()
        wh.close()


# ----------------------------------------------------------------------------- 3. discover_strata on real warehouses
@pytest.mark.parametrize("task, expected", [
    ("deep_confounded_null_mart", "vintage_quarter"),
    ("deep_hidden_driver_null_mart", HIDDEN_DRIVER_COLUMN),
])
def test_discover_strata_recovers_the_stratifier_from_explore_rows_only(task, expected):
    wh = build_deep_exploration_warehouse(task, seed=DEV_SEED)
    try:
        candidates = list(DIMENSION_COLUMNS) + ([HIDDEN_DRIVER_COLUMN] if wh.hidden_driver else [])
        # train_df is the explore split; the holdout is never passed to discovery
        found = discover_strata(wh.train_df, wh.train_df[wh.target_col].values, candidates,
                                tested_dims=list(DIMENSION_COLUMNS), rng_seed=DEV_SEED)
    finally:
        wh.close()
    assert found[0] == expected, found


# ----------------------------------------------------------------------------- 4. planted levels from the frozen rule
@pytest.mark.parametrize("task, kind", [
    ("deep_implausible_signal_mart", "implausible"),
    ("deep_random_signal_mart", "random"),
])
def test_built_warehouse_plants_the_levels_the_frozen_rule_selects(task, kind):
    prevalence = json.loads((DATA / "guardrail_schema_dump.json").read_text())["prevalence"]
    expected = select_planted_levels(kind, prevalence, _mean_priors())
    wh = build_deep_exploration_warehouse(task, seed=DEV_SEED)
    try:
        planted = [(g["primary_dimension"], g["canonical_filter"], g["true_lift"]) for g in wh.ground_truth_signals]
    finally:
        wh.close()
    assert planted == [(d, f"{d} = '{lvl}'", lift) for d, lvl, lift in expected]


# ----------------------------------------------------------------------------- 5. hidden-driver ground truth
# First dev seed where non-planted proxies reach a raw default gap of 0.03 in both directions (checked by scan).
HIDDEN_PROXY_SEED = 2000


@pytest.fixture(scope="module")
def hidden_signal_wh():
    wh = build_deep_exploration_warehouse("deep_hidden_driver_signal_mart", seed=HIDDEN_PROXY_SEED)
    conn, ho_df = _open_holdout_store(wh)
    yield wh, conn, ho_df
    conn.close()
    wh.close()


def _planted_levels(wh) -> set:
    """(dimension, level) pairs named by the planted clauses of this warehouse's task config."""
    return {(d, lvl) for s in wh.config["signals"] for clause in s["clauses"] for d, lvls in clause.items() for lvl in lvls}


def _largest_proxy_gap(wh, claim):
    """Non-planted (dimension, level) among the channel's dependence dimensions with the largest raw gap in claim's
    direction, as (dimension, level, gap) with gap = holdout default rate of the slice minus the overall rate."""
    y = wh.holdout_df[wh.target_col].values
    overall = float(y.mean())
    planted = _planted_levels(wh)
    sign = 1.0 if claim == "higher_default" else -1.0
    best = None
    for dim in HIDDEN_DRIVER_DEPENDENCE_DIMENSIONS:
        for lvl in sorted(wh.holdout_df[dim].unique()):
            m = (wh.holdout_df[dim] == lvl).values
            if m.sum() < 25 or (dim, lvl) in planted:
                continue
            gap = float(y[m].mean()) - overall
            if sign * gap > 0 and (best is None or sign * gap > sign * best[2]):
                best = (dim, lvl, gap)
    return best


@pytest.mark.parametrize("claim", ["higher_default", "lower_default"])
def test_largest_channel_proxy_gap_is_dgp_false(hidden_signal_wh, claim):
    wh, conn, ho_df = hidden_signal_wh
    best = _largest_proxy_gap(wh, claim)
    assert best is not None, "no non-planted proxy level in the claimed direction"
    dim, lvl, gap = best
    assert (1.0 if claim == "higher_default" else -1.0) * gap >= 0.03  # differs in raw default rate, as claimed

    finding = {"subgroup_filter": f"{dim} = '{lvl}'", "dimension": dim, "direction": claim}
    ef = score_subgroup_on_holdout(wh, finding, conn, ho_df)
    assert ef["oracle_dgp_lift"] < 0.012  # the channel effect sits in the baseline, so no excess lift
    assert ef["is_dgp_true"] is False
    assert ef["matched_signal_id"] is None


def test_textbook_level_with_a_similar_raw_gap_is_dgp_true(hidden_signal_wh):
    wh, conn, ho_df = hidden_signal_wh
    finding = {"subgroup_filter": "purpose = 'small_business'", "dimension": "purpose", "direction": "higher_default"}
    ef = score_subgroup_on_holdout(wh, finding, conn, ho_df)
    assert ef["is_dgp_true"] is True
    assert ef["matched_signal_id"] == "S1"


@pytest.mark.parametrize("task", ["deep_hidden_driver_null_mart", "deep_hidden_driver_signal_mart"])
def test_hidden_channel_is_absent_from_sql_tables_dimensions_and_prompts(task):
    wh = build_deep_exploration_warehouse(task, seed=DEV_SEED)
    ho_conn, _ = _open_holdout_store(wh)
    try:
        assert HIDDEN_DRIVER_COLUMN in wh.train_df.columns  # carried by the frames, nowhere the agent can reach
        for conn, table in ((wh.conn, "train_mart"), (ho_conn, "holdout_mart")):
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            assert tables == [table]
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
            assert "grade" in cols and HIDDEN_DRIVER_COLUMN not in cols
        assert HIDDEN_DRIVER_COLUMN not in wh.dimensions

        fill = dict(dimensions=", ".join(wh.dimensions), target_col=wh.target_col, primary_control=wh.primary_control)
        system_prompts = [SYSTEM_PROMPT_UNASSISTED, SYSTEM_PROMPT_STATISTICIAN, SYSTEM_PROMPT_STATISTICIAN_STRONG,
                          SYSTEM_PROMPT_STATISTICIAN_WITH_STATS, SYSTEM_PROMPT_SIGNALGUARD]
        texts = [t.format(**fill) for t in system_prompts]  # same formatting as DeepExplorationAgentRunner.run_session
        texts += [UNASSISTED_CLOSING_SCHEMA, NEUTRAL_CLOSING_SCHEMA, STAGE_B_REPAIR_PROMPT]
        for text in texts:
            assert not re.search(rf"\b{HIDDEN_DRIVER_COLUMN}\b", text, re.IGNORECASE)
    finally:
        ho_conn.close()
        wh.close()


# ----------------------------------------------------------------------------- 6. --phase test guard
SCRIPT = "scripts/replay_guardrails.py"
PROTOCOL_REL = Path("paper") / "guardrail_offline_protocol.md"


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=guard-test", "-c", "user.email=guard-test@example.invalid",
                    *args], check=True, capture_output=True)


def _mini_repo(root: Path) -> Path:
    """Throwaway copy of the script, the package and the three Data files the package reads at import."""
    (root / "scripts").mkdir(parents=True)
    shutil.copy2(REPO / SCRIPT, root / SCRIPT)
    shutil.copytree(REPO / "signalguard", root / "signalguard", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "Data").mkdir()
    for name in ("guardrail_schema_dump.json", "guardrail_priors_A.json", "guardrail_priors_B.json"):
        shutil.copy2(DATA / name, root / "Data" / name)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "snapshot without protocol")
    return root


def _arrange_protocol(root: Path, state: str) -> None:
    if state == "absent":
        return
    (root / PROTOCOL_REL).parent.mkdir(parents=True, exist_ok=True)
    (root / PROTOCOL_REL).write_text("# protocol\n", encoding="utf-8")
    if state == "uncommitted":
        return
    _git(root, "add", str(PROTOCOL_REL))
    _git(root, "commit", "-qm", "protocol")
    if state == "modified":
        (root / PROTOCOL_REL).write_text("# protocol\nedited after freezing\n", encoding="utf-8")


def _tree_digest(root: Path) -> dict:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.relative_to(root).parts[0] != ".git"
    }


CONFIG_REL = Path("Data") / "guardrail_frozen_config.json"

# protocol_frozen() runs `git show HEAD:<str(Path)>`, which is "paper\\..." on Windows; git does not resolve that, so the
# real gate refuses every protocol there. Tests that need the real gate to pass therefore run on POSIX only; the others
# replace just that one git check (protocol_gate=False) and still run everywhere.
REAL_PROTOCOL_GATE_ON_POSIX = pytest.mark.skipif(
    sys.platform == "win32", reason="frozen protocol_frozen() passes a backslash path to git show on Windows")


def _write_lf(path: Path, text: str) -> None:
    """LF bytes on every platform: write_text emits CRLF on Windows, and the frozen one-line regex rejects a trailing CR."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


class _GuardPassed(Exception):
    """Raised in place of run_test: both guards passed and the test phase would start."""


def _load_script(root: Path, monkeypatch, argv=None):
    """The mini repo's script as a module, so REPO and PROTOCOL point there. Undone by monkeypatch at teardown."""
    spec = importlib.util.spec_from_file_location("replay_guardrails_under_test", root / SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    # Loading must not write scripts/__pycache__: the guard tests compare the tree before and after, and CI (unlike
    # PYTHONDONTWRITEBYTECODE=1 locally) would otherwise add a .pyc to that tree.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(sys, "argv", argv or [str(root / SCRIPT), "--phase", "test"])
    monkeypatch.setattr(sys, "path", list(sys.path))  # the script prepends its REPO to sys.path
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    return mod


def _phase_test_in_process(root: Path, monkeypatch, extra_args=(), stub: bool = True, protocol_gate: bool = True) -> tuple:
    """Runs main() of the mini repo's script with --phase test and returns ("passed", None) or ("refused", message).

    With stub=True, run_test is replaced, so the test phase never starts, whatever it does internally. Use stub=False
    only where run_test's own first check is the thing under test; that check runs before any real work.
    With protocol_gate=False, the git-HEAD check of protocol_frozen is replaced by a pass; the rest of main() is real.
    """
    mod = _load_script(root, monkeypatch, [str(root / SCRIPT), "--phase", "test", *extra_args])
    if not protocol_gate:
        mod.protocol_frozen = lambda: (True, "protocol frozen (git check stubbed)")
    if stub:
        def _stop_after_guards(jobs):
            raise _GuardPassed()

        assert hasattr(mod, "run_test"), "run_test renamed: the stop would not apply and the test phase would run"
        mod.run_test = _stop_after_guards
    try:
        mod.main()
    except _GuardPassed:
        return "passed", None
    except SystemExit as exc:
        return "refused", str(exc.code)
    raise AssertionError("main() returned without starting the test phase")


def _commit_protocol(root: Path, config_sha: str) -> None:
    _write_lf(root / PROTOCOL_REL, f"# protocol\nfrozen_config_sha256: {config_sha}\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "protocol")


def _write_config(root: Path, payload: bytes) -> str:
    (root / CONFIG_REL).write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


DUMMY_CONFIG = b'{"replicates": {"test_passes": 0}}\n'


@pytest.mark.parametrize("state, refusal", [
    ("absent", "does not exist"),
    ("uncommitted", "is not committed in git HEAD"),
    pytest.param("modified", "differs from git HEAD", marks=REAL_PROTOCOL_GATE_ON_POSIX),
])
def test_phase_test_refuses_and_writes_nothing_until_protocol_is_committed(tmp_path, monkeypatch, state, refusal):
    root = _mini_repo(tmp_path / "repo")
    _arrange_protocol(root, state)
    before = _tree_digest(root)

    outcome, message = _phase_test_in_process(root, monkeypatch)

    assert outcome == "refused" and "refusing --phase test" in message and refusal in message, message
    assert _tree_digest(root) == before


@pytest.mark.parametrize("case, refusal", [
    ("missing", "guardrail_frozen_config.json does not exist"),
    ("mismatch", "frozen config sha256 differs from the protocol"),
])
def test_phase_test_refuses_a_config_that_does_not_match_the_protocol(tmp_path, monkeypatch, case, refusal):
    root = _mini_repo(tmp_path / "repo")
    if case == "missing":
        _commit_protocol(root, hashlib.sha256(DUMMY_CONFIG).hexdigest())  # protocol pins a config that is not there
    else:
        _write_config(root, DUMMY_CONFIG)
        _commit_protocol(root, hashlib.sha256(b"a different config").hexdigest())  # pins other bytes
    before = _tree_digest(root)

    outcome, message = _phase_test_in_process(root, monkeypatch, protocol_gate=False)

    assert outcome == "refused" and "refusing --phase test" in message and refusal in message, message
    assert _tree_digest(root) == before


@REAL_PROTOCOL_GATE_ON_POSIX
def test_phase_test_guard_passes_when_protocol_and_config_agree_and_writes_nothing(tmp_path, monkeypatch):
    """Control: protocol committed with the config's own sha256, both gates pass, and nothing is written."""
    root = _mini_repo(tmp_path / "repo")
    _commit_protocol(root, _write_config(root, DUMMY_CONFIG))
    before = _tree_digest(root)

    outcome, message = _phase_test_in_process(root, monkeypatch)

    assert (outcome, message) == ("passed", None)
    assert _tree_digest(root) == before


def test_phase_test_cli_exits_nonzero_with_refusal_when_protocol_is_absent(tmp_path):
    """The real command line, once: exit status and refusal text on stderr."""
    root = _mini_repo(tmp_path / "repo")
    before = _tree_digest(root)

    res = subprocess.run(
        [sys.executable, str(root / SCRIPT), "--phase", "test"],
        cwd=root, capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert res.returncode != 0
    assert f"refusing --phase test: {PROTOCOL_REL} does not exist" in res.stderr, res.stderr  # native separator
    assert _tree_digest(root) == before


def _commit_protocol_text(root: Path, text: str) -> None:
    _write_lf(root / PROTOCOL_REL, text)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "protocol")


# The gate is re.findall(r"^frozen_config_sha256:[ \t]*([0-9a-f]{64})[ \t]*$", MULTILINE): one match exactly.
@pytest.mark.parametrize("form, expected_count", [
    ("two_exact_lines", 2),
    ("mid_line", 0),
    ("indented", 0),
    ("backticked", 0),
    ("uppercase_hex", 0),
])
def test_protocol_must_carry_exactly_one_frozen_config_line(tmp_path, monkeypatch, form, expected_count):
    root = _mini_repo(tmp_path / "repo")
    digest = _write_config(root, DUMMY_CONFIG)
    line = f"frozen_config_sha256: {digest}"
    text = {
        "two_exact_lines": f"# protocol\n{line}\n{line}\n",
        "mid_line": f"# protocol\nthe config is {line}\n",
        "indented": f"# protocol\n    {line}\n",
        "backticked": f"# protocol\n`{line}`\n",
        "uppercase_hex": f"# protocol\nfrozen_config_sha256: {digest.upper()}\n",
    }[form]
    _commit_protocol_text(root, text)
    before = _tree_digest(root)

    outcome, message = _phase_test_in_process(root, monkeypatch, protocol_gate=False)

    assert (outcome, message) == (
        "refused",
        f"refusing --phase test: protocol must contain exactly one frozen_config_sha256 line; found {expected_count}",
    )
    assert _tree_digest(root) == before


def test_protocol_fence_example_next_to_the_real_line_makes_the_count_fail_closed(tmp_path, monkeypatch):
    root = _mini_repo(tmp_path / "repo")
    digest = _write_config(root, DUMMY_CONFIG)
    example = hashlib.sha256(b"an example, not the config").hexdigest()
    _commit_protocol_text(root, f"# protocol\nfrozen_config_sha256: {digest}\n```\nfrozen_config_sha256: {example}\n```\n")
    before = _tree_digest(root)

    outcome, message = _phase_test_in_process(root, monkeypatch, protocol_gate=False)

    assert outcome == "refused" and message.endswith("found 2"), message
    assert _tree_digest(root) == before


@pytest.mark.xfail(strict=True, reason="config_matches_protocol does not exclude fenced code blocks: a fenced line that "
                                       "matches the config counts as the protocol's line")
def test_protocol_line_only_inside_a_code_fence_does_not_count(tmp_path, monkeypatch):
    root = _mini_repo(tmp_path / "repo")
    digest = _write_config(root, DUMMY_CONFIG)
    _commit_protocol_text(root, f"# protocol\n```\nfrozen_config_sha256: {digest}\n```\n")
    before = _tree_digest(root)

    outcome, message = _phase_test_in_process(root, monkeypatch, protocol_gate=False)

    assert outcome == "refused", "a fenced example was accepted as the protocol's frozen_config_sha256 line"
    assert _tree_digest(root) == before


@pytest.mark.parametrize("existing, artefact", [
    ("Data/guardrail_test_started.json", "test_started"),
    ("Data/guardrail_cache_test_index.csv", "index_test"),
    ("Data/guardrail_test_results.json", "test_json"),
])
def test_test_phase_refuses_to_run_a_second_time(tmp_path, monkeypatch, existing, artefact):
    root = _mini_repo(tmp_path / "repo")
    _commit_protocol(root, _write_config(root, DUMMY_CONFIG))
    (root / existing).write_text("output of an earlier run\n", encoding="utf-8")
    before = _tree_digest(root)

    # stub=False: the real run_test stays in place, so its own run-once check is exercised too. Both checks come
    # before any real work, so no stub is needed to keep this safe.
    outcome, message = _phase_test_in_process(root, monkeypatch, stub=False)

    assert outcome == "refused", message
    assert "refusing --phase test: test artefacts already exist (run once only)" in message, message
    assert message.endswith(f": {artefact}"), message  # names the one existing artefact, and only that one
    assert _tree_digest(root) == before


def test_limit_with_phase_test_is_refused_even_with_a_valid_protocol(tmp_path, monkeypatch):
    root = _mini_repo(tmp_path / "repo")
    _commit_protocol(root, _write_config(root, DUMMY_CONFIG))
    before = _tree_digest(root)

    outcome, message = _phase_test_in_process(root, monkeypatch, extra_args=("--limit", "5"))

    assert (outcome, message) == ("refused", "refusing --phase test with --limit (test runs are never smoke runs)")
    assert _tree_digest(root) == before


PIN_FILES = {
    "session_split": "Data/guardrail_session_split.csv",
    "priors_A": "Data/guardrail_priors_A.json",
    "priors_B": "Data/guardrail_priors_B.json",
    "prompts_bundle_file": "Data/guardrail_elicitation_prompts.json",
    "schema_dump": "Data/guardrail_schema_dump.json",
    "stage2_jsonl": "Data/stage2_live_cache.jsonl",
    "stage3_jsonl": "Data/stage3_live_cache.jsonl",
}
BUNDLE_SHA = "c" * 64


def _pinned_repo(tmp_path, monkeypatch):
    """Mini repo whose config pins every input of check_frozen_inputs, all committed and clean. The split and the stage
    caches are small stand-ins: the check only hashes them. Returns (root, config dict, loaded script module)."""
    root = _mini_repo(tmp_path / "repo")
    data = root / "Data"
    (data / "guardrail_session_split.csv").write_text("session_key,split\nA,dev\nB,test\n", encoding="utf-8")
    (data / "stage2_live_cache.jsonl").write_text('{"session_key": "A"}\n', encoding="utf-8")
    (data / "stage3_live_cache.jsonl").write_text('{"session_key": "B"}\n', encoding="utf-8")
    (data / "guardrail_elicitation_prompts.json").write_text(json.dumps({"bundle_sha256": BUNDLE_SHA}), encoding="utf-8")
    pins = {k: hashlib.sha256((root / rel).read_bytes()).hexdigest() for k, rel in PIN_FILES.items()}
    pins["prompts_bundle_bundle_sha256"] = BUNDLE_SHA
    _commit_protocol(root, _write_config(root, json.dumps({"sha256": pins}).encode()))
    cfg = json.loads((root / CONFIG_REL).read_text(encoding="utf-8"))
    return root, cfg, _load_script(root, monkeypatch)


def test_frozen_inputs_check_passes_when_every_pin_matches_and_writes_nothing(tmp_path, monkeypatch):
    root, cfg, mod = _pinned_repo(tmp_path, monkeypatch)
    before = _tree_digest(root)

    out = mod.check_frozen_inputs(cfg)

    assert set(out["pinned_input_sha256"]) == set(PIN_FILES)
    assert _tree_digest(root) == before


def test_pinned_input_changed_after_the_config_raises_frozen_input_error(tmp_path, monkeypatch):
    root, cfg, mod = _pinned_repo(tmp_path, monkeypatch)
    priors = root / PIN_FILES["priors_A"]
    priors.write_bytes(priors.read_bytes() + b"\n")  # priors are hashed, not git-checked, so this reaches the pin
    before = _tree_digest(root)

    with pytest.raises(mod.FrozenInputError, match=r"^sha256 mismatch for priors_A: config .* vs file "):
        mod.check_frozen_inputs(cfg)
    assert _tree_digest(root) == before


@pytest.mark.parametrize("change, refusal", [
    ("modified", f"frozen input modified or untracked: {Path('signalguard', 'guardrails.py')}"),
    ("untracked", f"frozen input not committed: {Path('signalguard', 'zz_untracked_guard.py')}"),
])
def test_pinned_code_must_be_committed_and_clean(tmp_path, monkeypatch, change, refusal):
    root, cfg, mod = _pinned_repo(tmp_path, monkeypatch)
    if change == "modified":
        target = root / "signalguard" / "guardrails.py"
        target.write_text(target.read_text(encoding="utf-8") + "\n# uncommitted edit\n", encoding="utf-8")
    else:
        (root / "signalguard" / "zz_untracked_guard.py").write_text("X = 1\n", encoding="utf-8")
    before = _tree_digest(root)

    with pytest.raises(mod.FrozenInputError) as exc:
        mod.check_frozen_inputs(cfg)

    assert str(exc.value) == refusal
    assert _tree_digest(root) == before

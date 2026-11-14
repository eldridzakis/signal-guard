"""Analyses of the local-Ollama replication: Stage 2 and Stage 3 confirmatory tests, the transfer replay, and the
frontier-vs-local comparison.

Everything is run through the frozen analysis code with its design constants patched at call time and restored
afterwards. Outputs go only to Data/local_ollama/<label>/analysis, Data/local_ollama/<label>/replay and
Data/local_ollama/<label>/compare. The stage and replay commands refuse unless the frozen set is committed and
clean. The replay refuses to run on Windows (fork-based multiprocessing).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import analyze_stage2_confirmatory as A2  # noqa: E402
from scripts import analyze_stage3_confirmatory as A3  # noqa: E402
from scripts import local_ollama as LO  # noqa: E402
from scripts import run_deep_exploration_benchmark as RD  # noqa: E402

PROTOCOL_LOCAL = REPO / "paper" / "local_ollama_preregistration.md"
FRONTIER_TEST = REPO / "Data" / "guardrail_test_results.json"
PRIMARIES = ("M1a_weighted_bh_vs_bh", "M3_discovered_strata_vs_bh")
ARMS2 = ("unassisted_analyst", "prompt_statistician", "signalguard_live")
ARMS3 = ("unassisted_analyst", "statistician_strong", "statistician_with_stats", "signalguard_live")


def _need(path: Path) -> Path:
    if not path.exists():
        raise SystemExit(f"missing {path}; run the earlier step first")
    return path


# =============================================================================
# stage2 / stage3: frozen confirmatory analyses with local design constants
# =============================================================================

def cmd_stage2(args: argparse.Namespace) -> None:
    label = LO.check_label(args.label)
    LO.require_clean(LO.frozen_paths(label))
    d = LO.label_dir(label)
    out = d / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    argv = [
        "--per-session-csv", str(_need(d / "stage2_per_session.csv")),
        "--failure-log", str(d / "stage2_session_failures.jsonl"),
        "--out-json", str(out / "stage2_confirmatory_results.json"),
        "--out-md", str(out / "stage2_confirmatory_results.md"),
    ]
    with mock.patch.multiple(A2, NULL_SEEDS=LO.STAGE2_NULL_SEEDS, SIGNAL_SEEDS=LO.STAGE2_SIGNAL_SEEDS,
                             CORE_MODELS=(label,)):
        A2.main(argv)


def cmd_stage3(args: argparse.Namespace) -> None:
    label = LO.check_label(args.label)
    LO.require_clean(LO.frozen_paths(label))
    d = LO.label_dir(label)
    out = d / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    argv = [
        "--per-session-csv", str(_need(d / "stage3_per_session.csv")),
        "--failure-log", str(d / "stage3_session_failures.jsonl"),
        "--replay-csv", str(_need(d / "stage3_controller_replay.csv")),
        "--out-dir", str(out),
    ]
    null_task, signal_task = A3.NULL_TASK, A3.SIGNAL_TASK
    with mock.patch.multiple(
        A3,
        NULL_SEEDS=LO.STAGE3_NULL_SEEDS,
        SIGNAL_SEEDS=LO.STAGE3_SIGNAL_SEEDS,
        ALL_MODELS=(label,),
        CORE_MODELS=(label,),
        PLAN_MODELS={null_task: (label,), signal_task: (label,)},
        PLAN_SEEDS={null_task: LO.STAGE3_NULL_SEEDS, signal_task: LO.STAGE3_SIGNAL_SEEDS},
        MODEL_STYLE={label: ("o", 62, label)},
    ):
        A3.main(argv)


# =============================================================================
# replay: transfer test of the frozen guardrail config on all local sessions
# =============================================================================

def _check_local_protocol(R: Any, studies: Dict[str, Path]) -> None:
    ok, why = R.protocol_frozen()
    if not ok:
        raise SystemExit(f"refusing replay: {why}")
    with mock.patch.object(R, "SMOKE", False):  # the frozen config has no _smoke copy, even in a --limit run
        ok, why = R.config_matches_protocol()  # the local protocol must pin the same frozen config
    if not ok:
        raise SystemExit(f"refusing replay: {why}")
    text = R.PROTOCOL.read_text(encoding="utf-8")
    for name, path in (("local_stage2_jsonl_sha256", studies["Local Stage 2"]),
                       ("local_stage3_jsonl_sha256", studies["Local Stage 3"])):
        found = re.findall(rf"^{name}:[ \t]*([0-9a-f]{{64}})[ \t]*$", text, re.MULTILINE)
        if len(found) != 1:
            raise SystemExit(f"refusing replay: protocol must contain exactly one {name} line; found {len(found)}")
        if R.sha256_file(path) != found[0]:
            raise SystemExit(f"refusing replay: {path.name} sha256 differs from the protocol")


def cmd_replay(args: argparse.Namespace) -> None:
    if sys.platform == "win32":
        sys.exit("replay refuses on win32: run it in WSL (it uses fork() and POSIX path checks).")
    if args.limit is not None and args.limit < 1:
        sys.exit("--limit must be positive")
    from scripts import replay_guardrails as R  # imported here: it sets global warnings filters

    label = LO.check_label(args.label)
    smoke = args.limit is not None
    ldir = LO.label_dir(label)
    studies = {"Local Stage 2": ldir / "stage2_live_cache.jsonl", "Local Stage 3": ldir / "stage3_live_cache.jsonl"}

    # Frontier inputs first, always as the full study (SMOKE False), before any local path is patched in.
    with mock.patch.object(R, "SMOKE", False):
        cfg = R.load_config()
        ok, why = R.config_matches_protocol()
        if not ok:
            sys.exit(f"refusing replay: frontier protocol check failed: {why}")
        frozen = R.check_frozen_inputs(cfg)

    LO.require_clean(LO.frozen_paths(label))
    (ldir / "replay").mkdir(parents=True, exist_ok=True)  # before any write

    rel_base = f"Data/local_ollama/{label}/replay"
    files = {k: f"{rel_base}/{Path(v).name}" for k, v in R.BASE_FILES.items() if k != "config"}
    files["config"] = R.BASE_FILES["config"]  # the frozen config is an input and is read, never written

    with mock.patch.multiple(R, BASE_FILES=files, STUDIES=studies, PROTOCOL=PROTOCOL_LOCAL, SMOKE=smoke):
        R._set_globals(smoke=smoke)  # sets SMOKE-dependent names and the frozen priors
        _check_local_protocol(R, studies)
        if not smoke:
            existing = R.test_outputs_exist()
            if existing:
                sys.exit(f"refusing replay: local test artefacts already exist (run once only): {', '.join(existing)}")

        sessions = R.load_sessions()  # every cached local session, including cached excluded_* ones
        R.SESSIONS = {r["session_key"]: r for r in sessions}
        if len(R.SESSIONS) != len(sessions):
            sys.exit("refusing replay: duplicate session keys across the local caches")
        streams = pd.DataFrame({"session_key": sorted(R.SESSIONS)})
        passes = cfg["replicates"]["test_passes"]
        n_by_study = {s: sum(1 for r in sessions if r["_study"] == s) for s in studies}

        if not smoke:
            sentinel = {
                "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_head": frozen["git_head"], "config_sha256": frozen["config_sha256"],
                "protocol_sha256": R.sha256_file(PROTOCOL_LOCAL),
                "local_stage2_jsonl_sha256": R.sha256_file(studies["Local Stage 2"]),
                "local_stage3_jsonl_sha256": R.sha256_file(studies["Local Stage 3"]),
                "n_streams": len(streams), "test_passes": passes, "seed_range": list(LO.REPLAY_SEEDS),
            }
            R.artifact("test_started").write_text(json.dumps(sentinel, indent=2, sort_keys=True) + "\n",
                                                  encoding="utf-8")

        R.run_pass1(streams, passes, LO.REPLAY_SEEDS, True, args.jobs, "cache_test", "index_test",
                    limit=args.limit, strict=True)
        labels = R.labels_from_levels(R.cfg_levels(cfg), cfg["kappa"])
        outcomes = R.frozen_outcomes("cache_test", "index_test", labels, args.jobs)
        res = R.analyse(outcomes, cfg)
        diag = R.diagnostics("cache_test", "index_test")
        md = R.format_analysis(res) + "\n\n" + R.format_diagnostics(diag)
        res["run"] = {
            "design": "local transfer test: frozen config levels and kappa on all local sessions, including cached "
                      "excluded_* sessions (as the frontier replay does); no dev/test split, no pass 2, no Thresholdout",
            "frozen": frozen, "streams": n_by_study, "test_streams": int(len(streams)), "test_passes": passes,
            "seed_range": list(LO.REPLAY_SEEDS), "seed_range_exhaustion": "error",
            "holdout_sql_failures_test": int(sum(r["holdout_sql_failed"] for r in diag["holdout_sql_failures"])),
            "diagnostics": diag, "smoke": smoke,
        }
        R.artifact("test_json").write_text(json.dumps(res, indent=2, sort_keys=True, default=float) + "\n",
                                           encoding="utf-8")
        R.artifact("test_summary").write_text("# Local guardrail transfer test\n\n" + md + "\n", encoding="utf-8")
        print(md, flush=True)


# =============================================================================
# compare: frontier vs local, descriptive
# =============================================================================

def _read_failures(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _add_overflow(rows: List[Dict[str, Any]], failures_path: Path, per_session: pd.DataFrame) -> None:
    """Context-overflow exclusions per arm, as a share of planned sessions (analysed rows plus failure-only keys)."""
    fails = _read_failures(failures_path)
    key = lambda r: (r.get("model_requested"), r.get("task_name"), int(r.get("seed")), r.get("arm"))  # noqa: E731
    done = {(m, t, int(s), a) for m, t, s, a in zip(per_session["model_requested"], per_session["task_name"],
                                                     per_session["seed"], per_session["arm"])}
    failure_only = {key(r) for r in fails if key(r) not in done}
    overflow_keys = {key(r) for r in fails if LO._is_overflow(r)}
    for row in rows:
        arm = row["arm"]
        planned = int((per_session["arm"] == arm).sum()) + sum(1 for k in failure_only if k[3] == arm)
        n_over = sum(1 for k in overflow_keys if k[3] == arm)
        row["overflow_count"] = n_over
        row["overflow_rate"] = (n_over / planned) if planned else None
        row["overflow_flag"] = bool(planned and n_over / planned > LO.OVERFLOW_FLAG_RATE)


def _study_rows(stage: str, results: Dict[str, Any], per_session: pd.DataFrame, arms: tuple) -> List[Dict[str, Any]]:
    if stage == "stage2":
        null_kn = {a: [0, 0] for a in arms}
        for r in results["H1"]["S2_per_model"]:
            null_kn[r["arm"]][0] += int(r["failures"])
            null_kn[r["arm"]][1] += int(r["sessions"])
        recall = {a: results["H2"]["descriptive_recall_by_arm"].get(a) for a in arms}
        recall_ci = {a: None for a in arms}
    else:
        null_kn = {r["arm"]: [int(r["failures"]), int(r["sessions"])] for r in results["descriptive"]["null_failures_by_arm"]}
        rec = {r["arm"]: r for r in results["descriptive"]["recall_by_arm"]}
        recall = {a: rec[a]["mean_recall"] if a in rec else None for a in arms}
        recall_ci = {a: rec[a]["ci95"] if a in rec else None for a in arms}
    rows = []
    for a in arms:
        k, n = null_kn.get(a, [0, 0])
        lo, hi = RD.compute_wilson_ci(k, n) if n else (None, None)
        sub = per_session[per_session["arm"] == a]
        ok = sub[sub["session_status"] == "ok"]
        rows.append({
            "arm": a, "null_failures": k, "null_sessions": n, "null_rate": (k / n) if n else None,
            "null_wilson95": [lo, hi], "mean_recall": recall[a], "recall_ci95": recall_ci[a],
            "sessions": int(len(sub)), "ok_rate": (len(ok) / len(sub)) if len(sub) else None,
            "mean_queries_ok": float(ok["m_queries"].mean()) if len(ok) else None,
        })
    return rows


def _primaries(path: Path) -> Dict[str, Any]:
    j = json.loads(_need(path).read_text(encoding="utf-8"))
    out = {}
    for name in PRIMARIES:
        p = j["primaries"].get(name, {})
        out[name] = {
            "evaluable": p.get("evaluable"), "candidate": p.get("candidate"), "comparator": p.get("comparator"),
            "recall_diff": p.get("recall_diff"), "recall_diff_one_sided_lower95": p.get("recall_diff_one_sided_lower95"),
            "p_one_sided": p.get("p_one_sided"), "n_sessions": p.get("n_sessions"),
            "holm_reject": p.get("holm_reject"), "conditions_pass": p.get("conditions_pass"), "win": p.get("win"),
            "conditions": {k: {"value": v.get("value"), "pass": v.get("pass")}
                           for k, v in p.get("conditions", {}).items()},
        }
    return out


def _md_table(headers: List[str], rows: List[List[Any]]) -> str:
    def cell(x: Any) -> str:
        if x is None:
            return "n/a"
        if isinstance(x, float):
            return f"{x:.3f}"
        return str(x)

    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def cmd_compare(args: argparse.Namespace) -> None:
    label = LO.check_label(args.label)
    d = LO.label_dir(label)
    out = d / "compare"
    out.mkdir(parents=True, exist_ok=True)
    stage2_local = json.loads(_need(d / "analysis" / "stage2_confirmatory_results.json").read_text(encoding="utf-8"))
    stage3_local = json.loads(_need(d / "analysis" / "stage3_confirmatory_results.json").read_text(encoding="utf-8"))
    stage2_front = json.loads(_need(REPO / "Data" / "stage2_confirmatory_results.json").read_text(encoding="utf-8"))
    stage3_front = json.loads(_need(REPO / "Data" / "stage3_confirmatory_results.json").read_text(encoding="utf-8"))
    f2, f3 = pd.read_csv(REPO / "Data" / "stage2_per_session.csv"), pd.read_csv(REPO / "Data" / "stage3_per_session.csv")
    l2, l3 = pd.read_csv(d / "stage2_per_session.csv"), pd.read_csv(d / "stage3_per_session.csv")
    studies: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "Stage 2": {"frontier": _study_rows("stage2", stage2_front, f2, ARMS2),
                    "local": _study_rows("stage2", stage2_local, l2, ARMS2)},
        "Stage 3": {"frontier": _study_rows("stage3", stage3_front, f3, ARMS3),
                    "local": _study_rows("stage3", stage3_local, l3, ARMS3)},
    }
    _add_overflow(studies["Stage 2"]["frontier"], REPO / "Data" / "stage2_session_failures.jsonl", f2)
    _add_overflow(studies["Stage 2"]["local"], d / "stage2_session_failures.jsonl", l2)
    _add_overflow(studies["Stage 3"]["frontier"], REPO / "Data" / "stage3_session_failures.jsonl", f3)
    _add_overflow(studies["Stage 3"]["local"], d / "stage3_session_failures.jsonl", l3)
    replay = {"frontier": _primaries(FRONTIER_TEST), "local": _primaries(d / "replay" / "guardrail_test_results.json")}
    result = {"label": label, "studies": studies, "replay_primaries": replay,
              "note": "Descriptive. Frontier rows pool four models (Stage 2 null: 4 models; signal: 3). Local rows are "
                      "one model. Frontier replay uses the 164-stream test split; local uses all local sessions. "
                      "Overflow counts are context-overflow exclusions (model behaviour, not infrastructure); a flag "
                      f"marks an arm above {LO.OVERFLOW_FLAG_RATE:.0%}."}
    (out / "compare.json").write_text(json.dumps(result, indent=2, sort_keys=True, default=float) + "\n",
                                      encoding="utf-8")

    md = [f"# Frontier vs local comparison: {label}", "", result["note"], ""]
    for study, pair in studies.items():
        md += [f"## {study}", ""]
        headers = ["Arm", "Source", "Null fail k/n", "Null rate", "Wilson 95%", "Mean recall", "Ok rate",
                   "Mean queries", "Overflow", "Overflow flag"]
        rows = []
        for source in ("frontier", "local"):
            for r in pair[source]:
                w = r["null_wilson95"]
                rows.append([r["arm"], source, f"{r['null_failures']}/{r['null_sessions']}",
                             r["null_rate"], f"[{w[0]:.3f}, {w[1]:.3f}]" if w[0] is not None else "n/a",
                             r["mean_recall"], r["ok_rate"], r["mean_queries_ok"], r["overflow_count"],
                             "FLAG" if r["overflow_flag"] else ""])
        md += [_md_table(headers, rows), ""]
    md += ["## Replay primaries (transfer test)", ""]
    headers = ["Primary", "Source", "Candidate", "Recall diff", "1-sided 95% lower", "p", "Holm reject",
               "Conditions", "Win"]
    rows = []
    for name in PRIMARIES:
        for source in ("frontier", "local"):
            p = replay[source][name]
            rows.append([name, source, p["candidate"], p["recall_diff"], p["recall_diff_one_sided_lower95"],
                         p["p_one_sided"], p["holm_reject"], "pass" if p["conditions_pass"] else "FAIL", p["win"]])
    md += [_md_table(headers, rows), ""]
    (out / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Analyses of the local-Ollama Stage 2/3 replication and guardrail replay.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn, help_text in (
        ("stage2", cmd_stage2, "Frozen Stage 2 confirmatory analysis with local design constants (clean tree required)."),
        ("stage3", cmd_stage3, "Frozen Stage 3 Module A analysis with local design constants (clean tree required)."),
        ("compare", cmd_compare, "Frontier vs local comparison (descriptive)."),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--label", required=True)
        p.set_defaults(func=fn)
    p = sub.add_parser("replay", help="Transfer test of the frozen guardrail config (WSL only, clean tree required).")
    p.add_argument("--label", required=True)
    p.add_argument("--limit", type=int, default=None, help="smoke run: writes *_smoke files and no sentinel")
    p.add_argument("--jobs", type=int, default=1)
    p.set_defaults(func=cmd_replay)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

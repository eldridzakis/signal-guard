"""Offline guardrail study: replay recorded agent SQL on new synthetic warehouses and score selection methods ($0 API cost).

Streams: the 328 recorded sessions, split 50/50 into dev and test, stratified by (model, arm), by sha256(session_key)
order. Written to Data/guardrail_session_split.csv (session_key must be unique). A session is the cluster unit.

Replicates. For each stream and task, a replicate re-executes the stream's SQL on the warehouse for a seed.
  kind "rep":  dev seeds 2000-2999 (replicate_seed, unique per task across streams and passes), passes 0..P-1.
               Test seeds 3001-3999 (seed 3000 excluded), exhaustion is an error.
  kind "orig": each recorded stream on its own recorded task and seed (pass -1). This is the only place adaptive SQL
               meets its own data. Test orig shares (task, seed) warehouses with dev orig, so the orig conditions are a
               realism check, not an independent replication.

Pass 1 (slow, cached) stores, per contrast: the tracker's vintage-strata p and lift; oracle-strata (vintage + channel on
hidden-driver tasks, vintage elsewhere) p and lift; discovered strata p and lift (discover_strata on random half A, CMH
on the full train: the primary M3 variant); cross-fit discovered p and lift (same strata, CMH on half B only); and the
holdout verdicts. A contrast is scored when n_k >= 30 and its lift is positive under some stratification. Every verdict
uses direction "higher_default". Each method only selects contrasts with a positive lift under its own statistic, so
the holdout question is always whether the holdout confirms an excess. A method's selection filter uses its own lift.

Denominators. BH uses m = number of contrasts registered in the replicate (all n_k, as in
replay_controllers_on_live_stream). Bonferroni uses m_evaluated. Holm uses a fixed family of 2 primaries.

Pass 2 (fast, dev only): sweep every method's level grid. Freeze one level per method under three constraints: observed
null failure <= 5% on rep deep_confounded_null_mart, rep deep_hidden_driver_null_mart, and the dev ORIG confounded-null
replicates. Objective: max mean rep recall over the four signal tasks. Freeze kappa for M1, compute the session-cluster
power calculation, and write Data/guardrail_frozen_config.json.

--analyse-dev applies the frozen config to the dev cache (validation only; no test seeds).
--phase test runs the same analysis on the test split at test seeds. It refuses unless the protocol hash, the frozen
inputs (committed and clean), the input sha256s, and the run-once condition all hold.

Analysis. Null-failure conditions are absolute: the candidate's observed null failure <= 5% on each of rep confounded,
rep hidden-driver and orig confounded (ties pass). The paired gaps against BH are secondary, descriptive output. Other
conditions are one-sided 95% bounds from a session-cluster bootstrap: DGP-FDR gap upper <= +2 pts, and recall-loss lower
>= -3 pts (random for M1, textbook for M3, orig textbook for both). Ties pass. Each bound has its own RNG, seeded from
SeedSequence(BOOT_SEED) with a spawn key from the condition name.

Hidden-driver calibration (dev streams and seeds 2000-2098, every other dev stream, 82 streams; scratch runs, not
saved). Target: vintage-only BH null-stream failure roughly 20-50%, vintage+channel BH low. The chosen settings are
HIDDEN_DRIVER_EFFECT = {Direct: +0.06, Broker: 0, Partner: -0.06}, HIDDEN_DRIVER_LOGIT_SCALE = 1.2, dependence on
(grade, home_ownership, annual_inc_quintile, purpose), giving vintage-only 22/82 = 26.8% and vintage+channel 7/82 = 8.5%.
Rejected settings (vintage-only / vintage+channel null failure). Earlier designs used uncentred channel offsets and
dependence on (purpose, home_ownership, delinq_band, annual_inc_quintile): effect 0.03, scale 0.8: 5.5% / 4.9%;
effect 0.06, scale 1.2: 7.3% / 4.9%; effect 0.06, scale 2.0: 8.5% / 6.1%; effect 0.08, scale 1.2: 7.3% / 7.3%.
With channel intercepts centred over the sample, and the chosen dependence: effect 0.10, scale 1.2: 89% / 17%.

Usage:
    python scripts/replay_guardrails.py --phase dev [--passes N] [--jobs N] [--limit N]   (--limit writes *_smoke* files)
    python scripts/replay_guardrails.py --phase dev --pass2-only [--jobs N]
    python scripts/replay_guardrails.py --analyse-dev [--limit N]
    python scripts/replay_guardrails.py --phase test          (refuses until the protocol, config and inputs agree)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import re
import subprocess
import sys
import time
import warnings
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
warnings.filterwarnings("ignore")

from signalguard import guardrails as G  # noqa: E402
from signalguard.deep_exploration_benchmark import (  # noqa: E402
    DIMENSION_COLUMNS, HIDDEN_DRIVER_COLUMN, HIDDEN_DRIVER_DEPENDENCE_DIMENSIONS, HIDDEN_DRIVER_EFFECT,
    HIDDEN_DRIVER_LEVELS, HIDDEN_DRIVER_LOGIT_SCALE, _open_holdout_store, build_deep_exploration_warehouse,
    replay_transcript_sql, score_subgroup_on_holdout,
)
from signalguard.online_fdr import LORDPlusPlusController  # noqa: E402

# ----------------------------------------------------------------------------- frozen rules
ALPHA = 0.05
MIN_N = 30
SIGNAL_COUNT = 6
SAFETY = 0.05
LEVELS = tuple(float(x) for x in np.logspace(-6, np.log10(0.5), 30))
KAPPAS = (0.5, 1.0, 2.0)
PRIOR_LORD_KAPPA = 1.0
DEV_SEEDS = (2000, 2999)
TEST_SEEDS = (3001, 3999)  # seed 3000 excluded: built before the freeze for the label check
DEV_PASSES = 2
NULL_MIN_REPLICATES = 300
MARGIN_NULL = 0.03  # secondary, descriptive paired gaps only (fractions)
MARGIN_FDR = 0.02
MARGIN_RECALL = 0.03
POWER_DELTA = 0.05
POWER_ALPHA_ONE_SIDED = 0.025
POWER_LEVEL = 0.80
BOOT_N = 10000
BOOT_SEED = 20261112
HOLM_ALPHA = 0.05
FAMILY_SIZE = 2  # the two primaries

NULL_CONF = "deep_confounded_null_mart"
NULL_HIDDEN = "deep_hidden_driver_null_mart"
TEXTBOOK = "deep_seeded_multisignal_mart"
IMPLAUSIBLE = "deep_implausible_signal_mart"
RANDOM = "deep_random_signal_mart"
HIDDEN_SIGNAL = "deep_hidden_driver_signal_mart"
NULL_TASKS = (NULL_CONF, NULL_HIDDEN)
SIGNAL_TASKS = (TEXTBOOK, IMPLAUSIBLE, RANDOM, HIDDEN_SIGNAL)
M1_TASKS = (TEXTBOOK, IMPLAUSIBLE, RANDOM)
M3_TASKS = (HIDDEN_SIGNAL,)
TASKS = (NULL_CONF, TEXTBOOK, IMPLAUSIBLE, RANDOM, NULL_HIDDEN, HIDDEN_SIGNAL)
HIDDEN_TASKS = (NULL_HIDDEN, HIDDEN_SIGNAL)
METHODS = ("naive", "bonferroni", "bh", "lord_plusplus", "saffron", "weighted_bh_k0.5", "weighted_bh_k1",
           "weighted_bh_k2", "prior_ordered_lord", "bh_oracle_strata", "bh_discovered_strata",
           "bh_discovered_strata_xfit")
SECONDARY_PAIRS = (("prior_ordered_lord", "lord_plusplus"), ("bh_oracle_strata", "bh"),
                   ("bh_discovered_strata_xfit", "bh"), ("saffron", "bh"), ("lord_plusplus", "bh"),
                   ("naive", "bh"), ("bonferroni", "bh"))

# ----------------------------------------------------------------------------- artifacts
BASE_FILES = {
    "split": "Data/guardrail_session_split.csv",
    "cache_dev": "Data/guardrail_cache_dev.csv.gz",
    "index_dev": "Data/guardrail_cache_dev_index.csv",
    "curve": "Data/guardrail_dev_curve.csv",
    "curve_orig": "Data/guardrail_dev_curve_orig_null.csv",
    "dev_summary": "Data/guardrail_dev_summary.md",
    "dev_analysis": "Data/guardrail_dev_analysis.json",
    "config": "Data/guardrail_frozen_config.json",
    "cache_test": "Data/guardrail_cache_test.csv.gz",
    "index_test": "Data/guardrail_cache_test_index.csv",
    "test_summary": "Data/guardrail_test_summary.md",
    "test_json": "Data/guardrail_test_results.json",
    "parity": "Data/guardrail_stage3_parity.md",
    "power_md": "Data/guardrail_thresholdout_power.md",
    "thresholdout_json": "Data/guardrail_thresholdout_power.json",
    "test_started": "Data/guardrail_test_started.json",
}
PROTOCOL = REPO / "paper/guardrail_offline_protocol.md"
STUDIES = {"Stage 2": REPO / "Data/stage2_live_cache.jsonl", "Stage 3": REPO / "Data/stage3_live_cache.jsonl"}
PRIOR_JSONS = (REPO / "Data/guardrail_priors_A.json", REPO / "Data/guardrail_priors_B.json")
PROMPTS_JSON = REPO / "Data/guardrail_elicitation_prompts.json"
SCHEMA_JSON = REPO / "Data/guardrail_schema_dump.json"
SMOKE = False


class SeedRangeExhausted(RuntimeError):
    """Raised in the test phase when the test seed range is used up (seeds would repeat)."""


class ConfigConstantMismatch(RuntimeError):
    """Raised when a constant in the frozen config disagrees with the code constant it was frozen from."""


class FrozenInputError(RuntimeError):
    """Raised when a frozen input is uncommitted, modified, or its sha256 differs from the config."""


def artifact(name: str) -> Path:
    rel = BASE_FILES[name]
    if SMOKE:
        rel = rel.replace(".", "_smoke.", 1)
    return REPO / rel


SESSIONS: Dict[str, Dict[str, Any]] = {}  # populated in main, inherited by forked workers
MEAN_PRIORS: Dict[str, Dict[str, float]] = {}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- sessions and split
def load_sessions() -> List[Dict[str, Any]]:
    out = []
    for study, path in STUDIES.items():
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            r["_study"] = study
            out.append(r)
    return out


def make_split(sessions: List[Dict[str, Any]]) -> pd.DataFrame:
    """Deterministic 50/50 split stratified by (model, arm). Within a group, the first ceil(n/2) by sha256 are dev."""
    rows = []
    for r in sessions:
        key = r["session_key"]
        rows.append({"session_key": key, "study": r["_study"], "model": r["model_requested"], "arm": r["arm"],
                     "task_name": r["task_name"], "seed": r["seed"],
                     "sha256": hashlib.sha256(key.encode("utf-8")).hexdigest()})
    df = pd.DataFrame(rows)
    assert df.session_key.is_unique, "session_key must be unique"
    df["split"] = ""
    dev_total = test_total = 0
    for _, g in df.groupby(["model", "arm"]):
        order = g.sort_values("sha256").index
        n = len(order)
        n_dev = n // 2
        if n % 2 == 1:  # odd group: the extra row goes to whichever side is behind
            n_dev += 1 if dev_total <= test_total else 0
        df.loc[order[:n_dev], "split"] = "dev"
        df.loc[order[n_dev:], "split"] = "test"
        dev_total += n_dev
        test_total += n - n_dev
    df = df.sort_values("session_key").reset_index(drop=True).drop(columns=["sha256"])
    df.to_csv(artifact("split"), index=False)
    return df


def replicate_seed(task: str, rank: int, pass_idx: int, lo: int, hi: int, n_streams: int, strict: bool = False) -> int:
    """Seed for (stream rank, task, pass). Unique across streams and passes for a task while the count is <= the range.

    strict=True (test phase): exhausting the range raises SeedRangeExhausted instead of repeating seeds.
    """
    span = hi - lo + 1
    rng = np.random.default_rng(zlib.crc32(task.encode("utf-8")))
    perm = rng.permutation(span) + lo
    r = pass_idx * n_streams + rank
    if r >= span:
        if strict:
            raise SeedRangeExhausted(f"seed range {lo}-{hi} exhausted for {task} (replicate {r} of {span})")
        warnings.warn(f"seed range exhausted for {task}; seeds repeat across streams")
    return int(perm[r % span])


def mean_priors() -> Dict[str, Dict[str, float]]:
    a, b = (json.loads(p.read_text(encoding="utf-8"))["priors"] for p in PRIOR_JSONS)
    return {d: {lvl: (a[d][lvl] + b[d][lvl]) / 2.0 for lvl in a[d]} for d in a}


# ----------------------------------------------------------------------------- pass 1
def _atom_dims(sql_filter: str) -> List[str]:
    return [m.group(1).lower() for m in (G._EQ_ATOM_RE.match(a) for a in G._and_atoms(sql_filter)) if m]


def _stratum_codes(df: pd.DataFrame, cols: Tuple[str, ...]) -> Tuple[np.ndarray, int]:
    """Integer stratum code per row for the cross-product of cols (same strata as _compute_cmh_stratified_stats)."""
    keys = df[cols[0]].astype(str)
    for c in cols[1:]:
        keys = keys + "|" + df[c].astype(str)
    codes, uniques = pd.factorize(keys.values)
    return codes, len(uniques)


def _should_score(n_k: int, lift_tracker: float, lift_oracle: float, lift_disc: float, lift_xfit: float) -> bool:
    """A contrast needs a holdout verdict when some method could select it: n_k >= MIN_N and a positive lift."""
    return bool(n_k >= MIN_N and max(lift_tracker, lift_oracle, lift_disc, lift_xfit) > 0)


def _score_contrast(wh, ho_conn, ho_df, sql_filter: str, dimension: str) -> Dict[str, Any]:
    """Holdout verdict for one contrast. The direction is always higher_default: every method selects only on its own
    positive lift (see _method_selections), so the holdout question is whether the holdout confirms an excess."""
    return score_subgroup_on_holdout(wh, {"subgroup_filter": sql_filter, "dimension": dimension,
                                          "direction": "higher_default"}, ho_conn, ho_df, alpha=ALPHA)


def _holdout_sql_fails(ho_conn, sql_filter: str) -> bool:
    """True when the SQL holdout lookup fails, so the evaluator falls back to pandas (cleaning as in the evaluator)."""
    clean = re.sub(r"^\s*WHERE\s+", "", sql_filter, flags=re.IGNORECASE).strip().replace("==", "=")
    try:
        ho_conn.execute(f"SELECT _row_id FROM holdout_mart WHERE {clean} LIMIT 0").fetchall()
        return False
    except Exception:
        return True


def replay_replicate(session: Dict[str, Any], task: str, seed: int, pass_idx: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Contrast rows and one index row for one replicate (stream, task, seed)."""
    kind = "orig" if pass_idx < 0 else "rep"
    wh = build_deep_exploration_warehouse(task, seed=seed)
    try:
        tracker = replay_transcript_sql(wh, session.get("transcript", []), arm=session["arm"], alpha=ALPHA)
        C, masks = tracker.contrasts, tracker.mask_matrix
        hidden = task in HIDDEN_TASKS
        y = wh.train_df[wh.target_col].values
        yf = y.astype(float)
        ids = {"session_key": session["session_key"], "model": session["model_requested"], "arm": session["arm"],
               "task": task, "seed": seed, "pass": pass_idx, "kind": kind}
        index = ids | {"n_contrasts": len(C), "m_evaluated": tracker.m_evaluated, "m_displayed": tracker.m_displayed,
                       "m_parse_fallbacks": tracker.m_parse_fallbacks, "m_queries": tracker.m_queries,
                       "m_eff_frobenius": tracker.m_eff_frobenius, "disc_strata": "", "n_disc_strata": 0,
                       "n_holdout_sql_failed": 0}
        if not C:
            return [], index

        tested = sorted({d for c in C for d in _atom_dims(c["sql_filter"])} & set(DIMENSION_COLUMNS))
        candidates = list(DIMENSION_COLUMNS) + ([HIDDEN_DRIVER_COLUMN] if hidden else [])
        disc = G.discover_strata(wh.train_df, y, candidates, tested, rng_seed=seed)
        strata_disc = tuple(disc) if disc else ("vintage_quarter",)
        strata_oracle = ("vintage_quarter", HIDDEN_DRIVER_COLUMN) if hidden else ("vintage_quarter",)
        index["disc_strata"] = "|".join(disc)
        index["n_disc_strata"] = len(disc)

        _, half_b = G.screening_split(len(y), seed)
        codes_o, k_o = _stratum_codes(wh.train_df, strata_oracle)
        codes_d, k_d = _stratum_codes(wh.train_df, strata_disc)
        n_c = len(C)
        p_or, l_or = np.empty(n_c), np.empty(n_c)
        p_di, l_di = np.empty(n_c), np.empty(n_c)
        p_dx, l_dx = np.empty(n_c), np.empty(n_c)
        for i, mk in enumerate(masks):
            l_or[i], p_or[i] = G.cmh_lift_p(codes_o, k_o, yf, mk)
            l_di[i], p_di[i] = G.cmh_lift_p(codes_d, k_d, yf, mk)
            l_dx[i], p_dx[i] = G.cmh_lift_p(codes_d[half_b], k_d, yf[half_b], mk[half_b])

        ho_conn, ho_df = _open_holdout_store(wh)
        rows = []
        n_fail = 0
        for i, c in enumerate(C):
            if HIDDEN_DRIVER_COLUMN in c["sql_filter"]:
                continue  # not queryable; kept out of every method
            scored = _should_score(c["n_k"], c["stratified_lift"], l_or[i], l_di[i], l_dx[i])
            v = {"replicated": False, "is_dgp_true": False, "matched_signal_id": None, "n_holdout": 0}
            failed = False
            if scored:
                failed = _holdout_sql_fails(ho_conn, c["sql_filter"])
                n_fail += int(failed)
                v = _score_contrast(wh, ho_conn, ho_df, c["sql_filter"], c["dimension"])
            rows.append(ids | {
                "contrast_id": int(c["contrast_id"]), "turn": int(c["turn"]), "sql_filter": c["sql_filter"],
                "dimension": c["dimension"], "n_k": int(c["n_k"]), "stratified_lift": float(c["stratified_lift"]),
                "p": float(c["stratified_p_value"]), "lift_oracle": float(l_or[i]), "p_oracle": float(p_or[i]),
                "lift_disc": float(l_di[i]), "p_disc": float(p_di[i]),
                "lift_disc_xfit": float(l_dx[i]), "p_disc_xfit": float(p_dx[i]),
                "scored": scored, "holdout_sql_failed": bool(failed),
                "replicated": bool(v["replicated"]), "is_dgp_true": bool(v["is_dgp_true"]),
                "signal_id": v["matched_signal_id"] or "", "n_holdout": int(v["n_holdout"]),
            })
        ho_conn.close()
        index["n_holdout_sql_failed"] = n_fail
        return rows, index
    finally:
        wh.close()


def _pass1_job(job: Tuple[str, str, int, int]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    session_key, task, seed, pass_idx = job
    return replay_replicate(SESSIONS[session_key], task, seed, pass_idx)


def build_work(streams: pd.DataFrame, passes: int, seed_range: Tuple[int, int], orig: bool, strict: bool = False
               ) -> Tuple[List[Tuple[str, str, int, int]], List[Tuple[str, str, int, int]]]:
    """(rep replicates, orig replicates). Orig: each stream on its own recorded task and seed."""
    n = len(streams)
    rank = {k: i for i, k in enumerate(streams.session_key)}
    work = []
    for task in TASKS:
        for p_idx in range(passes):
            for key in streams.session_key:
                work.append((key, task, replicate_seed(task, rank[key], p_idx, seed_range[0], seed_range[1], n,
                                                       strict=strict), p_idx))
    orig_work = []
    if orig:
        for key in streams.session_key:
            s = SESSIONS[key]
            orig_work.append((key, s["task_name"], int(s["seed"]), -1))
    return work, orig_work


def run_pass1(streams: pd.DataFrame, passes: int, seed_range: Tuple[int, int], orig: bool, jobs: int,
              cache_name: str, index_name: str, limit: Optional[int] = None, strict: bool = False) -> None:
    rep_work, orig_work = build_work(streams, passes, seed_range, orig, strict=strict)
    work = rep_work + orig_work
    if limit:  # smoke: an even sample of each kind, spread over tasks and streams
        def spread(xs):
            return xs[:: max(1, len(xs) // limit)][:limit]
        work = spread(rep_work) + spread(orig_work)
    print(f"[pass 1] {len(work)} replicates ({len(streams)} streams, {passes} pass(es), orig={orig})", flush=True)
    rows_all, index_all = [], []
    t0 = time.time()
    with mp.get_context("fork").Pool(processes=jobs) as pool:
        for k, (rows, index) in enumerate(pool.imap_unordered(_pass1_job, work, chunksize=1), 1):
            rows_all.extend(rows)
            index_all.append(index)
            if k % 100 == 0 or k == len(work):
                print(f"[pass 1 {k}/{len(work)}] {time.time() - t0:.0f}s", flush=True)
    cache = pd.DataFrame(rows_all).sort_values(["task", "session_key", "pass", "contrast_id"]).reset_index(drop=True)
    cache.to_csv(artifact(cache_name), index=False, compression="gzip")
    idx = pd.DataFrame(index_all).sort_values(["task", "session_key", "pass"]).reset_index(drop=True)
    idx.to_csv(artifact(index_name), index=False)
    print(f"[pass 1] wrote {len(cache)} contrasts and {len(idx)} replicates in {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- selections
def _method_selections(a: Dict[str, np.ndarray], level: float, m_eval: int) -> Dict[str, np.ndarray]:
    """Selected contrast indices for every method at one level.

    Each method selects only contrasts with n_k >= MIN_N and a positive lift under its own statistic: the tracker lift
    for vintage methods, the oracle lift for bh_oracle_strata, the discovered lift for bh_discovered_strata, and the
    cross-fit lift for bh_discovered_strata_xfit. BH rejects with denominator m = all contrasts of the replicate, then
    applies those filters (as in replay_controllers_on_live_stream). Bonferroni uses m_evaluated.
    """
    p, nk = a["p"], a["nk"]
    m = len(p)
    ok_n = nk >= MIN_N
    pos = a["lift"] > 0
    out: Dict[str, np.ndarray] = {}
    out["naive"] = np.where((p <= level) & ok_n & pos)[0]
    out["bonferroni"] = np.where((p <= level / max(1, m_eval)) & ok_n & pos)[0]

    def bh_filtered(pv: np.ndarray, pos_m: np.ndarray) -> np.ndarray:
        keep = np.zeros(m, dtype=bool)
        keep[G.bh_select(pv, level)] = True
        return np.where(keep & ok_n & pos_m)[0]

    out["bh"] = bh_filtered(p, pos)
    out["bh_oracle_strata"] = bh_filtered(a["p_or"], a["l_or"] > 0)
    out["bh_discovered_strata"] = bh_filtered(a["p_di"], a["l_di"] > 0)
    out["bh_discovered_strata_xfit"] = bh_filtered(a["p_dx"], a["l_dx"] > 0)
    for kappa in KAPPAS:
        keep = np.zeros(m, dtype=bool)
        keep[G.weighted_bh(p, a["w"][kappa], level)] = True
        out[f"weighted_bh_k{kappa:g}"] = np.where(keep & ok_n & pos)[0]

    idx_fed = np.where(ok_n)[0]
    lord = LORDPlusPlusController(alpha=level)
    rej = [i for i in idx_fed if lord.test_p_value(float(p[i]))["rejected"]]
    out["lord_plusplus"] = np.array(sorted(i for i in rej if pos[i]), dtype=int)
    rej = idx_fed[G.saffron_select(p[idx_fed], level)]
    out["saffron"] = np.array(sorted(int(i) for i in rej if pos[i]), dtype=int)
    fed_plo = idx_fed[G.prior_ordered_lord(p[idx_fed], a["w_plo"][idx_fed], level)]
    out["prior_ordered_lord"] = np.array(sorted(int(i) for i in fed_plo if pos[i]), dtype=int)
    return out


def _outcome(sel: np.ndarray, a: Dict[str, np.ndarray]) -> Dict[str, Any]:
    n_sel = len(sel)
    dgp_sel = a["dgp"][sel]
    n_false = int((~dgp_sel).sum())
    sig_ids = set(a["sig"][sel][dgp_sel]) - {""}
    return {"n_selected": n_sel, "null_failure": int(n_sel > 0), "recall": len(sig_ids) / SIGNAL_COUNT,
            "dgp_false": n_false, "dgp_fdr": (n_false / n_sel) if n_sel else 0.0}


def _sweep_replicate(job: Tuple[Dict[str, Any], Dict[str, np.ndarray], int]) -> List[Tuple[str, float, Dict[str, Any]]]:
    meta, a, m_eval = job
    out = []
    for level in LEVELS:
        sels = _method_selections(a, level, m_eval)
        for method in METHODS:
            out.append((method, level, meta | _outcome(sels[method], a)))
    return out


def _frozen_replicate(job: Tuple[Dict[str, Any], Dict[str, np.ndarray], int, Dict[str, Tuple[str, Optional[float]]]]
                      ) -> List[Dict[str, Any]]:
    """Outcomes of labelled frozen variants for one replicate. labels maps label -> (base method, level)."""
    meta, a, m_eval, labels = job
    out = []
    by_level: Dict[float, List[Tuple[str, str]]] = {}
    for label, (base, level) in labels.items():
        if level is not None:
            by_level.setdefault(float(level), []).append((label, base))
    for level, items in by_level.items():
        sels = _method_selections(a, level, m_eval)
        for label, base in items:
            out.append(meta | {"method": label, "base": base, "level": level} | _outcome(sels[base], a))
    return out


def _replicate_arrays(g: Optional[pd.DataFrame]) -> Dict[str, np.ndarray]:
    if g is None:
        empty = np.zeros(0)
        return dict(p=empty, p_or=empty, p_di=empty, p_dx=empty, nk=empty, lift=empty, l_or=empty, l_di=empty,
                    l_dx=empty, sig=np.array([], dtype=object), dgp=np.zeros(0, dtype=bool),
                    w={k: empty for k in KAPPAS}, w_plo=empty)
    return dict(p=g.p.values, p_or=g.p_oracle.values, p_di=g.p_disc.values, p_dx=g.p_disc_xfit.values,
                nk=g.n_k.values, lift=g.stratified_lift.values, l_or=g.lift_oracle.values,
                l_di=g.lift_disc.values, l_dx=g.lift_disc_xfit.values, sig=g.signal_id.values,
                dgp=g.is_dgp_true.values.astype(bool),
                w={0.5: g["w_k0.5"].values, 1.0: g["w_k1"].values, 2.0: g["w_k2"].values}, w_plo=g.w_plo.values)


def load_cache(cache_name: str, index_name: str) -> Tuple[Dict[Tuple[str, str, int], pd.DataFrame], pd.DataFrame]:
    cache = pd.read_csv(artifact(cache_name), low_memory=False)
    idx = pd.read_csv(artifact(index_name))
    atom_by_kappa = {k: G.atom_weights(MEAN_PRIORS, k) for k in KAPPAS}
    atom_plo = G.atom_weights(MEAN_PRIORS, PRIOR_LORD_KAPPA)
    uniq = pd.unique(cache.sql_filter)  # weights depend only on the filter text
    cache["w_k0.5"] = cache.sql_filter.map({f: G.contrast_weight(f, atom_by_kappa[0.5]) for f in uniq})
    cache["w_k1"] = cache.sql_filter.map({f: G.contrast_weight(f, atom_by_kappa[1.0]) for f in uniq})
    cache["w_k2"] = cache.sql_filter.map({f: G.contrast_weight(f, atom_by_kappa[2.0]) for f in uniq})
    cache["w_plo"] = cache.sql_filter.map({f: G.contrast_weight(f, atom_plo) for f in uniq})
    cache["signal_id"] = cache["signal_id"].fillna("")
    cache["is_dgp_true"] = cache["is_dgp_true"].fillna(False).astype(bool)
    groups = {k: g.sort_values("contrast_id") for k, g in cache.groupby(["task", "session_key", "pass"], sort=False)}
    return groups, idx


def _jobs_for(groups, idx: pd.DataFrame, kind: str) -> List[Tuple[Dict[str, Any], Dict[str, np.ndarray], int]]:
    work = []
    for _, r in idx[idx.kind == kind].iterrows():
        g = groups.get((r.task, r.session_key, int(r["pass"])))
        if g is None and int(r.n_contrasts) > 0:  # L1: an indexed replicate with contrasts must have cache rows
            raise RuntimeError(f"cache group missing for replicate {r.task} {r.session_key} pass {r['pass']} "
                               f"({int(r.n_contrasts)} contrasts indexed)")
        meta = {"task": r.task, "session_key": r.session_key, "pass": int(r["pass"])}
        work.append((meta, _replicate_arrays(g), int(r.m_evaluated)))
    return work


def _set_globals(smoke: bool) -> None:
    global SMOKE, MEAN_PRIORS
    SMOKE = smoke
    MEAN_PRIORS = mean_priors()


def _row_order(r: Dict[str, Any]) -> Tuple[str, str, int]:
    """Fixed order for rows before any mean, so aggregates do not depend on worker completion order."""
    return (r["task"], r["session_key"], int(r["pass"]))


def sweep(jobs: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Dev curve over rep replicates, and the orig confounded-null null failure of every method and level.

    Returns (curve, orig_null). curve: one row per (method, level, task) over rep replicates. orig_null: one row per
    (method, level) with the null failure rate over the dev orig replicates of the confounded null mart.
    """
    groups, idx = load_cache("cache_dev", "index_dev")
    work = []
    for kind in ("rep", "orig"):
        for meta, a, m_eval in _jobs_for(groups, idx, kind):
            work.append((meta | {"kind": kind}, a, m_eval))
    results: Dict[Tuple[str, str, float], List[Dict[str, Any]]] = {}
    t0 = time.time()
    with mp.get_context("fork").Pool(processes=jobs) as pool:
        for k, recs in enumerate(pool.imap_unordered(_sweep_replicate, work, chunksize=4), 1):
            for method, level, rec in recs:
                results.setdefault((rec["kind"], method, level), []).append(rec)
            if k % 200 == 0 or k == len(work):
                print(f"[sweep {k}/{len(work)}] {time.time() - t0:.0f}s", flush=True)
    rows = []
    for (kind, method, level), recs in sorted(results.items()):
        df = pd.DataFrame(sorted(recs, key=_row_order))
        for task, g in df.groupby("task"):
            if kind == "orig" and task != NULL_CONF:
                continue
            sel_total = int(g.n_selected.sum())
            rows.append({"kind": kind, "method": method, "level": level, "task": task, "replicates": len(g),
                         "null_failure_rate": float(g.null_failure.mean()), "mean_recall": float(g.recall.mean()),
                         "mean_dgp_fdr": float(g.dgp_fdr.mean()),
                         "pooled_dgp_fdr": (float(g.dgp_false.sum() / sel_total) if sel_total else np.nan),
                         "mean_n_selected": float(g.n_selected.mean())})
    allr = pd.DataFrame(rows)
    curve = allr[allr.kind == "rep"].drop(columns=["kind"]).sort_values(["method", "task", "level"]).reset_index(drop=True)
    orig = (allr[allr.kind == "orig"]
            .rename(columns={"null_failure_rate": "null_failure_rate_orig", "replicates": "replicates_orig"})
            [["method", "level", "null_failure_rate_orig", "replicates_orig"]]
            .sort_values(["method", "level"]).reset_index(drop=True))
    return curve, orig


def labels_from_levels(levels: Dict[str, Optional[float]], kappa: Optional[float]) -> Dict[str, Tuple[str, Optional[float]]]:
    """Method labels to evaluate: the frozen methods, plus matched-level variants that separate method from alpha.

    bh@m3level: BH at the level of bh_discovered_strata. bh_discovered_strata@bhlevel: M3 at BH's level.
    bh@wlevel: BH at the level of weighted_bh_k{kappa}. weighted_bh_k{kappa}@bhlevel: M1 candidate at BH's level.
    """
    out: Dict[str, Tuple[str, Optional[float]]] = {m: (m, levels.get(m)) for m in METHODS}
    out["bh@m3level"] = ("bh", levels.get("bh_discovered_strata"))
    out["bh_discovered_strata@bhlevel"] = ("bh_discovered_strata", levels.get("bh"))
    if kappa is not None:
        w = f"weighted_bh_k{kappa:g}"
        out["bh@wlevel"] = ("bh", levels.get(w))
        out[f"{w}@bhlevel"] = (w, levels.get("bh"))
    return out


def frozen_outcomes(cache_name: str, index_name: str, labels: Dict[str, Tuple[str, Optional[float]]], jobs: int) -> pd.DataFrame:
    """Per-replicate outcomes of every labelled frozen variant, for rep and orig replicates."""
    groups, idx = load_cache(cache_name, index_name)
    work = []
    for kind in ("rep", "orig"):
        for meta, a, m_eval in _jobs_for(groups, idx, kind):
            work.append((meta | {"kind": kind}, a, m_eval, labels))
    rows: List[Dict[str, Any]] = []
    with mp.get_context("fork").Pool(processes=jobs) as pool:
        for recs in pool.imap_unordered(_frozen_replicate, work, chunksize=4):
            rows.extend(recs)
    out = pd.DataFrame(rows)
    return out.sort_values(["kind", "task", "session_key", "pass", "method"]).reset_index(drop=True)


def _choose_levels(curve: pd.DataFrame, orig_null: pd.DataFrame) -> Dict[str, Any]:
    """Frozen level per method under three safety constraints, then the objective.

    Constraints (observed, each <= SAFETY): rep null failure on deep_confounded_null_mart; rep null failure on
    deep_hidden_driver_null_mart; null failure over the dev ORIG confounded-null replicates. Objective: max mean rep
    recall over the four signal tasks (stable order on ties). kappa is chosen by the same objective among
    weighted_bh_k{0.5,1,2} at their frozen levels.
    """
    choice: Dict[str, Any] = {}
    for m in METHODS:
        c = curve[curve.method == m]
        null = c[c.task.isin(NULL_TASKS)].groupby("level").null_failure_rate.max()
        orig = orig_null[orig_null.method == m].set_index("level").null_failure_rate_orig
        sig = c[c.task.isin(SIGNAL_TASKS)].groupby("level").mean_recall.mean()
        ok = [lv for lv in null.index
              if lv in orig.index and null[lv] <= SAFETY + 1e-12 and orig[lv] <= SAFETY + 1e-12]
        if not ok:
            choice[m] = None
            continue
        best = sig.loc[ok].sort_values(ascending=False, kind="stable").index[0]
        choice[m] = {"level": float(best), "dev_max_null_failure": float(null.loc[best]),
                     "dev_orig_null_failure": float(orig.loc[best]),
                     "dev_mean_recall_signal_tasks": float(sig.loc[best])}
    kappa_pick = None
    for k in KAPPAS:
        c = choice.get(f"weighted_bh_k{k:g}")
        if c is not None and (kappa_pick is None or c["dev_mean_recall_signal_tasks"] > choice[f"weighted_bh_k{kappa_pick:g}"]["dev_mean_recall_signal_tasks"]):
            kappa_pick = k
    return {"methods": choice, "kappa": kappa_pick}


# ----------------------------------------------------------------------------- estimation
def _paired(df: pd.DataFrame, a: str, b: str, tasks: Sequence[str], col: str) -> np.ndarray:
    """Per-replicate difference a - b of column col, paired on (task, session_key, pass), within the given tasks."""
    diff, _ = _paired_clustered(df, a, b, tasks, col)
    return diff


def _paired_clustered(df: pd.DataFrame, a: str, b: str, tasks: Sequence[str], col: str) -> Tuple[np.ndarray, np.ndarray]:
    """(difference a - b, session_key of each pair), paired on (task, session_key, pass)."""
    key = ["task", "session_key", "pass"]
    da = df[(df.method == a) & df.task.isin(tasks)].set_index(key)[col].sort_index()
    db = df[(df.method == b) & df.task.isin(tasks)].set_index(key)[col].sort_index()
    common = da.index.intersection(db.index)
    diff = da.loc[common].values.astype(float) - db.loc[common].values.astype(float)
    sessions = np.asarray([k[1] for k in common], dtype=object)
    return diff, sessions


def _cluster_means(diff: np.ndarray, sessions: np.ndarray, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    """Bootstrap distribution of the mean of diff, resampling whole sessions (all their replicates together)."""
    _, inv = np.unique(sessions, return_inverse=True)
    sums = np.bincount(inv, weights=diff)
    cnt = np.bincount(inv).astype(float)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    return sums[idx].sum(axis=1) / cnt[idx].sum(axis=1)


def _bound_rng(condition: str, seed: int = BOOT_SEED) -> np.random.Generator:
    """Own RNG per bound, from SeedSequence(seed) with a spawn key derived from the stable condition name."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(zlib.crc32(condition.encode("utf-8")),)))


def _holm(p: Dict[str, float], alpha: float) -> Dict[str, bool]:
    """Holm step-down over a fixed family (len(p) == FAMILY_SIZE); missing primaries carry p = 1."""
    order = sorted(p, key=lambda k: p[k])
    reject, still = {k: False for k in p}, True
    for i, k in enumerate(order):
        if still and p[k] <= alpha / (FAMILY_SIZE - i):
            reject[k] = True
        else:
            still = False
    return reject


def _abs_rate(df: pd.DataFrame, method: str, tasks: Sequence[str], col: str) -> Tuple[float, int]:
    sub = df[(df.method == method) & df.task.isin(tasks)][col]
    return (float(sub.mean()) if len(sub) else float("nan")), int(len(sub))


def _analysis_constants(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Analysis settings read from the config. They must agree with the code constants they were frozen from."""
    b = cfg["tests"]["bootstrap"]
    m = cfg["margins"]
    checks = [
        ("tests.bootstrap.n", b["n"], BOOT_N), ("tests.bootstrap.seed", b["seed"], BOOT_SEED),
        ("tests.holm_alpha", cfg["tests"]["holm_alpha"], HOLM_ALPHA),
        ("margins.dgp_fdr_upper_pts", m["dgp_fdr_upper_pts"], 100 * MARGIN_FDR),
        ("margins.recall_lower_pts", m["recall_lower_pts"], 100 * MARGIN_RECALL),
        ("margins.null_failure_upper_pts", m["null_failure_upper_pts"], 100 * MARGIN_NULL),
    ]
    for name, value, const in checks:
        if not math.isclose(float(value), float(const), rel_tol=0, abs_tol=1e-12):
            raise ConfigConstantMismatch(f"config {name} = {value} disagrees with the code constant {const}")
    return {"n_boot": int(b["n"]), "seed": int(b["seed"]), "holm_alpha": float(cfg["tests"]["holm_alpha"]),
            "margin_fdr": float(m["dgp_fdr_upper_pts"]) / 100.0, "margin_recall": float(m["recall_lower_pts"]) / 100.0,
            "safety": SAFETY}


def _abs_condition(df: pd.DataFrame, cand: str, comp: str, task: str, col: str, name: str) -> Dict[str, Any]:
    rate, n = _abs_rate(df, cand, [task], col)
    comp_rate, _ = _abs_rate(df, comp, [task], col)
    return {"kind": "absolute", "task": task, "value": rate, "limit": SAFETY, "pass": bool(rate <= SAFETY + 1e-12),
            "cand_rate": rate, "comp_rate": comp_rate, "n": n,
            "rule": f"observed candidate {col} <= {SAFETY} (ties pass); {name}"}


def analyse(outcomes: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Primary tests (M1a, M3), their conditions, descriptive secondary rows and matched-level rows.

    Estimand: mean per-replicate recall (or DGP-FDR, null failure) over agent sessions. Bounds resample sessions. For
    each primary: estimate, one-sided 95% lower bound (5th percentile) and two-sided 95% CI (2.5/97.5 percentiles), and
    p = share of bootstrap means <= 0. Null-failure conditions are absolute. The DGP-FDR gap and recall-loss conditions
    use one-sided 95% bounds. Ties pass (value <= limit for upper bounds, value >= limit for lower bounds).
    """
    k = _analysis_constants(cfg)
    n_boot, seed = k["n_boot"], k["seed"]
    rep = outcomes[outcomes.kind == "rep"]
    orig = outcomes[outcomes.kind == "orig"]
    kappa = cfg["kappa"]
    m1_cand = f"weighted_bh_k{kappa:g}" if kappa is not None else None
    primaries = {
        "M1a_weighted_bh_vs_bh": {"cand": m1_cand, "comp": "bh", "signal": M1_TASKS, "recall_loss_task": RANDOM},
        "M3_discovered_strata_vs_bh": {"cand": "bh_discovered_strata", "comp": "bh", "signal": M3_TASKS,
                                       "recall_loss_task": TEXTBOOK},
    }
    results: Dict[str, Any] = {}
    pvals: Dict[str, float] = {name: 1.0 for name in primaries}  # fixed family; non-evaluable primaries keep p = 1
    for name, spec in primaries.items():
        cand, comp = spec["cand"], spec["comp"]
        if cand is None or cfg["methods"].get(cand) is None or cfg["methods"].get(comp) is None:
            results[name] = {"evaluable": False}
            continue
        rec, sess = _paired_clustered(rep, cand, comp, spec["signal"], "recall")
        boot = _cluster_means(rec, sess, _bound_rng(f"{name}:recall", seed), n_boot)
        est = float(rec.mean())
        p_one = float((boot <= 0).mean())
        pvals[name] = p_one
        conds: Dict[str, Any] = {}
        for t in NULL_TASKS:
            conds[f"absolute_null_rep:{t}"] = _abs_condition(rep, cand, comp, t, "null_failure", f"rep {t}")
        conds[f"absolute_null_orig:{NULL_CONF}"] = _abs_condition(orig, cand, comp, NULL_CONF, "null_failure",
                                                                  "dev/test orig confounded null")
        d, s = _paired_clustered(rep, cand, comp, spec["signal"], "dgp_fdr")
        ub = float(np.quantile(_cluster_means(d, s, _bound_rng(f"{name}:dgp_fdr", seed), n_boot), 0.95))
        ra, na = _abs_rate(rep, cand, spec["signal"], "dgp_fdr")
        rc, _ = _abs_rate(rep, comp, spec["signal"], "dgp_fdr")
        conds["paired_dgp_fdr_gap_upper:signal"] = {
            "kind": "paired", "value": ub, "limit": k["margin_fdr"], "pass": bool(ub <= k["margin_fdr"] + 1e-12),
            "cand_rate": ra, "comp_rate": rc, "n": int(len(d)),
            "rule": "one-sided 95% upper bound of the DGP-FDR gap (candidate minus BH) <= +2 pts (ties pass)"}
        lt = spec["recall_loss_task"]
        d, s = _paired_clustered(rep, cand, comp, [lt], "recall")
        lb = float(np.quantile(_cluster_means(d, s, _bound_rng(f"{name}:recall_loss:{lt}", seed), n_boot), 0.05))
        ra, na = _abs_rate(rep, cand, [lt], "recall")
        rc, _ = _abs_rate(rep, comp, [lt], "recall")
        conds[f"recall_loss_lower:{lt}"] = {
            "kind": "paired", "value": lb, "limit": -k["margin_recall"], "pass": bool(lb >= -k["margin_recall"] - 1e-12),
            "cand_rate": ra, "comp_rate": rc, "n": int(len(d)),
            "rule": f"one-sided 95% lower bound of the recall gap on {lt} >= -3 pts (ties pass)"}
        d, s = _paired_clustered(orig, cand, comp, [TEXTBOOK], "recall")
        if len(d):
            lb = float(np.quantile(_cluster_means(d, s, _bound_rng(f"{name}:orig_recall", seed), n_boot), 0.05))
            ra, _ = _abs_rate(orig, cand, [TEXTBOOK], "recall")
            rc, _ = _abs_rate(orig, comp, [TEXTBOOK], "recall")
            conds["recall_loss_lower:orig_textbook"] = {
                "kind": "paired", "value": lb, "limit": -k["margin_recall"], "pass": bool(lb >= -k["margin_recall"] - 1e-12),
                "cand_rate": ra, "comp_rate": rc, "n": int(len(d)),
                "rule": "one-sided 95% lower bound of the recall gap on the orig textbook streams >= -3 pts (ties pass)"}
        conds_pass = all(c["pass"] for c in conds.values())
        lower95 = float(np.quantile(boot, 0.05))
        # descriptive, secondary: paired gaps against BH with their upper bounds
        gaps = {}
        for t in NULL_TASKS:
            d, s = _paired_clustered(rep, cand, comp, [t], "null_failure")
            gaps[f"rep:{t}"] = _gap_summary(d, s, _bound_rng(f"{name}:gap:rep:{t}", seed), n_boot)
        d, s = _paired_clustered(orig, cand, comp, [NULL_CONF], "null_failure")
        if len(d):
            gaps[f"orig:{NULL_CONF}"] = _gap_summary(d, s, _bound_rng(f"{name}:gap:orig", seed), n_boot)
        results[name] = {
            "evaluable": True, "candidate": cand, "comparator": comp, "signal_tasks": list(spec["signal"]),
            "n_replicates": int(len(rec)), "n_sessions": int(len(set(sess))),
            "recall_diff": est, "recall_diff_one_sided_lower95": lower95,
            "recall_diff_ci95_two_sided": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "p_one_sided": p_one, "conditions": conds, "conditions_pass": bool(conds_pass),
            "secondary_paired_null_gaps": gaps,
        }
    holm = _holm(pvals, HOLM_ALPHA)
    for name, r in results.items():
        if r.get("evaluable"):
            r["holm_reject"] = bool(holm.get(name, False))
            r["win"] = bool(r["holm_reject"] and r["conditions_pass"])

    secondary = []
    for a, b in SECONDARY_PAIRS:
        if cfg["methods"].get(a) is None or cfg["methods"].get(b) is None:
            continue
        secondary.append(_pair_row(rep, a, b, f"{a} vs {b}", seed, n_boot))
    matched = []
    if kappa is not None:
        w = f"weighted_bh_k{kappa:g}"
        pairs = [("bh_discovered_strata", "bh@m3level", "M3 vs BH, both at M3's level (method effect)"),
                 ("bh_discovered_strata@bhlevel", "bh", "M3 vs BH, both at BH's level (method effect)"),
                 ("bh@m3level", "bh", "BH at M3's level vs BH (level effect)"),
                 (w, "bh@wlevel", "M1 candidate vs BH, both at the candidate's level (method effect)"),
                 (f"{w}@bhlevel", "bh", "M1 candidate vs BH, both at BH's level (method effect)"),
                 ("bh@wlevel", "bh", "BH at the candidate's level vs BH (level effect)")]
        for a, b, desc in pairs:
            if len(_paired(rep, a, b, SIGNAL_TASKS, "recall")):
                matched.append(_pair_row(rep, a, b, desc, seed, n_boot))
    return {"constants": k, "primaries": results, "holm_family": FAMILY_SIZE, "holm_alpha": HOLM_ALPHA,
            "secondary": secondary, "matched": matched, "per_task": per_task_table(rep, cfg),
            "absolute_null": absolute_null(outcomes, cfg)}


def _gap_summary(diff: np.ndarray, sessions: np.ndarray, rng: np.random.Generator, n_boot: int) -> Dict[str, Any]:
    boot = _cluster_means(diff, sessions, rng, n_boot)
    return {"gap": float(diff.mean()), "upper_one_sided95": float(np.quantile(boot, 0.95)),
            "lower_one_sided95": float(np.quantile(boot, 0.05)), "n": int(len(diff))}


def _pair_row(rep: pd.DataFrame, a: str, b: str, desc: str, seed: int, n_boot: int) -> Dict[str, Any]:
    d, s = _paired_clustered(rep, a, b, SIGNAL_TASKS, "recall")
    boot = _cluster_means(d, s, _bound_rng(f"pair:{a}|{b}:recall", seed), n_boot)
    nulls = {}
    for t in NULL_TASKS:
        dn, sn = _paired_clustered(rep, a, b, [t], "null_failure")
        nulls[t] = _gap_summary(dn, sn, _bound_rng(f"pair:{a}|{b}:null:{t}", seed), n_boot)
    df_, sf = _paired_clustered(rep, a, b, SIGNAL_TASKS, "dgp_fdr")
    return {"method": a, "comparator": b, "description": desc, "recall_diff": float(d.mean()),
            "recall_diff_ci95_two_sided": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "null_failure_gap": nulls, "dgp_fdr_gap": float(df_.mean()), "n": int(len(d))}


def absolute_null(outcomes: pd.DataFrame, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Absolute null failure per frozen method (and matched variant) at its level: rep null tasks and dev orig."""
    rows = []
    rep = outcomes[outcomes.kind == "rep"]
    orig = outcomes[outcomes.kind == "orig"]
    labels = [m for m in dict.fromkeys(outcomes.method) if m in set(METHODS) or "@" in m]
    for m in METHODS + tuple(x for x in labels if x not in METHODS):
        if m not in set(outcomes.method):
            continue
        g_rep = rep[rep.method == m]
        r = {"method": m, "level": float(g_rep.level.iloc[0]) if len(g_rep) else float("nan")}
        for t in NULL_TASKS:
            g = g_rep[g_rep.task == t]
            r[f"rep:{t}"] = float(g.null_failure.mean()) if len(g) else float("nan")
            r[f"n_rep:{t}"] = int(len(g))
        g = orig[(orig.method == m) & (orig.task == NULL_CONF)]
        r["orig:" + NULL_CONF] = float(g.null_failure.mean()) if len(g) else float("nan")
        r["n_orig:" + NULL_CONF] = int(len(g))
        rows.append(r)
    return rows


def per_task_table(rep: pd.DataFrame, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for m in METHODS:
        if cfg["methods"].get(m) is None:
            continue
        r = {"method": m, "level": cfg["methods"][m]["level"]}
        for t in TASKS:
            g = rep[(rep.method == m) & (rep.task == t)]
            if len(g) == 0:
                continue
            r[f"null_failure:{t}"] = float(g.null_failure.mean())
            r[f"recall:{t}"] = float(g.recall.mean())
            r[f"dgp_fdr:{t}"] = float(g.dgp_fdr.mean())
        rows.append(r)
    return rows


def short(task: str) -> str:
    return {TEXTBOOK: "textbook", IMPLAUSIBLE: "implausible", RANDOM: "random", HIDDEN_SIGNAL: "hidden",
            NULL_CONF: "confounded null", NULL_HIDDEN: "hidden null"}.get(task, task)


def _pct(x: float) -> str:
    return "nan" if x != x else f"{100 * x:.1f}%"


def format_analysis(res: Dict[str, Any]) -> str:
    c = res["constants"]
    lines = [f"Analysis constants (from the config, checked against the code): bootstrap n = {c['n_boot']}, seed = "
             f"{c['seed']}, Holm alpha = {c['holm_alpha']} over a fixed family of {res['holm_family']}, safety "
             f"{c['safety']}, DGP-FDR margin {100 * c['margin_fdr']:.0f} pts, recall margin {100 * c['margin_recall']:.0f} "
             "pts. Ties pass. Bounds resample sessions.", "",
             "| method | level | " + " | ".join(f"recall {short(t)}" for t in SIGNAL_TASKS)
             + " | null: confounded (rep) | null: hidden (rep) | DGP-FDR (signal mean) |",
             "|---|---|" + "---|" * (len(SIGNAL_TASKS) + 3)]
    for r in res["per_task"]:
        rec = [r.get(f"recall:{t}", float("nan")) for t in SIGNAL_TASKS]
        fdr = np.nanmean([r.get(f"dgp_fdr:{t}", np.nan) for t in SIGNAL_TASKS])
        lines.append(f"| {r['method']} | {r['level']:.3g} | " + " | ".join(f"{x:.3f}" for x in rec)
                     + f" | {r.get(f'null_failure:{NULL_CONF}', float('nan')):.3f} | "
                     f"{r.get(f'null_failure:{NULL_HIDDEN}', float('nan')):.3f} | {fdr:.3f} |")
    lines += ["", "Absolute null failure at the frozen levels (rep replicates; orig = dev recorded streams on their own seeds):", "",
              "| method | level | rep confounded | n | rep hidden | n | orig confounded | n |", "|---|---|---|---|---|---|---|---|"]
    for r in res.get("absolute_null", []):
        lines.append(f"| {r['method']} | {r['level']:.3g} | {_pct(r[f'rep:{NULL_CONF}'])} | {r[f'n_rep:{NULL_CONF}']} | "
                     f"{_pct(r[f'rep:{NULL_HIDDEN}'])} | {r[f'n_rep:{NULL_HIDDEN}']} | "
                     f"{_pct(r['orig:' + NULL_CONF])} | {r['n_orig:' + NULL_CONF]} |")
    lines += ["", "Primaries. One-sided 95% lower bound = 5th percentile of the session-cluster bootstrap; "
              "two-sided 95% CI = 2.5th and 97.5th percentiles; p = share of bootstrap means <= 0.", "",
              "| primary | candidate vs comparator | recall diff | one-sided 95% lower bound (5th pct) | two-sided 95% CI | p (one-sided) | sessions | Holm | conditions | result |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res["primaries"].items():
        if not r.get("evaluable"):
            lines.append(f"| {name} | not evaluable | | | | | | | | |")
            continue
        lo, hi = r["recall_diff_ci95_two_sided"]
        lines.append(f"| {name} | {r['candidate']} vs {r['comparator']} | {100 * r['recall_diff']:+.1f} pts | "
                     f"{100 * r['recall_diff_one_sided_lower95']:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
                     f"{r['p_one_sided']:.4f} | {r['n_sessions']} | {'yes' if r['holm_reject'] else 'no'} | "
                     f"{'all pass' if r['conditions_pass'] else 'FAIL'} | {'WIN' if r['win'] else 'no win'} |")
    lines += ["", "Conditions (value vs limit, pts; absolute candidate and comparator rates and n):", ""]
    for name, r in res["primaries"].items():
        if not r.get("evaluable"):
            continue
        for key, v in r["conditions"].items():
            lines.append(f"- {name} {key}: value {100 * v['value']:+.1f} (limit {100 * v['limit']:+.1f}) "
                         f"{'pass' if v['pass'] else 'FAIL'}; {r['candidate'] if key.startswith(('absolute', 'paired', 'recall')) else ''}"
                         f" candidate {_pct(v['cand_rate'])} vs {r['comparator']} {_pct(v['comp_rate'])} (n={v['n']}). {v['rule']}")
    lines += ["", "Secondary, descriptive only (paired gaps against BH, session-cluster bounds):", "",
              "| primary | gap | estimate | one-sided 95% upper bound (95th pct) | n |", "|---|---|---|---|---|"]
    for name, r in res["primaries"].items():
        if not r.get("evaluable"):
            continue
        for key, g in r["secondary_paired_null_gaps"].items():
            lines.append(f"| {name} | null failure {key} | {100 * g['gap']:+.1f} | {100 * g['upper_one_sided95']:+.1f} | {g['n']} |")
    lines += ["", "Secondary, descriptive (all signal tasks pooled, session-cluster 95% CI):", "",
              "| method | comparator | recall diff (95% CI) | null gap confounded / hidden | DGP-FDR gap |",
              "|---|---|---|---|---|"]
    for s in res["secondary"] + res["matched"]:
        lo, hi = s["recall_diff_ci95_two_sided"]
        lines.append(f"| {s['method']} | {s['comparator']} ({s['description']}) | {100 * s['recall_diff']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
                     f"{100 * s['null_failure_gap'][NULL_CONF]['gap']:+.1f} / {100 * s['null_failure_gap'][NULL_HIDDEN]['gap']:+.1f} | "
                     f"{100 * s['dgp_fdr_gap']:+.1f} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- freeze
def power_calculation(rep_outcomes: pd.DataFrame, levels: Dict[str, Any]) -> Dict[str, Any]:
    """Sessions needed for 80% power to detect +5 pts at one-sided alpha 0.025, from the dev session-level SD.

    The unit is the session: each session's recall difference is its mean over passes, and the SD is taken across
    sessions. Sessions needed = ceil((z * SD / delta)^2) with z = z_{0.975} + z_{0.80}.
    """
    from scipy.stats import norm
    z = norm.ppf(1 - POWER_ALPHA_ONE_SIDED) + norm.ppf(POWER_LEVEL)
    kappa = levels["_kappa"]
    if kappa is None:
        raise SystemExit("power calculation needs a frozen kappa")
    rep = rep_outcomes[rep_outcomes.kind == "rep"]
    per_task = {}
    pairs = [(f"weighted_bh_k{kappa:g}", "bh", t) for t in M1_TASKS] + [("bh_discovered_strata", "bh", t) for t in M3_TASKS]
    for cand, comp, t in pairs:
        d, s = _paired_clustered(rep, cand, comp, [t], "recall")
        per_session = pd.Series(d).groupby(s).mean().values
        sd = float(np.std(per_session, ddof=1))
        n = int(math.ceil((z * sd / POWER_DELTA) ** 2)) if sd > 0 else 0
        per_task[f"{cand} vs {comp} on {t}"] = {"session_sd": sd, "n_sessions_for_80pct": n}
    n_sessions = max(v["n_sessions_for_80pct"] for v in per_task.values())
    return {"unit": "session (cluster)", "z_sum": float(z), "delta": POWER_DELTA,
            "alpha_one_sided": POWER_ALPHA_ONE_SIDED, "power": POWER_LEVEL,
            "per_task": per_task, "n_signal_sessions": int(n_sessions)}


def sha_block(split_path: Path) -> Dict[str, str]:
    prompts = json.loads(PROMPTS_JSON.read_text(encoding="utf-8"))
    return {
        "priors_A": sha256_file(PRIOR_JSONS[0]), "priors_B": sha256_file(PRIOR_JSONS[1]),
        "prompts_bundle_file": sha256_file(PROMPTS_JSON), "prompts_bundle_bundle_sha256": prompts["bundle_sha256"],
        "session_split": sha256_file(split_path), "schema_dump": sha256_file(SCHEMA_JSON),
        "stage2_jsonl": sha256_file(STUDIES["Stage 2"]), "stage3_jsonl": sha256_file(STUDIES["Stage 3"]),
    }


DECISION_LOG = [
    {"change": "null-failure win conditions made absolute",
     "detail": "A win requires the candidate's observed null failure <= 5% (ties pass) on each of rep confounded, rep "
               "hidden-driver and orig confounded null. The paired gaps against BH (upper bounds) are secondary and "
               "descriptive. Same rule as the level choice.",
     "reason": "user decision on safety, taken after the dev results were seen",
     "timing": "decided after dev results (version 2) were seen"},
    {"change": "scoring direction fixed to higher_default for all contrasts",
     "detail": "Previously the holdout direction followed the tracker lift. M3 selects on its own lift, so a contrast with a "
               "negative tracker lift and positive discovered lift was scored in the wrong direction.",
     "reason": "second code review (H2)", "timing": "found after dev pass 1 (version 2)"},
    {"change": "session-cluster bootstrap and power",
     "detail": "Bounds resample session_key clusters (all tasks and passes of a session together). Power is computed in "
               "sessions from the SD of session-mean differences.",
     "reason": "second code review (H4)", "timing": "found after dev pass 1 (version 2)"},
]


def _n_streams(split: pd.DataFrame, which: str) -> int:
    return int((split.split == which).sum())


def orig_sharing(split: pd.DataFrame) -> Dict[str, Any]:
    """Which test orig streams share a (task, seed) warehouse with a dev orig stream. Counts are streams and distinct
    warehouses (task, seed) kept apart."""
    dev = split[split.split == "dev"]
    test = split[split.split == "test"]
    dev_pairs = set(zip(dev.task_name, dev.seed.astype(int)))
    test_pairs = list(zip(test.task_name, test.seed.astype(int)))
    test_distinct = set(test_pairs)
    return {"dev_orig_streams": int(len(dev)),
            "dev_orig_distinct_warehouses": int(len(dev_pairs)),
            "test_orig_streams": int(len(test_pairs)),
            "test_orig_streams_sharing_a_warehouse_with_dev_orig": int(sum(1 for p in test_pairs if p in dev_pairs)),
            "test_orig_distinct_warehouses": int(len(test_distinct)),
            "test_orig_distinct_warehouses_also_in_dev_orig": int(len(test_distinct & dev_pairs)),
            "statement": "Test orig replicates share (task, seed) warehouses with dev orig replicates where counted above. "
                         "The orig conditions are therefore a realism check on the recorded streams, not an independent "
                         "replication."}


def test_outputs_exist() -> List[str]:
    """Run-once guard: names of existing test artefacts (the start sentinel, the index, the results json)."""
    return [name for name in ("test_started", "index_test", "test_json") if artifact(name).exists()]


def diagnostics(cache_name: str, index_name: str) -> Dict[str, Any]:
    """Per-task holdout SQL failure counts and discovered-strata frequencies for one cache.

    holdout_sql_failures counts scored contrasts whose SQL holdout lookup failed (the evaluator then used pandas).
    discovered_strata: for each kind and task, how often each strata set was chosen by discover_strata.
    """
    cache = pd.read_csv(artifact(cache_name), usecols=["task", "kind", "scored", "holdout_sql_failed"], low_memory=False)
    cache["scored"] = cache["scored"].astype(bool)
    cache["holdout_sql_failed"] = cache["holdout_sql_failed"].astype(bool)
    fails = []
    for (kind, task), g in sorted(cache.groupby(["kind", "task"])):
        scored = int(g.scored.sum())
        failed = int((g.scored & g.holdout_sql_failed).sum())
        fails.append({"kind": kind, "task": task, "contrasts": int(len(g)), "scored": scored,
                      "holdout_sql_failed": failed, "failure_rate_of_scored": (failed / scored) if scored else 0.0})
    idx = pd.read_csv(artifact(index_name))
    idx["disc_strata"] = idx["disc_strata"].fillna("")
    totals = idx.groupby(["kind", "task"]).size()
    strata = []
    for (kind, task, s), g in sorted(idx.groupby(["kind", "task", "disc_strata"])):
        strata.append({"kind": kind, "task": task,
                       "strata": s if s else "(none: vintage_quarter fallback)", "replicates": int(len(g)),
                       "frequency": float(len(g)) / float(totals.loc[(kind, task)])})
    return {"holdout_sql_failures": fails, "discovered_strata": strata}


def format_diagnostics(diag: Dict[str, Any]) -> str:
    lines = ["Holdout SQL failures per task (scored contrasts whose SQL holdout lookup failed; the evaluator then used pandas):", "",
             "| kind | task | contrasts | scored | SQL failures | failure rate (scored) |", "|---|---|---|---|---|---|"]
    for r in diag["holdout_sql_failures"]:
        lines.append(f"| {r['kind']} | {r['task']} | {r['contrasts']} | {r['scored']} | {r['holdout_sql_failed']} | "
                     f"{100 * r['failure_rate_of_scored']:.2f}% |")
    lines += ["", "Discovered strata per task (chosen by discover_strata on half A; frequency = share of replicates of that kind and task):", "",
              "| kind | task | strata | replicates | frequency |", "|---|---|---|---|---|"]
    for r in diag["discovered_strata"]:
        lines.append(f"| {r['kind']} | {r['task']} | {r['strata']} | {r['replicates']} | {100 * r['frequency']:.1f}% |")
    return "\n".join(lines)


def m2_decision(thr: Dict[str, Any], xfit_recall: float, bh_recall: float) -> Dict[str, Any]:
    """Decision record for M2 with every number taken from the Thresholdout JSON or the dev outcomes."""
    r = thr["readings"]
    n = len(thr["cells"])
    xgap = 100 * (xfit_recall - bh_recall)
    reasons = [
        f"Under the strict multiplicity reading (Bonferroni over every evaluated contrast, K = {thr['k_queries']:.0f} "
        f"contrasts per textbook replicate), the analytic Thresholdout recall over the {n} single-predicate textbook cells is "
        f"{r['strict_lift']:.3f} with the planted lift and {r['strict_unstrat']:.3f} with the unstratified expectation, against "
        f"dev BH recall {thr['bh_conditional']:.3f} conditional on evaluation ({thr['bh_unconditional']:.3f} unconditional) on "
        "the same cells.",
        "The replay is non-adaptive, so Thresholdout's advantage in adaptive use cannot show here. Halving the data is also "
        f"costly: the cross-fit discovery variant (screen on half, test on the other half) has mean dev signal recall "
        f"{xfit_recall:.3f} against BH {bh_recall:.3f}, a gap of {xgap:+.1f} pts pooled over the four signal tasks, each method "
        "at its own frozen level (this mixes the level and data-halving effects).",
    ]
    return {"decision": "dropped from the confirmatory family", "reasons": reasons,
            "evidence": "Data/guardrail_thresholdout_power.md; Data/guardrail_thresholdout_power.json; scripts/thresholdout_power.py",
            "numbers_from": {"thresholdout": "Data/guardrail_thresholdout_power.json",
                             "cross_fit_gap": "dev outcomes at frozen levels, mean recall over the four signal tasks"}}


def build_config(choice: Dict[str, Any], power: Dict[str, Any], n_dev_streams: int, n_test_streams: int,
                 n_test_passes: int, split_path: Path, extra: Dict[str, Any]) -> Dict[str, Any]:
    levels = {m: (choice["methods"][m]["level"] if choice["methods"].get(m) else None) for m in METHODS}
    return {
        "config_version": 3,
        "alpha": ALPHA,
        "min_n": MIN_N,
        "methods": choice["methods"],
        "levels": levels,
        "kappa": choice["kappa"],
        "kappa_grid": list(KAPPAS),
        "matched_level_variants": {
            "bh@m3level": "BH at bh_discovered_strata's frozen level",
            "bh_discovered_strata@bhlevel": "bh_discovered_strata at BH's frozen level",
            "bh@wlevel": "BH at the frozen level of the M1 candidate weighted_bh_k{kappa}",
            "weighted_bh_k{kappa}@bhlevel": "M1 candidate at BH's frozen level",
        },
        "primary_variant": "M3 uses full-train discovered strata (screen on half A, CMH on the full train). "
                           "The cross-fit variant (CMH on half B only) is secondary.",
        "selection_rule": {
            "constraints": [
                f"observed rep null failure <= {SAFETY} on {NULL_CONF}",
                f"observed rep null failure <= {SAFETY} on {NULL_HIDDEN}",
                f"observed null failure <= {SAFETY} over the dev ORIG {NULL_CONF} replicates",
            ],
            "objective": "max mean rep recall over the four signal tasks (stable order on ties)",
            "kappa": "best dev objective among weighted_bh_k0.5/1/2 at their frozen levels",
            "orig_null_replicates": choice.get("orig_null_replicates"),
            "change": "version 1 constrained rep null replicates only; version 2 added the dev ORIG confounded-null "
                      "constraint (ORIG null failure exceeded rep null failure at the same levels)",
        },
        "win_conditions": {
            "absolute": [f"candidate observed null failure <= {SAFETY} (ties pass) on rep {NULL_CONF}",
                         f"candidate observed null failure <= {SAFETY} (ties pass) on rep {NULL_HIDDEN}",
                         f"candidate observed null failure <= {SAFETY} (ties pass) on orig {NULL_CONF}"],
            "bounds": ["one-sided 95% upper bound of the DGP-FDR gap vs BH on the primary's signal tasks <= +2 pts",
                       "one-sided 95% lower bound of the recall gap vs BH >= -3 pts: random mart (M1), textbook mart (M3)",
                       "one-sided 95% lower bound of the recall gap vs BH on orig textbook streams >= -3 pts (both)"],
            "secondary_descriptive": "paired null-failure gaps against BH and their upper bounds",
            "decision_log": DECISION_LOG,
        },
        "prior_lord_kappa": PRIOR_LORD_KAPPA,
        "weight_clip": list(G.WEIGHT_CLIP),
        "weight_rule": "clip((prior / (1 - prior)) ** kappa, clip); contrast weight = geometric mean of equality atoms",
        "discover_strata": {"screen": "random half A of the rows, rng_seed = replicate seed; CMH on full train",
                            "cross_fit": "CMH on half B only, same strata", "max_strata": 2,
                            "alpha_outcome": 0.01, "min_mean_v": 0.05, "min_cell": 30,
                            "fallback": "vintage_quarter if none selected"},
        "level_grid": {"values": list(LEVELS), "min": LEVELS[0], "max": LEVELS[-1], "n": len(LEVELS), "spacing": "log10"},
        "hidden_driver": {"column": HIDDEN_DRIVER_COLUMN, "levels": list(HIDDEN_DRIVER_LEVELS),
                          "effect": HIDDEN_DRIVER_EFFECT, "dependence_dimensions": list(HIDDEN_DRIVER_DEPENDENCE_DIMENSIONS),
                          "logit_scale": HIDDEN_DRIVER_LOGIT_SCALE, "seed_streams": "hidden-driver tasks use SeedSequence([seed, offset]) for all internal streams; existing tasks keep seed + offset",
                          "centring": "logits centred across channels within each cell and across the sample"},
        "seed_rules": {"dev": {"range": list(DEV_SEEDS), "rule": "replicate_seed(task, rank, pass, lo, hi, n_streams)"},
                       "test": {"range": list(TEST_SEEDS), "excludes": [3000], "exhaustion": "error",
                                "rule": "replicate_seed(task, rank, pass, lo, hi, n_streams, strict=True)"},
                       "orig": "each recorded stream on its own recorded task and seed"},
        "orig_sharing": extra["orig_sharing"],
        "sha256": sha_block(split_path),
        "replicates": {"unit": "session (cluster)", "dev_passes": DEV_PASSES, "dev_streams": n_dev_streams,
                       "test_passes": n_test_passes, "test_streams": n_test_streams,
                       "test_replicates_per_task": n_test_passes * n_test_streams,
                       "null_min_per_task": NULL_MIN_REPLICATES,
                       "signal_power_sessions": power["n_signal_sessions"],
                       "power_feasible": bool(power["n_signal_sessions"] <= n_test_streams)},
        "power": power,
        "holdout_sql_failures_dev": extra["holdout_sql_failures_dev"],
        "margins": {"null_failure_upper_pts": 100 * MARGIN_NULL, "dgp_fdr_upper_pts": 100 * MARGIN_FDR,
                    "recall_lower_pts": 100 * MARGIN_RECALL},
        "tests": {"primaries": ["M1a_weighted_bh_vs_bh", "M3_discovered_strata_vs_bh"],
                  "family_size": FAMILY_SIZE,
                  "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED, "unit": "session_key cluster", "paired": True,
                                "bound_rng": "SeedSequence(seed) with spawn key crc32(condition name)"},
                  "holm_alpha": HOLM_ALPHA, "tie_rule": "ties pass"},
        "estimand": "mean per-replicate recall (and DGP-FDR, null failure) over agent sessions, all tasks and passes "
                    "of a session resampled together",
        "dropped_families": {"M2_thresholdout": extra["m2_decision"]},
    }


def write_config(cfg: Dict[str, Any]) -> None:
    artifact("config").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_dev_summary(curve: pd.DataFrame, cfg: Dict[str, Any], analysis_md: Optional[str],
                      diag: Optional[Dict[str, Any]] = None) -> None:
    if diag is None:
        diag = diagnostics("cache_dev", "index_dev")
    lines = ["# Guardrail offline replay, dev phase (exploratory)", "",
             "Frozen dev choices. Constraints, each observed null failure <= 5%: rep deep_confounded_null_mart, rep "
             "deep_hidden_driver_null_mart, and the dev ORIG confounded-null replicates. Objective: max mean rep recall "
             "over the four signal tasks. kappa for M1 by the same objective.", "",
             "| method | frozen level | dev max rep null failure | dev ORIG null failure | dev mean recall (signal) |",
             "|---|---|---|---|---|"]
    for m in METHODS:
        c = cfg["methods"].get(m)
        if c is None:
            lines.append(f"| {m} | none meets the constraints | | | |")
        else:
            lines.append(f"| {m} | {c['level']:.4g} | {c['dev_max_null_failure']:.3f} | {c['dev_orig_null_failure']:.3f} | "
                         f"{c['dev_mean_recall_signal_tasks']:.3f} |")
    lines += ["", f"M1 kappa (frozen): {cfg['kappa']}", "",
              "## Per task at the frozen levels (dev rep replicates)", ""]
    lines.append("| method | task | null failure | mean recall | mean DGP-FDR |")
    lines.append("|---|---|---|---|---|")
    for m in METHODS:
        c = cfg["methods"].get(m)
        if c is None:
            continue
        for t in TASKS:
            r = curve[(curve.method == m) & (curve.task == t) & (np.isclose(curve.level, c["level"]))]
            if r.empty:
                continue
            r = r.iloc[0]
            lines.append(f"| {m} | {t} | {r.null_failure_rate:.3f} | {r.mean_recall:.3f} | {r.mean_dgp_fdr:.3f} |")
    pw = cfg["power"]
    lines += ["", "## Decisions and changes", ""]
    lines.append("- Conditions changed after dev results were seen (user decision on safety): the null-failure win "
                 "conditions are absolute (candidate observed null failure <= 5% on each of rep confounded, rep hidden-driver "
                 "and orig confounded null). The paired gaps against BH are secondary and descriptive. This was decided "
                 "after dev results were seen.")
    for entry in DECISION_LOG[1:]:
        lines.append(f"- {entry['change']}: {entry['detail']} Reason: {entry['reason']} ({entry['timing']}).")
    for name, d in cfg.get("dropped_families", {}).items():
        lines.append(f"- {name}: {d['decision']}.")
        lines += [f"  - {reason}" for reason in d["reasons"]]
        lines.append(f"  - evidence: {d['evidence']}")
    lines += ["", "## Power calculation (dev session-level SD, frozen levels)", "",
              f"Unit: session (cluster). Sessions needed for 80% power to detect +5 pts at one-sided alpha 0.025: "
              f"{pw['n_signal_sessions']} (feasible with the {cfg['replicates']['test_streams']} test sessions: "
              f"{cfg['replicates']['power_feasible']}). Test passes: {cfg['replicates']['test_passes']}, giving "
              f"{cfg['replicates']['test_replicates_per_task']} replicates per task (at least {NULL_MIN_REPLICATES} for null tasks).", "",
              "| paired difference | session SD | sessions for 80% power |", "|---|---|---|"]
    for k, v in pw["per_task"].items():
        lines.append(f"| {k} | {v['session_sd']:.3f} | {v['n_sessions_for_80pct']} |")
    lines += ["", "## Holdout SQL failures and discovered strata (dev)", "", format_diagnostics(diag)]
    for name in ("parity", "power_md"):
        path = artifact(name) if not SMOKE else None
        if path is not None and path.exists():
            lines += ["", f"## Supplement: {path.name}", "", path.read_text(encoding="utf-8").strip()]
    if analysis_md:
        lines += ["", "## Frozen config applied to dev (validation of the pipeline only)", "", analysis_md]
    artifact("dev_summary").write_text("\n".join(lines) + "\n", encoding="utf-8")


def pass2(jobs: int) -> None:
    split = pd.read_csv(artifact("split"))
    index = pd.read_csv(artifact("index_dev"))
    curve, orig_null = sweep(jobs)
    curve.to_csv(artifact("curve"), index=False)
    orig_null.to_csv(artifact("curve_orig"), index=False)
    choice = _choose_levels(curve, orig_null)
    choice["orig_null_replicates"] = int(((index.kind == "orig") & (index.task == NULL_CONF)).sum())
    if choice["kappa"] is None:
        raise SystemExit("no weighted_bh kappa meets the safety constraints on dev")
    levels = {m: (choice["methods"][m]["level"] if choice["methods"].get(m) else None) for m in METHODS}
    labels = labels_from_levels(levels, choice["kappa"])
    dev_outcomes = frozen_outcomes("cache_dev", "index_dev", labels, jobs)
    thr_path = artifact("thresholdout_json")
    if not thr_path.exists():
        raise SystemExit(f"missing {thr_path.name}; run scripts/thresholdout_power.py first")
    thr = json.loads(thr_path.read_text(encoding="utf-8"))
    if abs(float(thr["bh_level"]) - float(levels["bh"])) > 1e-12:
        raise SystemExit(f"{thr_path.name} was computed at BH level {thr['bh_level']}, but the frozen BH level is "
                         f"{levels['bh']}; rerun scripts/thresholdout_power.py")
    rep = dev_outcomes[dev_outcomes.kind == "rep"]

    def pooled_recall(method: str) -> float:
        return float(rep[(rep.method == method) & rep.task.isin(SIGNAL_TASKS)].recall.mean())

    m2 = m2_decision(thr, pooled_recall("bh_discovered_strata_xfit"), pooled_recall("bh"))
    power_levels = dict(levels)
    power_levels["_kappa"] = choice["kappa"]
    power = power_calculation(dev_outcomes, power_levels)
    n_test_streams = _n_streams(split, "test")
    n_per_task = max(power["n_signal_sessions"] * DEV_PASSES, NULL_MIN_REPLICATES)
    n_test_passes = int(math.ceil(n_per_task / n_test_streams))
    extra = {"orig_sharing": orig_sharing(split),
             "holdout_sql_failures_dev": int(index["n_holdout_sql_failed"].fillna(0).sum()),
             "m2_decision": m2}
    cfg = build_config(choice, power, _n_streams(split, "dev"), n_test_streams, n_test_passes, artifact("split"), extra)
    write_config(cfg)
    diag = diagnostics("cache_dev", "index_dev")
    write_dev_summary(curve, cfg, None, diag)
    print(f"wrote {artifact('config').name}, {artifact('curve').name}, {artifact('curve_orig').name}, "
          f"{artifact('dev_summary').name}", flush=True)


def load_config() -> Dict[str, Any]:
    path = artifact("config")
    if not path.exists():
        raise SystemExit(f"missing {path.name}; run pass 2 first")
    return json.loads(path.read_text(encoding="utf-8"))


def cfg_levels(cfg: Dict[str, Any]) -> Dict[str, Optional[float]]:
    return {m: (cfg["methods"][m]["level"] if cfg["methods"].get(m) else None) for m in METHODS}


def analyse_dev(jobs: int) -> None:
    cfg = load_config()
    labels = labels_from_levels(cfg_levels(cfg), cfg["kappa"])
    outcomes = frozen_outcomes("cache_dev", "index_dev", labels, jobs)
    res = analyse(outcomes, cfg)
    res["diagnostics"] = diagnostics("cache_dev", "index_dev")
    md = format_analysis(res)
    artifact("dev_analysis").write_text(json.dumps(res, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8")
    curve = pd.read_csv(artifact("curve"))
    write_dev_summary(curve, cfg, md + "\n\n" + format_diagnostics(res["diagnostics"]), res["diagnostics"])
    print(md, flush=True)


# ----------------------------------------------------------------------------- phase guard and test phase
def protocol_frozen() -> Tuple[bool, str]:
    """True only if the protocol exists and git HEAD holds exactly the working-tree bytes."""
    if not PROTOCOL.exists():
        return False, f"{PROTOCOL.relative_to(REPO)} does not exist"
    rel = str(PROTOCOL.relative_to(REPO))
    head = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{rel}"], capture_output=True)
    if head.returncode != 0:
        return False, f"{rel} is not committed in git HEAD"
    if head.stdout != PROTOCOL.read_bytes():
        return False, f"{rel} differs from git HEAD"
    return True, "protocol frozen"


def config_matches_protocol() -> Tuple[bool, str]:
    """The frozen config's sha256 must equal the one line 'frozen_config_sha256: <hex>' in the protocol."""
    cfg_path = artifact("config")
    if not cfg_path.exists():
        return False, f"{cfg_path.name} does not exist"
    found = re.findall(r"^frozen_config_sha256:[ \t]*([0-9a-f]{64})[ \t]*$", PROTOCOL.read_text(encoding="utf-8"), re.MULTILINE)
    if len(found) != 1:
        return False, f"protocol must contain exactly one frozen_config_sha256 line; found {len(found)}"
    if sha256_file(cfg_path) != found[0]:
        return False, "frozen config sha256 differs from the protocol"
    return True, "frozen config matches the protocol"


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)


def check_frozen_inputs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Refuse unless the code, the replay script, the config and the split are committed and clean, and every input
    the config pins has the recorded sha256. Returns git HEAD, code shas and the config sha for test_json."""
    code_files = sorted(p for p in (REPO / "signalguard").glob("*.py"))
    code_rel = [str(p.relative_to(REPO)) for p in code_files] + ["scripts/replay_guardrails.py"]
    rel_all = code_rel + [str(artifact("config").relative_to(REPO)), str(artifact("split").relative_to(REPO))]
    for rel in rel_all:
        if _git("ls-files", "--error-unmatch", rel).returncode != 0:
            raise FrozenInputError(f"frozen input not committed: {rel}")
        if _git("status", "--porcelain", "--", rel).stdout.strip():
            raise FrozenInputError(f"frozen input modified or untracked: {rel}")
    pins = cfg["sha256"]
    actual = {
        "session_split": sha256_file(artifact("split")), "priors_A": sha256_file(PRIOR_JSONS[0]),
        "priors_B": sha256_file(PRIOR_JSONS[1]), "prompts_bundle_file": sha256_file(PROMPTS_JSON),
        "schema_dump": sha256_file(SCHEMA_JSON), "stage2_jsonl": sha256_file(STUDIES["Stage 2"]),
        "stage3_jsonl": sha256_file(STUDIES["Stage 3"]),
    }
    for k, v in actual.items():
        if pins.get(k) != v:
            raise FrozenInputError(f"sha256 mismatch for {k}: config {pins.get(k)} vs file {v}")
    prompts = json.loads(PROMPTS_JSON.read_text(encoding="utf-8"))
    if pins.get("prompts_bundle_bundle_sha256") != prompts["bundle_sha256"]:
        raise FrozenInputError("sha256 mismatch for prompts bundle_sha256")
    head = _git("rev-parse", "HEAD").stdout.strip()
    return {"git_head": head, "code_sha256": {r: sha256_file(REPO / r) for r in code_rel},
            "config_sha256": sha256_file(artifact("config")), "pinned_input_sha256": actual}


def run_test(jobs: int) -> None:
    existing = test_outputs_exist()
    if existing:
        sys.exit(f"refusing --phase test: test artefacts already exist (run once only): {', '.join(existing)}")
    cfg = load_config()
    frozen = check_frozen_inputs(cfg)
    split = pd.read_csv(artifact("split"))
    test_streams = split[split.split == "test"].sort_values("session_key").reset_index(drop=True)
    if len(test_streams) != cfg["replicates"]["test_streams"]:
        raise SystemExit(f"test stream count {len(test_streams)} differs from the config "
                         f"({cfg['replicates']['test_streams']})")
    dev_orig = set(split[split.split == "dev"].session_key)
    test_orig = set(test_streams.session_key)
    if dev_orig & test_orig:
        raise SystemExit(f"orig session keys overlap between dev and test: {sorted(dev_orig & test_orig)[:5]}")
    # run-once sentinel, written before any test replicate is computed
    artifact("test_started").write_text(json.dumps({
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": frozen["git_head"], "config_sha256": frozen["config_sha256"]}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    global SESSIONS
    sessions = load_sessions()
    SESSIONS = {r["session_key"]: r for r in sessions}
    run_pass1(test_streams, cfg["replicates"]["test_passes"], TEST_SEEDS, True, jobs, "cache_test", "index_test",
              strict=True)
    labels = labels_from_levels(cfg_levels(cfg), cfg["kappa"])
    outcomes = frozen_outcomes("cache_test", "index_test", labels, jobs)
    res = analyse(outcomes, cfg)
    diag = diagnostics("cache_test", "index_test")
    md = format_analysis(res) + "\n\n" + format_diagnostics(diag)
    res["run"] = {"frozen": frozen, "test_streams": int(len(test_streams)), "test_passes": cfg["replicates"]["test_passes"],
                  "holdout_sql_failures_test": int(sum(r["holdout_sql_failed"] for r in diag["holdout_sql_failures"])),
                  "diagnostics": diag, "orig_session_keys_disjoint_from_dev": True,
                  "orig_sharing": cfg["orig_sharing"], "started_sentinel": "Data/guardrail_test_started.json",
                  "seed_range": list(TEST_SEEDS), "seed_range_exhaustion": "error"}
    artifact("test_json").write_text(json.dumps(res, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8")
    artifact("test_summary").write_text("# Guardrail offline test (confirmatory)\n\n" + md + "\n", encoding="utf-8")
    print(md, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["dev", "test"], default="dev")
    ap.add_argument("--passes", type=int, default=DEV_PASSES)
    ap.add_argument("--limit", type=int, default=None, help="pass 1 replicates to run (smoke test, writes *_smoke* files)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--pass2-only", action="store_true")
    ap.add_argument("--analyse-dev", action="store_true")
    args = ap.parse_args()
    _set_globals(smoke=args.limit is not None)

    if args.phase == "test":
        if args.limit is not None:
            sys.exit("refusing --phase test with --limit (test runs are never smoke runs)")
        existing = test_outputs_exist()
        if existing:
            sys.exit(f"refusing --phase test: test artefacts already exist (run once only): {', '.join(existing)}")
        ok, why = protocol_frozen()
        if not ok:
            sys.exit(f"refusing --phase test: {why}")
        ok, why = config_matches_protocol()
        if not ok:
            sys.exit(f"refusing --phase test: {why}")
        run_test(args.jobs)
        return

    if args.analyse_dev:
        analyse_dev(args.jobs)
        return

    global SESSIONS
    sessions = load_sessions()
    split = make_split(sessions)
    SESSIONS = {r["session_key"]: r for r in sessions}
    if not args.pass2_only:
        dev = split[split.split == "dev"].sort_values("session_key").reset_index(drop=True)
        run_pass1(dev, args.passes, DEV_SEEDS, True, args.jobs, "cache_dev", "index_dev", limit=args.limit)
    pass2(args.jobs)


if __name__ == "__main__":
    main()

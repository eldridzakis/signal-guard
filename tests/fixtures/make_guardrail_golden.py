"""Writes tests/fixtures/guardrail_golden.json: values of the existing guardrail tasks at a committed revision.

Run it on a checkout of HEAD, so the fixture pins what the committed code computes:

    git worktree add --detach <tmp> HEAD
    PYTHONPATH=<tmp> python tests/fixtures/make_guardrail_golden.py --source-root <tmp>

Only functions that exist at HEAD are used. tests/test_guardrail_golden.py recomputes the same values on the
working tree (compute(REPO)) and compares canonical JSON exactly.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "guardrail_golden.json"
WAREHOUSE_TASKS = ("deep_confounded_null_mart", "deep_seeded_multisignal_mart")
WAREHOUSE_SEEDS = (42, 2001)
# (task, count): the first `count` records by session_key per task, see select_transcripts
TRANSCRIPT_QUOTA = (("deep_confounded_null_mart", 3), ("deep_seeded_multisignal_mart", 2))
CACHES = ("Data/stage2_live_cache.jsonl", "Data/stage3_live_cache.jsonl")
INPUTS = (
    "Data/LC_defaults_loanStats_with_random_parition.csv.gz",
    "Data/guardrail_priors_A.json",
    "Data/guardrail_priors_B.json",
    "Data/guardrail_schema_dump.json",
) + CACHES
SQL_BLOCK = re.compile(r"```sql", re.IGNORECASE)


def canon(x):
    """Plain Python containers and scalars, so json.dumps is exact (floats use repr; NaN stays 'NaN')."""
    if isinstance(x, dict):
        return {str(k): canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    if isinstance(x, np.ndarray):
        return canon(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def dumps(x) -> str:
    return json.dumps(canon(x), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def array_digest(a) -> str:
    a = np.ascontiguousarray(a)
    return _sha(f"{a.dtype.str}|{a.shape}|".encode() + a.tobytes())


def frame_digest(df) -> str:
    """Column names, dtypes and values. Numeric columns hash their bytes; other columns hash their text.

    String columns are labelled 'str', the dtype pandas 3 gives them. pandas 2 (the Python 3.10 CI jobs) holds them as
    object, so an object column of strings takes the same label. Values and order hash the same under both.
    """
    h = hashlib.sha256(dumps(list(df.columns)).encode())
    for c in df.columns:
        col = df[c]
        arr = col.to_numpy()
        label = "str" if col.dtype == object and pd.api.types.infer_dtype(col, skipna=True) == "string" else str(col.dtype)
        h.update(f"|{c}|{label}|{len(col)}|".encode())
        if arr.dtype.kind in "biufc":
            h.update(np.ascontiguousarray(arr).tobytes())
        else:
            h.update("\x1f".join(str(v) for v in arr.tolist()).encode("utf-8"))
    return h.hexdigest()


def select_transcripts(source_root: Path) -> list:
    """Per task, the first records by session_key whose transcript has SQL and whose reported_findings is non-empty.

    Findings are required so the holdout evaluation is exercised; both tasks are represented so planted-signal
    scoring (is_dgp_true, matched signal ids) is covered as well as the null.
    """
    recs = []
    for rel in CACHES:
        for line in (source_root / rel).read_text(encoding="utf-8").splitlines():
            if line.strip():
                recs.append(json.loads(line))
    out = []
    for task, k in TRANSCRIPT_QUOTA:
        cand = [
            r for r in recs
            if r.get("task_name") == task
            and r.get("reported_findings")
            and any(m.get("role") == "assistant" and SQL_BLOCK.search(m.get("content") or "") for m in r.get("transcript", []))
        ]
        cand.sort(key=lambda r: r["session_key"])
        out += cand[:k]
    return out


def compute(source_root) -> dict:
    """All golden values, computed with the signalguard package found under source_root."""
    source_root = Path(source_root).resolve()
    sys.path.insert(0, str(source_root))
    import signalguard
    from signalguard import deep_exploration_benchmark as D

    loaded = Path(signalguard.__file__).resolve()
    if not loaded.is_relative_to(source_root):
        raise RuntimeError(f"signalguard loaded from {loaded}, not from {source_root}")

    inputs = {rel: _sha((source_root / rel).read_bytes()) for rel in INPUTS}

    warehouses = {}
    for task in WAREHOUSE_TASKS:
        for seed in WAREHOUSE_SEEDS:
            wh = D.build_deep_exploration_warehouse(task, seed=seed)
            try:
                warehouses[f"{task}|seed={seed}"] = {
                    "n_explore": wh.n_explore,
                    "n_holdout": wh.n_holdout,
                    "primary_control": wh.primary_control,
                    "train_df": frame_digest(wh.train_df),
                    "holdout_df": frame_digest(wh.holdout_df),
                    "train_true_p": array_digest(wh.train_true_p),
                    "holdout_true_p": array_digest(wh.holdout_true_p),
                    "ground_truth_signals": canon(wh.ground_truth_signals),
                }
            finally:
                wh.close()

    transcripts = []
    for rec in select_transcripts(source_root):
        wh = D.build_deep_exploration_warehouse(rec["task_name"], seed=int(rec["seed"]))
        try:
            rescored = D.rescore_cached_session_sql_stream(wh, rec)
            # contrasts are replaced by the tracker's output only when queries ran; guard against the cached fallback
            assert rescored["m_queries"] > 0, rec["session_key"]
            ev = D.evaluate_deep_session_on_holdout(wh, rescored)
            assert ev["n_reported"] > 0, rec["session_key"]  # otherwise the holdout scoring is not exercised
        finally:
            wh.close()
        transcripts.append({
            "session_key": rec["session_key"],
            "task_name": rec["task_name"],
            "seed": int(rec["seed"]),
            "arm": rec["arm"],
            "m_queries": rescored["m_queries"],
            "evaluate": canon(ev),
            "contrasts": canon(rescored["contrasts"]),
        })

    return {"inputs": inputs, "warehouses": warehouses, "transcripts": transcripts}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-root", type=Path, required=True, help="checkout of the committed code (HEAD worktree)")
    ap.add_argument("--out", type=Path, default=FIXTURE)
    args = ap.parse_args()
    data = compute(args.source_root)
    args.out.write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(data['warehouses'])} warehouses, {len(data['transcripts'])} transcripts)")


if __name__ == "__main__":
    main()

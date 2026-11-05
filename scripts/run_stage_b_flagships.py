"""Runner for Phase 2 Stage B Flagships (Claude Sonnet 5.5 and GPT-6.1 Sol)."""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from signalguard.phase2_benchmark import (
    PHASE2_TASKS,
    Phase2SQLWarehouse,
    Phase2InteractiveAgentRunner,
    DecoupledHoldoutAuditor,
    Phase2TraceCache,
)
import pandas as pd


def run_model_benchmark(model_name: str, cache_path: Path, summary_csv: Path, seeds=[42, 59, 76], max_turns=8):
    cache = Phase2TraceCache(cache_path=str(cache_path))
    tasks = list(PHASE2_TASKS.keys())
    arms = ["unassisted", "bonferroni", "benjamini_hochberg", "signalguard"]
    total_runs = len(tasks) * len(arms) * len(seeds)

    print("\n" + "=" * 76, flush=True)
    print(f"  Starting Phase 2 Evaluation: {model_name.upper()} ({total_runs} sessions)", flush=True)
    print("=" * 76, flush=True)

    completed_records = []
    run_idx = 0

    for task in tasks:
        for arm in arms:
            for seed in seeds:
                run_idx += 1
                prefix = f"[{run_idx:02d}/{total_runs:02d}] {task[:18]} | {arm[:12]} | seed={seed}"

                # Check cache
                cached = cache.get(task=task, arm=arm, model=model_name, seed=seed)
                if cached is not None:
                    print(f"  {prefix} -> CACHED (FDR={cached.get('empirical_fdr', 0):.1f}%, F1={cached.get('discovery_f1', 0):.2f})", flush=True)
                    completed_records.append(cached)
                    continue

                wh = Phase2SQLWarehouse(task_name=task, seed=seed)
                runner = Phase2InteractiveAgentRunner(
                    warehouse=wh,
                    arm=arm,
                    model_name=model_name,
                    max_turns=max_turns,
                )

                try:
                    session_res = runner.run_session(dry_run=False)
                    evaluator = DecoupledHoldoutAuditor(warehouse=wh, alpha=0.05)
                    audit = evaluator.evaluate_reported_findings(session_res["reported_findings"])

                    record = {
                        "task": task,
                        "arm": arm,
                        "model": model_name,
                        "seed": seed,
                        "queries_executed": session_res["queries_executed"],
                        "n_reported": audit["n_reported"],
                        "n_replicated": audit["n_replicated"],
                        "n_failed": audit["n_failed"],
                        "empirical_fdr": audit["empirical_fdr"],
                        "precision": audit["precision"],
                        "signal_recall": audit["signal_recall"],
                        "discovery_f1": audit["discovery_f1"],
                        "reported_findings": session_res["reported_findings"],
                        "audit_details": audit["audit_details"],
                        "query_history": session_res.get("query_history", []),
                        "messages": session_res.get("messages", []),
                    }

                    cache.put(record)
                    completed_records.append(record)

                    print(
                        f"  {prefix} -> Queries: {record['queries_executed']} | "
                        f"Reported: {record['n_reported']} | "
                        f"Replicated: {record['n_replicated']} | "
                        f"FDR: {record['empirical_fdr']:.1f}% | "
                        f"Recall: {record['signal_recall']:.1f}% | "
                        f"F1: {record['discovery_f1']:.2f}",
                        flush=True,
                    )
                except Exception as e:
                    print(f"  {prefix} -> ERROR: {str(e)}", flush=True)

    if completed_records:
        df_all = pd.DataFrame(completed_records)
        summary = df_all.groupby(["model", "task", "arm"], as_index=False).agg({
            "queries_executed": "mean",
            "n_reported": "mean",
            "n_replicated": "mean",
            "empirical_fdr": "mean",
            "signal_recall": "mean",
            "discovery_f1": "mean",
            "seed": "count",
        }).rename(columns={"seed": "completed_splits"})

        summary_csv.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(summary_csv, index=False)
        print(f"\nSaved summary to: {summary_csv}", flush=True)
        print(summary.to_string(index=False), flush=True)

    return completed_records


def main():
    cache_path = REPO_ROOT / "Data" / "phase2_v2_contrast_cache.jsonl"
    
    # 1. Claude Sonnet 5.5
    sonnet_csv = REPO_ROOT / "Data" / "phase2_v2_contrast_sonnet_summary.csv"
    run_model_benchmark("claude-sonnet-5-5", cache_path, sonnet_csv)

    # 2. GPT-6.1 Sol
    sol_csv = REPO_ROOT / "Data" / "phase2_v2_contrast_sol_summary.csv"
    run_model_benchmark("gpt-6.1-sol", cache_path, sol_csv)


if __name__ == "__main__":
    main()

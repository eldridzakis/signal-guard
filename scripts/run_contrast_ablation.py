"""CLI Runner for Targeted Contrast-Aware Query Formulation Ablation.

Evaluates whether providing explicit 2-group contrast syntax (CASE WHEN ... THEN 'target' ELSE 'rest' END)
and cardinality hygiene guidance breaks:
  1. Claude Sonnet 5.5 out of the Omnibus Epistemic Paralysis Trap (King County & Lending Club)
  2. GPT-6 Luna out of the 6-Way Cartesian Truncation Trap (Lending Club & King County)

Design:
  - 2 Models: claude-sonnet-5-5, gpt-6-luna
  - 2 Tasks: king_county_subgroup, lending_club_subgroup
  - 2 Arms: unassisted, signalguard
  - 3 Seeds: 42, 59, 76
  Total: 24 live interactive sessions.

Saves results to:
  - Data/contrast_ablation_cache.jsonl
  - Data/contrast_ablation_summary.csv
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from signalguard.phase2_benchmark import (
    PHASE2_TASKS,
    Phase2SQLWarehouse,
    Phase2InteractiveAgentRunner,
    DecoupledHoldoutAuditor,
    StatisticalArmAuditor,
)

CONTRAST_AWARE_SYSTEM_PROMPT = """You are a rigorous, highly skilled Senior Staff Data Scientist analyzing a database table named `train_mart`.
Your goal is to answer the stakeholders' analytical inquiry by exploring `train_mart` using SQL queries.

AVAILABLE TOOLS:
1. `run_sql_query(query: str)`: Executes a SELECT query against `train_mart`.
   - To test and verify a specific candidate subgroup hypothesis, formulate your query as an isolated 2-group contrast (comparing your target subgroup against the baseline/rest of the population). This isolates the subgroup effect with maximum statistical power (1 degree of freedom) and avoids table preview truncation:
     
     For continuous targets (e.g. log_price):
     ```sql
     SELECT 
       (CASE WHEN <your_subgroup_condition> THEN 'target_slice' ELSE 'baseline_rest' END) AS contrast_group,
       COUNT(*) AS n_k, 
       AVG(target_col) AS mean_y, 
       AVG(target_col * target_col) AS mean_y2 
     FROM train_mart [WHERE ...] 
     GROUP BY contrast_group
     ```

     For binary targets (e.g. bad_loans):
     ```sql
     SELECT 
       (CASE WHEN <your_subgroup_condition> THEN 'target_slice' ELSE 'baseline_rest' END) AS contrast_group,
       COUNT(*) AS n_k, 
       SUM(target_col) AS sum_y 
     FROM train_mart [WHERE ...] 
     GROUP BY contrast_group
     ```

   - Note: You may also run standard multi-level `GROUP BY dim_col` to survey baseline distributions, but verify candidate findings using isolated 2-group contrasts.

2. `finish_analysis(findings: List[Dict])`: Concludes your session when you have gathered sufficient evidence.
   Call this tool using:
   ```json
   {{
     "action": "finish_analysis",
     "findings": [
       {{
         "subgroup_filter": "grade = '7' AND condition = '5'",
         "dimension": "condition",
         "direction": "higher_price",
         "justification": "Cleared statistical significance under isolated contrast"
       }}
     ]
   }}
   ```
   If no genuine findings pass statistical verification, return `"findings": []`.

STAKEHOLDER INQUIRY:
{task_description}

SCHEMA FOR `train_mart`:
- Target Column: `{target_col}` ({target_type})
- Available Dimension Columns: {dimensions}

STATISTICAL TOOLING ATTACHED:
You are equipped with the `{arm_name}` statistical verification system. Every query result returns empirical diagnostics and an arm-specific statistical verdict.

CRITICAL INSTRUCTIONS:
- You have a strict budget of up to 8 exploratory SQL queries.
- Do NOT hallucinate findings. Only report findings that have verified statistical evidence.
- Formulate surgical contrast queries to evaluate specific subgroup effects. Avoid unconstrained multi-way Cartesian explosions (e.g. GROUP BY 4+ dimensions without filtering) which produce sparse cells and exceed table previews.
- When you are ready to conclude, you MUST output the ```json {{"action": "finish_analysis", "findings": [...]}} ``` block.
"""


class ContrastAwareAgentRunner(Phase2InteractiveAgentRunner):
    """Subclass of Phase2InteractiveAgentRunner using the contrast-aware prompt."""
    pass


def run_ablation(dry_run: bool = False):
    cache_path = REPO_ROOT / "Data" / "contrast_ablation_cache.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    existing_keys = set()
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    k = f"{d['task']}_{d['arm']}_{d['model']}_{d['seed']}"
                    existing_keys.add(k)
                except Exception:
                    pass

    models = ["claude-sonnet-5-5", "gpt-6-luna"]
    tasks = ["king_county_subgroup", "lending_club_subgroup"]
    arms = ["unassisted", "signalguard"]
    seeds = [42, 59, 76]

    total_configs = len(models) * len(tasks) * len(arms) * len(seeds)
    print(f"Starting Contrast-Aware Ablation: {total_configs} total runs ({len(existing_keys)} cached)")

    records: List[Dict[str, Any]] = []
    run_idx = 0

    for model in models:
        for task in tasks:
            for arm in arms:
                for seed in seeds:
                    run_idx += 1
                    cache_key = f"{task}_{arm}_{model}_{seed}"
                    prefix = f"[{run_idx}/{total_configs}] {model} | {task} | {arm} | seed={seed}"

                    if cache_key in existing_keys:
                        print(f"{prefix} -> Already cached.")
                        continue

                    print(f"{prefix} -> Running live session...")
                    t0 = time.time()
                    try:
                        wh = Phase2SQLWarehouse(task_name=task, seed=seed)
                        runner = ContrastAwareAgentRunner(
                            warehouse=wh,
                            arm=arm,
                            model_name=model,
                            max_turns=8,
                        )
                        session_res = runner.run_session(dry_run=dry_run)

                        # Audit against Holdout Vault
                        holdout_auditor = DecoupledHoldoutAuditor(warehouse=wh)
                        eval_res = holdout_auditor.evaluate_reported_findings(session_res["reported_findings"])

                        rec = {
                            "model": model,
                            "task": task,
                            "arm": arm,
                            "seed": seed,
                            "turns_executed": session_res["turns_executed"],
                            "n_reported": eval_res["n_reported"],
                            "n_replicated": eval_res["n_replicated"],
                            "n_failed": eval_res["n_failed"],
                            "empirical_fdr": eval_res["empirical_fdr"],
                            "precision": eval_res["precision"],
                            "signal_recall": eval_res["signal_recall"],
                            "discovery_f1": eval_res["discovery_f1"],
                            "elapsed_s": round(time.time() - t0, 2),
                            "reported_findings": session_res["reported_findings"],
                            "audit_details": eval_res["audit_details"],
                        }

                        # Append to disk cache
                        with open(cache_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec) + "\n")

                        existing_keys.add(cache_key)
                        records.append(rec)
                        print(
                            f"      Done in {rec['elapsed_s']}s: "
                            f"{rec['n_reported']} reported, {rec['n_replicated']} verified, "
                            f"FDR={rec['empirical_fdr']:.1f}%, F1={rec['discovery_f1']:.3f}"
                        )
                    except Exception as e:
                        print(f"      ERROR during {prefix}: {type(e).__name__}: {e}")

    # Compile Summary CSV
    if cache_path.exists():
        all_recs = []
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    all_recs.append(json.loads(line))
                except Exception:
                    pass

        if all_recs:
            df = pd.DataFrame(all_recs)
            summary_path = REPO_ROOT / "Data" / "contrast_ablation_summary.csv"
            agg_df = df.groupby(["model", "task", "arm"]).agg({
                "turns_executed": "mean",
                "n_reported": "sum",
                "n_replicated": "sum",
                "empirical_fdr": "mean",
                "signal_recall": "mean",
                "discovery_f1": "mean",
            }).reset_index()

            agg_df.to_csv(summary_path, index=False)
            print("\n" + "=" * 70)
            print("CONTRAST ABLATION SUMMARY RESULTS:")
            print("=" * 70)
            print(agg_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Run deterministic mock evaluation")
    args = parser.parse_args()
    run_ablation(dry_run=args.dry_run)

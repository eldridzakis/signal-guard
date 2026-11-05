"""Rescores all cached Stage 1, Stage 2, and Contrast Ablation runs using DecoupledHoldoutAuditor.

Zero LLM API calls are made ($0.00 spend).
Updates:
  - Data/phase2_stage1_cache.jsonl
  - Data/contrast_ablation_cache.jsonl
Generates:
  - Data/phase2_stage1_summary.csv         (gemini-3.5-flash-lite)
  - Data/phase2_stage1_haiku_summary.csv   (claude-haiku-5-5)
  - Data/phase2_stage1_luna_summary.csv    (gpt-6-luna)
  - Data/phase2_stage2_sonnet_summary.csv  (claude-sonnet-5-5)
  - Data/phase2_stage2_sol_summary.csv     (gpt-6.1-sol)
  - Data/phase2_stage2_gemma_summary.csv   (gemma-4-26b-a4b-it)
  - Data/contrast_ablation_summary.csv     (claude-sonnet-5-5 & gpt-6-luna)
"""

import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from signalguard.phase2_benchmark import (
    Phase2SQLWarehouse,
    DecoupledHoldoutAuditor,
)
STAGE1_CACHE_PATH = REPO_ROOT / "Data" / "phase2_stage1_cache.jsonl"
CONTRAST_CACHE_PATH = REPO_ROOT / "Data" / "contrast_ablation_cache.jsonl"
CONTRAST_SUMMARY_PATH = REPO_ROOT / "Data" / "contrast_ablation_summary.csv"

STAGE_MODEL_MAP = {
    "gemini-3.5-flash-lite": REPO_ROOT / "Data" / "phase2_stage1_summary.csv",
    "claude-haiku-5-5": REPO_ROOT / "Data" / "phase2_stage1_haiku_summary.csv",
    "gpt-6-luna": REPO_ROOT / "Data" / "phase2_stage1_luna_summary.csv",
    "claude-sonnet-5-5": REPO_ROOT / "Data" / "phase2_stage2_sonnet_summary.csv",
    "gpt-6.1-sol": REPO_ROOT / "Data" / "phase2_stage2_sol_summary.csv",
    "gemma-4-26b-a4b-it": REPO_ROOT / "Data" / "phase2_stage2_gemma_summary.csv",
}


def rescore_all():
    warehouses: Dict[Tuple[str, int], Phase2SQLWarehouse] = {}

    def get_warehouse(task: str, seed: int) -> Phase2SQLWarehouse:
        key = (task, seed)
        if key not in warehouses:
            warehouses[key] = Phase2SQLWarehouse(task_name=task, seed=seed)
        return warehouses[key]

    # 1. Rescore Phase 2 Stage 1 & Stage 2 Cache
    if STAGE1_CACHE_PATH.exists():
        records = []
        with open(STAGE1_CACHE_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        print(f"Loaded {len(records)} cached session runs from {STAGE1_CACHE_PATH}")
        rescored_records = []

        for i, rec in enumerate(records, 1):
            task = rec["task"]
            arm = rec["arm"]
            seed = rec["seed"]
            model = rec.get("model", "gemini-3.5-flash-lite")
            findings = rec.get("reported_findings", [])

            wh = get_warehouse(task, seed)
            auditor = DecoupledHoldoutAuditor(warehouse=wh, alpha=0.05)
            audit = auditor.evaluate_reported_findings(findings)

            rec["n_reported"] = audit["n_reported"]
            rec["n_replicated"] = audit["n_replicated"]
            rec["n_failed"] = audit["n_failed"]
            rec["empirical_fdr"] = audit["empirical_fdr"]
            rec["precision"] = audit["precision"]
            rec["signal_recall"] = audit["signal_recall"]
            rec["discovery_f1"] = audit["discovery_f1"]
            rec["audit_details"] = audit["audit_details"]

            rescored_records.append(rec)

        # Write updated cache
        with open(STAGE1_CACHE_PATH, "w", encoding="utf-8") as f:
            for r in rescored_records:
                f.write(json.dumps(r) + "\n")
        print(f"Saved {len(rescored_records)} rescored records to {STAGE1_CACHE_PATH}")

        # Generate per-model summary CSVs
        df_all = pd.DataFrame(rescored_records)
        for model_name, out_path in STAGE_MODEL_MAP.items():
            df_model = df_all[df_all["model"] == model_name]
            if df_model.empty:
                print(f"No records found for model: {model_name}")
                continue

            summary = df_model.groupby(["task", "arm"], as_index=False).agg({
                "queries_executed": "mean",
                "n_reported": "mean",
                "n_replicated": "mean",
                "empirical_fdr": "mean",
                "signal_recall": "mean",
                "discovery_f1": "mean",
                "seed": "count",
            }).rename(columns={"seed": "completed_splits"})

            summary.to_csv(out_path, index=False)
            print(f"Saved summary for {model_name} to {out_path} ({len(summary)} rows)")

        # Print overall Gemini summary as primary
        df_gemini = df_all[df_all["model"] == "gemini-3.5-flash-lite"]
        if not df_gemini.empty:
            gem_summary = df_gemini.groupby(["task", "arm"], as_index=False).agg({
                "queries_executed": "mean",
                "n_reported": "mean",
                "n_replicated": "mean",
                "empirical_fdr": "mean",
                "signal_recall": "mean",
                "discovery_f1": "mean",
                "seed": "count",
            }).rename(columns={"seed": "completed_splits"})
            print("\n" + "=" * 86)
            print("  PHASE 2 SUMMARY: gemini-3.5-flash-lite")
            print("=" * 86)
            print(gem_summary.to_string(index=False))

    # 2. Rescore Contrast Ablation Cache
    if CONTRAST_CACHE_PATH.exists():
        records = []
        with open(CONTRAST_CACHE_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        print(f"\nLoaded {len(records)} cached runs from {CONTRAST_CACHE_PATH}")
        rescored_contrast = []

        for i, rec in enumerate(records, 1):
            task = rec["task"]
            arm = rec["arm"]
            seed = rec["seed"]
            findings = rec.get("reported_findings", [])

            wh = get_warehouse(task, seed)
            auditor = DecoupledHoldoutAuditor(warehouse=wh, alpha=0.05)
            audit = auditor.evaluate_reported_findings(findings)

            rec["n_reported"] = audit["n_reported"]
            rec["n_replicated"] = audit["n_replicated"]
            rec["n_failed"] = audit["n_failed"]
            rec["empirical_fdr"] = audit["empirical_fdr"]
            rec["precision"] = audit["precision"]
            rec["signal_recall"] = audit["signal_recall"]
            rec["discovery_f1"] = audit["discovery_f1"]
            rec["audit_details"] = audit["audit_details"]

            rescored_contrast.append(rec)

        # Write updated cache
        with open(CONTRAST_CACHE_PATH, "w", encoding="utf-8") as f:
            for r in rescored_contrast:
                f.write(json.dumps(r) + "\n")
        print(f"Saved {len(rescored_contrast)} rescored records to {CONTRAST_CACHE_PATH}")

        # Generate contrast ablation summary CSV
        df_contrast = pd.DataFrame(rescored_contrast)
        contrast_summary = df_contrast.groupby(["model", "task", "arm"], as_index=False).agg({
            "turns_executed": "mean",
            "n_reported": "sum",
            "n_replicated": "sum",
            "empirical_fdr": "mean",
            "signal_recall": "mean",
            "discovery_f1": "mean",
        })
        contrast_summary.to_csv(CONTRAST_SUMMARY_PATH, index=False)
        print(f"Saved contrast ablation summary to {CONTRAST_SUMMARY_PATH}")
        print("\n" + "=" * 86)
        print("  CONTRAST ABLATION SUMMARY")
        print("=" * 86)
        print(contrast_summary.to_string(index=False))


if __name__ == "__main__":
    rescore_all()

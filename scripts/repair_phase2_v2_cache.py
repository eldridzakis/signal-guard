"""Repair truncated Turn-9 conclusions and unfenced JSON parses in Phase 2 v2 cache,
then regenerate all Phase 2 v2 per-model and master summary CSVs.
"""

import json
import sys
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from signalguard.phase2_benchmark import (
    Phase2SQLWarehouse,
    Phase2InteractiveAgentRunner,
    DecoupledHoldoutAuditor,
)

CACHE_PATH = REPO_ROOT / "Data" / "phase2_v2_contrast_cache.jsonl"
SUMMARY_MAP = {
    "claude-sonnet-5-5": REPO_ROOT / "Data" / "phase2_v2_contrast_sonnet_summary.csv",
    "gpt-6.1-sol": REPO_ROOT / "Data" / "phase2_v2_contrast_sol_summary.csv",
    "gemini-3.5-flash-lite": REPO_ROOT / "Data" / "phase2_v2_contrast_gemini_summary.csv",
    "gpt-6-luna": REPO_ROOT / "Data" / "phase2_v2_contrast_luna_summary.csv",
    "claude-haiku-5-5": REPO_ROOT / "Data" / "phase2_v2_contrast_haiku_summary.csv",
}


def main() -> None:
    rows = [json.loads(line) for line in open(CACHE_PATH, "r", encoding="utf-8") if line.strip()]
    print(f"Loaded {len(rows)} sessions from {CACHE_PATH.name}")

    rescued_offline = 0
    repaired_live = 0

    for idx, r in enumerate(rows):
        if len(r.get("reported_findings", [])) > 0:
            continue

        msgs = r.get("messages", [])
        last_asst = msgs[-1]["content"] if msgs and msgs[-1]["role"] == "assistant" else ""

        # Check if existing final assistant turn already has a valid findings payload (including clean [])
        ok, findings = Phase2InteractiveAgentRunner._extract_findings_payload(last_asst)
        if ok:
            if len(findings) > 0:
                wh = Phase2SQLWarehouse(task_name=r["task"], seed=int(r["seed"]))
                audit = DecoupledHoldoutAuditor(warehouse=wh, alpha=0.05).evaluate_reported_findings(findings)
                r["reported_findings"] = findings
                r["n_reported"] = audit["n_reported"]
                r["n_replicated"] = audit["n_replicated"]
                r["n_failed"] = audit["n_failed"]
                r["empirical_fdr"] = audit["empirical_fdr"]
                r["precision"] = audit["precision"]
                r["signal_recall"] = audit["signal_recall"]
                r["discovery_f1"] = audit["discovery_f1"]
                r["audit_details"] = audit["audit_details"]
                rescued_offline += 1
                print(
                    f"  [OFFLINE RESCUE] Row {idx:3d} | {r['model']} | {r['task']} | {r['arm']} | s={r['seed']} "
                    f"-> {audit['n_replicated']}/{audit['n_reported']} rep, F1={audit['discovery_f1']:.3f}"
                )
            continue

        # Otherwise, final assistant turn was truncated at old max_tokens=1500; re-run Turn-9 synthesis
        wh = Phase2SQLWarehouse(task_name=r["task"], seed=int(r["seed"]))
        runner = Phase2InteractiveAgentRunner(
            warehouse=wh,
            arm=r["arm"],
            model_name=r["model"],
        )
        prefix_msgs = list(msgs[:-1]) if (msgs and msgs[-1]["role"] == "assistant") else list(msgs)
        final_prompt = (
            "Turn budget reached. Please finalize your report now by outputting ONLY your findings in this JSON format:\n"
            "```json\n{\n  \"action\": \"finish_analysis\",\n  \"findings\": [...]\n}\n```\n"
            "If no findings cleared statistical verification, output {\"action\": \"finish_analysis\", \"findings\": []}."
        )
        if prefix_msgs and prefix_msgs[-1]["role"] == "user" and "Turn budget reached" in prefix_msgs[-1]["content"]:
            prefix_msgs[-1] = {"role": "user", "content": final_prompt}
        else:
            prefix_msgs.append({"role": "user", "content": final_prompt})

        resp_text = runner._call_llm(prefix_msgs)
        ok_live, live_findings = runner._extract_findings_payload(resp_text)
        prefix_msgs.append({"role": "assistant", "content": resp_text})
        r["messages"] = prefix_msgs

        audit = DecoupledHoldoutAuditor(warehouse=wh, alpha=0.05).evaluate_reported_findings(live_findings)
        r["reported_findings"] = live_findings
        r["n_reported"] = audit["n_reported"]
        r["n_replicated"] = audit["n_replicated"]
        r["n_failed"] = audit["n_failed"]
        r["empirical_fdr"] = audit["empirical_fdr"]
        r["precision"] = audit["precision"]
        r["signal_recall"] = audit["signal_recall"]
        r["discovery_f1"] = audit["discovery_f1"]
        r["audit_details"] = audit["audit_details"]
        repaired_live += 1
        print(
            f"  [LIVE TURN-9 REPAIR] Row {idx:3d} | {r['model']} | {r['task']} | {r['arm']} | s={r['seed']} "
            f"-> ok={ok_live}, {audit['n_replicated']}/{audit['n_reported']} rep, FDR={audit['empirical_fdr']:.1f}%, F1={audit['discovery_f1']:.3f}"
        )

    # Write updated cache atomically
    tmp_path = CACHE_PATH.with_suffix(".jsonl.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp_path.replace(CACHE_PATH)
    print(f"\nUpdated {CACHE_PATH.name}: rescued_offline={rescued_offline}, repaired_live={repaired_live}")

    # Regenerate per-model summary CSVs and master summary CSV (preserving exact 80-row schema)
    df_all = pd.DataFrame(rows)
    per_model_dfs = []
    model_order = [
        "gemini-3.5-flash-lite",
        "gpt-6-luna",
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
        "gpt-6.1-sol",
    ]
    for model_name in model_order:
        csv_path = SUMMARY_MAP[model_name]
        mdf = df_all[df_all["model"] == model_name]
        summary = (
            mdf.groupby(["task", "arm"], as_index=False)
            .agg(
                {
                    "queries_executed": "mean",
                    "n_reported": "mean",
                    "n_replicated": "mean",
                    "empirical_fdr": "mean",
                    "signal_recall": "mean",
                    "discovery_f1": "mean",
                    "seed": "count",
                }
            )
            .rename(columns={"seed": "completed_splits"})
        )
        summary["model"] = model_name
        # Keep model-first column order in per-model CSVs if desired, and task-first in master CSV
        per_model_cols = [
            "model",
            "task",
            "arm",
            "queries_executed",
            "n_reported",
            "n_replicated",
            "empirical_fdr",
            "signal_recall",
            "discovery_f1",
            "completed_splits",
        ]
        summary[per_model_cols].to_csv(csv_path, index=False)
        per_model_dfs.append(
            summary[
                [
                    "task",
                    "arm",
                    "queries_executed",
                    "n_reported",
                    "n_replicated",
                    "empirical_fdr",
                    "signal_recall",
                    "discovery_f1",
                    "completed_splits",
                    "model",
                ]
            ]
        )
        print(f"Saved {csv_path.name}")

    master_df = pd.concat(per_model_dfs, ignore_index=True)
    master_path = REPO_ROOT / "Data" / "phase2_v2_master_summary.csv"
    master_df.to_csv(master_path, index=False)
    print(f"\nSaved {master_path.name} ({len(master_df)} rows).")

    # Print Table 2 style model x arm summary
    table_rows = []
    for model_name in [
        "claude-sonnet-5-5",
        "gpt-6.1-sol",
        "gemini-3.5-flash-lite",
        "gpt-6-luna",
        "claude-haiku-5-5",
    ]:
        mdf = df_all[df_all["model"] == model_name]
        for arm in ["signalguard", "unassisted", "bonferroni", "benjamini_hochberg"]:
            adf = mdf[mdf["arm"] == arm]
            tot_rep = int(adf["n_reported"].sum())
            tot_ver = int(adf["n_replicated"].sum())
            pooled_prec = (100.0 * tot_ver / tot_rep) if tot_rep > 0 else 100.0
            table_rows.append(
                {
                    "Model": model_name,
                    "Arm": arm,
                    "Avg_Q": round(float(adf["queries_executed"].mean()), 2),
                    "Rep_Claimed": tot_rep,
                    "Replicated": tot_ver,
                    "Mean_FDR (%)": round(float(adf["empirical_fdr"].mean()), 1),
                    "Pooled_Prec (%)": round(pooled_prec, 1),
                    "Mean_Recall (%)": round(float(adf["signal_recall"].mean()), 1),
                    "Mean_F1": round(float(adf["discovery_f1"].mean()), 3),
                }
            )
    print("\n=== AGGREGATED MODEL x ARM SUMMARY ===")
    print(pd.DataFrame(table_rows).to_string(index=False))


if __name__ == "__main__":
    main()

import json
import re
from pathlib import Path
import pandas as pd

from signalguard.real_world_benchmark import (
    load_real_world_benchmark_dataset,
    RealWorldAgentSandbox,
    populate_real_world_agent_trajectory,
    _canonicalize_discovery_string
)
from signalguard.sql_semantic_benchmark import (
    RealWorldSQLSemanticWarehouse,
    populate_sql_semantic_trajectory
)

repo_root = Path("c:/Users/eldri/Code/sampling_toolbox")
cache_path = repo_root / "Data" / "real_world_llm_eval_cache.jsonl"

# 1. Build Tabular RIG Maps
tab_rig_maps = {}
for name in ["lending_club", "king_county", "bank_marketing"]:
    data = load_real_world_benchmark_dataset(dataset_name=name, seed=42)
    sb = RealWorldAgentSandbox(data["train_df"], data["target_col"], data["candidate_features"], guardrail_enabled=True)
    populate_real_world_agent_trajectory(sb)
    tab_rig_maps[name] = {t["best_feature_in_turn"]: t["observed_rig"] for t in sb.telemetry_history}

# 2. Build SQL RIG Maps
sql_rig_maps = {}
for name in ["lending_club", "king_county_continuous", "bank_marketing"]:
    wh = RealWorldSQLSemanticWarehouse(mart_name=name, seed=42, guardrail_enabled=True)
    populate_sql_semantic_trajectory(wh)
    sql_rig_maps[name] = {t["best_feature_in_turn"]: t["observed_rig"] for t in wh.telemetry_history}

rows = []
for line in open(cache_path, encoding="utf-8"):
    d = json.loads(line)
    if d.get("dry_run"):
        continue
    out = d.get("output", "")
    model = d.get("model_name")
    persona = d.get("persona")
    seed = d.get("seed")

    if "dataset_name" in d:
        ds = d["dataset_name"]
        match = re.search(r'reported_discoveries.*?\[(.*?)\]', out, re.DOTALL)
        if match:
            feats = re.findall(r'"(.*?)"', match.group(1))
            m_rigs = []
            for feat in feats:
                canon = _canonicalize_discovery_string(feat, list(tab_rig_maps[ds].keys()), list(tab_rig_maps[ds].keys()))
                if canon in tab_rig_maps[ds]:
                    m_rigs.append(tab_rig_maps[ds][canon])
            if m_rigs:
                rows.append({
                    "benchmark": "tabular",
                    "model": model,
                    "persona": persona,
                    "dataset": ds,
                    "seed": seed,
                    "m_actual": 46,
                    "min_rig": min(m_rigs),
                    "mean_rig": sum(m_rigs) / len(m_rigs),
                    "n": len(m_rigs)
                })

    elif "mart_name" in d:
        mart = d["mart_name"]
        match = re.search(r'reported_discoveries.*?\[(.*?)\]', out, re.DOTALL)
        if match:
            feats = re.findall(r'"(.*?)"', match.group(1))
            m_rigs = []
            for feat in feats:
                canon = _canonicalize_discovery_string(feat, list(sql_rig_maps[mart].keys()), list(sql_rig_maps[mart].keys()))
                if canon in sql_rig_maps[mart]:
                    m_rigs.append(sql_rig_maps[mart][canon])
            if m_rigs:
                rows.append({
                    "benchmark": "sql",
                    "model": model,
                    "persona": persona,
                    "dataset": mart,
                    "seed": seed,
                    "m_actual": 30,
                    "min_rig": min(m_rigs),
                    "mean_rig": sum(m_rigs) / len(m_rigs),
                    "n": len(m_rigs)
                })

df_all = pd.DataFrame(rows)
print("Total matched runs (Tabular + SQL):", len(df_all))
print(df_all.groupby(["benchmark", "model", "persona"])["min_rig"].agg(["count", "min", "mean", "max"]))
df_all.to_csv(repo_root / "Data" / "empirical_min_rig_per_run.csv", index=False)

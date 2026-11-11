from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import json,re
recs=[json.loads(l) for l in open(ROOT / "Data" / "deep_exploration_live_cache.jsonl",encoding="utf-8") if l.strip()]
print(len(recs))
for r in recs:
    tr=r.get("transcript",[])
    synth=[m for m in tr if m["role"]=="user" and "FINAL SYNTHESIS" in m["content"]]
    dbl_in_synth = any("{{" in m["content"] for m in synth)
    asst_dbl = sum(1 for m in tr if m["role"]=="assistant" and "{{" in m["content"])
    sel_star = sum(1 for m in tr if m["role"]=="assistant" and re.search(r"select\s+\*", m["content"], re.I))
    print(r["model_requested"][:14], r["task_name"][5:12], r["arm"][:10], r.get("seed"), "synth_msgs",len(synth),"dbl",dbl_in_synth,"asst_dbl",asst_dbl,"selstar",sel_star,"m_eval",r.get("m_evaluated"),"nrep",len(r.get("reported_findings",[])), "status", r.get("session_status"), "nturns", sum(1 for m in tr if m["role"]=="assistant"))

import json,re,sys
sys.path.insert(0, r"C:\Users\eldri\Code\sampling_toolbox")
from signalguard.deep_exploration_benchmark import DeepExplorationAgentRunner as R
recs=[json.loads(l) for l in open(r"C:\Users\eldri\Code\sampling_toolbox\Data\deep_exploration_live_cache.jsonl",encoding="utf-8") if l.strip()]
for r in recs:
    if r["model_requested"].startswith("gemini") and r["arm"]=="signalguard_live" and "null" in r["task_name"]:
        print(r["transcript"][-1]["content"][:600]); print(R._extract_findings_payload(r["transcript"][-1]["content"]))
    if r["arm"]=="unassisted_analyst" and "null" in r["task_name"] and r["m_evaluated"]>4000:
        cs=r["contrasts"]; from collections import Counter
        print(r["model_requested"], Counter(c["turn"] for c in cs).most_common(3))
        t=Counter(c["turn"] for c in cs).most_common(1)[0][0]
        asst=[m for m in r["transcript"] if m["role"]=="assistant"]
        print(asst[t-1]["content"][:900]); print("----")

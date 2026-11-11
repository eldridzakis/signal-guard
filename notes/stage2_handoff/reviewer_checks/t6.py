from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys, time, json, re
sys.path.insert(0, str(ROOT))
from signalguard.deep_exploration_benchmark import *
recs=[json.loads(l) for l in open(ROOT / "Data" / "deep_exploration_live_cache.jsonl",encoding="utf-8") if l.strip()]
r=[r for r in recs if r["arm"]=="unassisted_analyst" and "null" in r["task_name"] and r["model_requested"].startswith("gpt")][0]
asst=[m for m in r["transcript"] if m["role"]=="assistant"]
q=re.search(r"```sql\s*(.*?)\s*```", asst[3]["content"], re.S).group(1)
wh = build_deep_exploration_warehouse("deep_confounded_null_mart", seed=43)
for arm in ["prompt_statistician","signalguard_live"]:
    tr = UnredactedSQLSessionTracker(wh, arm=arm)
    t=time.time(); out = tr.execute_query(q, 4)
    print(arm, "m_eval", tr.m_evaluated, "secs %.1f"%(time.time()-t), "chars returned", len(out), "lines", out.count("\n"))

from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import json,re,sys
sys.stdout.reconfigure(encoding="utf-8")
from collections import Counter
recs=[json.loads(l) for l in open(ROOT / "Data" / "deep_exploration_live_cache.jsonl",encoding="utf-8") if l.strip()]
for r in recs:
    if r["arm"]=="unassisted_analyst" and "null" in r["task_name"] and r["m_evaluated"]>4000:
        cs=r["contrasts"]
        t=Counter(c["turn"] for c in cs).most_common(1)[0][0]
        asst=[m for m in r["transcript"] if m["role"]=="assistant"]
        print(r["model_requested"], t); print(asst[t-1]["content"][:1500]); print([c["sql_filter"] for c in cs if c["turn"]==t][:3]); print("----")

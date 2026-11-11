from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys, time
sys.path.insert(0, str(ROOT))
from signalguard.deep_exploration_benchmark import *
import signalguard.deep_exploration_benchmark as d
wh = build_deep_exploration_warehouse("deep_confounded_null_mart", seed=43)
for arm in ["unassisted_analyst"]:
    tr = UnredactedSQLSessionTracker(wh, arm=arm)
    for q in ["SELECT * FROM train_mart LIMIT 5",
              "SELECT purpose, grade, default_flag FROM train_mart LIMIT 10"]:
        t=time.time(); out = tr.execute_query(q, 1)
        print(q, "-> m_eval", tr.m_evaluated, "m_disp", tr.m_displayed, "contrasts", len(tr.contrasts), "secs %.1f"%(time.time()-t))
# double braces in synthesis message
print(repr(UNASSISTED_CLOSING_SCHEMA[:30]))
print(DeepExplorationAgentRunner._extract_findings_payload("```json\n" + UNASSISTED_CLOSING_SCHEMA.replace("```json","").replace("```","") + "\n```"))

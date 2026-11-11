from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys, time
sys.path.insert(0, str(ROOT))
from signalguard.deep_exploration_benchmark import *
wh = build_deep_exploration_warehouse("deep_confounded_null_mart", seed=43)
tr = UnredactedSQLSessionTracker(wh, arm="signalguard_live")
t=time.time(); out = tr.execute_query("SELECT * FROM train_mart LIMIT 5", 1)
print("sg m_eval", tr.m_evaluated, "secs %.1f"%(time.time()-t), "ledger chars", len(out))
print(out[-600:])

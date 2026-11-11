from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import sys, itertools
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_stage2_confirmatory import *
from scipy.stats import hypergeom
strata=[(3,7,0,7),(1,7,1,7),(5,7,2,7)]
# brute force
import numpy as np
pm=[]
for k1,n1,k2,n2 in strata:
    K=k1+k2; pm.append({x:hypergeom.pmf(x,n1+n2,K,n1) for x in range(0,min(n1,K)+1)})
obs=sum(s[0] for s in strata); p=0
for combo in itertools.product(*[list(d.items()) for d in pm]):
    if sum(c[0] for c in combo)>=obs: p+=np.prod([c[1] for c in combo])
print(p, stratified_exact_one_sided(strata))
print(fisher_one_sided(5,7,0,7), fisher_one_sided(0,7,5,7))
print(holm_adjust({"a":0.01,"b":0.04}), holm_adjust({"a":float('nan'),"b":0.01}))
z=np.array([0.1]*12); print(sign_flip_exact_p(z), 1/4096)

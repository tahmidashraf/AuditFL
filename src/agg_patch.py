# extend brace with ablation flags
import numpy as np
from . import aggregators as AG
def brace_flags(U, rep=None, beta=0.8, use_rep=True, use_norm=True):
    n=len(U); r=np.median(np.stack(U,0),0); rn=np.linalg.norm(r)+1e-12
    ts=np.array([max(0.0,float(np.dot(u,r)/((np.linalg.norm(u)+1e-12)*rn))) for u in U])
    if rep is None: rep=np.ones(n)*0.5
    rep=np.clip(beta*rep+(1-beta)*ts,0.0,1.0)
    w = rep*ts if use_rep else ts.copy()
    w = np.ones(n)/n if w.sum()==0 else w/w.sum()
    agg=np.zeros_like(r)
    for wi,ui in zip(w,U):
        s=(rn/(np.linalg.norm(ui)+1e-12)) if use_norm else 1.0
        agg+= wi*s*ui
    return agg, rep, ts, w
AG.brace_flags=brace_flags

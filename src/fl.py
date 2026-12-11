"""Federated training loop with non-IID partition, Byzantine clients, audit ledger."""
import numpy as np
from .model import MLP, local_train, evaluate
from . import aggregators as AG
from .attacks import apply_attack
from .ledger import AuditLedger

def dirichlet_partition(y, K, alpha, rng):
    idx_by_c={c:rng.permutation(np.where(y==c)[0]) for c in np.unique(y)}
    shards=[[] for _ in range(K)]
    for c,idx in idx_by_c.items():
        prop=rng.dirichlet([alpha]*K); cuts=(np.cumsum(prop)*len(idx)).astype(int)[:-1]
        for k,part in enumerate(np.split(idx,cuts)): shards[k].extend(part.tolist())
    return [np.array(s) for s in shards]

def run(Xtr,ytr,Xte,yte, agg="fedavg", attack="none", f=0, K=20, rounds=40,
        alpha=0.5, lr=0.1, local_steps=3, seed=0, subsample=20000,
        root_size=200, use_ledger=False):
    rng=np.random.default_rng(seed); d_in=Xtr.shape[1]
    if subsample and subsample<len(Xtr):
        sel=rng.choice(len(Xtr),subsample,replace=False); Xtr=Xtr[sel]; ytr=ytr[sel]
    # optional clean root set for FLTrust (held out, server-side)
    root_idx=rng.choice(len(Xtr),root_size,replace=False)
    Xroot,yroot=Xtr[root_idx],ytr[root_idx]
    shards=dirichlet_partition(ytr,K,alpha,rng)
    mal=set(rng.choice(K,f,replace=False).tolist()) if f>0 else set()
    g=MLP(d_in,seed=seed).get()
    rep=np.ones(K)*0.5; ledger=AuditLedger() if use_ledger else None
    hist=[]
    for t in range(rounds):
        U=[]; ids=[]
        for k in range(K):
            Xk,yk=Xtr[shards[k]],ytr[shards[k]]
            if len(Xk)==0: Xk,yk=Xtr[:8],ytr[:8]
            atk=attack
            if attack=="onoff_signflip":
                atk = "sign_flip" if (t%2==1) else "none"   # malicious defect on odd rounds
            if k in mal and atk=="label_flip": yk=1-yk
            u=local_train(g,Xk,yk,d_in,lr=lr,steps=local_steps,seed=seed*100+k)
            if k in mal and atk not in ("label_flip","none"):
                u=apply_attack(atk,u,rng)
            U.append(u.astype(np.float32)); ids.append(k)
        if agg=="fedavg": d=AG.fedavg(U)
        elif agg=="krum": d=AG.krum(U,f=f)
        elif agg=="multikrum": d=AG.multikrum(U,f=f)
        elif agg=="trimmed_mean": d=AG.trimmed_mean(U,f=f)
        elif agg=="median": d=AG.coord_median(U)
        elif agg=="fltrust":
            r=local_train(g,Xroot,yroot,d_in,lr=lr,steps=local_steps,seed=seed)
            d=AG.fltrust(U,root_update=r)
        elif agg.startswith("brace"):
            from .agg_patch import brace_flags
            ur = ("norep" not in agg); un = ("nonorm" not in agg)
            d,rep,ts,w=brace_flags(U,rep=rep,use_rep=ur,use_norm=un)
            if ledger is not None: ledger.commit_round(t,ids,U,ts,rep,w)
        else: raise ValueError(agg)
        g=g+d
        if t==rounds-1 or t%10==0:
            hist.append((t,evaluate(g,Xte,yte,d_in)["f1"]))
    res=evaluate(g,Xte,yte,d_in); res["hist"]=hist
    if ledger is not None: res["overhead"]=ledger.overhead()
    return res

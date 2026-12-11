"""Robust aggregation rules (from scratch) + proposed BRACE. Inputs: list of update vectors."""
import numpy as np

def fedavg(U, **k): return np.mean(U,0)

def _pair_dist(U):
    n=len(U); D=np.zeros((n,n))
    for i in range(n):
        for j in range(i+1,n):
            d=np.sum((U[i]-U[j])**2); D[i,j]=D[j,i]=d
    return D

def krum(U, f=0, m=1, **k):
    n=len(U); D=_pair_dist(U); kk=n-f-2
    if kk<1: kk=1
    scores=[np.sort(D[i])[1:1+kk].sum() for i in range(n)]
    idx=np.argsort(scores)[:m]
    return np.mean([U[i] for i in idx],0)

def multikrum(U, f=0, **k):
    n=len(U); m=max(1,n-f); return krum(U,f=f,m=m)

def trimmed_mean(U, f=0, **k):
    M=np.stack(U,0); n=M.shape[0]; b=min(f,(n-1)//2)
    Ms=np.sort(M,0)
    return Ms[b:n-b].mean(0) if n-2*b>0 else M.mean(0)

def coord_median(U, **k):
    return np.median(np.stack(U,0),0)

def fltrust(U, root_update=None, **k):
    """FLTrust: ReLU(cos) trust vs a clean root update, norm-normalized."""
    r=root_update; rn=np.linalg.norm(r)+1e-12
    ts=np.array([max(0.0,float(np.dot(u,r)/((np.linalg.norm(u)+1e-12)*rn))) for u in U])
    if ts.sum()==0: return np.zeros_like(r)
    agg=np.zeros_like(r)
    for ui,ti in zip(U,ts):
        agg+= ti*(rn/(np.linalg.norm(ui)+1e-12))*ui
    return agg/ts.sum()

def brace(U, rep=None, beta=0.8, **k):
    """Proposed: root-free robust reference (coord-median) + ReLU(cos) trust +
       persistent EMA reputation + norm-normalized reputation-weighted aggregation.
       Returns (aggregate, new_rep, trust_scores, weights) for auditing."""
    n=len(U)
    r=np.median(np.stack(U,0),0)            # consensus reference, NO clean data needed
    rn=np.linalg.norm(r)+1e-12
    ts=np.array([max(0.0,float(np.dot(u,r)/((np.linalg.norm(u)+1e-12)*rn))) for u in U])
    if rep is None: rep=np.ones(n)*0.5
    rep=np.clip(beta*rep+(1-beta)*ts,0.0,1.0)   # persistent reputation
    w=rep*ts
    if w.sum()==0: w=np.ones(n)/n
    else: w=w/w.sum()
    agg=np.zeros_like(r)
    for wi,ui in zip(w,U):
        agg+= wi*(rn/(np.linalg.norm(ui)+1e-12))*ui   # norm-normalized (defeats scaling)
    return agg, rep, ts, w

def rfa(U, iters=8, eps=1e-5, **k):
    """Robust Federated Averaging: geometric median via smoothed Weiszfeld."""
    M = np.stack(U, 0)
    z = M.mean(0)
    for _ in range(iters):
        d = np.linalg.norm(M - z, axis=1)
        w = 1.0 / np.maximum(d, eps)
        z = (w[:, None] * M).sum(0) / w.sum()
    return z

def bulyan(U, f=0, return_witness=False, **k):
    """Bulyan (El Mhamdi et al., ICML 2018): iterated Krum selection of
    theta = n-2f candidates, then per-coordinate trimmed mean of the
    beta = theta-2f values closest to the coordinate median.

    Validity: requires n >= 4f+3. Invalid configurations raise ValueError;
    there is deliberately NO fallback (a silent trimmed-mean fallback produced
    invalid results in earlier experiments and must never be reported as Bulyan).

    Tie-breaking (deterministic): stage 1 selects the lowest-scoring candidate,
    ties broken by lowest client index; stage 2 sorts coordinates by
    (|x - med|, candidate position).
    """
    n = len(U)
    if n < 4 * f + 3:
        raise ValueError(
            f"Bulyan undefined for n={n}, f={f}: requires n >= 4f+3 = {4*f+3} "
            f"(max valid f for n={n} is {(n-3)//4})")
    sel = []
    pool = list(range(n))
    theta = n - 2 * f
    stage1_scores = []
    while len(sel) < theta:
        sub = [U[i] for i in pool]
        D = _pair_dist(sub)
        kk = max(1, len(pool) - f - 2)
        scores = [np.sort(D[i])[1:1 + kk].sum() for i in range(len(pool))]
        # lowest score wins; ties broken by lowest client index (pool is sorted)
        best_pos = min(range(len(pool)), key=lambda i: (scores[i], pool[i]))
        stage1_scores.append((list(pool), [float(s) for s in scores]))
        sel.append(pool[best_pos]); pool.pop(best_pos)
    S = np.stack([U[i] for i in sel], 0)
    med = np.median(S, 0)
    beta = theta - 2 * f          # >= 3 whenever n >= 4f+3
    out = np.zeros_like(med)
    for j in range(S.shape[1]):
        # deterministic: sort by (distance to median, candidate position)
        order = sorted(range(S.shape[0]), key=lambda i: (abs(float(S[i, j] - med[j])), i))
        out[j] = S[order[:beta], j].mean()
    if return_witness:
        return out, {"selected": sel, "theta": theta, "beta": beta,
                     "stage1": stage1_scores}
    return out

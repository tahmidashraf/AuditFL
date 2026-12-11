"""RQ3 supplement (reviewer W7): per-aggregator fixed-point vs float agreement on
REAL NSL-KDD client updates. For each rule we compute the float aggregate and the
Q16 fixed-point aggregate of the SAME updates, then report:
  - MSE( float_agg , dequant(fixed_agg) )         (absolute)
  - normalized MSE = MSE / mean(float_agg^2)      (scale-free)
  - max |diff|
  - clip frequency = fraction of |update coord| >= CLIP (=8.0)
Averaged over `seeds` FL rounds (one honest round each). No fabricated values:
updates come from src.model_torch.local_train on real data.
"""
import json, numpy as np
from src.data import load as load_nsl
from src.fl2 import dirichlet_partition
from src import model_torch as M
from src import aggregators as A
from src import quant_agg as Q

K, alpha, lr, local_steps = 20, 0.5, 0.1, 2
SEEDS = list(range(10))
CLIP = Q.CLIP  # 8.0

Xtr, ytr, Xte, yte = load_nsl("data/KDDTrain.txt", "data/KDDTest.txt")
d_in = Xtr.shape[1]

FLOAT = {
    "FedAvg":       lambda U, R: A.fedavg(U),
    "Multi-Krum":   lambda U, R: A.multikrum(U, f=4),
    "Trimmed Mean": lambda U, R: A.trimmed_mean(U, f=4),
    "Median":       lambda U, R: A.coord_median(U),
    "RFA":          lambda U, R: A.rfa(U, iters=8),
    "FLTrust":      lambda U, R: A.fltrust(U, root_update=R),
}
def fixed(name, U, R):
    Qm = np.stack([Q.quantize_update(u) for u in U], 0)
    if name == "FedAvg":       q = Q.fedavg_q(Qm, [1]*len(U))
    elif name == "Multi-Krum": q = Q.multikrum_q(Qm, f=4)
    elif name == "Trimmed Mean": q = Q.trimmed_mean_q(Qm, f=4)
    elif name == "Median":     q = Q.median_q(Qm)
    elif name == "RFA":        q = Q.rfa_q(Qm, iters=8, eps_q=1)
    elif name == "FLTrust":    q = Q.fltrust_q(Qm, Q.quantize_update(R))
    agg = q[0] if isinstance(q, tuple) else q          # first element is the aggregate
    agg = np.array([float(x) for x in np.asarray(agg).ravel()])  # handle int64/big-int
    return Q.dequantize_update(agg)

acc = {n: {"mse": [], "nmse": [], "maxabs": []} for n in FLOAT}
clip_hits = clip_tot = 0
for seed in SEEDS:
    rng = np.random.default_rng(seed)
    shards = dirichlet_partition(ytr, K, alpha, rng)
    g0 = M.make_model(d_in, hidden=(128, 64), seed=seed)
    g = np.concatenate([p.detach().numpy().ravel() for p in g0.parameters()]).astype(np.float32)
    U = []
    for k in range(K):
        Xk, yk = Xtr[shards[k]], ytr[shards[k]]
        if len(Xk) == 0:
            Xk, yk = Xtr[:8], ytr[:8]
        u = M.local_train(g, Xk, yk, d_in, lr=lr, steps=local_steps, seed=seed*100+k, hidden=(128, 64)).astype(np.float32)
        U.append(u)
        clip_hits += int(np.sum(np.abs(u) >= CLIP)); clip_tot += u.size
    Xr, yr = Xtr[:2000], ytr[:2000]
    R = M.local_train(g, Xr, yr, d_in, lr=lr, steps=local_steps, seed=seed, hidden=(128, 64)).astype(np.float32)
    for name, fn in FLOAT.items():
        af = np.asarray(fn(U, R), float)
        aq = np.asarray(fixed(name, U, R), float)
        mse = float(np.mean((af - aq) ** 2))
        acc[name]["mse"].append(mse)
        acc[name]["nmse"].append(mse / (float(np.mean(af ** 2)) + 1e-30))
        acc[name]["maxabs"].append(float(np.max(np.abs(af - aq))))

out = {"K": K, "seeds": len(SEEDS), "clip_frequency": clip_hits / clip_tot,
       "CLIP": CLIP, "per_rule": {}}
for n, d in acc.items():
    out["per_rule"][n] = {"mse_mean": float(np.mean(d["mse"])), "mse_std": float(np.std(d["mse"])),
                          "nmse_mean": float(np.mean(d["nmse"])), "maxabs_mean": float(np.mean(d["maxabs"]))}
json.dump(out, open("results/fp_mse.json", "w"), indent=1)
print(f"clip_frequency = {out['clip_frequency']:.2e}  (0 = clipping never fires)")
for n, d in out["per_rule"].items():
    print(f"  {n:13s} MSE={d['mse_mean']:.2e}  nMSE={d['nmse_mean']:.2e}  max|d|={d['maxabs_mean']:.2e}")

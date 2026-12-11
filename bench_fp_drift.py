"""RQ3 supplement (reviewer follow-up): cumulative fixed-point vs float trajectory
drift over 30 rounds. Runs the audited fixed-point pipeline and the float pipeline
INDEPENDENTLY from the same init/data/seed under min-max attack, tracking the model
divergence ||theta_fixed - theta_float|| each round. Answers: is the drift systematic
(bias) or a bounded random walk, and does it explain FedAvg's final-F1 gap while
Multi-Krum/FLTrust stay equivalent? Real code + data; no fabricated values.
"""
import json, numpy as np
from src.data import load as load_nsl
from src.fl2 import dirichlet_partition
from src import model_torch as M, aggregators as A, quant_agg as Q
from src.attacks_strong import craft

K, f, alpha, lr, steps, ROUNDS, SEEDS = 20, 8, 0.5, 0.1, 2, 30, list(range(3))
Xtr, ytr, Xte, yte = load_nsl("data/KDDTrain.txt", "data/KDDTest.txt"); Xtr, ytr = Xtr[:10000], ytr[:10000]
d_in = Xtr.shape[1]

def agg_float(name, U, R):
    if name == "FedAvg":     return A.fedavg(U)
    if name == "Multi-Krum": return A.multikrum(U, f=f)
    if name == "FLTrust":    return A.fltrust(U, root_update=R)

def agg_fixed(name, U, R):
    Qm = np.stack([Q.quantize_update(u) for u in U], 0)
    if name == "FedAvg":     q = Q.fedavg_q(Qm, [1]*len(U))
    elif name == "Multi-Krum": q = Q.multikrum_q(Qm, f=f)
    elif name == "FLTrust":  q = Q.fltrust_q(Qm, Q.quantize_update(R))
    agg = q[0] if isinstance(q, tuple) else q
    return Q.dequantize_update(np.array([float(x) for x in np.asarray(agg).ravel()]))

def updates(theta, shards, mal, rng, seed):
    U = []
    for k in range(K):
        Xk, yk = Xtr[shards[k]], ytr[shards[k]]
        if len(Xk) == 0: Xk, yk = Xtr[:8], ytr[:8]
        U.append(M.local_train(theta, Xk, yk, d_in, lr=lr, steps=steps, seed=seed*100+k, hidden=(128, 64)).astype(np.float32))
    benign = [U[k] for k in range(K) if k not in mal]
    if mal:
        m_upd = craft("minmax", benign, K, f)
        for k in mal: U[k] = m_upd
    Xr, yr = Xtr[:2000], ytr[:2000]
    R = M.local_train(theta, Xr, yr, d_in, lr=lr, steps=steps, seed=seed, hidden=(128, 64)).astype(np.float32)
    return U, R

out = {"rounds": ROUNDS, "seeds": len(SEEDS), "attack": "minmax", "per_rule": {}}
for name in ["FedAvg", "Multi-Krum", "FLTrust"]:
    finals, cums, biases = [], [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        shards = dirichlet_partition(ytr, K, alpha, rng)
        mal = set(rng.choice(K, f, replace=False).tolist())
        g0 = M.make_model(d_in, hidden=(128, 64), seed=seed)
        th_fl = np.concatenate([p.detach().numpy().ravel() for p in g0.parameters()]).astype(np.float32)
        th_fx = th_fl.copy()
        per_round = []
        diff_vec_sum = np.zeros_like(th_fl)
        for t in range(ROUNDS):
            U_fl, R_fl = updates(th_fl, shards, mal, rng, seed*1000+t)
            U_fx, R_fx = updates(th_fx, shards, mal, rng, seed*1000+t)
            th_fl = th_fl + np.asarray(agg_float(name, U_fl, R_fl), np.float32)
            th_fx = th_fx + np.asarray(agg_fixed(name, U_fx, R_fx), np.float32)
            d = th_fx - th_fl
            per_round.append(float(np.linalg.norm(d)))
            diff_vec_sum += d
        finals.append(per_round[-1])                       # ||dtheta|| at round 30
        cums.append(float(np.sum(per_round)))              # cumulative path length
        # systematic bias vs random walk: |mean drift direction| / cumulative magnitude
        biases.append(float(np.linalg.norm(diff_vec_sum) / (np.sum(np.abs(per_round)) + 1e-30)))
    out["per_rule"][name] = {
        "final_drift_norm_mean": float(np.mean(finals)), "final_drift_norm_std": float(np.std(finals)),
        "cumulative_pathlen_mean": float(np.mean(cums)),
        "bias_ratio_mean": float(np.mean(biases)),  # ~1 systematic, ~0 random-walk cancellation
    }
json.dump(out, open("results/fp_drift.json", "w"), indent=1)
for n, d in out["per_rule"].items():
    print(f"{n:11s} final_drift={d['final_drift_norm_mean']:.3e}  cum={d['cumulative_pathlen_mean']:.3e}  bias={d['bias_ratio_mean']:.2f}")

"""Baseline-subtracted peak process RSS per (aggregator, K), using psutil (not
tracemalloc, which only tracks Python allocations and reported a constant
baseline). Reports the RSS increase of building one audited round over the
process baseline after data load. Writes results/memory_rss.json.
"""
import gc
import json
import os

import numpy as np
import psutil

from src.data import load as load_nsl
from src import model_torch as M, quant_agg as qa, keys, roundrecord as rr
from src.fl2 import dirichlet_partition

proc = psutil.Process(os.getpid())


def rss_mb():
    return proc.memory_info().rss / 1e6


def one_round(agg, K, f, Xtr, ytr, d_in, shards, theta):
    U = []
    for k in range(K):
        Xk, yk = Xtr[shards[k]], ytr[shards[k]]
        if len(Xk) == 0: Xk, yk = Xtr[:8], ytr[:8]
        U.append(M.local_train(theta, Xk, yk, d_in, steps=2, seed=k).astype(np.float32))
    Q = np.stack([qa.quantize_update(u) for u in U], 0)
    cfg = {"f": f} if agg in ("krum", "multikrum", "trimmed_mean", "bulyan") else {}
    if agg == "rfa": cfg = {"iters": 8, "eps_q": 1}
    if agg == "fltrust": cfg = {"root_update_q": qa.quantize_update(theta).tolist()}
    if agg == "fedavg": cfg = {"counts": [len(shards[k]) or 1 for k in range(K)]}
    kp = {i: keys.KeyPair() for i in range(K)}; coord = keys.KeyPair()
    reg = {i: kp[i].pk for i in range(K)}
    mh = rr.hash_model(qa.quantize_update(theta))
    sus = [keys.sign_update(kp[i], b"\x11"*32, 1, mh, i,
           np.ascontiguousarray(Q[i], dtype=">i8").tobytes(), len(shards[i]) or 1) for i in range(K)]
    rec = rr.build_round_record(b"\x11"*32, 1, qa.quantize_update(theta), agg, cfg,
                                sus, {i: Q[i] for i in range(K)}, reg, b"\x00"*32)
    return rec


def main():
    Xtr, ytr, Xte, yte = load_nsl("data/KDDTrain.txt", "data/KDDTest.txt")
    rng = np.random.default_rng(0); sel = rng.choice(len(Xtr), 12000, replace=False)
    Xtr, ytr = Xtr[sel], ytr[sel]; d_in = Xtr.shape[1]
    g = M.make_model(d_in, seed=0)
    theta = np.concatenate([p.detach().numpy().ravel() for p in g.parameters()]).astype(np.float32)
    gc.collect(); baseline = rss_mb()
    out = {"_baseline_mb": round(baseline, 1)}
    for agg in ["fedavg", "multikrum", "fltrust", "median", "trimmed_mean", "rfa"]:
        for K in [20, 50, 100]:
            f = int(0.4 * K)
            shards = dirichlet_partition(ytr, K, 0.5, np.random.default_rng(K))
            gc.collect(); before = rss_mb(); peak = before
            for _ in range(3):
                rec = one_round(agg, K, f, Xtr, ytr, d_in, shards, theta)
                peak = max(peak, rss_mb()); del rec;
            out[f"{agg}|K{K}"] = round(max(0.0, peak - baseline), 1)
            print(f"{agg}|K{K}: +{out[f'{agg}|K{K}']} MB over baseline {baseline:.0f}", flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/memory_rss.json", "w"), indent=2)
    print("wrote results/memory_rss.json")


if __name__ == "__main__":
    main()

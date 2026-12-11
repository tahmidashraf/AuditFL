"""Synthetic scalability sweep (reviewer Priority 1): audit-path cost vs client
count K at fixed model dimension d. Measures the REAL operations the auditor performs
-- Ed25519 signature verification, RFC-6962 Merkle root construction, off-chain storage,
and deterministic re-execution for a coordinate-wise rule (median, O(Kd)) and the Krum
family (Multi-Krum, O(K^2 d)) -- showing where end-to-end audit cost stops being linear.
Fixed d; timings are medians over reps. Writes results/scale.json.
"""
import json, time, gc
import numpy as np
from src import keys, merkle, quant_agg as Q

D = 2048           # fixed model dimension (representative compressed update)
KS = [100, 250, 500, 1000, 2000]
KRUM_MAX_K = 1000  # Multi-Krum measured where feasible; beyond this it is impractical
REPS = 3
try:
    import psutil, os
    _proc = psutil.Process(os.getpid())
    rss = lambda: _proc.memory_info().rss
except Exception:
    rss = lambda: 0


def med(fn):
    ts = []
    for _ in range(REPS):
        gc.collect(); t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


out = {"d": D, "reps": REPS, "K": KS, "rows": []}
kp = keys.KeyPair()
for K in KS:
    rng = np.random.default_rng(0)
    # synthetic quantized int64 updates in the realistic magnitude band (~2^13)
    Qm = rng.integers(-8000, 8000, size=(K, D), dtype=np.int64)
    msgs = [Qm[i].tobytes() for i in range(K)]
    sigs = [kp.sign(m) for m in msgs]
    leaves = [keys.sha256(m) for m in msgs]

    t_verify = med(lambda: [keys.verify(kp.pk, m, s) for m, s in zip(msgs, sigs)])
    t_merkle = med(lambda: merkle.merkle_root(leaves))
    t_median = med(lambda: Q.median_q(Qm))
    base = rss()
    t_krum = None
    if K <= KRUM_MAX_K:
        t_krum = med(lambda: Q.multikrum_q(Qm, f=K // 5))
    peak_mb = max(rss() - base, Qm.nbytes) / 1e6
    storage_mb = K * D * 8 / 1e6          # int64 signed updates off-chain
    row = {"K": K, "verify_ms": 1e3 * t_verify, "merkle_ms": 1e3 * t_merkle,
           "median_ms": 1e3 * t_median,
           "multikrum_ms": (1e3 * t_krum) if t_krum is not None else None,
           "storage_MB": storage_mb, "onchain_bytes": 32}
    out["rows"].append(row)
    print(f"K={K:5d}  verify={row['verify_ms']:8.1f}ms  merkle={row['merkle_ms']:7.1f}ms  "
          f"median={row['median_ms']:7.1f}ms  m-krum={row['multikrum_ms'] if t_krum else 'n/a':>9}  "
          f"store={storage_mb:7.1f}MB  on-chain=32B", flush=True)

json.dump(out, open("results/scale.json", "w"), indent=1)
print("wrote results/scale.json")

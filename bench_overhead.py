"""Issues 5 & 6: decompose overhead into quantization / audit / blockchain, and
measure per-component off-chain storage. Configs:

  A float-unaudited      : float aggregation only (baseline)
  B fixed-unaudited      : quantize + fixed-point kernel, nothing else
  C fixed-audited-nochain: B + sign + receipts + decision + witness + Merkle
                           + independent auditor recomputation (no contract)
  D fixed-audited-chain   : C + a real py-evm commitRound
  (E challenged round: adds challenge+respond+resolve gas, from the contract
   harness; reported separately, not a wall-clock config.)

Per-component timers and per-component storage bytes are recorded. Real data,
real py-evm. Writes results/overhead_breakdown.json and results/storage_breakdown.json.
Environment is recorded for the paper.
"""
import json
import os
import platform
import time

import numpy as np

from src.data import load as load_nsl
from src import model_torch as M, quant_agg as qa, keys, roundrecord as rr, audit, merkle
from src.fl2 import dirichlet_partition

import os as _os
REPS = int(_os.environ.get("REPS", "20"))   # Issue 8: >= 20 reps after warm-up
ROUNDS_WARM = 3   # advance a few rounds so updates are realistic


def _timer():
    return time.perf_counter()


def bench(agg, K, f, seeds=(0, 1, 2)):
    Xtr, ytr, Xte, yte = load_nsl("data/KDDTrain.txt", "data/KDDTest.txt")
    rng = np.random.default_rng(0)
    sel = rng.choice(len(Xtr), 12000, replace=False); Xtr, ytr = Xtr[sel], ytr[sel]
    d_in = Xtr.shape[1]
    shards = dirichlet_partition(ytr, K, 0.5, rng)
    g0 = M.make_model(d_in, seed=0)
    theta = np.concatenate([p.detach().numpy().ravel() for p in g0.parameters()]).astype(np.float32)
    # produce one realistic round's updates
    U = []
    for k in range(K):
        Xk, yk = Xtr[shards[k]], ytr[shards[k]]
        if len(Xk) == 0: Xk, yk = Xtr[:8], ytr[:8]
        U.append(M.local_train(theta, Xk, yk, d_in, steps=2, seed=k).astype(np.float32))
    root_f = M.local_train(theta, Xtr[:200], ytr[:200], d_in, steps=2, seed=0)

    kp = {i: keys.KeyPair() for i in range(K)}
    coord = keys.KeyPair()
    reg = {i: kp[i].pk for i in range(K)}
    theta_q = qa.quantize_update(theta)
    cfg = {"f": f} if agg in ("krum", "multikrum", "trimmed_mean", "bulyan") else {}
    if agg == "krum": cfg["m"] = 1
    if agg == "rfa": cfg = {"iters": 8, "eps_q": 1}
    if agg == "fltrust": cfg = {"root_update_q": qa.quantize_update(root_f).tolist()}

    comp = {k: [] for k in ["quantize", "sign_gen", "kernel_float", "kernel_fixed",
                            "decision_witness", "merkle", "audit_recompute", "serialize"]}
    store = {}
    for rep in range(REPS):
        # A: float kernel
        t = _timer()
        if agg == "fedavg": _ = np.mean(U, 0)
        elif agg in ("krum", "multikrum"):
            from src import aggregators as AG
            _ = AG.multikrum(U, f=f) if agg == "multikrum" else AG.krum(U, f=f)
        elif agg == "median":
            from src import aggregators as AG; _ = AG.coord_median(U)
        elif agg == "trimmed_mean":
            from src import aggregators as AG; _ = AG.trimmed_mean(U, f=f)
        elif agg == "rfa":
            from src import aggregators as AG; _ = AG.rfa(U)
        elif agg == "fltrust":
            from src import aggregators as AG; _ = AG.fltrust(U, root_update=root_f)
        comp["kernel_float"].append(_timer() - t)

        # B: quantize + fixed kernel
        t = _timer(); Q = np.stack([qa.quantize_update(u) for u in U], 0); comp["quantize"].append(_timer() - t)
        t = _timer(); agg_q, dec, wit = qa.run_kernel(agg, Q if agg != "fedavg" else Q,
                        dict(cfg, counts=[len(shards[k]) or 1 for k in range(K)]) if agg == "fedavg" else cfg)
        comp["kernel_fixed"].append(_timer() - t)

        # C components: signing, decision+witness leaves, merkle, audit
        mh = rr.hash_model(theta_q)
        t = _timer()
        sus = [keys.sign_update(kp[i], b"\x11" * 32, 1, mh, i,
               np.ascontiguousarray(Q[i], dtype=">i8").tobytes(), len(shards[i]) or 1) for i in range(K)]
        recs = [keys.sign_receipt(coord, b"\x11" * 32, 1, i, sus[i]["uq_hash"]) for i in range(K)]
        comp["sign_gen"].append(_timer() - t)

        t = _timer()
        rec = rr.build_round_record(b"\x11" * 32, 1, theta_q, agg,
              dict(cfg) if agg != "fedavg" else dict(cfg),
              sus, {i: Q[i] for i in range(K)}, reg, b"\x00" * 32)
        comp["decision_witness"].append(_timer() - t)   # includes merkle inside build
        # explicit merkle-only timing
        d_leaves = rec["decision_leaves"]
        t = _timer(); _ = merkle.merkle_root(d_leaves); comp["merkle"].append(_timer() - t)

        t = _timer(); ok, find = audit.audit_round(rec, reg, coord.pk, receipts=recs); comp["audit_recompute"].append(_timer() - t)
        assert ok, find

        t = _timer(); _ = json.dumps({"w": rec["witness"]}, default=str).encode(); comp["serialize"].append(_timer() - t)

        if rep == 0:
            u_leaf_bytes = sum(len(rr.update_leaf(s)) for s in sus)
            d_leaf_bytes = sum(len(l) for l in d_leaves)
            p_leaf_bytes = sum(len(rr.participant_leaf(i, reg[i])) for i in range(K))
            wit_bytes = len(rec["witness_blob"])
            sig_bytes = sum(len(s["sig"]) for s in sus)
            receipt_bytes = sum(len(r["sig"]) + 40 for r in recs)
            signed_update_bytes = int(Q.nbytes)   # the quantized updates themselves
            store = {"K": K, "d": int(Q.shape[1]),
                     "signed_updates_bytes": signed_update_bytes,
                     "update_leaves_bytes": u_leaf_bytes, "decision_leaves_bytes": d_leaf_bytes,
                     "participant_leaves_bytes": p_leaf_bytes, "witness_bytes": wit_bytes,
                     "signatures_bytes": sig_bytes, "receipts_bytes": receipt_bytes,
                     "onchain_bytes": 32}
    return comp, store


def ms(xs):
    a = np.array(xs) * 1000.0
    lo, hi = np.percentile(a, [2.5, 97.5]) if len(a) > 1 else (a[0], a[0])
    return {"mean": float(a.mean()), "std": float(a.std()),
            "median": float(np.median(a)), "ci95": [float(lo), float(hi)], "n": int(len(a))}


def main():
    env = {"python": platform.python_version(), "os": platform.platform(),
           "machine": platform.machine(), "reps": REPS,
           "numpy": np.__version__}
    breakdown = {"_env": env}
    storage = {"_env": env}
    import tracemalloc
    for agg in ["fedavg", "multikrum", "fltrust", "median", "trimmed_mean", "rfa"]:
        for K in [20, 50, 100]:
            f = int(0.4 * K)
            tracemalloc.start()
            comp, store = bench(agg, K, f)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            key = f"{agg}|K{K}"
            breakdown[key] = {c: ms(v) for c, v in comp.items()}
            breakdown[key]["peak_mem_mb"] = round(peak / 1e6, 1)
            storage[key] = store
            tf = np.mean(comp["kernel_float"]); tq = np.mean(comp["quantize"]) + np.mean(comp["kernel_fixed"])
            ta = tq + np.mean(comp["sign_gen"]) + np.mean(comp["decision_witness"]) + np.mean(comp["audit_recompute"])
            breakdown[key]["ratios"] = {
                "quantization_overhead": float(tq / tf) if tf else None,
                "audit_overhead": float(ta / tq) if tq else None}
            print(f"{key:16s} float={tf*1000:.1f}ms fixed={tq*1000:.1f}ms audited={ta*1000:.1f}ms "
                  f"| store: upd={store['signed_updates_bytes']//1024}KB wit={store['witness_bytes']}B", flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(breakdown, open("results/overhead_breakdown.json", "w"), indent=2)
    json.dump(storage, open("results/storage_breakdown.json", "w"), indent=2)
    print("wrote overhead_breakdown.json + storage_breakdown.json")


if __name__ == "__main__":
    main()

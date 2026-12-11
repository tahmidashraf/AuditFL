"""Direction-B experiment queue at 10 seeds. Checkpointed and resumable:
every finished run is written to results/v10_partial.json immediately; rerun
until it prints ALL DONE.

Job groups, in priority order:
  A  main robustness matrix (float pipeline fl2, comparable to v2): 2 datasets
     x 8 methods (no Bulyan at 40% -- undefined) x 6 attacks x seeds 0-9
  C  Byzantine-ratio sweep (NSL, minmax+sign_flip, 10 seeds)
  D  Dirichlet-alpha sweep (NSL, minmax, 10 seeds)
  B  Bulyan valid-regime grid (K,f) in {(20,2),(20,4),(35,8),(43,10)} with
     trimmed-mean comparison rows, float pipeline
  E  H3 quantization ablation: audited fixed-point pipeline (fl3) vs float
     runs from group A, NSL, 3 methods x {none,minmax} x 10 seeds
  F  H2 overhead: fl3 (audited) vs fl2 (unaudited) wall-clock, K in {20,50,100}

Attack detection rates (H1) are produced by run_detection.py, not here.
"""
import json
import os
import time

from src.data import load as load_nsl
from src import data_unsw, fl2, fl3

OUT = "results/v10_partial.json"
SEEDS10 = list(range(10))

_D = {}


def data(name):
    if name not in _D:
        if name == "nsl":
            _D[name] = load_nsl("data/KDDTrain.txt", "data/KDDTest.txt")
        else:
            Xtr, ytr, Xte, yte, _ = data_unsw.load()
            _D[name] = (Xtr, ytr, Xte, yte)
    return _D[name]


ATTACKS = ["none", "label_flip", "sign_flip", "alie", "minmax", "minsum"]
MAIN_METHODS = ["fedavg", "krum", "multikrum", "trimmed_mean", "median",
                "rfa", "fltrust", "brace"]


def jobs():
    # --- A: main matrix, float pipeline ---
    for ds in ["nsl", "unsw"]:
        for atk in ATTACKS:
            for m in MAIN_METHODS:
                for s in SEEDS10:
                    yield ("A", "float", ds, m, atk, 8, 20, s, 0.5, 30)
    # --- C: Byzantine-ratio sweep ---
    for f in [2, 4, 6, 8, 10]:
        for m in ["fltrust", "multikrum", "median", "rfa", "brace"]:
            for atk in ["sign_flip", "minmax"]:
                for s in SEEDS10:
                    yield ("C", "float", "nsl", m, atk, f, 20, s, 0.5, 30)
    # --- D: alpha sweep ---
    for a in [0.1, 0.3, 0.5, 1.0]:
        for m in ["fltrust", "multikrum", "brace"]:
            for s in SEEDS10:
                yield ("D", "float", "nsl", m, "minmax", 8, 20, s, a, 30)
    # --- B: Bulyan valid-regime grid (+ trimmed-mean comparison) ---
    for ds in ["nsl", "unsw"]:
        for (K, f) in [(20, 2), (20, 4), (35, 8), (43, 10)]:
            for m in ["bulyan", "trimmed_mean", "multikrum"]:
                for atk in ["none", "sign_flip", "minmax"]:
                    for s in SEEDS10:
                        yield ("B", "float", ds, m, atk, f, K, s, 0.5, 30)
    # --- E: H3 quantization ablation, audited fixed-point pipeline ---
    for m in ["fedavg", "multikrum", "fltrust"]:
        for atk in ["none", "minmax"]:
            for s in SEEDS10:
                yield ("E", "quant", "nsl", m, atk, 8, 20, s, 0.5, 30)
    # --- F: H2 overhead, both pipelines, 10 rounds, timing focus ---
    for K in [20, 50, 100]:
        f = int(0.4 * K)
        for m in ["fedavg", "multikrum", "fltrust", "median", "trimmed_mean", "rfa"]:
            for pipe in ["quant", "float"]:
                for s in [0, 1, 2]:
                    yield ("F", pipe, "nsl", m, "none", f, K, s, 0.5, 10)


def key(j):
    tag, pipe, ds, m, atk, f, K, s, a, R = j
    return f"{tag}|{pipe}|{ds}|{m}|{atk}|f{f}|K{K}|s{s}|a{a}|R{R}"


def run_job(j):
    tag, pipe, ds, m, atk, f, K, s, a, R = j
    Xtr, ytr, Xte, yte = data(ds)
    if pipe == "float":
        r = fl2.run(Xtr, ytr, Xte, yte, agg=m, attack=atk, f=f, K=K, rounds=R,
                    seed=s, subsample=12000, alpha=a)
        rec = {k: r[k] for k in ("f1", "acc", "precision", "recall")}
        if tag == "F":
            t0 = time.perf_counter()
            fl2.run(Xtr, ytr, Xte, yte, agg=m, attack=atk, f=f, K=K, rounds=R,
                    seed=s, subsample=12000, alpha=a)
            rec["total_s"] = time.perf_counter() - t0
    else:
        r = fl3.run(Xtr, ytr, Xte, yte, agg=m, attack=atk, f=f, K=K, rounds=R,
                    seed=s, subsample=12000, alpha=a)
        rec = {k: r[k] for k in ("f1", "acc", "precision", "recall")}
        o = dict(r["overhead"])
        rec["overhead"] = {k: o[k] for k in ("commit_s", "audit_s", "train_s",
                                             "total_s", "witness_bytes",
                                             "onchain_bytes", "rounds", "K")}
    return rec


def main():
    os.makedirs("results", exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    J = list(jobs())
    todo = [j for j in J if key(j) not in res]
    print(f"total={len(J)} done={len(J) - len(todo)} todo={len(todo)}", flush=True)
    budget = float(os.environ.get("BUDGET", "1e12"))
    t0 = time.time()
    n = 0
    for j in todo:
        if time.time() - t0 > budget:
            break
        try:
            rec = run_job(j)
        except Exception as e:                    # record failures, keep going
            rec = {"error": f"{type(e).__name__}: {e}"}
        res[key(j)] = rec
        json.dump(res, open(OUT, "w"))
        n += 1
        msg = rec.get("f1")
        print(f"[{n}/{len(todo)}] {key(j):60s} "
              f"{'f1=%.3f' % msg if isinstance(msg, float) else rec.get('error', '')}",
              flush=True)
    left = len([j for j in J if key(j) not in res])
    print(f"ran={n} remaining={left}", flush=True)
    if left == 0:
        print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()

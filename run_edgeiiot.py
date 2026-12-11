"""Edge-IIoTset experiment runner (RUNNABLE; execution PENDING in our sandbox
because Kaggle is unreachable here). Run on a Kaggle-authenticated machine:

    python run_edgeiiot.py            # downloads via kagglehub, runs full matrix

Produces results/edgeiiot_partial.json with the SAME protocol as the NSL-KDD /
UNSW-NB15 experiments, so gen_tables3-style aggregation applies directly.
Checkpointed and resumable. NOTHING here is reported in the paper until this has
actually been run and the results file populated.
"""
import json, os, time
import numpy as np
from src import data_edgeiiot, fl2

OUT = "results/edgeiiot_partial.json"
BUDGET = float(os.environ.get("BUDGET", "600"))
MAX_ROWS = int(os.environ.get("MAX_ROWS", "200000"))  # subsample huge CSV for tractability

_D = {}
def data():
    if "d" not in _D:
        _D["d"] = data_edgeiiot.load(max_rows=MAX_ROWS, seed=0)[:4]
    return _D["d"]

METHODS = ["fedavg", "krum", "multikrum", "trimmed_mean", "median", "bulyan", "rfa", "fltrust", "brace"]
ATTACKS = ["none", "label_flip", "sign_flip", "alie", "minmax", "minsum"]
SEEDS = [0, 1, 2, 3, 4]

def jobs():
    # main table: 9 methods x 6 attacks x 5 seeds (K=20, 40% Byzantine, alpha=0.5)
    for atk in ATTACKS:
        for m in METHODS:
            for s in SEEDS:
                yield ("main", m, atk, 8, 20, s, 0.5)
    # scalability: K=50,100 on strong attacks
    for K in [50, 100]:
        f = int(0.4 * K)
        for m in ["fedavg", "median", "multikrum", "fltrust", "brace"]:
            for atk in ["sign_flip", "alie"]:
                for s in [0, 1, 2]:
                    yield ("scale", m, atk, f, K, s, 0.5)
    # byzantine sweep (min-max)
    for f in [2, 4, 6, 8, 10]:
        for m in ["fltrust", "multikrum", "median", "rfa", "brace"]:
            for s in [0, 1, 2]:
                yield ("byz", m, "minmax", f, 20, s, 0.5)
    # alpha sweep (min-max)
    for a in [0.1, 0.3, 0.5, 1.0]:
        for m in ["fltrust", "multikrum", "brace"]:
            for s in [0, 1, 2]:
                yield ("alpha", m, "minmax", 8, 20, s, a)

def key(j):
    tag, m, atk, f, K, s, a = j
    return f"{tag}|{m}|{atk}|f{f}|K{K}|s{s}|a{a}"

def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    Xtr, ytr, Xte, yte = data()
    print(f"Edge-IIoTset loaded: train={len(ytr)} test={len(yte)} d_in={Xtr.shape[1]} "
          f"attack_ratio tr/te={ytr.mean():.3f}/{yte.mean():.3f}")
    J = list(jobs()); todo = [j for j in J if key(j) not in res]
    print(f"total={len(J)} done={len(J)-len(todo)} todo={len(todo)}")
    t0 = time.time()
    for j in todo:
        if time.time() - t0 > BUDGET:
            break
        tag, m, atk, f, K, s, a = j
        r = fl2.run(Xtr, ytr, Xte, yte, agg=m, attack=atk, f=f, K=K, rounds=30,
                    seed=s, subsample=12000, alpha=a)
        res[key(j)] = {"f1": r["f1"], "acc": r["acc"], "precision": r["precision"], "recall": r["recall"]}
        json.dump(res, open(OUT, "w"))
    left = len([j for j in J if key(j) not in res])
    print(f"remaining={left}", "ALL DONE" if left == 0 else "")

if __name__ == "__main__":
    main()

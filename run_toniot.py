"""TON-IoT experiments (second modern IoT dataset). Checkpointed.
  A binary robustness matrix: 8 methods x 6 attacks x 10 seeds (fl2 float)
  M multiclass (10 classes): 4 methods x 3 attacks x 10 seeds (fl3_multi, audited)
Uses cached preprocessed arrays. Writes results/toniot_partial.json.
"""
import json
import os

import numpy as np

from src import fl2, fl3_multi

OUT = "results/toniot_partial.json"
_BIN = np.load("data/toniot_bin_cache.npy", allow_pickle=True).item()
_MUL = np.load("data/toniot_multi_cache.npy", allow_pickle=True).item()

METH = ["fedavg", "krum", "multikrum", "trimmed_mean", "median", "rfa", "fltrust", "brace"]
ATTACKS = ["none", "label_flip", "sign_flip", "alie", "minmax", "minsum"]


def jobs():
    for atk in ATTACKS:
        for m in METH:
            for s in range(10):
                yield ("A", m, atk, s)
    for m in ["fedavg", "multikrum", "fltrust", "median"]:
        for atk in ["none", "sign_flip", "minmax"]:
            for s in range(10):
                yield ("M", m, atk, s)


def run_job(j):
    tag, m, atk, s = j
    if tag == "A":
        r = fl2.run(_BIN["Xtr"], _BIN["ytr"], _BIN["Xte"], _BIN["yte"],
                    agg=m, attack=atk, f=8, K=20, rounds=30, seed=s, subsample=12000, alpha=0.5)
        return {k: r[k] for k in ("f1", "acc", "precision", "recall")}
    f = 8 if m != "fedavg" else 0
    r = fl3_multi.run(_MUL["Xtr"], _MUL["ytr"], _MUL["Xte"], _MUL["yte"], _MUL["C"],
                      agg=m, attack=atk, f=f, K=20, rounds=30, seed=s, subsample=12000)
    return {"macro_f1": r["macro_f1"], "acc": r["acc"]}


def main():
    os.makedirs("results", exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    J = list(jobs()); todo = [j for j in J if "|".join(map(str, j)) not in res]
    print(f"total={len(J)} todo={len(todo)}", flush=True)
    for i, j in enumerate(todo):
        try:
            res["|".join(map(str, j))] = run_job(j)
        except Exception as e:
            res["|".join(map(str, j))] = {"error": f"{type(e).__name__}: {e}"}
        json.dump(res, open(OUT, "w"))
        v = res["|".join(map(str, j))]
        msg = v.get("f1", v.get("macro_f1", v.get("error")))
        print(f"[{i+1}/{len(todo)}] {'|'.join(map(str,j)):26s} "
              f"{('%.3f' % msg) if isinstance(msg, float) else msg}", flush=True)
    if len([j for j in J if '|'.join(map(str, j)) not in res]) == 0:
        print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()

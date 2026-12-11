"""Multiclass audited experiments (checkpointed, resumable).
2 datasets x 4 aggregators x 3 class-agnostic attacks x 10 seeds x 30 rounds.
Every round is fully audited, so this also confirms the accountability pipeline
is label-agnostic. Writes results/multi_partial.json.
"""
import json
import os
import time

from src import data_multiclass as dm, fl3_multi

OUT = "results/multi_partial.json"
_D = {}


def data(ds):
    if ds not in _D:
        _D[ds] = dm.load_nsl_multi() if ds == "nsl" else dm.load_unsw_multi()
    return _D[ds]


def jobs():
    for ds in ["nsl", "unsw"]:
        for m in ["fedavg", "multikrum", "fltrust", "median"]:
            for atk in ["none", "sign_flip", "minmax"]:
                for s in range(10):
                    yield (ds, m, atk, s)


def key(j):
    return "|".join(map(str, j))


def main():
    os.makedirs("results", exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    J = list(jobs())
    todo = [j for j in J if key(j) not in res]
    print(f"total={len(J)} done={len(J)-len(todo)} todo={len(todo)}", flush=True)
    for i, j in enumerate(todo):
        ds, m, atk, s = j
        Xtr, ytr, Xte, yte, C = data(ds)
        f = 8 if m != "fedavg" else 0
        try:
            r = fl3_multi.run(Xtr, ytr, Xte, yte, C, agg=m, attack=atk, f=f,
                              K=20, rounds=30, seed=s, subsample=12000)
            res[key(j)] = {"macro_f1": r["macro_f1"], "acc": r["acc"],
                           "per_class_f1": r["per_class_f1"]}
        except Exception as e:
            res[key(j)] = {"error": f"{type(e).__name__}: {e}"}
        json.dump(res, open(OUT, "w"))
        print(f"[{i+1}/{len(todo)}] {key(j):30s} "
              f"{'macro_f1=%.3f' % res[key(j)].get('macro_f1', 0) if 'macro_f1' in res[key(j)] else res[key(j)].get('error')}",
              flush=True)
    if len([j for j in J if key(j) not in res]) == 0:
        print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()

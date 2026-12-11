"""Rerun the Edge-IIoTset MULTICLASS robustness matrix on the leakage-hardened
(deduplicated + identifier-ablated) data, to confirm the multiclass results are
stable after the Phase-1 leakage audit. Binary is omitted: the leakage audit
showed it is trivially separable (stump F1=1.0) and thus uninformative for
robustness.

4 aggregators x 3 class-agnostic attacks x 10 seeds. Checkpointed.
Writes results/edge_clean_partial.json.
"""
import json
import os

import numpy as np

from src import fl3_multi

OUT = "results/edge_clean_partial.json"
_C = np.load("data/edge_multi_clean_cache.npy", allow_pickle=True).item()


def jobs():
    for m in ["fedavg", "multikrum", "fltrust", "median"]:
        for atk in ["none", "sign_flip", "minmax"]:
            for s in range(10):
                yield (m, atk, s)


def main():
    os.makedirs("results", exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    J = list(jobs())
    todo = [j for j in J if "|".join(map(str, j)) not in res]
    print(f"total={len(J)} todo={len(todo)}", flush=True)
    for i, j in enumerate(todo):
        m, atk, s = j
        f = 8 if m != "fedavg" else 0
        try:
            r = fl3_multi.run(_C["Xtr"], _C["ytr"], _C["Xte"], _C["yte"], _C["C"],
                              agg=m, attack=atk, f=f, K=20, rounds=30, seed=s,
                              subsample=12000)
            res["|".join(map(str, j))] = {"macro_f1": r["macro_f1"], "acc": r["acc"],
                                          "per_class_f1": r["per_class_f1"]}
        except Exception as e:
            res["|".join(map(str, j))] = {"error": f"{type(e).__name__}: {e}"}
        json.dump(res, open(OUT, "w"))
        v = res["|".join(map(str, j))]
        print(f"[{i+1}/{len(todo)}] {'|'.join(map(str,j)):24s} "
              f"{('macro_f1=%.3f' % v['macro_f1']) if 'macro_f1' in v else v['error']}", flush=True)
    if len([j for j in J if '|'.join(map(str, j)) not in res]) == 0:
        print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()

"""Issue 5: Edge-IIoTset overlap investigation.

Defines 'overlap' precisely (exact feature-vector equality after 4-dp rounding),
explains the dedup+ablation increase, and adds:
  - exact cross-split duplicate counts before/after ablation,
  - a ZERO-EXACT-OVERLAP split (drop test rows duplicating any train row),
  - a centralized MLP baseline,
alongside the stump / logistic / random-label / majority baselines.

Grouped / device / chronological splits are INFEASIBLE from the ML CSV: the base
loader drops frame.time, ip.src_host, ip.dst_host, so no grouping key survives.
This is reported as a limitation, not silently omitted.

Writes results/edge_overlap_audit.json.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score

from src import data_edge_clean as dc

CSV = "data/Edge-IIoTset dataset/Selected dataset for ML and DL/ML-EdgeIIoT-dataset.csv"


def rowset(A):
    return set(map(lambda r: hash(r.tobytes()), np.ascontiguousarray(A.round(4))))


def zero_overlap(Xtr, ytr, Xte, yte):
    """Drop test rows whose 4-dp feature vector duplicates any train row."""
    htr = rowset(Xtr)
    keep = np.array([hash(np.ascontiguousarray(Xte[i].round(4)).tobytes()) not in htr
                     for i in range(len(Xte))])
    return Xte[keep], yte[keep], int((~keep).sum())


def baselines(Xtr, ytr, Xte, yte, seed=0):
    binary = len(np.unique(np.concatenate([ytr, yte]))) == 2
    avg = "binary" if binary else "macro"
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(Xtr), min(40000, len(Xtr)), replace=False)
    st = DecisionTreeClassifier(max_depth=1).fit(Xtr[sub], ytr[sub])
    lr = LogisticRegression(max_iter=300).fit(Xtr[sub], ytr[sub])
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60,
                        random_state=seed).fit(Xtr[sub], ytr[sub])
    ysh = ytr[sub].copy(); rng.shuffle(ysh)
    lr2 = LogisticRegression(max_iter=300).fit(Xtr[sub], ysh)
    maj = np.bincount(yte).argmax()
    return {"stump_f1": float(f1_score(yte, st.predict(Xte), average=avg)),
            "logistic_f1": float(f1_score(yte, lr.predict(Xte), average=avg)),
            "centralized_mlp_f1": float(f1_score(yte, mlp.predict(Xte), average=avg)),
            "random_label_f1": float(f1_score(yte, lr2.predict(Xte), average=avg)),
            "majority_f1": float(f1_score(yte, np.full_like(yte, maj), average=avg))}


def main():
    rows = []
    for label, task in [("Attack_label", "binary"), ("Attack_type", "multiclass")]:
        # original (no dedup/ablate)
        Xtr, ytr, Xte, yte, d, aud0 = dc.load_clean(CSV, label_col=label, ablate=False, dedup=False)
        o0 = len(rowset(Xtr) & rowset(Xte))
        b0 = baselines(Xtr, ytr, Xte, yte)
        rows.append({"task": task, "split": "original", "overlap": o0,
                     "overlap_frac": o0 / len(yte), **b0})
        # dedup + ablate
        Xtr, ytr, Xte, yte, d, aud1 = dc.load_clean(CSV, label_col=label, ablate=True, dedup=True)
        o1 = len(rowset(Xtr) & rowset(Xte))
        b1 = baselines(Xtr, ytr, Xte, yte)
        rows.append({"task": task, "split": "dedup+ablated", "overlap": o1,
                     "overlap_frac": o1 / len(yte), "dups_removed": aud1["duplicates_removed"], **b1})
        # zero-exact-overlap (on dedup+ablated features)
        Xte2, yte2, dropped = zero_overlap(Xtr, ytr, Xte, yte)
        b2 = baselines(Xtr, ytr, Xte2, yte2)
        rows.append({"task": task, "split": "zero-overlap", "overlap": 0,
                     "test_rows_dropped": int(dropped), "test_n": int(len(yte2)), **b2})
        print(f"[{task}] orig overlap={o0} stump={b0['stump_f1']:.3f} | "
              f"dedup+abl overlap={o1} stump={b1['stump_f1']:.3f} mlp={b1['centralized_mlp_f1']:.3f} | "
              f"zero-overlap(-{dropped}) stump={b2['stump_f1']:.3f} mlp={b2['centralized_mlp_f1']:.3f}", flush=True)
    json.dump({"metric": "exact feature-vector equality after 4-dp rounding; the "
                         "increase after ablation is a dimensionality artifact "
                         "(fewer columns -> more identical vectors), not new leakage; "
                         "grouped/device/chronological splits infeasible (identifiers "
                         "dropped in base preprocessing)",
               "rows": rows}, open("results/edge_overlap_audit.json", "w"), indent=2)
    print("wrote results/edge_overlap_audit.json")


if __name__ == "__main__":
    main()

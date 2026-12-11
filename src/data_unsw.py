"""UNSW-NB15 loader (canonical training/testing partition).

- drops id and attack_cat
- one-hot encodes proto/service/state (categories fixed on TRAIN; unseen test
  categories map to all-zero, so there is no test->train leakage)
- standardizes numeric features using TRAIN mean/std only
- binary label (0 normal, 1 attack), already provided
Returns Xtr, ytr, Xte, yte (float32 / int64) and d_in.
"""
import numpy as np
import pandas as pd

CAT = ["proto", "service", "state"]
DROP = ["id", "attack_cat", "label"]


def load(train_csv="data/UNSW_train.csv", test_csv="data/UNSW_test.csv"):
    tr = pd.read_csv(train_csv)
    te = pd.read_csv(test_csv)
    ytr = tr["label"].to_numpy().astype(np.int64)
    yte = te["label"].to_numpy().astype(np.int64)

    num_cols = [c for c in tr.columns if c not in CAT + DROP]

    # numeric block, standardized on train stats
    Xtr_num = tr[num_cols].to_numpy(dtype=np.float64)
    Xte_num = te[num_cols].to_numpy(dtype=np.float64)
    mu = Xtr_num.mean(0); sd = Xtr_num.std(0); sd[sd == 0] = 1.0
    Xtr_num = ((Xtr_num - mu) / sd).astype(np.float32)
    Xte_num = ((Xte_num - mu) / sd).astype(np.float32)

    # categorical one-hot with categories fixed on train
    tr_cat = pd.get_dummies(tr[CAT].astype(str), prefix=CAT)
    te_cat = pd.get_dummies(te[CAT].astype(str), prefix=CAT)
    te_cat = te_cat.reindex(columns=tr_cat.columns, fill_value=0)
    Xtr_cat = tr_cat.to_numpy(dtype=np.float32)
    Xte_cat = te_cat.to_numpy(dtype=np.float32)

    Xtr = np.concatenate([Xtr_num, Xtr_cat], axis=1).astype(np.float32)
    Xte = np.concatenate([Xte_num, Xte_cat], axis=1).astype(np.float32)
    return Xtr, ytr, Xte, yte, Xtr.shape[1]


if __name__ == "__main__":
    Xtr, ytr, Xte, yte, d = load()
    print("UNSW-NB15:", Xtr.shape, Xte.shape, "d_in", d,
          "nan", bool(np.isnan(Xtr).any() or np.isnan(Xte).any()),
          "train attack-ratio", round(float(ytr.mean()), 3),
          "test attack-ratio", round(float(yte.mean()), 3))

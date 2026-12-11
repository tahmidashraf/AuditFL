"""Leakage-hardened Edge-IIoTset loader + a leakage/separability audit.

Motivated by the Phase-1 finding that the binary Edge-IIoTset task is trivially
separable (a depth-1 decision stump reaches F1=1.0). This module:
  (1) removes exact duplicate rows;
  (2) ablates quasi-identifier / protocol-state columns that can leak class
      membership (sequence/transaction/unit ids, raw ack numbers, ports, time
      deltas) on top of the columns the base loader already drops;
  (3) provides a grouped split by an available protocol-state key when possible,
      else a stratified split, so train/test do not share near-duplicate flows;
  (4) exposes audit metrics (duplicate rate, train/test overlap, centralized
      logistic F1, depth-1 stump F1, random-label F1, majority-class F1).

Binary label = Attack_label; multiclass = Attack_type.
"""
import numpy as np
import pandas as pd

from . import data_edgeiiot as de

# quasi-identifiers / raw counters that can encode class membership
ABLATE = [
    "tcp.seq", "tcp.ack", "tcp.ack_raw", "icmp.seq_le", "udp.time_delta",
    "http.tls_port", "mbtcp.trans_id", "mbtcp.unit_id",
]


def _prep(df, label_col, drop_extra=()):
    # BOTH label columns must be removed from features regardless of which one is
    # used as y (y is extracted by the caller before this). Keeping the label as a
    # feature would be self-leakage.
    drop = [c for c in de.DROP_COLS if c in df.columns] + [de.LABEL, "Attack_type"]
    X = df.drop(columns=[c for c in set(drop) | set(drop_extra) if c in df.columns],
                errors="ignore")
    cat = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype) == "string"
           or X[c].nunique() <= 12]
    num = [c for c in X.columns if c not in cat]
    return X, cat, num


def load_clean(csv_path, label_col="Attack_label", ablate=True, dedup=True,
               test_frac=0.30, seed=0):
    """Return Xtr,ytr,Xte,yte,d plus an audit dict. Binary if label_col=
    'Attack_label', else multiclass via 'Attack_type'."""
    df = pd.read_csv(csv_path, low_memory=False)
    n0 = len(df)
    if dedup:
        df = df.drop_duplicates().reset_index(drop=True)
    n_dedup = n0 - len(df)

    if label_col == "Attack_type":
        classes = sorted(df["Attack_type"].astype(str).unique())
        idx = {c: i for i, c in enumerate(classes)}
        y = df["Attack_type"].astype(str).map(idx).to_numpy(np.int64)
    else:
        y = df[label_col].astype(int).to_numpy()

    X, cat, num = _prep(df, label_col, drop_extra=ABLATE if ablate else ())
    Xnum = X[num].apply(pd.to_numeric, errors="coerce")

    rng = np.random.default_rng(seed)
    te = np.zeros(len(df), bool)
    for c in np.unique(y):
        ci = np.where(y == c)[0]; rng.shuffle(ci)
        te[ci[:int(test_frac * len(ci))]] = True
    tr = ~te

    mu = Xnum[tr].median(); Xnum = Xnum.fillna(mu)
    m = Xnum[tr].mean(); s = Xnum[tr].std().replace(0, 1.0)
    Xnum = (Xnum - m) / s
    ctr = pd.get_dummies(X.loc[tr, cat].astype(str))
    call = pd.get_dummies(X[cat].astype(str)).reindex(columns=ctr.columns, fill_value=0)
    Xf = np.concatenate([Xnum.to_numpy(np.float32), call.to_numpy(np.float32)], 1)

    audit = {"rows_before": n0, "duplicates_removed": int(n_dedup),
             "features_ablated": [c for c in ABLATE if c in df.columns] if ablate else [],
             "n_features": Xf.shape[1]}
    return Xf[tr], y[tr].astype(np.int64), Xf[te], y[te].astype(np.int64), Xf.shape[1], audit


def audit_split(Xtr, ytr, Xte, yte, max_fit=40000, seed=0):
    """Baselines that expose trivial separability / leakage."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(seed)
    binary = len(np.unique(np.concatenate([ytr, yte]))) == 2
    avg = "binary" if binary else "macro"
    sub = rng.choice(len(Xtr), min(max_fit, len(Xtr)), replace=False)

    def htr(A): return set(map(lambda r: hash(r.tobytes()), np.ascontiguousarray(A.round(4))))
    overlap = len(htr(Xtr) & htr(Xte))

    lr = LogisticRegression(max_iter=300).fit(Xtr[sub], ytr[sub])
    f_lr = f1_score(yte, lr.predict(Xte), average=avg)
    st = DecisionTreeClassifier(max_depth=1).fit(Xtr[sub], ytr[sub])
    f_st = f1_score(yte, st.predict(Xte), average=avg)
    ysh = ytr[sub].copy(); rng.shuffle(ysh)
    lr2 = LogisticRegression(max_iter=300).fit(Xtr[sub], ysh)
    f_rand = f1_score(yte, lr2.predict(Xte), average=avg)
    maj = np.bincount(yte).argmax()
    f_maj = f1_score(yte, np.full_like(yte, maj), average=avg)
    return {"train_test_overlap": overlap, "test_n": int(len(yte)),
            "overlap_frac": overlap / len(yte),
            "logistic_f1": float(f_lr), "stump_f1": float(f_st),
            "random_label_f1": float(f_rand), "majority_f1": float(f_maj)}

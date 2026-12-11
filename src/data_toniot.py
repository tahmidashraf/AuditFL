"""TON-IoT (Train_Test_Network.csv) loader for the audited FL pipeline.

A modern IoT/IIoT network-flow IDS dataset (UNSW Canberra). Unlike Edge-IIoTset's
binary task, TON-IoT is non-trivial once identifiers are removed. We drop the
identifier / leakage columns up front (IP addresses, ports, timestamp, and
high-cardinality free-text URI/subject/user-agent fields) so the task cannot be
solved by memorising endpoints.

Binary label = 'label' (0 normal, 1 attack); multiclass = 'type' (normal + 9
attack families). TON-IoT uses '-' for missing values; numerics are coerced and
imputed on TRAIN statistics only.
"""
import numpy as np
import pandas as pd

CSV = "data/Train_Test_Network.csv"
LABELS = ["label", "type"]
# identifiers / leakage / high-cardinality free text -> always dropped
DROP = ["ts", "src_ip", "dst_ip", "src_port", "dst_port",
        "dns_query", "http_uri", "http_user_agent",
        "ssl_subject", "ssl_issuer", "weird_addl"]


def _prep(df):
    X = df.drop(columns=[c for c in DROP + LABELS if c in df.columns], errors="ignore")
    # TON-IoT null token
    X = X.replace("-", np.nan)
    cat = [c for c in X.columns if X[c].dtype == object or X[c].nunique() <= 12]
    num = [c for c in X.columns if c not in cat]
    return X, cat, num


def load(csv_path=CSV, label_col="label", ablate=True, dedup=True,
         test_frac=0.30, seed=0):
    """Return Xtr, ytr, Xte, yte, d, audit-dict. Binary if label_col='label',
    else multiclass via 'type'."""
    df = pd.read_csv(csv_path, low_memory=False)
    n0 = len(df)
    if dedup:
        df = df.drop_duplicates().reset_index(drop=True)
    n_dedup = n0 - len(df)

    if label_col == "type":
        classes = sorted(df["type"].astype(str).unique())
        idx = {c: i for i, c in enumerate(classes)}
        y = df["type"].astype(str).map(idx).to_numpy(np.int64)
    else:
        y = df[label_col].astype(int).to_numpy()

    X, cat, num = _prep(df)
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
    Xf = np.nan_to_num(Xf, nan=0.0, posinf=0.0, neginf=0.0)

    audit = {"rows_before": n0, "duplicates_removed": int(n_dedup),
             "n_features": int(Xf.shape[1]), "identifiers_dropped": DROP}
    return Xf[tr], y[tr].astype(np.int64), Xf[te], y[te].astype(np.int64), Xf.shape[1], audit


def audit_split(Xtr, ytr, Xte, yte, seed=0):
    """Leakage / separability baselines (same protocol as the Edge-IIoTset audit)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import f1_score
    binary = len(np.unique(np.concatenate([ytr, yte]))) == 2
    avg = "binary" if binary else "macro"
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(Xtr), min(40000, len(Xtr)), replace=False)

    def hs(A): return set(map(lambda r: hash(r.tobytes()), np.ascontiguousarray(A.round(4))))
    overlap = len(hs(Xtr) & hs(Xte))
    st = DecisionTreeClassifier(max_depth=1).fit(Xtr[sub], ytr[sub])
    lr = LogisticRegression(max_iter=300).fit(Xtr[sub], ytr[sub])
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60, random_state=seed).fit(Xtr[sub], ytr[sub])
    ysh = ytr[sub].copy(); rng.shuffle(ysh)
    lr2 = LogisticRegression(max_iter=300).fit(Xtr[sub], ysh)
    maj = np.bincount(yte).argmax()
    return {"overlap": overlap, "overlap_frac": overlap / len(yte),
            "stump_f1": float(f1_score(yte, st.predict(Xte), average=avg)),
            "logistic_f1": float(f1_score(yte, lr.predict(Xte), average=avg)),
            "centralized_mlp_f1": float(f1_score(yte, mlp.predict(Xte), average=avg)),
            "random_label_f1": float(f1_score(yte, lr2.predict(Xte), average=avg)),
            "majority_f1": float(f1_score(yte, np.full_like(yte, maj), average=avg))}


if __name__ == "__main__":
    for lab, tag in [("label", "binary"), ("type", "multiclass")]:
        Xtr, ytr, Xte, yte, d, a = load(label_col=lab)
        au = audit_split(Xtr, ytr, Xte, yte)
        print(f"[{tag}] train={len(ytr)} test={len(yte)} d={d} dups={a['duplicates_removed']} "
              f"stump={au['stump_f1']:.3f} logreg={au['logistic_f1']:.3f} "
              f"mlp={au['centralized_mlp_f1']:.3f} rand={au['random_label_f1']:.3f} maj={au['majority_f1']:.3f}")

"""Edge-IIoTset loader for the federated IDS pipeline.

Downloads the dataset via kagglehub (as specified by the dataset authors) and
preprocesses the ML/DL "selected" CSV into a binary intrusion-detection task.

Binary label column: 'Attack_label' (0 = normal, 1 = attack).
Multi-class label column: 'Attack_type' (Normal + 14 attack classes) -- optional.

Standard leakage/identifier columns are dropped (per the dataset authors'
preprocessing notes): timestamps, host IPs, ARP IPv4 strings, raw HTTP/TCP
payload fields, and high-cardinality free-text fields.

NOTE: this sandbox cannot reach Kaggle (network is restricted to GitHub/PyPI),
so this loader is released as runnable code and the Edge-IIoTset experiments are
marked PENDING in the manuscript. Run it on a Kaggle-authenticated machine.
"""
import os
import numpy as np
import pandas as pd

# columns to drop: identifiers / leakage / raw payloads / free-text
DROP_COLS = [
    "frame.time", "ip.src_host", "ip.dst_host",
    "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
    "http.file_data", "http.request.full_uri", "http.request.uri.query",
    "icmp.transmit_timestamp", "tcp.options", "tcp.payload",
    "tcp.srcport", "tcp.dstport", "udp.port", "mqtt.msg",
    "Attack_type",            # multi-class label: drop for the binary task
]
LABEL = "Attack_label"


def _download():
    import kagglehub
    path = kagglehub.dataset_download(
        "mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot")
    # locate the ML/DL selected CSV
    for root, _, files in os.walk(path):
        for f in files:
            if f in ("DNN-EdgeIIoT-dataset.csv", "ML-EdgeIIoT-dataset.csv"):
                return os.path.join(root, f)
    raise FileNotFoundError("Edge-IIoTset selected ML/DL CSV not found under " + path)


def load(csv_path=None, test_frac=0.30, seed=0, max_rows=None):
    """Return Xtr, ytr, Xte, yte, d_in for binary Edge-IIoTset.

    csv_path: if None, download via kagglehub. test_frac: stratified holdout.
    Preprocessing: drop leakage cols, one-hot low-cardinality categoricals,
    standardize numerics on TRAIN stats only (no leakage).
    """
    if csv_path is None:
        csv_path = _download()
    df = pd.read_csv(csv_path, low_memory=False)
    if max_rows:
        df = df.sample(n=min(max_rows, len(df)), random_state=seed)

    y = df[LABEL].astype(int).to_numpy()
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns] + [LABEL],
                errors="ignore")

    # split categorical (object / low-cardinality) vs numeric
    cat_cols = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype) == "string"
                or X[c].nunique() <= 12]
    num_cols = [c for c in X.columns if c not in cat_cols]

    # numeric: coerce, fill NaN with train median later
    Xnum = X[num_cols].apply(pd.to_numeric, errors="coerce")

    # stratified train/test split (index-based, no leakage)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    te = np.zeros(len(df), bool)
    for c in np.unique(y):
        ci = idx[y == c]
        rng.shuffle(ci)
        te[ci[:int(test_frac * len(ci))]] = True
    tr = ~te

    # numerics standardized on TRAIN stats
    mu = Xnum[tr].median()
    Xnum = Xnum.fillna(mu)
    m = Xnum[tr].mean(); s = Xnum[tr].std().replace(0, 1.0)
    Xnum = (Xnum - m) / s

    # categoricals one-hot with categories fixed on TRAIN
    cat_tr = pd.get_dummies(X.loc[tr, cat_cols].astype(str))
    cat_all = pd.get_dummies(X[cat_cols].astype(str)).reindex(columns=cat_tr.columns, fill_value=0)

    Xfull = np.concatenate([Xnum.to_numpy(np.float32), cat_all.to_numpy(np.float32)], axis=1)
    Xtr, ytr = Xfull[tr], y[tr].astype(np.int64)
    Xte, yte = Xfull[te], y[te].astype(np.int64)
    return Xtr, ytr, Xte, yte, Xfull.shape[1]


def describe(csv_path=None):
    """Print exact dataset statistics (run on a machine with the real CSV)."""
    Xtr, ytr, Xte, yte, d = load(csv_path)
    print(f"Edge-IIoTset: train={len(ytr)} test={len(yte)} features={d}")
    print(f"  train attack ratio={ytr.mean():.3f} test attack ratio={yte.mean():.3f}")
    print(f"  NaN: {bool(np.isnan(Xtr).any() or np.isnan(Xte).any())}")


if __name__ == "__main__":
    describe()

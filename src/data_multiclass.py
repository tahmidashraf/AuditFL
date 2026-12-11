"""Multiclass loaders for NSL-KDD (5 classes) and UNSW-NB15 (10 classes).

Same preprocessing as the binary loaders (train-fixed one-hot, train-statistic
standardization) but returns integer class labels instead of normal-vs-attack,
so the paper can report multiclass macro-F1 (a standard IoT-J expectation the
binary-only study lacked). The audit layer is label-agnostic: it commits and
verifies update vectors, so nothing in the accountability pipeline changes.
"""
import numpy as np
import pandas as pd

from .data import COLS, CAT, NUM

# canonical NSL-KDD 5-superclass map (Normal, DoS, Probe, R2L, U2R)
NSL_MAP = {"normal": 0,
           "neptune": 1, "smurf": 1, "back": 1, "teardrop": 1, "pod": 1,
           "land": 1, "apache2": 1, "processtable": 1, "mailbomb": 1,
           "udpstorm": 1, "worm": 1,
           "satan": 2, "ipsweep": 2, "portsweep": 2, "nmap": 2, "mscan": 2,
           "saint": 2,
           "warezclient": 3, "guess_passwd": 3, "warezmaster": 3, "imap": 3,
           "ftp_write": 3, "multihop": 3, "phf": 3, "spy": 3, "snmpguess": 3,
           "named": 3, "xlock": 3, "xsnoop": 3, "sendmail": 3, "httptunnel": 3,
           "snmpgetattack": 3,
           "buffer_overflow": 4, "rootkit": 4, "loadmodule": 4, "perl": 4,
           "sqlattack": 4, "xterm": 4, "ps": 4}
NSL_CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def load_nsl_multi(train_path="data/KDDTrain.txt", test_path="data/KDDTest.txt"):
    tr = pd.read_csv(train_path, names=COLS)
    te = pd.read_csv(test_path, names=COLS)
    ytr = tr["label"].map(lambda x: NSL_MAP.get(x, 3)).to_numpy(np.int64)  # unknown->R2L
    yte = te["label"].map(lambda x: NSL_MAP.get(x, 3)).to_numpy(np.int64)
    full = pd.concat([tr[CAT], te[CAT]], axis=0)
    dummies = pd.get_dummies(full, columns=CAT)
    Xtr_cat = dummies.iloc[:len(tr)].to_numpy(np.float32)
    Xte_cat = dummies.iloc[len(tr):].to_numpy(np.float32)
    Xtr_num = tr[NUM].to_numpy(np.float32); Xte_num = te[NUM].to_numpy(np.float32)
    mu = Xtr_num.mean(0); sd = Xtr_num.std(0); sd[sd == 0] = 1.0
    Xtr = np.hstack([(Xtr_num - mu) / sd, Xtr_cat]).astype(np.float32)
    Xte = np.hstack([(Xte_num - mu) / sd, Xte_cat]).astype(np.float32)
    return Xtr, ytr, Xte, yte, 5


UNSW_CAT = ["proto", "service", "state"]
UNSW_CLASSES = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS",
                "Reconnaissance", "Analysis", "Backdoor", "Shellcode", "Worms"]
_UNSW_IDX = {c: i for i, c in enumerate(UNSW_CLASSES)}


def load_unsw_multi(train_csv="data/UNSW_train.csv", test_csv="data/UNSW_test.csv"):
    tr = pd.read_csv(train_csv); te = pd.read_csv(test_csv)

    def lab(df):
        cat = df["attack_cat"].fillna("Normal").astype(str).str.strip()
        cat = cat.replace({"": "Normal"})
        return cat.map(lambda x: _UNSW_IDX.get(x, 0)).to_numpy(np.int64)
    ytr, yte = lab(tr), lab(te)
    drop = ["id", "attack_cat", "label"]
    num_cols = [c for c in tr.columns if c not in UNSW_CAT + drop]
    Xtr_num = tr[num_cols].to_numpy(np.float64); Xte_num = te[num_cols].to_numpy(np.float64)
    mu = Xtr_num.mean(0); sd = Xtr_num.std(0); sd[sd == 0] = 1.0
    Xtr_num = ((Xtr_num - mu) / sd).astype(np.float32)
    Xte_num = ((Xte_num - mu) / sd).astype(np.float32)
    tr_cat = pd.get_dummies(tr[UNSW_CAT].astype(str), prefix=UNSW_CAT)
    te_cat = pd.get_dummies(te[UNSW_CAT].astype(str), prefix=UNSW_CAT)
    te_cat = te_cat.reindex(columns=tr_cat.columns, fill_value=0)
    Xtr = np.concatenate([Xtr_num, tr_cat.to_numpy(np.float32)], 1).astype(np.float32)
    Xte = np.concatenate([Xte_num, te_cat.to_numpy(np.float32)], 1).astype(np.float32)
    return Xtr, ytr, Xte, yte, 10


if __name__ == "__main__":
    for name, fn in [("NSL", load_nsl_multi), ("UNSW", load_unsw_multi)]:
        Xtr, ytr, Xte, yte, C = fn()
        print(f"{name}: X{Xtr.shape} classes={C} "
              f"train dist={np.bincount(ytr, minlength=C).tolist()}")

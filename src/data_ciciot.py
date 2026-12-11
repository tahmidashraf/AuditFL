"""CICIoT2023 loader (reviewer #1). 46 numeric flow-statistic features + label.
No endpoint identifiers present (aggregated flow features), so no identifier ablation
needed. Binary = BenignTraffic vs attack. Subsamples the (pre-shuffled) train/test CSVs,
standardises numerics on train stats, handles inf/nan. Returns (Xtr,ytr,Xte,yte).
"""
import numpy as np, pandas as pd

BASE = "paper/CICIOT23"

def _load(path, nrows, seed):
    df = pd.read_csv(path, nrows=nrows)
    df.columns = [c.strip() for c in df.columns]
    y = (df["label"].astype(str) != "BenignTraffic").astype(np.int64).values  # 1=attack
    X = df.drop(columns=["label"]).apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y

def load(ntrain=40000, ntest=10000, seed=0, read_train=160000, read_test=60000):
    Xtr, ytr = _load(f"{BASE}/train/train.csv", read_train, seed)
    Xte, yte = _load(f"{BASE}/test/test.csv", read_test, seed)
    rng = np.random.default_rng(seed)
    # stratified subsample so benign (rare) is represented
    def strat(X, y, n):
        idx0 = np.where(y == 0)[0]; idx1 = np.where(y == 1)[0]
        n0 = min(len(idx0), n // 2); n1 = n - n0
        take = np.concatenate([rng.choice(idx0, n0, replace=False),
                               rng.choice(idx1, min(len(idx1), n1), replace=False)])
        rng.shuffle(take)
        return X[take], y[take]
    Xtr, ytr = strat(Xtr, ytr, ntrain); Xte, yte = strat(Xte, yte, ntest)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr = ((Xtr - mu) / sd).astype(np.float32); Xte = ((Xte - mu) / sd).astype(np.float32)
    return Xtr, ytr.astype(np.int64), Xte, yte.astype(np.int64)

if __name__ == "__main__":
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import f1_score
    Xtr, ytr, Xte, yte = load()
    print(f"train {Xtr.shape} benign%={100*(ytr==0).mean():.1f} | test {Xte.shape} benign%={100*(yte==0).mean():.1f}")
    # separability audit: depth-1 stump + random-label baseline
    for depth, tag in [(1, "stump depth-1"), (None, "full tree")]:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xtr, ytr)
        print(f"  {tag}: test F1={f1_score(yte, clf.predict(Xte)):.3f}")
    yr = np.random.default_rng(0).permutation(ytr)
    clf = DecisionTreeClassifier(max_depth=None, random_state=0).fit(Xtr, yr)
    print(f"  random-label full tree: test F1={f1_score(yte, clf.predict(Xte)):.3f} (majority check)")

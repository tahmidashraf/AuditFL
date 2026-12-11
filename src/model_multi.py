"""Multiclass MLP head + macro-F1 evaluation, reusing the binary flat-vector
DELTA API so all aggregators and the audit layer operate unchanged.
"""
import numpy as np
import torch
import torch.nn as nn

from .model_torch import MLP, _flatten, _load_flat

torch.set_num_threads(1)


def make_model(d_in, hidden=(128, 64), d_out=5, seed=0):
    torch.manual_seed(seed)
    return MLP(d_in, hidden=hidden, d_out=d_out)


def local_train(global_vec, X, y, d_in, d_out, lr=0.1, steps=2, seed=0,
                hidden=(128, 64), batch=4096):
    m = make_model(d_in, hidden=hidden, d_out=d_out, seed=seed)
    _load_flat(m, np.asarray(global_vec, np.float32))
    Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.long)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    n = Xt.shape[0]
    for _ in range(steps):
        if n > batch:
            idx = torch.randperm(n)[:batch]
            xb, yb = Xt[idx], yt[idx]
        else:
            xb, yb = Xt, yt
        opt.zero_grad()
        lossf(m(xb), yb).backward()
        opt.step()
    new = _flatten(m).numpy().astype(np.float32)
    return new - np.asarray(global_vec, np.float32)


@torch.no_grad()
def evaluate_multi(global_vec, X, y, d_in, d_out, hidden=(128, 64)):
    m = make_model(d_in, hidden=hidden, d_out=d_out, seed=0)
    _load_flat(m, np.asarray(global_vec, np.float32))
    Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    pred = m(Xt).argmax(1).numpy()
    y = np.asarray(y)
    acc = float((pred == y).mean())
    f1s = []
    for c in range(d_out):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    # macro-F1 over classes present in the test set
    present = [c for c in range(d_out) if (y == c).any()]
    macro = float(np.mean([f1s[c] for c in present]))
    return dict(acc=acc, macro_f1=macro, per_class_f1=f1s)

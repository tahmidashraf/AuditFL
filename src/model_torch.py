"""PyTorch MLP for federated IDS, exposing the same flat-vector DELTA API as the
numpy model so all aggregators operate unchanged on 1-D update vectors.

Supports a configurable hidden stack so we can run a deeper model than the
original 122-64-2 prototype (e.g. [128, 64]).
"""
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)  # deterministic, single-CPU environment


class MLP(nn.Module):
    def __init__(self, d_in, hidden=(128, 64), d_out=2):
        super().__init__()
        layers = []
        prev = d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers += [nn.Linear(prev, d_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _flatten(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def _load_flat(model, vec):
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(torch.as_tensor(vec[i:i + n], dtype=torch.float32).reshape(p.shape))
            i += n


def make_model(d_in, hidden=(128, 64), seed=0):
    torch.manual_seed(seed)
    return MLP(d_in, hidden=hidden)


def num_params(d_in, hidden=(128, 64), d_out=2):
    m = MLP(d_in, hidden=hidden, d_out=d_out)
    return int(sum(p.numel() for p in m.parameters()))


def local_train(global_vec, X, y, d_in, lr=0.1, steps=3, seed=0,
                hidden=(128, 64), batch=4096):
    """SGD from the global model; returns the DELTA (local - global) as np.float32."""
    m = make_model(d_in, hidden=hidden, seed=seed)
    _load_flat(m, np.asarray(global_vec, dtype=np.float32))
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
        loss = lossf(m(xb), yb)
        loss.backward()
        opt.step()
    new = _flatten(m).numpy().astype(np.float32)
    return new - np.asarray(global_vec, dtype=np.float32)


@torch.no_grad()
def evaluate(global_vec, X, y, d_in, hidden=(128, 64)):
    m = make_model(d_in, hidden=hidden, seed=0)
    _load_flat(m, np.asarray(global_vec, dtype=np.float32))
    Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    pred = m(Xt).argmax(1).numpy()
    y = np.asarray(y)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(acc=acc, precision=prec, recall=rec, f1=f1)

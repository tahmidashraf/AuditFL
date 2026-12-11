"""Upgraded federated training loop (v2).

- PyTorch MLP (configurable depth)
- non-IID Dirichlet partition
- simple Byzantine attacks (sign/gaussian/scaling/label-flip/on-off) AND strong
  coordinated attacks (ALIE, min-max, min-sum) crafted from the benign set
- supports large K, optional audit ledger
"""
import numpy as np
from . import model_torch as M
from . import aggregators as AG
from .attacks import apply_attack
from .attacks_strong import craft, COORDINATED
from .ledger import AuditLedger


def dirichlet_partition(y, K, alpha, rng):
    idx_by_c = {c: rng.permutation(np.where(y == c)[0]) for c in np.unique(y)}
    shards = [[] for _ in range(K)]
    for c, idx in idx_by_c.items():
        prop = rng.dirichlet([alpha] * K)
        cuts = (np.cumsum(prop) * len(idx)).astype(int)[:-1]
        for k, part in enumerate(np.split(idx, cuts)):
            shards[k].extend(part.tolist())
    return [np.array(s, dtype=np.int64) for s in shards]


def run(Xtr, ytr, Xte, yte, agg="fedavg", attack="none", f=0, K=20, rounds=30,
        alpha=0.5, lr=0.1, local_steps=2, seed=0, subsample=12000,
        root_size=200, hidden=(128, 64), use_ledger=False, beta=0.8):
    rng = np.random.default_rng(seed)
    d_in = Xtr.shape[1]
    if subsample and subsample < len(Xtr):
        sel = rng.choice(len(Xtr), subsample, replace=False)
        Xtr = Xtr[sel]; ytr = ytr[sel]
    root_idx = rng.choice(len(Xtr), root_size, replace=False)
    Xroot, yroot = Xtr[root_idx], ytr[root_idx]
    shards = dirichlet_partition(ytr, K, alpha, rng)
    mal = set(rng.choice(K, f, replace=False).tolist()) if f > 0 else set()

    g = M.make_model(d_in, hidden=hidden, seed=seed)
    g = np.concatenate([p.detach().numpy().ravel() for p in g.parameters()]).astype(np.float32)
    rep = np.ones(K) * 0.5
    ledger = AuditLedger() if use_ledger else None
    hist = []

    for t in range(rounds):
        # --- per-client honest updates (malicious also compute honestly first) ---
        U = []
        for k in range(K):
            Xk, yk = Xtr[shards[k]], ytr[shards[k]]
            if len(Xk) == 0:
                Xk, yk = Xtr[:8], ytr[:8]
            atk = attack
            if attack == "onoff_signflip":
                atk = "sign_flip" if (t % 2 == 1) else "none"
            if k in mal and atk == "label_flip":
                yk = 1 - yk
            u = M.local_train(g, Xk, yk, d_in, lr=lr, steps=local_steps,
                              seed=seed * 100 + k, hidden=hidden)
            U.append(u.astype(np.float32))

        # --- apply attacks ---
        eff = attack if attack != "onoff_signflip" else ("sign_flip" if (t % 2 == 1) else "none")
        if eff in COORDINATED and mal:
            benign = [U[k] for k in range(K) if k not in mal]
            m_upd = craft(eff, benign, K, f)
            for k in mal:
                U[k] = m_upd
        elif eff in ("sign_flip", "gaussian", "scaling"):
            for k in mal:
                U[k] = apply_attack(eff, U[k], rng).astype(np.float32)
        # label_flip handled at training; none -> nothing

        ids = list(range(K))
        if agg == "fedavg":
            d = AG.fedavg(U)
        elif agg == "krum":
            d = AG.krum(U, f=f)
        elif agg == "multikrum":
            d = AG.multikrum(U, f=f)
        elif agg == "trimmed_mean":
            d = AG.trimmed_mean(U, f=f)
        elif agg == "median":
            d = AG.coord_median(U)
        elif agg == "rfa":
            d = AG.rfa(U)
        elif agg == "bulyan":
            d = AG.bulyan(U, f=f)
        elif agg == "fltrust":
            r = M.local_train(g, Xroot, yroot, d_in, lr=lr, steps=local_steps,
                             seed=seed, hidden=hidden)
            d = AG.fltrust(U, root_update=r)
        elif agg.startswith("brace"):
            from .agg_patch import brace_flags
            ur = ("norep" not in agg); un = ("nonorm" not in agg)
            d, rep, ts, w = brace_flags(U, rep=rep, use_rep=ur, use_norm=un, beta=beta)
            if ledger is not None:
                ledger.commit_round(t, ids, U, ts, rep, w)
        else:
            raise ValueError(agg)

        g = g + d
        if t == rounds - 1 or t % 10 == 0:
            hist.append((t, M.evaluate(g, Xte, yte, d_in, hidden=hidden)["f1"]))

    res = M.evaluate(g, Xte, yte, d_in, hidden=hidden)
    res["hist"] = hist
    if ledger is not None:
        res["overhead"] = ledger.overhead()
    return res

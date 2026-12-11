"""Audited multiclass FL runner: identical accountability pipeline (fixed-point
quantization, signing, receipts, C_t commitment, per-round auditing) with a
multiclass MLP head and macro-F1 evaluation. Attacks that operate on update
vectors (sign_flip, ALIE, min-max, min-sum) are class-agnostic and carry over;
label_flip is generalized to a random class shift for malicious clients.
"""
import numpy as np

from . import model_multi as MM
from .attacks import apply_attack
from .attacks_strong import craft, COORDINATED
from .fl2 import dirichlet_partition
from .fl_audited import AuditedSession


def run(Xtr, ytr, Xte, yte, n_classes, agg="fedavg", attack="none", f=0, K=20,
        rounds=30, alpha=0.5, lr=0.1, local_steps=2, seed=0, subsample=12000,
        root_size=200, hidden=(128, 64), audit_every_round=True):
    rng = np.random.default_rng(seed)
    d_in = Xtr.shape[1]
    if subsample and subsample < len(Xtr):
        sel = rng.choice(len(Xtr), subsample, replace=False)
        Xtr = Xtr[sel]; ytr = ytr[sel]
    root_idx = rng.choice(len(Xtr), root_size, replace=False)
    Xroot, yroot = Xtr[root_idx], ytr[root_idx]
    shards = dirichlet_partition(ytr, K, alpha, rng)
    mal = set(rng.choice(K, f, replace=False).tolist()) if f > 0 else set()

    g0 = MM.make_model(d_in, hidden=hidden, d_out=n_classes, seed=seed)
    theta0 = np.concatenate([p.detach().numpy().ravel()
                             for p in g0.parameters()]).astype(np.float32)

    cfg = {"f": f} if agg in ("krum", "multikrum", "trimmed_mean", "bulyan") else {}
    if agg == "krum":
        cfg["m"] = 1
    if agg == "rfa":
        cfg = {"iters": 8, "eps_q": 1}
    session = AuditedSession(seed.to_bytes(4, "big") + b"\x00" * 28,
                             list(range(K)), agg, cfg, theta0,
                             audit_every_round=audit_every_round)
    counts = {k: max(1, len(shards[k])) for k in range(K)}
    hist = []
    for t in range(rounds):
        g = session.theta_float().astype(np.float32)
        U = []
        for k in range(K):
            Xk, yk = Xtr[shards[k]], ytr[shards[k]]
            if len(Xk) == 0:
                Xk, yk = Xtr[:8], ytr[:8]
            if k in mal and attack == "label_flip":
                yk = (yk + 1 + rng.integers(0, n_classes - 1, size=len(yk))) % n_classes
            u = MM.local_train(g, Xk, yk, d_in, n_classes, lr=lr,
                               steps=local_steps, seed=seed * 100 + k, hidden=hidden)
            U.append(u.astype(np.float32))
        if attack in COORDINATED and mal:
            benign = [U[k] for k in range(K) if k not in mal]
            m_upd = craft(attack, benign, K, f)
            for k in mal:
                U[k] = m_upd
        elif attack in ("sign_flip", "gaussian", "scaling"):
            for k in mal:
                U[k] = apply_attack(attack, U[k], rng).astype(np.float32)
        root_update = None
        if agg == "fltrust":
            root_update = MM.local_train(g, Xroot, yroot, d_in, n_classes, lr=lr,
                                         steps=local_steps, seed=seed, hidden=hidden)
        session.run_round_updates(t + 1, {k: U[k] for k in range(K)},
                                  counts=counts, root_update=root_update)
        if t == rounds - 1:
            gf = session.theta_float().astype(np.float32)
            hist.append((t, MM.evaluate_multi(gf, Xte, yte, d_in, n_classes,
                                              hidden=hidden)["macro_f1"]))
    gf = session.theta_float().astype(np.float32)
    res = MM.evaluate_multi(gf, Xte, yte, d_in, n_classes, hidden=hidden)
    res["hist"] = hist
    res["overhead"] = dict(session.stats)
    return res

"""Audited federated training loop (v3 = Direction B).

Same protocol as fl2 (PyTorch MLP, Dirichlet non-IID partition, identical
attack implementations and seeding) but aggregation runs through the audited
pipeline: fixed-point quantization, Ed25519-signed updates, coordinator
receipts, extended round commitment C_t, and (optionally) full independent
auditing of every round. Supports the 8 standard rules via quant_agg kernels.

Differences from fl2 that experiments must account for:
- aggregation is fixed-point (H3 quantization ablation compares against fl2);
- Bulyan validity (K >= 4f+3) is enforced, not silently bypassed.
"""
import time
import numpy as np

from . import model_torch as M
from .attacks import apply_attack
from .attacks_strong import craft, COORDINATED
from .fl2 import dirichlet_partition
from .fl_audited import AuditedSession


def run(Xtr, ytr, Xte, yte, agg="fedavg", attack="none", f=0, K=20, rounds=30,
        alpha=0.5, lr=0.1, local_steps=2, seed=0, subsample=12000,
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

    g0 = M.make_model(d_in, hidden=hidden, seed=seed)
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
    t_train = 0.0
    t0_all = time.perf_counter()
    for t in range(rounds):
        g = session.theta_float().astype(np.float32)
        # --- per-client honest updates (identical logic to fl2) ---
        tt = time.perf_counter()
        U = []
        for k in range(K):
            Xk, yk = Xtr[shards[k]], ytr[shards[k]]
            if len(Xk) == 0:
                Xk, yk = Xtr[:8], ytr[:8]
            if k in mal and attack == "label_flip":
                yk = 1 - yk
            u = M.local_train(g, Xk, yk, d_in, lr=lr, steps=local_steps,
                              seed=seed * 100 + k, hidden=hidden)
            U.append(u.astype(np.float32))
        # --- apply attacks (identical logic to fl2) ---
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
            root_update = M.local_train(g, Xroot, yroot, d_in, lr=lr,
                                        steps=local_steps, seed=seed,
                                        hidden=hidden)
        t_train += time.perf_counter() - tt

        session.run_round_updates(t + 1, {k: U[k] for k in range(K)},
                                  counts=counts, root_update=root_update)
        if t == rounds - 1 or t % 10 == 0:
            gf = session.theta_float().astype(np.float32)
            hist.append((t, M.evaluate(gf, Xte, yte, d_in, hidden=hidden)["f1"]))

    gf = session.theta_float().astype(np.float32)
    res = M.evaluate(gf, Xte, yte, d_in, hidden=hidden)
    res["hist"] = hist
    res["overhead"] = dict(session.stats,
                           train_s=t_train,
                           total_s=time.perf_counter() - t0_all,
                           rounds=rounds, K=K)
    res["session"] = session
    return res

"""Strong, coordinated (omniscient) Byzantine attacks.

These adversaries see the benign updates of the round and craft a single
malicious update assigned to all compromised clients. References:
  - ALIE: Baruch, Baruch, Goldberg, "A little is enough", NeurIPS 2019.
  - min-max / min-sum: Shejwalkar & Houmansadr, "Manipulating the Byzantine",
    NDSS 2021 (a.k.a. Fang-style optimised local model poisoning).
  - IPM: Xie et al., inner-product manipulation (here as the min-sum family).
"""
import numpy as np
from scipy.stats import norm

COORDINATED = {"alie", "minmax", "minsum", "ipm"}


def _stats(benign):
    M = np.stack(benign, 0)
    return M, M.mean(0), M.std(0)


def alie(benign, K, f):
    """mal = mean - z * std, with z from the ALIE supportability bound."""
    _, mu, sd = _stats(benign)
    s = np.floor(K / 2 + 1) - f
    frac = (K - f - s) / max(K - f, 1)
    frac = min(max(frac, 1e-3), 1 - 1e-3)
    z = float(norm.ppf(frac))
    z = max(z, 0.0)
    return (mu - z * sd).astype(np.float32)


def _minmax(benign, dev):
    """Largest gamma s.t. max dist(mal, benign) <= max pairwise benign dist."""
    M, mu, _ = _stats(benign)
    # max pairwise distance among benign
    dists = []
    for i in range(len(benign)):
        d = np.linalg.norm(M - M[i], axis=1)
        dists.append(d.max())
    threshold = max(dists)
    lo, hi = 0.0, 100.0
    for _ in range(30):
        g = (lo + hi) / 2
        mal = mu + g * dev
        dmax = np.linalg.norm(M - mal, axis=1).max()
        if dmax <= threshold:
            lo = g
        else:
            hi = g
    return (mu + lo * dev).astype(np.float32)


def _minsum(benign, dev):
    """Largest gamma s.t. sum dist^2(mal, benign) <= max_i sum_j dist^2(b_i,b_j)."""
    M, mu, _ = _stats(benign)
    sums = []
    for i in range(len(benign)):
        d2 = ((M - M[i]) ** 2).sum(1)
        sums.append(d2.sum())
    threshold = max(sums)
    lo, hi = 0.0, 100.0
    for _ in range(30):
        g = (lo + hi) / 2
        mal = mu + g * dev
        s2 = ((M - mal) ** 2).sum(1).sum()
        if s2 <= threshold:
            lo = g
        else:
            hi = g
    return (mu + lo * dev).astype(np.float32)


def craft(name, benign, K, f):
    """Return a single crafted malicious update (assigned to all malicious clients)."""
    _, mu, sd = _stats(benign)
    if name == "alie":
        return alie(benign, K, f)
    # perturbation direction: negative std (deviation), a strong generic choice
    dev = -sd
    nz = np.linalg.norm(dev)
    if nz > 0:
        dev = dev / nz * np.linalg.norm(mu + 1e-9)
    if name == "minmax":
        return _minmax(benign, dev)
    if name in ("minsum", "ipm"):
        return _minsum(benign, dev)
    raise ValueError(name)

"""Decision-tuple extraction per aggregator, and a real Merkle inclusion-proof
harness. This backs the aggregator-to-audit mapping table with executable code:
for every aggregation rule we define exactly what (tau, rho, w, witness) is
committed, run the audit ledger with it, and measure real witness sizes and
Merkle proof lengths.
"""
import hashlib
import numpy as np
from . import aggregators as AG


def H(b):
    return hashlib.sha256(b).digest()


def _norm_w(w):
    s = w.sum()
    return w / s if s > 0 else np.ones_like(w) / len(w)


def decision_tuple(name, U, f=0, root_update=None, rep=None, beta=0.8):
    """Return per-client (tau, rho, w) and a short witness descriptor for `name`.

    Aggregators without explicit trust/reputation are represented by a
    well-defined effective decision:
      - FedAvg: uniform weight; witness = none (full average).
      - Krum/Multi-Krum: selected-client mask -> tau in {0,1}; witness = pairwise
        distance scores.
      - Trimmed-Mean: per-coordinate kept fraction -> tau = fraction of coords
        retained; witness = trimmed coordinate mask.
      - Median: per-coordinate selection frequency -> tau = fraction of coords
        for which the client is the median; witness = none (deterministic).
      - FLTrust: tau = ReLU(cos) to root update; witness = root-update hash.
      - RFA: tau = normalised Weiszfeld weight; witness = none (deterministic).
      - BRACE: tau = ReLU(cos) to median reference; rho = EMA reputation; witness = none.
    """
    n = len(U)
    M = np.stack(U, 0)
    rho = np.zeros(n) if rep is None else np.asarray(rep, float)
    witness = "none"

    if name == "fedavg":
        tau = np.ones(n)
        w = np.ones(n) / n
    elif name in ("krum", "multikrum"):
        D = AG._pair_dist(U)
        kk = max(1, n - f - 2)
        scores = np.array([np.sort(D[i])[1:1 + kk].sum() for i in range(n)])
        m = 1 if name == "krum" else max(1, n - f)
        sel = np.argsort(scores)[:m]
        tau = np.zeros(n); tau[sel] = 1.0          # selected-client mask
        w = _norm_w(tau.copy())
        witness = "pairwise_distance_scores"
    elif name == "trimmed_mean":
        b = min(f, (n - 1) // 2)
        order = np.argsort(M, 0)                    # per-coordinate ranking
        kept = np.ones((n, M.shape[1]), bool)
        for j in range(M.shape[1]):
            kept[order[:b, j], j] = False
            kept[order[n - b:, j], j] = False
        tau = kept.mean(1)                          # fraction of coords retained
        w = _norm_w(tau.copy())
        witness = "trimmed_coordinate_mask"
    elif name == "median":
        med = np.median(M, 0)
        # fraction of coords where client is closest to the median (selection freq.)
        closest = np.argmin(np.abs(M - med), 0)
        tau = np.array([(closest == i).mean() for i in range(n)])
        w = _norm_w(tau.copy() + 1e-9)
        witness = "median_threshold"
    elif name == "fltrust":
        r = root_update
        rn = np.linalg.norm(r) + 1e-12
        tau = np.array([max(0.0, float(np.dot(u, r) / ((np.linalg.norm(u) + 1e-12) * rn))) for u in U])
        w = _norm_w(tau.copy())
        # The tuple alone cannot reproduce the aggregate: FLTrust also applies a
        # per-client norm-normalization factor. Commit the FULL coefficient set.
        coef = np.array([t * (rn / (np.linalg.norm(u) + 1e-12)) for t, u in zip(tau, U)])
        witness = ("root_update_hash:" + H(np.asarray(r, np.float32).tobytes()).hex()[:16]
                   + "|root_norm:%.9g|coefs:" % rn
                   + ",".join("%.9g" % c for c in coef))
    elif name == "rfa":
        z = AG.rfa(U)
        d = np.linalg.norm(M - z, axis=1)
        tau = _norm_w(1.0 / np.maximum(d, 1e-5))
        w = tau.copy()
        witness = "weiszfeld_weights"
    elif name == "bulyan":
        _, bwit = AG.bulyan(U, f=f, return_witness=True)   # raises if n < 4f+3
        sel = bwit["selected"]
        tau = np.zeros(n); tau[sel] = 1.0                  # stage-1 selection mask
        w = _norm_w(tau.copy())
        witness = ("bulyan_selected:" + ",".join(map(str, sorted(sel)))
                   + f"|theta:{bwit['theta']}|beta:{bwit['beta']}")
    elif name.startswith("brace"):
        r = np.median(M, 0)
        rn = np.linalg.norm(r) + 1e-12
        tau = np.array([max(0.0, float(np.dot(u, r) / ((np.linalg.norm(u) + 1e-12) * rn))) for u in U])
        rho = np.clip(beta * (rho if rep is not None else np.ones(n) * 0.5) + (1 - beta) * tau, 0, 1)
        w = _norm_w(rho * tau)
        witness = "median_reference"
    else:
        raise ValueError(name)
    return tau, rho, w, witness


# ---------------- Merkle inclusion proof harness ----------------
def _leaf(t, cid, u, tau, rho, w):
    return (f"{t}|{cid}|".encode() + H(np.asarray(u, np.float32).tobytes())
            + f"|{tau:.6f}|{rho:.6f}|{w:.6f}".encode())


def build_tree(leaves):
    lvl = [H(l) for l in leaves]
    levels = [lvl]
    while len(lvl) > 1:
        if len(lvl) % 2:
            lvl = lvl + [lvl[-1]]
        lvl = [H(lvl[i] + lvl[i + 1]) for i in range(0, len(lvl), 2)]
        levels.append(lvl)
    return levels


def inclusion_proof(levels, index):
    """Return the sibling path for leaf `index`; proof length = #hashes to verify."""
    proof = []
    idx = index
    for lvl in levels[:-1]:
        sib = idx ^ 1
        if sib >= len(lvl):
            sib = idx  # duplicated last node
        proof.append(lvl[sib])
        idx //= 2
    return proof


def verify_proof(leaf_hash, proof, index, root):
    h = leaf_hash
    idx = index
    for sib in proof:
        h = H(h + sib) if idx % 2 == 0 else H(sib + h)
        idx //= 2
    return h == root


def measure_proof(K):
    """Build a K-leaf tree, generate+verify a proof, return proof length & cost."""
    leaves = [_leaf(0, i, np.random.randn(100).astype(np.float32),
                    0.5, 0.5, 1.0 / K) for i in range(K)]
    levels = build_tree(leaves)
    root = levels[-1][0]
    idx = K // 2
    proof = inclusion_proof(levels, idx)
    ok = verify_proof(H(leaves[idx]), proof, idx, root)
    return {"K": K, "proof_len_hashes": len(proof),
            "proof_bytes": len(proof) * 32, "verify_hashes": len(proof),
            "verified": bool(ok)}

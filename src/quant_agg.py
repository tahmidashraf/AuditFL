"""Fixed-point quantization and deterministic integer aggregation kernels.

Purpose: make every aggregation rule a *bit-exact, platform-independent pure
function* of (quantized updates, config), so an auditor's recomputation either
matches the committed outputs exactly or proves deviation. Floating point is
never hashed or committed; wherever a float is unavoidable (cosines, square
roots), it is derived from EXACT integer dot products via scalar IEEE-754
operations (deterministic per the standard) and immediately re-quantized.

Conventions (normative for the audit spec):
- Update coordinates: int64, scale 2^-QS (QS=16), clipped to [-CLIP, CLIP],
  so |Q_ij| <= CLIP * 2^QS = 2^19.
- Decision values (tau, rho, w) and coefficients: uint64 at scale 2^-WS (WS=32).
- Committed weight vectors sum to exactly 2^WS; the rounding residual is
  assigned one unit at a time in client-index order.
- Integer division rounds half away from zero (`_div_round`), symmetric in sign.
- All argmin/sort ties break toward the lowest client index / lowest coordinate.
- FLTrust's norm ratio is clamped to RATIO_MAX (protocol parameter): the
  rescaling step is meant to normalize magnitudes, and the clamp both bounds
  malicious amplification and keeps all accumulations inside int64.

Overflow safety (all sums exact in int64):
  pairwise sq dist: d * 2^40           -> requires d  <= 2^22 (~4.2M params)
  dot products:     d * 2^38           -> requires d  <= 2^24
  weighted sums:    K * 2^32 * 2^19    -> requires K  <= 2^11 (2048 clients)
  fltrust accum:    K * RATIO_MAX*2^51 -> requires K*RATIO_MAX <= 2^11
Guards below enforce these bounds and raise rather than silently wrap.
"""
import math
import numpy as np

QS = 16                 # update fixed-point fractional bits
WS = 32                 # weight/decision fixed-point fractional bits
CLIP = 8.0              # update clipping range (documented protocol parameter)
W_ONE = 1 << WS
RATIO_MAX = 16.0        # FLTrust norm-ratio clamp (documented protocol parameter)
_D_MAX = 1 << 22
_K_MAX = 1 << 11


def _guard(Q: np.ndarray):
    if Q.ndim != 2:
        raise ValueError("expected (K, d) matrix")
    K, d = Q.shape
    if d > _D_MAX or K > _K_MAX:
        raise ValueError(f"int64 exactness bounds exceeded: K={K}, d={d}")
    m = int(np.abs(Q).max()) if Q.size else 0
    if m > (1 << 19):
        raise ValueError(f"update magnitude {m} exceeds CLIP*2^QS = 2^19")


# ---------------- quantization ----------------
def quantize_update(u: np.ndarray, qs: int = QS, clip: float = CLIP) -> np.ndarray:
    """float update -> int64 fixed point (ties-to-even via rint; deterministic)."""
    c = np.clip(np.asarray(u, np.float64), -clip, clip)
    return np.rint(c * (1 << qs)).astype(np.int64)


def dequantize_update(q: np.ndarray, qs: int = QS) -> np.ndarray:
    return np.asarray(q, np.float64) / (1 << qs)


def quantize_weights(w: np.ndarray, ws: int = WS) -> np.ndarray:
    """Nonnegative float weights -> uint64 fixed point summing to EXACTLY 2^ws.

    floor-quantize, then distribute the residual one unit at a time in index
    order (deterministic)."""
    w = np.asarray(w, np.float64)
    if w.sum() <= 0 or np.any(w < 0):
        raise ValueError("weights must be nonnegative with positive sum")
    p = w / w.sum()
    q = np.floor(p * (1 << ws)).astype(np.int64)
    residual = (1 << ws) - int(q.sum())
    assert residual >= 0
    if residual:
        idx = np.arange(residual) % len(q)
        np.add.at(q, idx, 1)
    return q.astype(np.uint64)


def _div_round(num: int, den: int) -> int:
    """Integer division, round half away from zero, symmetric in sign."""
    if den <= 0:
        raise ValueError("den must be positive")
    if num >= 0:
        return (num + den // 2) // den
    return -((-num + den // 2) // den)


def _div_round_vec(num: np.ndarray, den: int) -> np.ndarray:
    """Vectorized `_div_round` on int64 arrays (exact)."""
    num = num.astype(np.int64, copy=False)
    out = np.empty(num.shape, np.int64)
    neg = num < 0
    out[~neg] = (num[~neg] + den // 2) // den
    out[neg] = -((-num[neg] + den // 2) // den)
    return out


def weighted_sum_q(Q: np.ndarray, w_q: np.ndarray) -> np.ndarray:
    """sum_i w_q[i] * Q[i] / 2^WS with deterministic rounding. Exact in int64
    for K <= 2048 (guarded)."""
    _guard(Q)
    w = w_q.astype(np.int64, copy=False)
    if int(w.max(initial=0)) > (1 << 33):
        raise ValueError("weight exceeds int64 exactness bound")
    acc = (Q * w[:, None]).sum(0, dtype=np.int64)
    return _div_round_vec(acc, W_ONE)


# ---------------- exact integer geometry (int64 fast paths) ----------------
def _sq_dist_rows(Q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact squared distances ||Q_i - v||^2 as int64 (guarded bounds)."""
    diff = Q - v
    return (diff * diff).sum(1, dtype=np.int64)


def _dot_rows(Q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return (Q * v).sum(1, dtype=np.int64)


def pairwise_sq_dists(Q: np.ndarray) -> np.ndarray:
    """Exact (K,K) int64 matrix of squared distances."""
    _guard(Q)
    K = Q.shape[0]
    D = np.zeros((K, K), np.int64)
    for i in range(K):
        d2 = _sq_dist_rows(Q[i + 1:], Q[i])
        D[i, i + 1:] = d2
        D[i + 1:, i] = d2
    return D


# ---------------- aggregation kernels ----------------
# Each returns (aggregate_q: int64[d], decisions: dict, witness: dict).
# decisions["w_q"] is the committed per-client weight vector (uint64, sums to
# 2^WS) when the rule IS a weighted combination; for coordinate-wise rules it
# is None and the committed decision is the result itself (see paper Sec. V).

def fedavg_q(Q: np.ndarray, counts):
    _guard(Q)
    counts = [int(c) for c in counts]
    if max(counts) > (1 << 31):
        raise ValueError("sample count exceeds bound")
    S = sum(counts)
    c = np.array(counts, np.int64)
    if len(counts) * max(counts) * (1 << 19) >= (1 << 62):
        raise ValueError("fedavg accumulation exceeds int64 bound")
    acc = (Q * c[:, None]).sum(0, dtype=np.int64)
    agg = _div_round_vec(acc, S)
    w_q = quantize_weights(np.array(counts, np.float64))
    return agg, {"w_q": w_q, "tau_q": np.full(len(counts), W_ONE, np.uint64)}, \
        {"counts": counts}


def _krum_scores(Q: np.ndarray, f: int):
    K = Q.shape[0]
    D = pairwise_sq_dists(Q)          # int64, each entry <= d*2^40 <= 2^62
    kk = max(1, K - f - 2)
    scores = []
    for i in range(K):
        row = np.sort(np.delete(D[i], i))
        # A Krum score sums up to K distances (each <= 2^62); the worst case is
        # K*2^62 = 2^73, which overflows int64. Accumulate in Python
        # arbitrary-precision ints so the score is EXACT for any admissible K,d.
        scores.append(sum(int(x) for x in row[:kk]))
    return D, scores


def krum_q(Q: np.ndarray, f: int, m: int = 1):
    _guard(Q)
    K = Q.shape[0]
    if K <= 2 * f + 2:
        raise ValueError(f"Krum requires K > 2f+2 (K={K}, f={f})")
    D, scores = _krum_scores(Q, f)
    order = sorted(range(K), key=lambda i: (scores[i], i))   # ties -> lowest id
    sel = sorted(order[:m])
    acc = Q[sel].sum(0, dtype=np.int64)
    agg = _div_round_vec(acc, len(sel))
    tau = np.zeros(K)
    tau[sel] = 1.0
    w_q = quantize_weights(tau)
    tau_q = (tau * W_ONE).astype(np.uint64)
    wit = {"f": f, "m": m, "scores": scores, "selected": sel,
           "dist_matrix_digest": _digest_ints(D.ravel().tolist())}
    return agg, {"w_q": w_q, "tau_q": tau_q}, wit


def multikrum_q(Q: np.ndarray, f: int):
    return krum_q(Q, f, m=max(1, Q.shape[0] - f))


def trimmed_mean_q(Q: np.ndarray, f: int):
    _guard(Q)
    K, d = Q.shape
    b = min(f, (K - 1) // 2)
    Ms = np.sort(Q, 0)                     # exact integer sort per coordinate
    acc = Ms[b:K - b].sum(0, dtype=np.int64)
    agg = _div_round_vec(acc, K - 2 * b)
    # informational per-client kept fraction (NOT the decision; see paper)
    order = np.argsort(Q, 0, kind="stable")
    kept_mask = np.ones((K, d), bool)
    cols = np.arange(d)
    for r in range(b):
        kept_mask[order[r], cols] = False
        kept_mask[order[K - 1 - r], cols] = False
    frac = kept_mask.mean(1)
    return agg, {"w_q": None, "tau_q": (frac * W_ONE).astype(np.uint64)}, \
        {"b": b, "result_digest": _digest_ints(agg.tolist())}


def median_q(Q: np.ndarray):
    _guard(Q)
    K, d = Q.shape
    Ms = np.sort(Q, 0)
    if K % 2:
        agg = Ms[K // 2].astype(np.int64)
    else:
        agg = _div_round_vec(Ms[K // 2 - 1] + Ms[K // 2], 2)
    closest = np.argmin(np.abs(Q - agg), 0)      # exact int compare; ties->lowest
    tau = np.bincount(closest, minlength=K) / d
    return agg, {"w_q": None, "tau_q": (tau * W_ONE).astype(np.uint64)}, \
        {"result_digest": _digest_ints(agg.tolist())}


def fltrust_q(Q: np.ndarray, Qroot: np.ndarray):
    """FLTrust with the FULL committed coefficient set: tau (ReLU cos), the
    clamped norm ratio, and the final per-client coefficient c_i -- fixing the
    defect where the committed weight could not reproduce the aggregate."""
    _guard(Q)
    K = Q.shape[0]
    nr = int(_dot_rows(Qroot[None, :], Qroot)[0])
    dots = _dot_rows(Q, Qroot)
    norms = (Q * Q).sum(1, dtype=np.int64)
    taus, coefs = [], []
    for i in range(K):
        ni, di = int(norms[i]), int(dots[i])
        if ni == 0 or nr == 0:
            cos, ratio = 0.0, 0.0
        else:
            cos = float(di) / (math.sqrt(float(ni)) * math.sqrt(float(nr)))
            ratio = min(math.sqrt(float(nr) / float(ni)), RATIO_MAX)
        tau = max(0.0, cos)
        taus.append(tau)
        coefs.append(tau * ratio)
    tau_q = np.array([int(round(t * W_ONE)) for t in taus], np.uint64)
    coef_q = np.array([int(round(c * W_ONE)) for c in coefs], np.int64)
    tsum = int(tau_q.sum())
    if tsum == 0:
        agg = np.zeros(Q.shape[1], np.int64)
        w_q = quantize_weights(np.ones(K))
    else:
        # coef_i <= RATIO_MAX*2^WS = 2^36; sum_i coef_i*Q_ij can reach
        # 2^19 * K * 2^36 = 2^66 > 2^63, so accumulate in Python big-ints.
        acc = (Q.astype(object) * coef_q.astype(object)[:, None]).sum(0)
        agg = np.array([_div_round(int(a), tsum) for a in acc], np.int64)
        w_q = quantize_weights(np.maximum(taus, 0.0)) if max(taus) > 0 \
            else quantize_weights(np.ones(K))
    wit = {"root_norm_sq": nr, "coef_q": coef_q.tolist(),
           "root_update_digest": _digest_ints(Qroot.tolist())}
    return agg, {"w_q": w_q, "tau_q": tau_q}, wit


def rfa_q(Q: np.ndarray, iters: int = 8, eps_q: int = 1):
    """Weiszfeld geometric median; every iterate is re-quantized so the whole
    trajectory is integer-committed and exactly recomputable."""
    _guard(Q)
    K = Q.shape[0]
    z = _div_round_vec(Q.sum(0, dtype=np.int64), K)
    iterate_weights = []
    for _ in range(iters):
        d2 = _sq_dist_rows(Q, z)
        dists = [max(math.sqrt(float(x)), float(eps_q)) for x in d2]
        w = np.array([1.0 / d for d in dists])
        w_q = quantize_weights(w)
        z = weighted_sum_q(Q, w_q)
        iterate_weights.append(w_q.tolist())
    tau_q = np.array(iterate_weights[-1], np.uint64)
    return z, {"w_q": tau_q, "tau_q": tau_q}, \
        {"iters": iters, "eps_q": eps_q, "iterate_weights": iterate_weights,
         "result_digest": _digest_ints(z.tolist())}


def bulyan_q(Q: np.ndarray, f: int):
    _guard(Q)
    K, d = Q.shape
    if K < 4 * f + 3:
        raise ValueError(
            f"Bulyan undefined for K={K}, f={f}: requires K >= 4f+3 = {4*f+3}")
    theta = K - 2 * f
    beta = theta - 2 * f
    pool = list(range(K))
    sel = []
    stage1 = []
    while len(sel) < theta:
        sub = Q[pool]
        _, scores = _krum_scores(sub, f)
        best_pos = min(range(len(pool)), key=lambda i: (scores[i], pool[i]))
        stage1.append({"pool": list(pool), "scores": scores})
        sel.append(pool[best_pos])
        pool.pop(best_pos)
    sel_sorted = sorted(sel)
    S = Q[sel]
    med, _, _ = median_q(S)
    dist = np.abs(S - med)                          # exact int64
    order = np.argsort(dist, 0, kind="stable")      # ties -> lower candidate pos
    gathered = np.take_along_axis(S, order[:beta], 0)
    agg = _div_round_vec(gathered.sum(0, dtype=np.int64), beta)
    tau = np.zeros(K)
    tau[sel_sorted] = 1.0
    return agg, {"w_q": quantize_weights(tau), "tau_q": (tau * W_ONE).astype(np.uint64)}, \
        {"f": f, "theta": theta, "beta": beta, "selected": sel,
         "stage1": stage1, "result_digest": _digest_ints(agg.tolist())}


def _digest_ints(xs) -> str:
    import hashlib
    h = hashlib.sha256()
    for x in xs:
        h.update(int(x).to_bytes(16, "big", signed=True))
    return h.hexdigest()


# Registry: rule name -> (kernel, needs)
KERNELS = {
    "fedavg": fedavg_q, "krum": krum_q, "multikrum": multikrum_q,
    "trimmed_mean": trimmed_mean_q, "median": median_q,
    "fltrust": fltrust_q, "rfa": rfa_q, "bulyan": bulyan_q,
}


def run_kernel(name: str, Q: np.ndarray, cfg: dict):
    """Dispatch with only the config keys each rule consumes (deterministic)."""
    if name == "fedavg":
        return fedavg_q(Q, cfg["counts"])
    if name == "krum":
        return krum_q(Q, cfg["f"], cfg.get("m", 1))
    if name == "multikrum":
        return multikrum_q(Q, cfg["f"])
    if name == "trimmed_mean":
        return trimmed_mean_q(Q, cfg["f"])
    if name == "median":
        return median_q(Q)
    if name == "fltrust":
        return fltrust_q(Q, np.asarray(cfg["root_update_q"], np.int64))
    if name == "rfa":
        return rfa_q(Q, cfg.get("iters", 8), cfg.get("eps_q", 1))
    if name == "bulyan":
        return bulyan_q(Q, cfg["f"])
    raise ValueError(name)

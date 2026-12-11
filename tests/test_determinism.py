"""Determinism / reproducibility of the audit commitment.

The zero-false-positive claim rests on an auditor recomputing byte-identical
commitments. This suite demonstrates the commitment is invariant to sources of
nondeterminism that plague float pipelines:

- cross-process, with RANDOMIZED PYTHONHASHSEED (dict/set ordering independence);
- the full kernel set at a realistic model dimension;
- FLTrust's float-derived quantities (cos, norm ratio via IEEE-754 sqrt/div),
  which are re-quantized immediately so the committed integers are stable.

True cross-architecture (different BLAS/OS) determinism additionally requires
that the pre-aggregation client updates be produced identically; the paper
states this as the fixed-point-submission assumption. Here we fix the quantized
updates and show the AGGREGATION + COMMITMENT is bit-exact, which is the part
the audit protocol controls.
"""
import os
import subprocess
import sys

import numpy as np

from src import quant_agg as qa, roundrecord as rr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A self-contained script that builds a commitment from a fixed seed and prints
# the hex of the aggregate + a decision-root-like digest for every kernel.
_CHILD = r'''
import numpy as np, hashlib, json, sys
sys.path.insert(0, r"__REPO__")
from src import quant_agg as qa
rng = np.random.default_rng(12345)
U = rng.normal(scale=0.5, size=(24, 200))
Q = np.stack([qa.quantize_update(u) for u in U], 0)
Qroot = qa.quantize_update(U.mean(0))
def dig(a): return hashlib.sha256(np.ascontiguousarray(a, dtype=">i8").tobytes()).hexdigest()
out = {}
specs = [("fedavg", {"counts":[100+i for i in range(24)]}),
         ("krum", {"f":4}), ("multikrum", {"f":4}),
         ("trimmed_mean", {"f":4}), ("median", {}),
         ("rfa", {"iters":8,"eps_q":1}), ("bulyan", {"f":4})]
for name, cfg in specs:
    agg, dec, wit = qa.run_kernel(name, Q, cfg)
    aw = dec["w_q"]
    wsig = "" if aw is None else dig(aw.astype("int64"))
    out[name] = [dig(agg), dig(dec["tau_q"].astype("int64")), wsig]
agg, dec, wit = qa.fltrust_q(Q, Qroot)
out["fltrust"] = [dig(agg), dig(dec["tau_q"].astype("int64")),
                  hashlib.sha256(json.dumps(wit["coef_q"]).encode()).hexdigest()]
print(json.dumps(out, sort_keys=True))
'''.replace("__REPO__", REPO)


def _run_child(hashseed):
    env = dict(os.environ, PYTHONHASHSEED=str(hashseed))
    r = subprocess.run([sys.executable, "-c", _CHILD], capture_output=True,
                       text=True, env=env, cwd=REPO)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_commitment_invariant_across_processes_and_hashseeds():
    a = _run_child(0)
    b = _run_child(1)
    c = _run_child(999)
    assert a == b == c, "commitment digests differ across processes / hash seeds"


def test_inprocess_repeatable():
    """Same inputs, repeated calls, identical committed commitment."""
    rng = np.random.default_rng(7)
    U = rng.normal(size=(16, 300))
    Q = np.stack([qa.quantize_update(u) for u in U], 0)
    outs = []
    for _ in range(3):
        agg, dec, wit = qa.multikrum_q(Q, f=3)
        outs.append((agg.tobytes(), rr.witness_blob(wit)))
    assert outs[0] == outs[1] == outs[2]


def test_attempt_index_changes_commitment():
    """C_{t,a} must bind the attempt: two attempts of the same logical round
    with the same inputs produce DISTINCT commitments (Issue: attempt indexing),
    so an invalidated attempt and its corrected re-commit are distinguishable."""
    import numpy as np
    from src import keys, quant_agg as qa, roundrecord as rr
    K, D = 6, 20
    kps = {i: keys.KeyPair() for i in range(K)}
    reg = {i: kps[i].pk for i in range(K)}
    theta = qa.quantize_update(np.zeros(D))
    sid = b"\x11" * 32
    mh = rr.hash_model(theta)
    uq = {i: qa.quantize_update(np.random.default_rng(i).normal(size=D)) for i in range(K)}
    sus = [keys.sign_update(kps[i], sid, 1, mh, i,
           np.ascontiguousarray(uq[i], dtype=">i8").tobytes(), 1) for i in range(K)]
    r0 = rr.build_round_record(sid, 1, theta, "fedavg", {}, sus, uq, reg, b"\x00"*32, attempt=0)
    r1 = rr.build_round_record(sid, 1, theta, "fedavg", {}, sus, uq, reg, b"\x00"*32, attempt=1)
    assert r0["commitment"] != r1["commitment"], "attempt index must change the commitment"
    assert rr.commitment(r0) == r0["commitment"] and rr.commitment(r1) == r1["commitment"]

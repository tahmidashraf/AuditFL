"""Fixed-point quantization and deterministic kernels."""
import numpy as np
import pytest

from src import quant_agg as qa
from src import aggregators as AG


def _updates(K=12, d=40, seed=0):
    rng = np.random.default_rng(seed)
    U = [rng.normal(scale=0.5, size=d) for _ in range(K)]
    Q = np.stack([qa.quantize_update(u) for u in U], 0)
    return U, Q


def test_quantize_roundtrip_error_bound():
    rng = np.random.default_rng(1)
    u = rng.normal(size=1000)
    q = qa.quantize_update(u)
    err = np.max(np.abs(qa.dequantize_update(q) - np.clip(u, -qa.CLIP, qa.CLIP)))
    assert err <= 2.0 ** -(qa.QS + 1) + 1e-12   # half an LSB


def test_weights_sum_exactly():
    rng = np.random.default_rng(2)
    for _ in range(20):
        w = rng.random(17)
        q = qa.quantize_weights(w)
        assert int(q.sum()) == qa.W_ONE


def test_div_round_symmetric():
    assert qa._div_round(7, 2) == 4 and qa._div_round(-7, 2) == -4
    assert qa._div_round(6, 3) == 2 and qa._div_round(-6, 3) == -2


@pytest.mark.parametrize("name,cfg", [
    ("fedavg", {}), ("krum", {"f": 2}), ("multikrum", {"f": 2}),
    ("trimmed_mean", {"f": 2}), ("median", {}), ("rfa", {}),
    ("bulyan", {"f": 2}),
])
def test_kernels_deterministic(name, cfg):
    _, Q = _updates(K=12, d=40, seed=3)
    c = dict(cfg)
    if name == "fedavg":
        c["counts"] = list(range(100, 112))
    a1, d1, w1 = qa.run_kernel(name, Q, c)
    a2, d2, w2 = qa.run_kernel(name, Q.copy(), dict(c))
    assert np.array_equal(a1, a2)
    assert np.array_equal(d1["tau_q"], d2["tau_q"])


def test_fltrust_kernel_deterministic_and_close_to_float():
    U, Q = _updates(K=10, d=40, seed=4)
    root = np.mean(U, 0)
    Qroot = qa.quantize_update(root)
    a1, dec, wit = qa.fltrust_q(Q, Qroot)
    a2, _, _ = qa.fltrust_q(Q.copy(), Qroot.copy())
    assert np.array_equal(a1, a2)
    ref = AG.fltrust(U, root_update=root)
    err = np.max(np.abs(qa.dequantize_update(a1) - ref))
    assert err < 1e-2, err


@pytest.mark.parametrize("name,cfg,ref", [
    ("fedavg", {}, lambda U, c: np.mean(U, 0)),
    ("trimmed_mean", {"f": 2}, lambda U, c: AG.trimmed_mean(U, f=2)),
    ("median", {}, lambda U, c: AG.coord_median(U)),
    ("multikrum", {"f": 2}, lambda U, c: AG.multikrum(U, f=2)),
])
def test_kernels_close_to_float_reference(name, cfg, ref):
    U, Q = _updates(K=12, d=40, seed=5)
    c = dict(cfg)
    if name == "fedavg":
        c["counts"] = [1] * 12
    agg_q, _, _ = qa.run_kernel(name, Q, c)
    err = np.max(np.abs(qa.dequantize_update(agg_q) - ref(U, c)))
    assert err < 1e-3, (name, err)

"""Bulyan validity, reference behaviour, and non-equality with trimmed mean."""
import numpy as np
import pytest

from src import aggregators as AG
from src import quant_agg as qa


def _rand(K, d, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=d).astype(np.float64) for _ in range(K)]


def test_invalid_config_raises():
    U = _rand(20, 10)
    with pytest.raises(ValueError):        # the old silent fallback is gone
        AG.bulyan(U, f=8)
    with pytest.raises(ValueError):
        AG.bulyan(U, f=5)                  # 4*5+3 = 23 > 20


def test_max_valid_f_boundary():
    U = _rand(20, 10)
    AG.bulyan(U, f=4)                      # 4*4+3 = 19 <= 20: valid
    with pytest.raises(ValueError):
        AG.bulyan(_rand(18, 10), f=4)      # 18 < 19: invalid


def test_differs_from_trimmed_mean_in_valid_regime():
    U = _rand(20, 30, seed=1)
    b = AG.bulyan(U, f=4)
    t = AG.trimmed_mean(U, f=4)
    assert not np.allclose(b, t), \
        "Bulyan must not equal trimmed mean on generic input"


def test_output_within_selected_range():
    U = _rand(15, 20, seed=2)
    out, wit = AG.bulyan(U, f=3, return_witness=True)
    S = np.stack([U[i] for i in wit["selected"]], 0)
    assert np.all(out >= S.min(0) - 1e-12) and np.all(out <= S.max(0) + 1e-12)


def test_reference_small_case():
    """Hand-checkable: 7 clients, f=1 (7 >= 4*1+3). One far outlier must be
    excluded from the theta = 5 selected candidates."""
    d = 4
    U = [np.full(d, float(i)) * 0.1 for i in range(6)]
    U.append(np.full(d, 1000.0))           # client 6: outlier
    out, wit = AG.bulyan(U, f=1, return_witness=True)
    assert wit["theta"] == 5 and wit["beta"] == 3
    assert 6 not in wit["selected"]
    assert np.all(np.abs(out) < 1.0)       # outlier never reaches the output


def test_quantized_kernel_matches_float_closely():
    U = _rand(15, 20, seed=3)
    Q = np.stack([qa.quantize_update(u) for u in U], 0)
    agg_q, dec, wit = qa.bulyan_q(Q, f=3)
    ref = AG.bulyan([u for u in U], f=3)
    err = np.max(np.abs(qa.dequantize_update(agg_q) - ref))
    assert err < 1e-3, f"quantized Bulyan deviates from float reference: {err}"


def test_quantized_kernel_deterministic():
    U = _rand(15, 20, seed=4)
    Q = np.stack([qa.quantize_update(u) for u in U], 0)
    a1, _, _ = qa.bulyan_q(Q, f=3)
    a2, _, _ = qa.bulyan_q(Q.copy(), f=3)
    assert np.array_equal(a1, a2)

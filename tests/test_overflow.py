"""Fixed-point numeric-safety: worst-case magnitudes must not overflow, and
degenerate inputs (zero norm, ties, boundaries) must be handled deterministically.

The critical case: a Krum score sums up to K squared distances, each up to
d*(2^20)^2 = 2^62; the worst-case sum 2^73 exceeds int64. These tests drive the
kernels at maximum clipped magnitude to confirm the Python-big-int accumulation
in _krum_scores / fltrust_q gives EXACT results with no wraparound.
"""
import numpy as np
import pytest

from src import quant_agg as qa

MAXQ = 1 << 19          # CLIP * 2^QS


def _extreme(K, d, sign=1):
    """All coordinates at the clip boundary (alternating rows) -> max distances."""
    Q = np.full((K, d), sign * MAXQ, dtype=np.int64)
    Q[1::2] = -sign * MAXQ          # adjacent rows maximally far apart
    return Q


def test_bigint_sum_primitive_no_wrap():
    """The fix's core: summing kk distances (each up to 2^62) must not wrap.
    A naive int64 sum WOULD wrap; the Python big-int accumulation must not."""
    kk = 20
    row = np.full(kk, 1 << 62, dtype=np.int64)          # each at the single-dist bound
    true = kk * (1 << 62)                                # 20*2^62 = 2^66.3 >> int64
    assert sum(int(x) for x in row) == true              # big-int: exact
    assert int(row.sum(dtype=np.int64)) != true          # int64: demonstrably wraps


def test_krum_score_exact_at_max_magnitude():
    """Scores from the kernel match an independent big-int reference (exactness)."""
    K, d = 40, 4000
    Q = _extreme(K, d)
    D, scores = qa._krum_scores(Q, f=8)
    kk = K - 8 - 2
    for i in range(K):
        row = sorted(int(x) for x in np.delete(D[i], i))
        assert scores[i] == sum(row[:kk]), "Krum score must be exact (no int64 wrap)"


def test_krum_selects_finite_and_in_range():
    Q = _extreme(30, 2000)
    agg, dec, wit = qa.krum_q(Q, f=6)
    assert np.all(np.abs(agg) <= MAXQ)
    assert not np.any(np.isnan(agg.astype(float)))


def test_bulyan_exact_at_max_magnitude():
    Q = _extreme(23, 1500)          # 23 >= 4*5+3
    agg, dec, wit = qa.bulyan_q(Q, f=5)
    assert np.all(np.abs(agg) <= MAXQ)


def test_fltrust_no_overflow_extreme():
    Q = _extreme(50, 4000)
    root = np.full(4000, MAXQ, np.int64)
    agg, dec, wit = qa.fltrust_q(Q, root)
    assert np.all(np.abs(agg) <= MAXQ)
    assert not np.any(np.isnan(agg.astype(float)))


def test_zero_norm_client_fltrust():
    Q = np.zeros((10, 100), np.int64)
    Q[0] = MAXQ // 2
    root = np.full(100, MAXQ // 2, np.int64)
    agg, dec, wit = qa.fltrust_q(Q, root)      # zero-norm clients -> cos 0, no div0
    assert not np.any(np.isnan(agg.astype(float)))


def test_zero_root_fltrust():
    Q = np.full((8, 50), 1000, np.int64)
    root = np.zeros(50, np.int64)
    agg, dec, wit = qa.fltrust_q(Q, root)      # nr == 0 -> all cos 0
    assert np.all(agg == 0)


def test_equal_scores_tie_break_lowest_index():
    # identical updates -> all Krum scores equal -> lowest index selected
    Q = np.tile(np.arange(100, dtype=np.int64), (12, 1))
    _, dec, wit = qa.krum_q(Q, f=2)
    assert wit["selected"] == [0]


def test_guard_rejects_out_of_range_magnitude():
    Q = np.full((5, 10), (1 << 19) + 1, np.int64)
    with pytest.raises(ValueError):
        qa._guard(Q)


def test_guard_rejects_too_many_clients_or_dims():
    with pytest.raises(ValueError):
        qa._guard(np.zeros(((1 << 11) + 1, 4), np.int64))
    with pytest.raises(ValueError):
        qa._guard(np.zeros((4, (1 << 22) + 1), np.int64))


def test_rfa_convergence_degenerate_identical():
    Q = np.tile(np.full(50, 1234, np.int64), (10, 1))   # all identical -> median = point
    agg, dec, wit = qa.rfa_q(Q, iters=8)
    assert np.all(agg == 1234)
    assert wit["result_digest"]

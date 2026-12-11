"""Normative fixed-point rounding test vectors (Issue 14).

Three deterministic conventions coexist; each is documented and pinned here so
the committed values are reproducible across platforms:

  (R1) update quantization  : round-half-to-EVEN  (numpy rint), then clip
  (R2) integer division     : round-half-AWAY-from-zero (symmetric in sign)
  (R3) weight quantization  : floor, then distribute the +1 residual to the
                              lowest indices so the vector sums to exactly 2^32

R1 and R2 use different half-way rules by design (R1 follows IEEE default
round-half-even for the initial float->int cast; R2 is symmetric so that
+x and -x aggregate to exactly opposite integers). Both are exact and
deterministic; this file is the published cross-process reference.
"""
import json
import os

import numpy as np

from src import quant_agg as qa


def test_R1_update_quantization_half_to_even():
    # value * 2^16 lands exactly on .5 for these inputs; rint -> nearest even
    scale = 1 << qa.QS
    cases = {0.5 / scale: 0, 1.5 / scale: 2, 2.5 / scale: 2, 3.5 / scale: 4,
             -0.5 / scale: 0, -1.5 / scale: -2, -2.5 / scale: -2}
    for v, want in cases.items():
        got = int(qa.quantize_update(np.array([v]))[0])
        assert got == want, f"R1 {v}*2^16 -> {got}, want {want}"


def test_R1_clipping_saturates():
    assert int(qa.quantize_update(np.array([1e9]))[0]) == (1 << 19)
    assert int(qa.quantize_update(np.array([-1e9]))[0]) == -(1 << 19)


def test_R2_division_half_away_from_zero():
    cases = [(7, 2, 4), (-7, 2, -4), (5, 2, 3), (-5, 2, -3),
             (6, 3, 2), (-6, 3, -2), (1, 2, 1), (-1, 2, -1), (0, 5, 0)]
    for num, den, want in cases:
        assert qa._div_round(num, den) == want, f"R2 {num}/{den}"


def test_R2_vectorized_matches_scalar():
    rng = np.random.default_rng(0)
    nums = rng.integers(-10**6, 10**6, size=1000)
    for den in (2, 3, 7, 20):
        vec = qa._div_round_vec(nums.copy(), den)
        for i in range(0, 1000, 53):
            assert int(vec[i]) == qa._div_round(int(nums[i]), den)


def test_R3_weights_sum_to_2pow32_and_residual_to_lowest():
    # equal weights on 3 clients: 2^32/3 is not integer -> residual 1 to index 0
    q = qa.quantize_weights(np.ones(3))
    assert int(q.sum()) == (1 << 32)
    assert int(q[0]) >= int(q[1]) and int(q[1]) == int(q[2])   # lowest index gets the extra unit


def test_R3_rejects_degenerate():
    import pytest
    with pytest.raises(ValueError):
        qa.quantize_weights(np.zeros(4))
    with pytest.raises(ValueError):
        qa.quantize_weights(np.array([1.0, -1.0, 1.0]))


def test_emit_reference_vectors(tmp_path=None):
    """Emit the published cross-process reference vector file."""
    scale = 1 << qa.QS
    ref = {
        "R1_half_even": {str(v): int(qa.quantize_update(np.array([v / scale]))[0])
                         for v in [-3, -2, -1, 0, 1, 2, 3, 5]},   # v/2 half-way points
        "R2_half_away": {f"{n}/{d}": qa._div_round(n, d)
                         for n, d in [(7, 2), (-7, 2), (5, 2), (-5, 2), (1, 2), (-1, 2)]},
        "R3_weight_sum": int(qa.quantize_weights(np.ones(7)).sum()),
    }
    os.makedirs("results", exist_ok=True)
    json.dump(ref, open("results/rounding_reference_vectors.json", "w"), indent=2)
    assert ref["R3_weight_sum"] == (1 << 32)

"""End-to-end audited FL session on a synthetic quadratic task: every
aggregator runs a multi-round chained session in which every round is
independently audited (zero findings), and the model actually improves --
i.e. fixed-point audited aggregation still learns.

Synthetic data only: machinery test, not a paper experiment.
"""
import numpy as np
import pytest

from src import fl_audited, quant_agg as qa

D = 25
K = 10
THETA_STAR = np.linspace(-1, 1, D)


def _local_update(rnd, cid, theta):
    """Noisy gradient step toward THETA_STAR (clients heterogeneous via cid)."""
    rng = np.random.default_rng(1000 * rnd + cid)
    grad = (THETA_STAR - theta) * 0.5
    return grad + rng.normal(scale=0.02 * (1 + cid % 3), size=D)


def _root_update(rnd, theta):
    return (THETA_STAR - theta) * 0.5


CASES = [
    ("fedavg", {}),
    ("krum", {"f": 2, "m": 1}),
    ("multikrum", {"f": 2}),
    ("trimmed_mean", {"f": 2}),
    ("median", {}),
    ("fltrust", {}),
    ("rfa", {"iters": 8, "eps_q": 1}),
    ("bulyan", {"f": 1}),          # K=10 >= 4*1+3
]


@pytest.mark.parametrize("name,cfg", CASES)
def test_audited_session_all_aggregators(name, cfg):
    s = fl_audited.AuditedSession(b"\x21" * 32, list(range(K)), name, cfg,
                                  theta0=np.zeros(D))
    err0 = np.linalg.norm(s.theta_float() - THETA_STAR)
    for t in range(1, 6):
        s.run_round(t, _local_update,
                    counts={i: 100 + i for i in range(K)},
                    root_update_fn=_root_update)
    err1 = np.linalg.norm(s.theta_float() - THETA_STAR)
    assert err1 < err0 * 0.5, (name, err0, err1)      # it actually learns
    assert len(s.records) == 5
    assert s.stats["onchain_bytes"] == 5 * 32          # constant-size on-chain
    # chain integrity across rounds
    for a, b in zip(s.records, s.records[1:]):
        assert b["prev_commitment"] == a["commitment"]
        assert b["prev_model_hash"] == a["next_model_hash"]

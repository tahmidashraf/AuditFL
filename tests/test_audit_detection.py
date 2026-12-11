"""Audit-machinery detection matrix: an honest round verifies cleanly (zero
false positives on these instances); every coordinator deviation E1-E11/E15 is
detected with the expected finding class, across aggregators.

NOTE: these are correctness tests of the audit machinery on synthetic updates.
They are NOT the paper's FL experiments (those need real datasets + Phase-4
protocol: 10 seeds, detection-rate statistics, etc.).
"""
import numpy as np
import pytest

from src import keys, quant_agg as qa, roundrecord as rr, audit
from src import malicious_coordinator as mc

K, D, F = 10, 30, 2
SESSION = b"\x11" * 32
GENESIS = b"\x00" * 32

AGGS = [
    ("fedavg", {}),
    ("krum", {"f": F, "m": 1}),
    ("multikrum", {"f": F}),
    ("trimmed_mean", {"f": F}),
    ("median", {}),
    ("fltrust", None),          # cfg built in fixture (root update)
    ("rfa", {"iters": 8, "eps_q": 1}),
    ("bulyan", {"f": F}),       # K=10 >= 4*2+3=11? NO -> use f=1 for bulyan
]


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(7)
    kps = {i: keys.KeyPair() for i in range(K)}
    registry = {i: kps[i].pk for i in range(K)}
    coord = keys.KeyPair()
    theta_q = qa.quantize_update(rng.normal(scale=0.1, size=D))
    U = {i: rng.normal(scale=0.5, size=D) for i in range(K)}
    Uq = {i: qa.quantize_update(U[i]) for i in range(K)}
    root_q = qa.quantize_update(np.mean([U[i] for i in range(K)], 0))
    return dict(kps=kps, registry=registry, coord=coord,
                theta_q=theta_q, Uq=Uq, root_q=root_q)


def _cfg(name, w):
    if name == "fltrust":
        return {"root_update_q": w["root_q"].tolist()}
    if name == "bulyan":
        return {"f": 1}                    # K=10 >= 4*1+3=7: valid
    return dict(next(c for n, c in AGGS if n == name) or {})


def _honest_round(name, w, rnd=1):
    model_hash = rr.hash_model(w["theta_q"])
    sus = []
    for i in range(K):
        su = keys.sign_update(w["kps"][i], SESSION, rnd, model_hash, i,
                              np.ascontiguousarray(w["Uq"][i], dtype=">i8").tobytes(),
                              count=100 + i)
        sus.append(su)
    receipts = [keys.sign_receipt(w["coord"], SESSION, rnd, su["client_id"],
                                  su["uq_hash"]) for su in sus]
    rec = rr.build_round_record(SESSION, rnd, w["theta_q"], name, _cfg(name, w),
                                sus, dict(w["Uq"]), w["registry"], GENESIS)
    return rec, receipts


@pytest.mark.parametrize("name", [n for n, _ in AGGS])
def test_honest_round_verifies(name, world):
    rec, receipts = _honest_round(name, world)
    ok, findings = audit.audit_round(rec, world["registry"], world["coord"].pk,
                                     receipts=receipts)
    assert ok, (name, findings)


@pytest.mark.parametrize("name", ["fedavg", "multikrum", "trimmed_mean", "fltrust"])
def test_e1_omission_detected_via_receipt(name, world):
    rec, receipts = _honest_round(name, world)
    bad, victim = mc.e1_omit_client(rec, victim_idx=0)
    ok, findings = audit.audit_round(bad, world["registry"], world["coord"].pk,
                                     receipts=receipts)
    assert not ok
    assert any(f == f"C10:omission-proven:{victim}" for f in findings), findings
    # and WITHOUT the receipt the smart omission is NOT detected -- this is the
    # documented limit of commitment-only auditing (Direction A honesty check)
    ok2, f2 = audit.audit_round(bad, world["registry"], world["coord"].pk)
    assert ok2, f2


def test_e2_duplicate_detected(world):
    rec, _ = _honest_round("fedavg", world)
    bad = mc.e2_duplicate_client(rec)
    ok, findings = audit.audit_round(bad, world["registry"], world["coord"].pk)
    assert not ok
    assert any(f.startswith("C4:duplicate") for f in findings), findings


def test_e3_update_alteration_detected(world):
    rec, _ = _honest_round("fedavg", world)
    bad = mc.e3_alter_update(rec)
    ok, findings = audit.audit_round(bad, world["registry"], world["coord"].pk)
    assert not ok
    assert any(f.startswith("C4:bad-signature") for f in findings), findings


@pytest.mark.parametrize("name", ["fedavg", "multikrum", "fltrust", "rfa"])
def test_e4_wrong_weight_detected(name, world):
    rec, _ = _honest_round(name, world)
    bad = mc.e4_wrong_weight(rec)
    ok, findings = audit.audit_round(bad, world["registry"], world["coord"].pk)
    assert not ok
    assert any(f.startswith("C8:decision-root") for f in findings), findings


@pytest.mark.parametrize("name", ["krum", "multikrum"])
def test_e5_wrong_selection_detected(name, world):
    rec, _ = _honest_round(name, world)
    bad = mc.e5_wrong_selection(rec)
    ok, findings = audit.audit_round(bad, world["registry"], world["coord"].pk)
    assert not ok
    assert any(f.startswith("C8:") for f in findings), findings


@pytest.mark.parametrize("name", ["krum", "trimmed_mean", "fltrust", "rfa", "bulyan"])
def test_e6_e7_e8_witness_tamper_detected(name, world):
    rec, _ = _honest_round(name, world)
    bad = mc.e6_alter_witness(rec)
    ok, findings = audit.audit_round(bad, world["registry"], world["coord"].pk)
    assert not ok
    assert any(f.startswith("C8:witness-root") for f in findings), findings


def test_e9_wrong_declared_config_detected(world):
    rec, _ = _honest_round("trimmed_mean", world)
    bad = mc.e9_wrong_config(rec, declared_cfg={"f": F + 1})
    ok, findings = audit.audit_round(bad, world["registry"], world["coord"].pk)
    assert not ok
    assert any(f.startswith("C8:") for f in findings), findings


def test_e9_bulyan_invalid_config_rejected(world):
    rec, _ = _honest_round("trimmed_mean", world)
    bad = mc.e9_wrong_config(rec, declared_cfg={"f": F}, declared_name="bulyan")
    ok, findings = audit.audit_round(bad, world["registry"], world["coord"].pk)
    assert not ok
    assert any("bulyan-invalid-config" in f for f in findings), findings


def test_e10_unrelated_model_detected(world):
    rec, _ = _honest_round("fedavg", world)
    bad = mc.e10_unrelated_model(rec)
    ok, findings = audit.audit_round(bad, world["registry"], world["coord"].pk)
    assert not ok
    assert any(f.startswith(("C9:", "C1:")) for f in findings), findings


def test_e11_payload_withholding_is_availability_failure(world):
    rec, _ = _honest_round("krum", world)
    bad = mc.e11_withhold_witness(rec)
    ok, findings = audit.audit_round(bad, world["registry"], world["coord"].pk)
    assert not ok
    assert any(f.startswith("C6:update-payload-missing") for f in findings), findings


def test_e15_cross_session_replay_detected(world):
    rec, _ = _honest_round("fedavg", world)
    bad = mc.e15_replay_other_session(rec)
    ok, findings = audit.audit_round(bad, world["registry"], world["coord"].pk)
    assert not ok
    assert any(f.startswith(("C1:", "C4:bad-signature")) for f in findings), findings


def test_round_chaining(world):
    """C2: a round whose prev pointers do not match the prior record is flagged."""
    r1, _ = _honest_round("fedavg", world, rnd=1)
    # honest round 2 built on r1's next model
    w2 = dict(world); w2["theta_q"] = r1["next_theta_q"]
    model_hash2 = rr.hash_model(w2["theta_q"])
    sus = [keys.sign_update(world["kps"][i], SESSION, 2, model_hash2, i,
                            np.ascontiguousarray(world["Uq"][i], dtype=">i8").tobytes(),
                            count=100 + i) for i in range(K)]
    r2 = rr.build_round_record(SESSION, 2, w2["theta_q"], "fedavg", {},
                               sus, dict(world["Uq"]), world["registry"],
                               r1["commitment"])
    ok, f = audit.audit_round(r2, world["registry"], world["coord"].pk,
                              prev_record=r1)
    assert ok, f
    # tamper the chain
    r2b = dict(r2); r2b["prev_commitment"] = b"\xAA" * 32
    r2b["commitment"] = rr.commitment(r2b)
    ok, f = audit.audit_round(r2b, world["registry"], world["coord"].pk,
                              prev_record=r1)
    assert not ok and any(x.startswith("C2:") for x in f)

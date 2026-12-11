"""Malicious-coordinator deviation harness (Phase-4 experiments E1-E11, E15).

Each deviation takes an HONEST round record (roundrecord.build_round_record
output) and returns a tampered record exactly as a deviating coordinator would
publish it -- internally consistent wherever the deviation allows, so that
detection must come from the audit checks, not from sloppy tampering.

E12/E13/E14 (unauthorized commit, equivocation, out-of-order) are contract-level
behaviours exercised in the contract test suite, not here.
"""
import copy
import numpy as np

from . import merkle, quant_agg as qa, roundrecord as rr


def _rebuild_commitment(r):
    r["commitment"] = rr.commitment(r)
    return r


def _recommit_updates(r):
    u_leaves = [rr.update_leaf(su) for su in r["signed_updates"]]
    r["signed_update_root"] = merkle.merkle_root(u_leaves)
    return r


def e1_omit_client(record, victim_idx=0):
    """Drop an accepted client and recompute EVERYTHING honestly over the
    reduced set -- the record is internally flawless, so detection must come
    from the victim's signed ACCEPT receipt (audit check C10)."""
    sus = [copy.deepcopy(su) for i, su in enumerate(record["signed_updates"])
           if i != victim_idx]
    dropped = record["signed_updates"][victim_idx]["client_id"]
    uq = {su["client_id"]: record["updates_q"][su["client_id"]] for su in sus}
    cfg = {k: v for k, v in record["config"].items() if k != "counts"}
    r = rr.build_round_record(record["session_id"], record["round"],
                              record["theta_q"], record["agg_name"], cfg,
                              sus, uq, record["participants"],
                              record["prev_commitment"])
    return r, dropped


def e2_duplicate_client(record, dup_idx=-1):
    """Include a (Byzantine) client's signed update twice."""
    r = copy.deepcopy(record)
    r["signed_updates"].append(copy.deepcopy(r["signed_updates"][dup_idx]))
    _recommit_updates(r)
    return _rebuild_commitment(r)


def e3_alter_update(record, victim_idx=0, scale=10.0):
    """Replace a client's update payload without a valid signature over it."""
    r = copy.deepcopy(record)
    cid = r["signed_updates"][victim_idx]["client_id"]
    altered = (np.asarray(r["updates_q"][cid], np.int64) * int(scale)).astype(np.int64)
    r["updates_q"][cid] = altered
    r["signed_updates"][victim_idx]["uq_hash"] = rr.hash_update_q(altered)
    _recommit_updates(r)          # signature is now invalid for the new hash
    return _rebuild_commitment(r)


def e4_wrong_weight(record, victim_idx=0, delta=1 << 20):
    """Commit a decision leaf whose weight differs from the rule's output."""
    r = copy.deepcopy(record)
    leaves = list(r["decision_leaves"])
    l = bytearray(leaves[victim_idx])
    w = int.from_bytes(l[24:32], "big")
    l[24:32] = int(w + delta).to_bytes(8, "big")
    leaves[victim_idx] = bytes(l)
    r["decision_leaves"] = leaves
    r["decision_root"] = merkle.merkle_root(leaves)
    return _rebuild_commitment(r)


def e5_wrong_selection(record):
    """Krum-family: claim a different selected set and commit decisions AND an
    aggregate that are internally consistent with the false claim -- detection
    must come from kernel recomputation (C8), not from bookkeeping errors."""
    r = copy.deepcopy(record)
    ids = [su["client_id"] for su in r["signed_updates"]]
    K = len(ids)
    sel = set(r["witness"]["selected"])
    swap_out = min(sel)
    swap_in = min(i for i in range(K) if i not in sel)
    claimed = sorted((sel - {swap_out}) | {swap_in})
    tau = np.zeros(K)
    tau[claimed] = 1.0
    w_q = qa.quantize_weights(tau)
    tau_q = (tau * qa.W_ONE).astype(np.uint64)
    leaves = [rr.decision_leaf(cid, int(tau_q[k]), 0, int(w_q[k]))
              for k, cid in enumerate(ids)]
    Q = np.stack([r["updates_q"][i] for i in ids], 0)
    acc = Q[claimed].astype(object).sum(0)
    agg = np.array([qa._div_round(int(a), len(claimed)) for a in acc], np.int64)
    wit = copy.deepcopy(r["witness"])
    wit["selected"] = claimed
    r["decision_leaves"] = leaves
    r["decision_root"] = merkle.merkle_root(leaves)
    r["witness"] = wit
    r["witness_blob"] = rr.witness_blob(wit)
    r["witness_root"] = merkle.merkle_root([r["witness_blob"]])
    r["aggregate_q"] = agg
    r["aggregate_hash"] = rr.hash_update_q(agg)
    r["next_theta_q"] = r["theta_q"] + agg
    r["next_model_hash"] = rr.hash_model(r["next_theta_q"])
    return _rebuild_commitment(r)


def e6_alter_witness(record):
    """Tamper one value inside the method witness blob."""
    r = copy.deepcopy(record)
    wit = copy.deepcopy(r["witness"])
    for k, v in wit.items():
        if isinstance(v, int):
            wit[k] = v + 1
            break
        if isinstance(v, list) and v and isinstance(v[0], int):
            v[0] += 1
            break
    else:
        wit["_tampered"] = 1
    r["witness"] = wit
    r["witness_blob"] = rr.witness_blob(wit)
    r["witness_root"] = merkle.merkle_root([r["witness_blob"]])
    return _rebuild_commitment(r)


def e9_wrong_config(record, declared_cfg=None, declared_name=None):
    """Run rule/config A, declare rule/config B."""
    r = copy.deepcopy(record)
    if declared_cfg is not None:
        r["config"] = declared_cfg
        r["config_hash"] = rr.config_hash(declared_cfg)
    if declared_name is not None:
        r["agg_name"] = declared_name
        r["agg_id"] = rr.AGG_IDS[declared_name]
    return _rebuild_commitment(r)


def e10_unrelated_model(record, rng=None):
    """Commit everything honestly but publish a different next model."""
    r = copy.deepcopy(record)
    rng = rng or np.random.default_rng(0)
    fake = r["next_theta_q"] + rng.integers(-1000, 1000, r["next_theta_q"].shape)
    r["next_theta_q"] = fake.astype(np.int64)
    r["next_model_hash"] = rr.hash_model(r["next_theta_q"])
    return _rebuild_commitment(r)


def e11_withhold_witness(record, victim_idx=0):
    """Publish the commitment but withhold audit payloads (here: one client's
    update). With full updates the method witness is recomputable, so the
    availability failure an auditor actually experiences is a missing payload;
    the round cannot be verified and must be marked DISPUTED."""
    r = copy.deepcopy(record)
    cid = r["signed_updates"][victim_idx]["client_id"]
    r["updates_q"] = {k: v for k, v in r["updates_q"].items() if k != cid}
    return r        # commitment unchanged -- availability failure, not mismatch


def e15_replay_other_session(record, other_session_id=b"S" * 32):
    """Present a record under a different session (replay across sessions)."""
    r = copy.deepcopy(record)
    r["session_id"] = other_session_id
    return r        # commitment now fails to recompute / signatures fail

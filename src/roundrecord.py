"""Round record and the extended round commitment C_t.

C_t = H( DS || sessionID || roundNumber || previousModelHash || participantRoot
       || signedUpdateRoot || aggregatorID || aggregatorConfigHash
       || decisionRoot || witnessRoot || aggregateUpdateHash || nextModelHash
       || previousRoundCommitment )

All fields fixed-width big-endian; leaves fixed-width with strictly increasing
client IDs (duplicate rejection is a syntactic check); trees are RFC 6962-style
(src/merkle.py); every committed number is fixed-point (src/quant_agg.py).
"""
import hashlib
import json
import numpy as np

from . import merkle, keys, quant_agg as qa

DS_COMMIT = b"AUDITFL-v1|commit|"
AGG_IDS = {"fedavg": 1, "krum": 2, "multikrum": 3, "trimmed_mean": 4,
           "median": 5, "fltrust": 6, "rfa": 7, "bulyan": 8}


def sha256(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def _u64(x: int) -> bytes:
    return int(x).to_bytes(8, "big")


def _u16(x: int) -> bytes:
    return int(x).to_bytes(2, "big")


def hash_update_q(uq: np.ndarray) -> bytes:
    """Canonical hash of a quantized update: int64 big-endian, in order."""
    return sha256(np.ascontiguousarray(uq, dtype=">i8").tobytes())


def hash_model(theta_q: np.ndarray) -> bytes:
    return hash_update_q(theta_q)


def config_hash(cfg: dict) -> bytes:
    """Canonical JSON (sorted keys, no floats allowed) of the aggregator config."""
    def chk(o):
        if isinstance(o, float):
            raise ValueError("config must be integer/fixed-point only")
        if isinstance(o, dict):
            for v in o.values():
                chk(v)
        if isinstance(o, (list, tuple)):
            for v in o:
                chk(v)
    chk(cfg)
    return sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode())


# ---------------- leaves ----------------
def participant_leaf(client_id: int, pk: bytes, eligible: bool = True) -> bytes:
    return _u64(client_id) + pk + bytes([1 if eligible else 0])


def update_leaf(su: dict) -> bytes:
    return _u64(su["client_id"]) + su["uq_hash"] + _u64(su["count"]) + su["sig"]


def decision_leaf(client_id: int, tau_q: int, rho_q: int, w_q: int,
                  included: bool = True) -> bytes:
    return (_u64(client_id) + _u64(tau_q) + _u64(rho_q) + _u64(w_q)
            + bytes([1 if included else 0]))


def witness_blob(wit: dict) -> bytes:
    return json.dumps(wit, sort_keys=True, separators=(",", ":")).encode()


def leaf_ids_strictly_increasing(leaves) -> bool:
    ids = [int.from_bytes(l[:8], "big") for l in leaves]
    return all(a < b for a, b in zip(ids, ids[1:]))


# ---------------- record ----------------
def build_round_record(session_id: bytes, rnd: int, theta_q: np.ndarray,
                       agg_name: str, cfg: dict, signed_updates: list,
                       updates_q: dict, participants: dict,
                       prev_commitment: bytes, coord_kp=None, attempt: int = 0):
    """Honest coordinator: aggregate deterministically and emit the full record.

    signed_updates: list of signed-update dicts (keys.sign_update output),
                    MUST be sorted by client_id.
    updates_q:      client_id -> int64 quantized update vector.
    participants:   client_id -> pubkey (the registered eligible set).
    """
    ids = [su["client_id"] for su in signed_updates]
    assert ids == sorted(set(ids)), "updates must be unique & sorted by client id"
    Q = np.stack([updates_q[i] for i in ids], 0)

    if agg_name == "fedavg":
        cfg = dict(cfg); cfg["counts"] = [su["count"] for su in signed_updates]
    agg_q, decisions, wit = qa.run_kernel(agg_name, Q, cfg)

    tau_q = decisions["tau_q"]
    w_q = decisions["w_q"]
    rho_q = decisions.get("rho_q", np.zeros(len(ids), np.uint64))
    d_leaves = [decision_leaf(cid, int(tau_q[k]), int(rho_q[k]),
                              int(w_q[k]) if w_q is not None else 0)
                for k, cid in enumerate(ids)]
    p_leaves = [participant_leaf(cid, pk) for cid, pk in sorted(participants.items())]
    u_leaves = [update_leaf(su) for su in signed_updates]
    w_blob = witness_blob(wit)

    next_theta_q = theta_q + agg_q

    record = {
        "session_id": session_id, "round": rnd, "attempt": int(attempt),
        "prev_model_hash": hash_model(theta_q),
        "participant_root": merkle.merkle_root(p_leaves),
        "signed_update_root": merkle.merkle_root(u_leaves),
        "agg_id": AGG_IDS[agg_name], "agg_name": agg_name,
        "config": cfg, "config_hash": config_hash(cfg),
        "decision_root": merkle.merkle_root(d_leaves),
        "witness_root": merkle.merkle_root([w_blob]),
        "aggregate_hash": hash_update_q(agg_q),
        "next_model_hash": hash_model(next_theta_q),
        "prev_commitment": prev_commitment,
        # full data (the witness-store payload)
        "signed_updates": signed_updates, "updates_q": updates_q,
        "participants": dict(participants), "decision_leaves": d_leaves,
        "witness": wit, "witness_blob": w_blob,
        "theta_q": theta_q, "aggregate_q": agg_q, "next_theta_q": next_theta_q,
    }
    record["commitment"] = commitment(record)
    return record


def commitment(r: dict) -> bytes:
    # C_{t,a} binds the attempt index a so an invalidated attempt and its
    # corrected re-commit produce distinct commitments (Issue: attempt indexing).
    return sha256(DS_COMMIT + r["session_id"] + _u64(r["round"])
                  + _u64(r.get("attempt", 0))
                  + r["prev_model_hash"] + r["participant_root"]
                  + r["signed_update_root"] + _u16(r["agg_id"])
                  + r["config_hash"] + r["decision_root"] + r["witness_root"]
                  + r["aggregate_hash"] + r["next_model_hash"]
                  + r["prev_commitment"])

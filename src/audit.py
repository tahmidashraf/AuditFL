"""Independent auditor: verify a published round record against its on-chain
commitment by full deterministic recomputation (Phase-3 Option A).

Checks, in order (each mismatch is a distinct, transferable finding):
  C1  commitment recomputes from the record's fields
  C2  chain binding: prev_commitment / prev_model_hash match the prior round
  C3  participant root matches the registered eligible set
  C4  update leaves: strictly increasing client IDs (duplicate rejection),
      every id registered & eligible, every signature valid
  C5  signed_update_root recomputes from the leaves
  C6  updates_q consistent with the signed hashes
  C7  config valid for the declared rule (e.g. Bulyan K >= 4f+3)
  C8  full kernel recomputation: decision_root, witness_root, aggregate_hash
  C9  model transition: next_model_hash == H(theta_q + aggregate_q)
  C10 omission challenge: any presented ACCEPT receipt whose (client, hash)
      is absent from the committed update set
"""
import numpy as np

from . import merkle, keys, quant_agg as qa, roundrecord as rr


def audit_round(record: dict, registry: dict, coord_pk: bytes,
                prev_record: dict = None, receipts: list = None):
    """Returns (ok: bool, findings: list[str])."""
    f = []
    r = record

    # C1 commitment integrity
    if rr.commitment(r) != r["commitment"]:
        f.append("C1:commitment-mismatch")

    # C2 chain binding
    if prev_record is not None:
        if r["prev_commitment"] != prev_record["commitment"]:
            f.append("C2:prev-commitment-mismatch")
        if r["prev_model_hash"] != prev_record["next_model_hash"]:
            f.append("C2:model-chain-broken")

    # C3 participant root
    p_leaves = [rr.participant_leaf(cid, pk) for cid, pk in sorted(registry.items())]
    if merkle.merkle_root(p_leaves) != r["participant_root"]:
        f.append("C3:participant-root-mismatch")

    # C4 update leaves: uniqueness, eligibility, signatures
    u_leaves = [rr.update_leaf(su) for su in r["signed_updates"]]
    if not rr.leaf_ids_strictly_increasing(u_leaves):
        f.append("C4:duplicate-or-unordered-client-ids")
    for su in r["signed_updates"]:
        cid = su["client_id"]
        if cid not in registry:
            f.append(f"C4:unregistered-client:{cid}")
            continue
        if not keys.verify_update(registry[cid], r["session_id"], r["round"],
                                  r["prev_model_hash"], su):
            f.append(f"C4:bad-signature:{cid}")

    # C5 signed-update root
    if merkle.merkle_root(u_leaves) != r["signed_update_root"]:
        f.append("C5:update-root-mismatch")

    # C6 update payloads match signed hashes
    for su in r["signed_updates"]:
        uq = r["updates_q"].get(su["client_id"])
        if uq is None:
            f.append(f"C6:update-payload-missing:{su['client_id']}")
        elif rr.hash_update_q(uq) != su["uq_hash"]:
            f.append(f"C6:update-payload-altered:{su['client_id']}")

    # C7 config validity
    name, cfg = r["agg_name"], r["config"]
    K = len(r["signed_updates"])
    if rr.AGG_IDS.get(name) != r["agg_id"]:
        f.append("C7:agg-id-name-mismatch")
    if rr.config_hash(cfg) != r["config_hash"]:
        f.append("C7:config-hash-mismatch")
    if name == "bulyan" and K < 4 * cfg.get("f", 0) + 3:
        f.append("C7:bulyan-invalid-config")
    if name in ("krum", "multikrum") and K <= 2 * cfg.get("f", 0) + 2:
        f.append("C7:krum-invalid-config")

    # C8 full recomputation (skip if inputs already known bad)
    if not any(x.startswith(("C4", "C6", "C7")) for x in f):
        ids = [su["client_id"] for su in r["signed_updates"]]
        Q = np.stack([r["updates_q"][i] for i in ids], 0)
        try:
            agg_q, decisions, wit = qa.run_kernel(name, Q, cfg)
        except Exception as e:
            # a declared config the rule cannot execute is itself a deviation
            f.append(f"C8:recomputation-failed:{type(e).__name__}")
            return False, f
        tau_q, w_q = decisions["tau_q"], decisions["w_q"]
        rho_q = decisions.get("rho_q", np.zeros(len(ids), np.uint64))
        d_leaves = [rr.decision_leaf(cid, int(tau_q[k]), int(rho_q[k]),
                                     int(w_q[k]) if w_q is not None else 0)
                    for k, cid in enumerate(ids)]
        if merkle.merkle_root(d_leaves) != r["decision_root"]:
            f.append("C8:decision-root-mismatch")
        if merkle.merkle_root([rr.witness_blob(wit)]) != r["witness_root"]:
            f.append("C8:witness-root-mismatch")
        if rr.hash_update_q(agg_q) != r["aggregate_hash"]:
            f.append("C8:aggregate-mismatch")

        # C9 model transition
        theta_next = None
        if prev_record is not None:
            theta_prev = prev_record.get("next_theta_q")
            if theta_prev is not None:
                theta_next = theta_prev + agg_q
        if theta_next is None and "theta_q" in r:
            theta_next = r["theta_q"] + agg_q
        if theta_next is not None and rr.hash_model(theta_next) != r["next_model_hash"]:
            f.append("C9:model-transition-mismatch")

    # C10 omission challenges
    committed = {(su["client_id"], su["uq_hash"]) for su in r["signed_updates"]}
    for rc in (receipts or []):
        if rc["status"] != keys.ACCEPT:
            continue
        if not keys.verify_receipt(coord_pk, r["session_id"], r["round"], rc):
            f.append(f"C10:invalid-receipt:{rc['client_id']}")
        elif (rc["client_id"], rc["uq_hash"]) not in committed:
            f.append(f"C10:omission-proven:{rc['client_id']}")

    return (len(f) == 0), f

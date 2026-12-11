"""Audited FL session driver: wires quantization, signing, receipts, round
records, chained commitments, and per-round independent auditing around ANY of
the eight aggregation kernels -- fixing the defect where the audit ledger only
ever ran for the BRACE aggregator.

The driver is model-agnostic: the caller supplies `local_update_fn(round, cid,
theta_float) -> float update vector`, so the same driver serves the PyTorch IDS
pipeline (fl2.py) and synthetic machinery tests. Aggregation itself runs on the
deterministic fixed-point kernels (quant_agg), which is what makes the audit
recomputation bit-exact.
"""
import time
import numpy as np

from . import keys, quant_agg as qa, roundrecord as rr, audit

GENESIS = b"\x00" * 32


class AuditedSession:
    def __init__(self, session_id: bytes, client_ids, agg_name: str, cfg: dict,
                 theta0: np.ndarray, audit_every_round: bool = True):
        self.session_id = session_id
        self.client_ids = sorted(client_ids)
        self.agg_name = agg_name
        self.cfg = dict(cfg)
        self.kps = {i: keys.KeyPair() for i in self.client_ids}
        self.registry = {i: self.kps[i].pk for i in self.client_ids}
        self.coord = keys.KeyPair()
        self.theta_q = qa.quantize_update(theta0)
        self.records = []
        self.receipts = []
        self.audit_every_round = audit_every_round
        self.stats = {"commit_s": 0.0, "audit_s": 0.0,
                      "witness_bytes": 0, "onchain_bytes": 0}

    def theta_float(self):
        return qa.dequantize_update(self.theta_q)

    def run_round(self, rnd: int, local_update_fn, counts=None,
                  root_update_fn=None):
        theta_f = self.theta_float()
        updates = {cid: local_update_fn(rnd, cid, theta_f)
                   for cid in self.client_ids}
        root_u = root_update_fn(rnd, theta_f) if root_update_fn else None
        return self.run_round_updates(rnd, updates, counts=counts,
                                      root_update=root_u)

    def run_round_updates(self, rnd: int, updates: dict, counts=None,
                          root_update=None):
        """Run one audited round from precomputed float updates (cid -> vec).
        This is the entry point for the FL pipeline, where attacks are applied
        to the float updates before submission (Byzantine clients sign their
        own crafted updates -- signatures authenticate, they do not sanitize)."""
        model_hash = rr.hash_model(self.theta_q)
        sus, updates_q, round_receipts = [], {}, []
        for cid in self.client_ids:
            uq = qa.quantize_update(updates[cid])
            payload = np.ascontiguousarray(uq, dtype=">i8").tobytes()
            su = keys.sign_update(self.kps[cid], self.session_id, rnd,
                                  model_hash, cid, payload,
                                  counts[cid] if counts else 1)
            sus.append(su)
            updates_q[cid] = uq
            round_receipts.append(keys.sign_receipt(
                self.coord, self.session_id, rnd, cid, su["uq_hash"]))

        cfg = dict(self.cfg)
        if self.agg_name == "fltrust":
            cfg["root_update_q"] = qa.quantize_update(root_update).tolist()

        prev = self.records[-1]["commitment"] if self.records else GENESIS
        t0 = time.perf_counter()
        rec = rr.build_round_record(self.session_id, rnd, self.theta_q,
                                    self.agg_name, cfg, sus, updates_q,
                                    self.registry, prev)
        self.stats["commit_s"] += time.perf_counter() - t0
        self.stats["witness_bytes"] += (len(rec["witness_blob"])
                                        + sum(len(rr.update_leaf(s)) for s in sus)
                                        + sum(len(l) for l in rec["decision_leaves"]))
        self.stats["onchain_bytes"] += 32          # one commitment per round

        if self.audit_every_round:
            t0 = time.perf_counter()
            ok, findings = audit.audit_round(
                rec, self.registry, self.coord.pk,
                prev_record=self.records[-1] if self.records else None,
                receipts=round_receipts)
            self.stats["audit_s"] += time.perf_counter() - t0
            if not ok:
                raise RuntimeError(f"audit failed in honest run: {findings}")

        self.records.append(rec)
        self.receipts.append(round_receipts)
        self.theta_q = rec["next_theta_q"]
        return rec

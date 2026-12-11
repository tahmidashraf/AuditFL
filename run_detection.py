"""H1: attack-detection rates on REAL FL rounds (not synthetic).

For each (aggregator, seed): train a short audited session on NSL-KDD to get a
realistic round state, take the final honest round record, apply every
applicable coordinator deviation from src/malicious_coordinator.py, and run the
independent auditor. Records detected / not-detected + audit wall-clock, plus
the honest-round false-positive check.

E12/E14 (contract-level) are covered by evm_gas_registry.py assertions.
Writes results/detection.json.
"""
import json
import os
import time

import numpy as np

from src.data import load as load_nsl
from src import fl3, audit
from src import malicious_coordinator as mc

SEEDS = list(range(10))
AGGS = ["fedavg", "multikrum", "trimmed_mean", "fltrust", "rfa", "median"]
ROUNDS = 5   # enough training for realistic update geometry


def deviations_for(agg):
    dev = {
        "E1_omission": lambda rec: mc.e1_omit_client(rec)[0],
        "E2_duplicate": mc.e2_duplicate_client,
        "E3_alter_update": mc.e3_alter_update,
        "E4_wrong_weight": mc.e4_wrong_weight,
        "E6_alter_witness": mc.e6_alter_witness,
        "E9_wrong_config": lambda rec: mc.e9_wrong_config(
            rec, declared_cfg={"f": rec["config"].get("f", 0) + 1}
            if "f" in rec["config"] else {"iters": 9, "eps_q": 1}),
        "E10_unrelated_model": mc.e10_unrelated_model,
        "E11_withhold_payload": mc.e11_withhold_witness,
        "E15_session_replay": mc.e15_replay_other_session,
    }
    if agg in ("krum", "multikrum"):
        dev["E5_wrong_selection"] = mc.e5_wrong_selection
    if agg == "median":                     # no config key to tamper for E9
        dev.pop("E9_wrong_config")
    return dev


def main():
    Xtr, ytr, Xte, yte = load_nsl("data/KDDTrain.txt", "data/KDDTest.txt")
    out = {}
    for agg in AGGS:
        for s in SEEDS:
            r = fl3.run(Xtr, ytr, Xte, yte, agg=agg, attack="minmax",
                        f=8 if agg != "fedavg" else 0, K=20, rounds=ROUNDS,
                        seed=s, subsample=12000, audit_every_round=False)
            sess = r["session"]
            rec = sess.records[-1]
            prev = sess.records[-2]
            receipts = sess.receipts[-1]

            t0 = time.perf_counter()
            ok, findings = audit.audit_round(rec, sess.registry, sess.coord.pk,
                                             prev_record=prev, receipts=receipts)
            honest_audit_s = time.perf_counter() - t0
            out[f"{agg}|s{s}|honest"] = {
                "false_positive": (not ok), "findings": findings,
                "audit_s": honest_audit_s}

            for name, fn in deviations_for(agg).items():
                try:
                    bad = fn(rec)
                    t0 = time.perf_counter()
                    ok2, f2 = audit.audit_round(bad, sess.registry,
                                                sess.coord.pk,
                                                prev_record=prev,
                                                receipts=receipts)
                    out[f"{agg}|s{s}|{name}"] = {
                        "detected": (not ok2), "findings": f2[:4],
                        "audit_s": time.perf_counter() - t0}
                except Exception as e:
                    out[f"{agg}|s{s}|{name}"] = {
                        "error": f"{type(e).__name__}: {e}"}
            print(f"{agg} seed {s} done", flush=True)
            os.makedirs("results", exist_ok=True)
            json.dump(out, open("results/detection.json", "w"), indent=1)

    # summary
    det, tot, fp = {}, {}, 0
    for k, v in out.items():
        agg, _, dev = k.split("|")
        if dev == "honest":
            fp += int(v.get("false_positive", False))
        elif "detected" in v:
            det[dev] = det.get(dev, 0) + int(v["detected"])
            tot[dev] = tot.get(dev, 0) + 1
    print("\n=== detection rates (real rounds, all aggregators x 10 seeds) ===")
    for dev in sorted(tot):
        print(f"  {dev:22s} {det[dev]}/{tot[dev]}")
    print(f"  honest-round false positives: {fp}")


if __name__ == "__main__":
    main()

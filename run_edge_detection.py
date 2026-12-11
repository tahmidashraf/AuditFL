"""H1 audit-detection on REAL Edge-IIoTset FL rounds (modern IoT dataset).
Mirrors run_detection.py but on Edge-IIoTset. Writes results/edge_detection.json.
"""
import json
import os
import time

import numpy as np

from src import fl3, audit
from src import malicious_coordinator as mc

_BIN = np.load("data/edgeiiot_cache.npy", allow_pickle=True).item()
SEEDS = list(range(10))
AGGS = ["fedavg", "multikrum", "trimmed_mean", "fltrust", "rfa", "median"]


def deviations_for(agg):
    dev = {
        "E1_omission": lambda rec: mc.e1_omit_client(rec)[0],
        "E2_duplicate": mc.e2_duplicate_client,
        "E3_alter_update": mc.e3_alter_update,
        "E4_wrong_weight": mc.e4_wrong_weight,
        "E6_alter_witness": mc.e6_alter_witness,
        "E10_unrelated_model": mc.e10_unrelated_model,
        "E11_withhold_payload": mc.e11_withhold_witness,
        "E15_session_replay": mc.e15_replay_other_session,
    }
    if agg != "median":
        dev["E9_wrong_config"] = lambda rec: mc.e9_wrong_config(
            rec, declared_cfg={"f": rec["config"].get("f", 0) + 1}
            if "f" in rec["config"] else {"iters": 9, "eps_q": 1})
    if agg in ("krum", "multikrum"):
        dev["E5_wrong_selection"] = mc.e5_wrong_selection
    return dev


def main():
    out = {}
    for agg in AGGS:
        for s in SEEDS:
            r = fl3.run(_BIN["Xtr"], _BIN["ytr"], _BIN["Xte"], _BIN["yte"],
                        agg=agg, attack="minmax", f=8 if agg != "fedavg" else 0,
                        K=20, rounds=5, seed=s, subsample=12000,
                        audit_every_round=False)
            sess = r["session"]
            rec, prev, receipts = sess.records[-1], sess.records[-2], sess.receipts[-1]
            t0 = time.perf_counter()
            ok, findings = audit.audit_round(rec, sess.registry, sess.coord.pk,
                                             prev_record=prev, receipts=receipts)
            out[f"{agg}|s{s}|honest"] = {"false_positive": (not ok),
                                         "audit_s": time.perf_counter() - t0}
            for name, fn in deviations_for(agg).items():
                try:
                    bad = fn(rec)
                    ok2, f2 = audit.audit_round(bad, sess.registry, sess.coord.pk,
                                                prev_record=prev, receipts=receipts)
                    out[f"{agg}|s{s}|{name}"] = {"detected": (not ok2),
                                                 "findings": f2[:3]}
                except Exception as e:
                    out[f"{agg}|s{s}|{name}"] = {"error": f"{type(e).__name__}: {e}"}
            os.makedirs("results", exist_ok=True)
            json.dump(out, open("results/edge_detection.json", "w"), indent=1)
            print(f"{agg} seed {s} done", flush=True)
    det, tot, fp = {}, {}, 0
    for k, v in out.items():
        _, _, dev = k.split("|")
        if dev == "honest":
            fp += int(v.get("false_positive", False))
        elif "detected" in v:
            det[dev] = det.get(dev, 0) + int(v["detected"]); tot[dev] = tot.get(dev, 0) + 1
    print("\n=== Edge-IIoTset detection ===")
    for dev in sorted(tot):
        print(f"  {dev:22s} {det[dev]}/{tot[dev]}")
    print(f"  honest false positives: {fp}")


if __name__ == "__main__":
    main()

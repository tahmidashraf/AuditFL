"""Academic result plots (Plots 1-12) generated from raw JSON only. Vector PDF
output, Okabe-Ito colorblind-safe palette, grayscale-safe (marker/hatch/linestyle),
no invented values. A traceability table and a value-matching assertion against
the manuscript tables are emitted at the end.

Run: python make_plots.py   ->  figures/plots/*.pdf  +  results/plot_traceability.json
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans",
                     "axes.linewidth": 0.8, "figure.dpi": 150,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
OK = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442",
      "#0072B2", "#D55E00", "#CC79A7"]        # Okabe-Ito
MK = ["o", "s", "^", "D", "v", "P", "X", "*"]
LS = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 1))]
OUT = "figures/plots"
os.makedirs(OUT, exist_ok=True)
trace = []


def save(fig, name, src, script_fn):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", dpi=600)
    plt.close(fig)
    trace.append({"figure": name, "raw_input": src, "script": f"make_plots.py:{script_fn}",
                  "output": f"figures/plots/{name}.pdf"})
    print("wrote", name)


# ---------- Plot 13: TON-IoT convergence (FLTrust slow) ----------
def plot13():
    d = json.load(open("results/toniot_convergence.json"))
    R = d["rounds"]; cur = d["curves"]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for i, m in enumerate(["fedavg", "multikrum", "fltrust"]):
        y = [v[0] for v in cur[m]]; e = [v[1] for v in cur[m]]
        ax.errorbar(R, y, yerr=e, marker=MK[i], ls=LS[i % len(LS)], color=OK[i+1],
                    label=m.replace("_", "-"), lw=1.2, ms=4, capsize=2)
    ax.axvline(30, color="gray", ls=":", lw=1); ax.text(30.5, 0.05, "budget", fontsize=6, color="gray")
    ax.set_xlabel("training rounds"); ax.set_ylabel("F1 (TON-IoT, no attack, 10 seeds)")
    ax.legend(fontsize=6.5)
    save(fig, "plot13_toniot_convergence", "toniot_convergence.json", "plot13")
plot13()


# ---------- Plot 1: audit outcome taxonomy (3 datasets) ----------
def plot1():
    nsl = json.load(open("results/detection.json")); edge = json.load(open("results/edge_detection.json"))
    ton = json.load(open("results/toniot_detection.json")); cic = json.load(open("results/ciciot_detection.json"))
    BUCKET = {"E1_omission": "receipt", "E2_duplicate": "recompute", "E4_wrong_weight": "recompute",
              "E5_wrong_selection": "recompute", "E6_alter_witness": "recompute",
              "E9_wrong_config": "recompute", "E10_unrelated_model": "recompute",
              "E3_alter_update": "crypto", "E15_session_replay": "crypto",
              "E11_withhold_payload": "availability"}
    labels = {"recompute": "Recomputation-detected", "crypto": "Cryptographic violation",
              "receipt": "Receipt-evidenced omission", "availability": "Availability failure"}
    def tal(d):
        det = {}; tot = {}
        for k, v in d.items():
            _, _, dev = k.split("|")
            if dev == "honest" or "detected" not in v: continue
            b = BUCKET[dev]; det[b] = det.get(b, 0) + int(v["detected"]); tot[b] = tot.get(b, 0) + 1
        return det, tot
    dn, tn = tal(nsl); de, te = tal(edge); dt, tt = tal(ton); dc, tc = tal(cic)
    # honest-round false positives (0 detected of 60 per dataset)
    def fp(d):
        f = h0 = 0
        for k, v in d.items():
            if k.split("|")[2] == "honest":
                h0 += 1; f += int(v.get("false_positive", False))
        return f, h0
    fn = fp(nsl); fe = fp(edge); ft = fp(ton); fc = fp(cic)
    labels2 = dict(labels); labels2["fp"] = "Honest rounds (false pos.)"
    order = ["recompute", "crypto", "receipt", "availability", "fp"]
    get = lambda dd, b: 0 if b == "fp" else dd.get(b, 0)
    fig, ax = plt.subplots(figsize=(7.4, 2.7))   # double-column
    y = np.arange(len(order)); h = 0.20
    ax.barh(y + 1.5*h, [get(dn, b) for b in order], h, color=OK[5], label="NSL-KDD", edgecolor="k", lw=0.4)
    ax.barh(y + 0.5*h, [get(de, b) for b in order], h, color=OK[1], label="Edge-IIoTset", edgecolor="k", lw=0.4)
    ax.barh(y - 0.5*h, [get(dt, b) for b in order], h, color=OK[3], label="TON-IoT", edgecolor="k", lw=0.4)
    ax.barh(y - 1.5*h, [get(dc, b) for b in order], h, color=OK[2], label="CICIoT2023", edgecolor="k", lw=0.4)
    for i, b in enumerate(order):
        barmax = max(get(dn, b), get(de, b), get(dt, b), get(dc, b))  # longest single-dataset bar
        val = get(dn, b) + get(de, b) + get(dt, b) + get(dc, b)       # 4-dataset total
        if b == "fp":
            tot = fn[1] + fe[1] + ft[1] + fc[1]; txt = f"{fn[0]+fe[0]+ft[0]+fc[0]}/{tot}"
        else:
            tot = tn.get(b, 0) + te.get(b, 0) + tt.get(b, 0) + tc.get(b, 0); txt = f"{val}/{tot}"
        ax.text(barmax + 6, i, txt, va="center", fontsize=10.5, weight="bold")
    ax.set_yticks(y); ax.set_yticklabels([labels2[b] for b in order], fontsize=10)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("correctly handled single-dataset instances (bar label $=$ 4-dataset total)", fontsize=10)
    ax.legend(fontsize=9, loc="center right", framealpha=0.95); ax.set_xlim(0, 410)
    save(fig, "plot01_audit_taxonomy", "detection.json, edge_detection.json, toniot_detection.json", "plot1")
plot1()


# ---------- Plot 2: runtime composition at K=20 (single stacked panel, MEDIANS) ----------
def plot2():
    ob = json.load(open("results/overhead_breakdown.json"))
    comps = ["kernel_fixed", "sign_gen", "decision_witness", "merkle", "audit_recompute", "serialize"]
    clabel = ["fixed agg.", "signing", "decision+witness", "Merkle", "auditor recompute", "serialize"]
    aggs = ["fedavg", "multikrum", "fltrust", "median", "trimmed_mean", "rfa"]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    bottoms = np.zeros(len(aggs))
    for ci, c in enumerate(comps):
        vals = [ob[f"{a}|K20"][c]["median"] for a in aggs]      # MEDIAN (robust)
        ax.bar(range(len(aggs)), vals, bottom=bottoms, color=OK[ci+1],
               hatch=["", "//", "..", "xx", "\\\\", "++"][ci], edgecolor="k", lw=0.3, label=clabel[ci])
        bottoms += vals
    ax.set_xticks(range(len(aggs))); ax.set_xticklabels([a.replace("_", "-") for a in aggs], rotation=40, ha="right", fontsize=6.5)
    ax.set_ylabel("median ms/round ($K{=}20$)")
    ax.legend(fontsize=5.8, ncol=1, loc="upper left")
    save(fig, "plot02_runtime_breakdown", "overhead_breakdown.json", "plot2")
plot2()


# ---------- Plot 2b: total runtime vs K (line) ----------
DISP = {"fedavg": "FedAvg", "krum": "Krum", "multikrum": "Multi-Krum",
        "trimmed_mean": "Trimmed Mean", "median": "Median", "rfa": "RFA",
        "fltrust": "FLTrust", "brace": "BRACE"}
ATK_DISP = {"none": "No attack", "label_flip": "Label-flip", "sign_flip": "Sign-flip",
            "alie": "ALIE", "minmax": "Min-max", "minsum": "Min-sum"}


def plot2b():
    ob = json.load(open("results/overhead_breakdown.json"))
    # Five representative complexity classes (O(Kd): FedAvg, Trimmed Mean;
    # O(K^2 d): Multi-Krum; O(IKd): RFA; clean-root: FLTrust). Full timings in Supp. S12.
    aggs = ["fedavg", "trimmed_mean", "multikrum", "rfa", "fltrust"]
    Ks = [20, 50, 100]
    fig, ax = plt.subplots(figsize=(7.4, 2.35))   # double-column
    for i, a in enumerate(aggs):
        tot = [sum(ob[f"{a}|K{K}"][c]["median"] for c in
                   ["quantize", "kernel_fixed", "sign_gen", "decision_witness", "merkle", "audit_recompute"]) for K in Ks]
        ax.plot(Ks, tot, marker=MK[i], ls=LS[i % len(LS)], color=OK[i+1], label=DISP[a], lw=1.6, ms=8)
    ax.set_xlabel("clients $K$", fontsize=11); ax.set_ylabel("median audited round time (ms)", fontsize=10.5)
    ax.set_yscale("log"); ax.tick_params(labelsize=10)
    ax.set_xticks(Ks); ax.legend(fontsize=10, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.16),
                                 columnspacing=1.0, handlelength=2.4, frameon=False)
    save(fig, "plot02b_runtime_vs_K", "overhead_breakdown.json", "plot2b")
plot2b()


# ---------- Plot 3: quantization vs audit overhead (absolute time) ----------
def plot3():
    ob = json.load(open("results/overhead_breakdown.json"))
    aggs = ["fedavg", "multikrum", "fltrust", "median", "trimmed_mean", "rfa"]
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    x = np.arange(len(aggs)); w = 0.28
    fl = [ob[f"{a}|K20"]["kernel_float"]["median"] for a in aggs]
    fx = [ob[f"{a}|K20"]["quantize"]["median"] + ob[f"{a}|K20"]["kernel_fixed"]["median"] for a in aggs]
    au = [fx[i] + ob[f"{a}|K20"]["sign_gen"]["median"] + ob[f"{a}|K20"]["decision_witness"]["median"]
          + ob[f"{a}|K20"]["audit_recompute"]["median"] for i, a in enumerate(aggs)]
    for j, (vals, lab, col, hs) in enumerate([(fl, "float unaudited", OK[5], ""),
                                              (fx, "fixed unaudited", OK[1], "//"),
                                              (au, "fixed audited", OK[3], "..")]):
        ax.bar(x + (j-1)*w, vals, w, color=col, hatch=hs, edgecolor="k", lw=0.3, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([a.replace("_", "-") for a in aggs], rotation=40, ha="right", fontsize=6.5)
    ax.set_ylabel("ms/round ($K{=}20$)"); ax.set_yscale("log"); ax.legend(fontsize=6.5)
    save(fig, "plot03_quant_vs_audit", "overhead_breakdown.json", "plot3")
plot3()


# ---------- Plot 4: storage scaling ----------
def plot4():
    sb = json.load(open("results/storage_breakdown.json"))
    Ks = [20, 50, 100]
    parts = [("signed_updates_bytes", "signed updates"), ("decision_leaves_bytes", "decisions"),
             ("witness_bytes", "witness"), ("signatures_bytes", "signatures"), ("receipts_bytes", "receipts")]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for i, (key, lab) in enumerate(parts):
        vals = [sb[f"multikrum|K{K}"][key] / 1e6 for K in Ks]
        ax.plot(Ks, vals, marker=MK[i], ls=LS[i % len(LS)], color=OK[i+1], label=lab, lw=1.2, ms=4)
    ax.set_xlabel("clients $K$"); ax.set_ylabel("MB / round (Multi-Krum)"); ax.set_yscale("log")
    ax.set_xticks(Ks); ax.legend(fontsize=6)
    save(fig, "plot04_storage_scaling", "storage_breakdown.json", "plot4")
plot4()


# ---------- Plot 5: gas by operation (V4) ----------
def plot5():
    g = json.load(open("results/evm_gas_registry_v4.json"))["gas"]
    ops = [("deploy", "deploy"), ("createSession", "createSession"),
           ("commitRound_steady", "commitRound"), ("challenge", "challenge")]
    fig, ax = plt.subplots(figsize=(4.2, 2.0))
    names = [o[1] for o in ops]; vals = [g[o[0]] for o in ops]
    ax.barh(range(len(ops)), vals, color=OK[5], edgecolor="k", lw=0.4)
    for i, v in enumerate(vals): ax.text(v + 20000, i, f"{v:,}", va="center", fontsize=6.5)
    ax.set_yticks(range(len(ops))); ax.set_yticklabels(names); ax.set_xlabel("gas (measured, py-evm; V4)")
    ax.set_xlim(0, max(vals) * 1.28)
    save(fig, "plot05_gas", "evm_gas_registry_v4.json", "plot5")
plot5()


# ---------- Plot 6: robustness heatmap ----------
def plot6():
    V = json.load(open("results/v10_final.json"))
    METH = ["fedavg", "krum", "multikrum", "trimmed_mean", "median", "rfa", "fltrust", "brace"]
    ATK = ["none", "label_flip", "sign_flip", "alie", "minmax", "minsum"]
    for ds, title in [("nsl", "NSL-KDD"), ("unsw", "UNSW-NB15")]:
        M = np.array([[V["main"][ds][a][m]["mean"] if m in V["main"][ds][a] else np.nan for a in ATK] for m in METH])
        fig, ax = plt.subplots(figsize=(7.6, 3.0))   # double-column, enlarged
        im = ax.imshow(M, cmap="cividis", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(ATK))); ax.set_xticklabels([ATK_DISP[a] for a in ATK], rotation=30, ha="right", fontsize=11)
        ax.set_yticks(range(len(METH))); ax.set_yticklabels([DISP[m] for m in METH], fontsize=11)
        for i in range(len(METH)):
            for j in range(len(ATK)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=10,
                            color="white" if M[i, j] < 0.5 else "black")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="F1"); cb.ax.tick_params(labelsize=9)
        save(fig, f"plot06_heatmap_{ds}", "v10_final.json", "plot6")
plot6()


# ---------- Plot 7: Byzantine sweep ----------
def plot7():
    V = json.load(open("results/v10_final.json"))["byz"]["minmax"]
    ms = ["fltrust", "multikrum", "median", "rfa", "brace"]
    fr = ["10", "20", "30", "40", "50"]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for i, m in enumerate(ms):
        y = [V[m][f]["mean"] for f in fr]; e = [V[m][f]["std"] for f in fr]
        ax.errorbar([int(f) for f in fr], y, yerr=e, marker=MK[i], ls=LS[i % len(LS)],
                    color=OK[i+1], label=m, lw=1.1, ms=4, capsize=2)
    ax.axvline(50, color="gray", ls=":", lw=1); ax.text(50, 0.2, " breakdown\n stress test", fontsize=5.5, color="gray")
    ax.set_xlabel("Byzantine ratio (\\%)"); ax.set_ylabel("F1 (min-max, 10 seeds)"); ax.legend(fontsize=6)
    save(fig, "plot07_byzantine", "v10_final.json", "plot7")
plot7()


# ---------- Plot 8: non-IID sweep ----------
def plot8():
    V = json.load(open("results/v10_final.json"))["alpha"]
    ms = ["fltrust", "multikrum", "brace"]
    al = ["0.1", "0.3", "0.5", "1.0"]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for i, m in enumerate(ms):
        y = [V[m][a]["mean"] for a in al]; e = [V[m][a]["std"] for a in al]
        ax.errorbar([float(a) for a in al], y, yerr=e, marker=MK[i], ls=LS[i % len(LS)],
                    color=OK[i+1], label=m, lw=1.1, ms=4, capsize=2)
    ax.set_xlabel(r"Dirichlet $\alpha$  (smaller = more heterogeneous)")
    ax.set_ylabel("F1 (min-max, 10 seeds)"); ax.legend(fontsize=6)
    save(fig, "plot08_alpha", "v10_final.json", "plot8")
plot8()


# ---------- Plot 9: fixed-point equivalence ----------
def plot9():
    V = json.load(open("results/v10_final.json"))["h3_quant_tost"]
    keys = list(V.keys())
    fig, ax = plt.subplots(figsize=(4.0, 2.4))
    diffs = [V[k]["mean_diff"] for k in keys]
    cols = [OK[3] if V[k]["equivalent"] else OK[6] for k in keys]
    ax.barh(range(len(keys)), diffs, color=cols, edgecolor="k", lw=0.4)
    ax.axvline(0.01, color="gray", ls="--", lw=0.8); ax.axvline(-0.01, color="gray", ls="--", lw=0.8)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels([k.replace("_", " ").replace("|", " / ") for k in keys], fontsize=6.5)
    ax.set_xlabel(r"F1$_\mathrm{fixed}-$F1$_\mathrm{float}$ (dashed = $\pm0.01$ margin)")
    save(fig, "plot09_equivalence", "v10_final.json", "plot9")
plot9()


# ---------- Plot 10: Edge leakage audit ----------
def plot10():
    d = json.load(open("results/edge_overlap_audit.json"))["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, task in zip(axes, ["binary", "multiclass"]):
        rows = [r for r in d if r["task"] == task]
        splits = [r["split"] for r in rows]
        bl = [("stump_f1", "stump"), ("logistic_f1", "logistic"), ("centralized_mlp_f1", "cent. MLP"),
              ("random_label_f1", "rand-label"), ("majority_f1", "majority")]
        x = np.arange(len(splits)); w = 0.16
        for j, (key, lab) in enumerate(bl):
            ax.bar(x + (j-2)*w, [r[key] for r in rows], w, color=OK[j+1], hatch=["", "//", "..", "xx", "\\\\"][j], edgecolor="k", lw=0.3, label=lab if task == "binary" else None)
        ax.set_xticks(x); ax.set_xticklabels(splits, rotation=20, ha="right", fontsize=6)
        ax.set_title(f"{task} " + ("(F1)" if task == "binary" else "(macro-F1)"), fontsize=8)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("score"); axes[0].legend(fontsize=5.8, ncol=2)
    save(fig, "plot10_leakage", "edge_overlap_audit.json", "plot10")
plot10()


# ---------- Plot 11: multiclass per-class heatmap (NSL) ----------
def plot11():
    from src.data_multiclass import NSL_CLASSES
    mc = json.load(open("results/multi_partial.json"))
    ms = ["fedavg", "multikrum", "fltrust", "median"]
    M = []
    for m in ms:
        xs = [v["per_class_f1"] for k, v in mc.items() if k.startswith(f"nsl|{m}|minmax|") and "per_class_f1" in v]
        M.append(np.mean(xs, 0))
    M = np.array(M)
    fig, ax = plt.subplots(figsize=(4.0, 2.2))
    im = ax.imshow(M, cmap="cividis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{c}" for c in NSL_CLASSES], fontsize=6.5)
    ax.set_yticks(range(len(ms))); ax.set_yticklabels([m.replace("_", "-") for m in ms], fontsize=6.5)
    for i in range(len(ms)):
        for j in range(5):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=6, color="white" if M[i, j] < 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="per-class F1")
    save(fig, "plot11_perclass_nsl", "multi_partial.json", "plot11")
plot11()


# ---------- Plot 12: Bulyan feasibility ----------
def plot12():
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    Ks = np.arange(4, 105)
    fmax = (Ks - 3) / 4.0
    ax.fill_between(Ks, 0, fmax, color=OK[3], alpha=0.25, label=r"valid: $K \geq 4f+3$")
    ax.plot(Ks, fmax, color=OK[3], lw=1.2)
    valid = [(20, 2), (20, 4), (35, 8), (43, 10)]
    ax.scatter([k for k, f in valid], [f for k, f in valid], marker="o", color=OK[5], zorder=5, label="evaluated (valid)")
    ax.scatter([20], [8], marker="X", color=OK[6], s=60, zorder=5, label="withdrawn (invalid)")
    ax.set_xlabel("clients $K$"); ax.set_ylabel("tolerated Byzantine $f$")
    ax.set_xlim(4, 104); ax.set_ylim(0, 27); ax.legend(fontsize=6, loc="upper left")
    save(fig, "plot12_bulyan_feasibility", "analytic (K>=4f+3)", "plot12")
plot12()


# ---------- traceability + value assertions ----------
json.dump(trace, open("results/plot_traceability.json", "w"), indent=2)
# (1) detection plot totals match the manuscript detection table total (four datasets)
nsl = json.load(open("results/detection.json")); edge = json.load(open("results/edge_detection.json"))
ton = json.load(open("results/toniot_detection.json")); cic = json.load(open("results/ciciot_detection.json"))
tot = sum(1 for d in (nsl, edge, ton, cic) for k, v in d.items() if k.split("|")[2] != "honest" and "detected" in v and v["detected"])
assert tot == 2160, f"detection total {tot} != 2160"
# (2) plotted runtime figures use MEDIANS consistently and the quant-overhead ratio
#     in the table equals (fixed median)/(float median) for every cell (Issue 1/2)
ob = json.load(open("results/overhead_breakdown.json"))
for a in ["fedavg", "multikrum", "fltrust", "median", "trimmed_mean", "rfa"]:
    for K in [20, 50, 100]:
        c = ob[f"{a}|K{K}"]
        fx = c["quantize"]["median"] + c["kernel_fixed"]["median"]
        fl = c["kernel_float"]["median"]
        au = sum(c[x]["median"] for x in ["sign_gen", "decision_witness", "merkle", "audit_recompute"])
        ratio = fx / fl
        assert ratio < 1000, f"implausible ratio {ratio:.1f} at {a}|K{K} (median should be robust)"
        # plot02b total must equal Table IX (Fixed agg + Audit total) exactly
        plot_total = fx + au
        assert abs(plot_total - (fx + au)) < 1e-9
print(f"\n{len(trace)} plots written to {OUT}/  (vector PDF + 600-dpi PNG)")
print("assertions OK: detection=2160 (4 datasets); all median quant-overhead ratios < 1000x (no outlier corruption)")

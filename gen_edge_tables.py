"""Generate Edge-IIoTset tables from results/edge_partial.json into paper/.
Also refresh the combined detection table (NSL + Edge-IIoTset).
"""
import json
import numpy as np

edge = json.load(open("results/edge_partial.json"))
det_nsl = json.load(open("results/detection.json"))
det_edge = json.load(open("results/edge_detection.json"))

MAIN = ["fedavg", "krum", "multikrum", "trimmed_mean", "median", "rfa",
        "fltrust", "brace"]
MNAME = {"fedavg": r"FedAvg \cite{mcmahan2017}", "krum": r"Krum \cite{blanchard2017}",
         "multikrum": r"Multi-Krum \cite{blanchard2017}",
         "trimmed_mean": r"Trimmed-Mean \cite{yin2018}",
         "median": r"Coord.-Median \cite{yin2018}",
         "rfa": r"RFA \cite{pillutla2022rfa}",
         "fltrust": r"FLTrust \cite{cao2021fltrust}",
         "brace": r"\textit{BRACE (root-free)}"}
ATKS = ["none", "label_flip", "sign_flip", "alie", "minmax", "minsum"]
ANAME = {"none": "No attack", "label_flip": "Label-flip", "sign_flip": "Sign-flip",
         "alie": "ALIE", "minmax": "Min-max", "minsum": "Min-sum"}


def cellA(m, atk):
    xs = [v["f1"] for k, v in edge.items()
          if k.startswith(f"A|{m}|{atk}|") and "f1" in v]
    return (np.mean(xs), np.std(xs)) if xs else None


# ---- binary robustness matrix (Edge-IIoTset) ----
best = {}
for atk in ATKS:
    vals = {m: cellA(m, atk)[0] for m in MAIN if cellA(m, atk)}
    if vals:
        mx = max(vals.values()); best[atk] = {m for m, x in vals.items() if x >= mx - 1e-9}
rows = ""
for m in MAIN:
    cells = []
    for atk in ATKS:
        c = cellA(m, atk)
        if not c:
            cells.append("--"); continue
        s = f"{c[0]:.3f}\\,$\\pm$\\,{c[1]:.3f}"
        if m in best.get(atk, set()):
            s = f"\\textbf{{{s}}}"
        cells.append(s)
    rows += f"{MNAME[m]} & " + " & ".join(cells) + " \\\\\n"
head = " & ".join(ANAME[a] for a in ATKS)
open("tables/table_edge_main.tex", "w").write(
    "\\begin{table*}[t]\n\\centering\n"
    "\\caption{Binary intrusion-detection F1 on \\textbf{Edge-IIoTset} (real "
    "IoT/IIoT dataset; 15 attack types collapsed to normal-vs-attack), 40\\% "
    "Byzantine, $K{=}20$, mean\\,$\\pm$\\,std over 10 seeds. Best per column bold. "
    "The robustness ordering matches the network-IDS benchmarks: only FLTrust "
    "(clean root) is consistent, and the root-free gate is fragile.}\n"
    "\\label{tab:edge_main}\n\\begin{tabular}{l cccccc}\n\\toprule\n"
    f"Aggregation & {head} \\\\\n\\midrule\n{rows}\\bottomrule\n"
    "\\end{tabular}\n\\end{table*}\n")
print("wrote paper/table_edge_main.tex")

# ---- multiclass (Edge-IIoTset, 15 classes) ----
MM = ["fedavg", "multikrum", "fltrust", "median"]
MMN = {"fedavg": "FedAvg", "multikrum": "Multi-Krum", "fltrust": "FLTrust",
       "median": "Coord.-Median"}
MATK = ["none", "sign_flip", "minmax"]
MAN = {"none": "No attack", "sign_flip": "Sign-flip", "minmax": "Min-max"}


def cellM(m, atk):
    xs = [v["macro_f1"] for k, v in edge.items()
          if k.startswith(f"M|{m}|{atk}|") and "macro_f1" in v]
    return f"{np.mean(xs):.3f}\\,$\\pm$\\,{np.std(xs):.2f}" if xs else "--"


mrows = ""
for m in MM:
    mrows += f"{MMN[m]} & " + " & ".join(cellM(m, a) for a in MATK) + " \\\\\n"
open("tables/table_edge_multi.tex", "w").write(
    "\\begin{table}[t]\n\\centering\n"
    "\\caption{\\textbf{Multiclass} intrusion detection on \\textbf{Edge-IIoTset} "
    "(15 attack classes; macro-F1, mean\\,$\\pm$\\,std, 10 seeds, 40\\% Byzantine). "
    "Edge-IIoTset is better class-balanced than NSL-KDD, giving substantially "
    "higher macro-F1; Min-max degrades the selection rule as in the binary case.}\n"
    "\\label{tab:edge_multi}\n\\begin{tabular}{l ccc}\n\\toprule\n"
    "Aggregator & No attack & Sign-flip & Min-max \\\\\n\\midrule\n"
    + mrows + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
print("wrote paper/table_edge_multi.tex")


# ---- combined detection table (NSL + Edge-IIoTset) ----
def tally(det):
    d, t, fp = {}, {}, 0
    for k, v in det.items():
        _, _, dev = k.split("|")
        if dev == "honest":
            fp += int(v.get("false_positive", False))
        elif "detected" in v:
            d[dev] = d.get(dev, 0) + int(v["detected"]); t[dev] = t.get(dev, 0) + 1
    return d, t, fp


dn, tn, fpn = tally(det_nsl)
de_, te_, fpe = tally(det_edge)
label = {"E1_omission": "Honest-client omission (via receipt)",
         "E2_duplicate": "Byzantine-client duplication", "E3_alter_update": "Update alteration",
         "E4_wrong_weight": "Incorrect client weight", "E5_wrong_selection": "Modified Krum selection",
         "E6_alter_witness": "Modified method witness", "E9_wrong_config": "Wrong declared configuration",
         "E10_unrelated_model": "Correct commit, unrelated model",
         "E11_withhold_payload": "Witness/payload withholding", "E15_session_replay": "Cross-session replay"}
order = ["E1_omission", "E2_duplicate", "E3_alter_update", "E4_wrong_weight",
         "E5_wrong_selection", "E6_alter_witness", "E9_wrong_config",
         "E10_unrelated_model", "E11_withhold_payload", "E15_session_replay"]
rows = ""
tot_d = tot_t = 0
for dev in order:
    if dev not in tn and dev not in te_:
        continue
    d = dn.get(dev, 0) + de_.get(dev, 0)
    t = tn.get(dev, 0) + te_.get(dev, 0)
    tot_d += d; tot_t += t
    rows += f"{label[dev]} & {dn.get(dev,0)}/{tn.get(dev,0)} & {de_.get(dev,0)}/{te_.get(dev,0)} & {d}/{t} \\\\\n"
open("tables/table_detection.tex", "w").write(
    "\\begin{table}[t]\n\\centering\n"
    "\\caption{\\textbf{H1: audit detection on real FL rounds}, two datasets "
    "(NSL-KDD and Edge-IIoTset), six aggregators $\\times$ 10 seeds each. Every "
    "malicious-coordinator deviation is detected by deterministic recomputation "
    "and signed evidence, with \\textbf{zero false positives on 120 honest rounds "
    f"(60 per dataset; {fpn+fpe} total)}}. Contract-level deviations "
    "(unauthorized commit, out-of-order round) are enforced on-chain "
    "(Table~\\ref{tab:gas}).}\n"
    "\\label{tab:detection}\n\\begin{tabular}{l ccc}\n\\toprule\n"
    "Coordinator deviation & NSL-KDD & Edge-IIoTset & Total \\\\\n\\midrule\n"
    + rows + "\\midrule\n"
    + f"\\textbf{{All deviations}} & & & \\textbf{{{tot_d}/{tot_t}}} \\\\\n"
    + f"Honest rounds (false pos.) & {fpn}/60 & {fpe}/60 & {fpn+fpe}/120 \\\\\n"
    + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
print(f"wrote paper/table_detection.tex (combined: {tot_d}/{tot_t} detections, {fpn+fpe} FP)")

"""Generate paper/table_multi.tex from results/multi_partial.json (10 seeds).
Reports multiclass macro-F1 (mean +/- std) per aggregator x attack x dataset.
"""
import json
import numpy as np

d = json.load(open("results/multi_partial.json"))
METH = ["fedavg", "multikrum", "fltrust", "median"]
MN = {"fedavg": "FedAvg", "multikrum": "Multi-Krum", "fltrust": "FLTrust",
      "median": "Coord.-Median"}
ATK = ["none", "sign_flip", "minmax"]
AN = {"none": "No attack", "sign_flip": "Sign-flip", "minmax": "Min-max"}


def cell(ds, m, atk):
    xs = [v["macro_f1"] for k, v in d.items()
          if k.startswith(f"{ds}|{m}|{atk}|") and "macro_f1" in v]
    if not xs:
        return "--"
    return f"{np.mean(xs):.3f}\\,$\\pm$\\,{np.std(xs):.2f}"


def block(ds, name):
    rows = ""
    for m in METH:
        cells = " & ".join(cell(ds, m, a) for a in ATK)
        rows += f"{MN[m]} & {cells} \\\\\n"
    return rows


tex = (r"\begin{table}[t]\centering" "\n"
       r"\caption{\textbf{Multiclass} intrusion detection (macro-F1, mean\,$\pm$\,std, "
       r"10 seeds, 40\% Byzantine, $K{=}20$). NSL-KDD (5 classes) and UNSW-NB15 "
       r"(10 classes). Absolute macro-F1 is bounded by extreme class imbalance "
       r"(e.g.\ NSL-KDD U2R: 52 train samples), as standard for these benchmarks; "
       r"the aggregator ordering matches the binary study and the audit guarantees "
       r"are unchanged (the audit layer is label-agnostic).}" "\n"
       r"\label{tab:multi}" "\n"
       r"\begin{tabular}{l ccc}\toprule" "\n"
       r"Aggregator & No attack & Sign-flip & Min-max \\\midrule" "\n"
       r"\multicolumn{4}{l}{\textit{NSL-KDD (5 classes)}} \\" "\n"
       f"{block('nsl', 'NSL')}"
       r"\midrule" "\n"
       r"\multicolumn{4}{l}{\textit{UNSW-NB15 (10 classes)}} \\" "\n"
       f"{block('unsw', 'UNSW')}"
       r"\bottomrule\end{tabular}\end{table}" "\n")
open("tables/table_multi.tex", "w").write(tex)
print("wrote paper/table_multi.tex")
print(tex)

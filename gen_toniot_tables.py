"""Generate TON-IoT tables into paper/ (script file, not heredoc, to avoid
backslash mangling). Binary robustness (main), multiclass + leakage (supplementary)."""
import json
import numpy as np

d = json.load(open("results/toniot_partial.json"))
la = json.load(open("results/toniot_leakage_audit.json"))

METH = ["fedavg", "krum", "multikrum", "trimmed_mean", "median", "rfa", "fltrust", "brace"]
MNAME = {"fedavg": r"FedAvg \cite{mcmahan2017}", "krum": r"Krum \cite{blanchard2017}",
         "multikrum": r"Multi-Krum \cite{blanchard2017}", "trimmed_mean": r"Trimmed-Mean \cite{yin2018}",
         "median": r"Coord.-Median \cite{yin2018}", "rfa": r"RFA \cite{pillutla2022rfa}",
         "fltrust": r"FLTrust$^{\dagger}$ \cite{cao2021fltrust}", "brace": r"\textit{BRACE (root-free)}"}
ATKS = ["none", "label_flip", "sign_flip", "alie", "minmax", "minsum"]
ANAME = {"none": "No attack", "label_flip": "Label-flip", "sign_flip": "Sign-flip",
         "alie": "ALIE", "minmax": "Min-max", "minsum": "Min-sum"}


def cell(m, atk):
    xs = [v["f1"] for k, v in d.items() if k.startswith(f"A|{m}|{atk}|") and "f1" in v]
    return (np.mean(xs), np.std(xs)) if xs else None


best = {}
for atk in ATKS:
    vals = {m: cell(m, atk)[0] for m in METH if cell(m, atk) and m != "fltrust"}
    mx = max(vals.values()); best[atk] = {m for m, x in vals.items() if x >= mx - 1e-9}
rows = ""
for m in METH:
    cells = []
    for atk in ATKS:
        c = cell(m, atk)
        if not c:
            cells.append("--"); continue
        s = f"{c[0]:.3f}\\,$\\pm$\\,{c[1]:.3f}"
        if m in best[atk]:
            s = f"\\textbf{{{s}}}"
        cells.append(s)
    rows += f"{MNAME[m]} & " + " & ".join(cells) + " \\\\\n"
head = " & ".join(ANAME[a] for a in ATKS)
cap = (r"Binary intrusion-detection F1 on \textbf{TON-IoT} (modern IoT network "
       r"flows; 40\% Byzantine, $K{=}20$, 30 rounds, mean\,$\pm$\,std over 10 seeds; "
       r"endpoint identifiers removed). Unlike Edge-IIoTset's trivially separable "
       r"binary task, TON-IoT is non-trivial (Suppl.\ Table~S9), so this ordering is "
       r"informative---and it \emph{differs} from the other datasets, reinforcing "
       r"that no single rule is universally reliable: selection rules "
       r"(Krum/Multi-Krum) are the most attack-resistant here, FedAvg collapses "
       r"under sign-flip/min-max, and the root-free gate is weakest. "
       r"$^{\dagger}$FLTrust converges more slowly than the fixed 30-round budget on "
       r"TON-IoT (F1$\approx0$ at 30 rounds, recovering to $0.66$ by 60), so its "
       r"clean-root advantage is also convergence-budget dependent; it is excluded "
       r"from the per-column best (bold).")
tex = ("\\begin{table*}[t]\n\\centering\n\\caption{" + cap + "}\n"
       "\\label{tab:main_toniot}\n\\begin{tabular}{l cccccc}\n\\toprule\n"
       "Aggregation & " + head + " \\\\\n\\midrule\n" + rows +
       "\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
open("tables/table_main_toniot.tex", "w").write(tex)
print("wrote paper/table_main_toniot.tex")

# ---- multiclass (supplementary) ----
MM = ["fedavg", "multikrum", "fltrust", "median"]
MN = {"fedavg": "FedAvg", "multikrum": "Multi-Krum", "fltrust": "FLTrust", "median": "Coord.-Median"}


def mcell(m, a):
    xs = [v["macro_f1"] for k, v in d.items() if k.startswith(f"M|{m}|{a}|") and "macro_f1" in v]
    return f"{np.mean(xs):.3f}\\,$\\pm$\\,{np.std(xs):.2f}" if xs else "--"


mrows = "".join(f"{MN[m]} & " + " & ".join(mcell(m, a) for a in ["none", "sign_flip", "minmax"]) + " \\\\\n" for m in MM)
mtex = ("\\begin{table}[t]\n\\centering\n\\caption{\\textbf{TON-IoT multiclass} "
        "(10 classes) macro-F1, mean\\,$\\pm$\\,std, 10 seeds, 40\\% Byzantine, "
        "$K{=}20$, 30 rounds. A genuinely non-trivial modern-IoT multiclass task "
        "(centralized MLP $0.50$).}\n\\label{tab:toniot_multi}\n"
        "\\begin{tabular}{l ccc}\n\\toprule\nAggregator & No attack & Sign-flip & Min-max \\\\\n"
        "\\midrule\n" + mrows + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
open("tables/table_toniot_multi.tex", "w").write(mtex)
print("wrote paper/table_toniot_multi.tex")

# ---- leakage (supplementary) ----
lrows = ""
for r in la:
    drop = f" ($-${r['test_rows_dropped']})" if "test_rows_dropped" in r else ""
    of = r.get("overlap_frac", 0.0)
    lrows += (f"{r['task']} & {r['split']}{drop} & {of*100:.1f}\\% & {r['stump_f1']:.3f} & "
              f"{r['logistic_f1']:.3f} & {r['centralized_mlp_f1']:.3f} & {r['random_label_f1']:.3f} & {r['majority_f1']:.3f} \\\\\n")
ltex = ("\\begin{table}[t]\n\\centering\n\\caption{\\textbf{TON-IoT} leakage / "
        "separability audit (binary F1; multiclass macro-F1; identifiers dropped, "
        "deduplicated). Unlike Edge-IIoTset, TON-IoT is \\emph{non-trivial}: a "
        "depth-1 stump reaches only $0.69$ (binary) / $0.14$ (multiclass), so a real "
        "model is required. Random-label equals the majority baseline (no "
        "memorization leakage); the zero-overlap split leaves results unchanged.}\n"
        "\\label{tab:toniot_leakage}\n\\begin{tabular}{ll r cc c cc}\n\\toprule\n"
        "Task & Split & Overlap & Stump & Logistic & Cent.\\ MLP & Random & Majority \\\\\n"
        "\\midrule\n" + lrows + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
open("tables/table_toniot_leakage.tex", "w").write(ltex)
print("wrote paper/table_toniot_leakage.tex")

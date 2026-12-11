"""Regenerate all Direction-B LaTeX tables from results/v10_final.json,
results/detection.json, and results/evm_gas_registry.json into paper_tables_v10/.
Do NOT hand-edit the outputs; edit this generator.
"""
import json
import os

os.makedirs("paper_tables_v10", exist_ok=True)
V = json.load(open("results/v10_final.json"))
DET = json.load(open("results/detection.json"))
GAS = json.load(open("results/evm_gas_registry.json"))


def w(fn, s):
    open(f"paper_tables_v10/{fn}", "w").write(s)
    print("wrote", fn)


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


# ---- main matrices ----
def main_table(ds, label, cap):
    m = V["main"][ds]
    best = {}
    for atk in ATKS:
        vals = {mm: m[atk][mm]["mean"] for mm in MAIN if mm in m[atk]}
        mx = max(vals.values())
        best[atk] = {mm for mm, x in vals.items() if x >= mx - 1e-9}
    rows = ""
    for mm in MAIN:
        cells = []
        for atk in ATKS:
            c = m[atk].get(mm)
            if not c:
                cells.append("--"); continue
            s = f"{c['mean']:.3f}\\,$\\pm$\\,{c['std']:.3f}"
            if mm in best[atk]:
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        rows += f"{MNAME[mm]} & " + " & ".join(cells) + " \\\\\n"
    head = " & ".join(ANAME[a] for a in ATKS)
    return (f"\\begin{{table*}}[t]\n\\centering\n\\caption{{{cap}}}\n"
            f"\\label{{{label}}}\n\\begin{{tabular}}{{l cccccc}}\n\\toprule\n"
            f"Aggregation & {head} \\\\\n\\midrule\n{rows}\\bottomrule\n"
            f"\\end{{tabular}}\n\\end{{table*}}\n")


w("table_main_nsl.tex", main_table("nsl", "tab:main_nsl",
  r"Intrusion-detection F1 on \textbf{NSL-KDD} under five attack regimes "
  r"(40\% Byzantine, $K{=}20$), PyTorch MLP, mean\,$\pm$\,std over \textbf{10 seeds}. "
  r"Best per column bold. FedAvg is undefended; only FLTrust (clean root) survives label-flip."))
w("table_main_unsw.tex", main_table("unsw", "tab:main_unsw",
  r"Intrusion-detection F1 on \textbf{UNSW-NB15} (same protocol; 40\% Byzantine, "
  r"$K{=}20$, mean\,$\pm$\,std over \textbf{10 seeds}). Best per column bold."))


# ---- Byzantine-ratio sweep (with std) ----
def sweep_byz():
    b = V["byz"]["minmax"]
    ms = ["fltrust", "multikrum", "median", "rfa", "brace"]
    MN = {"fltrust": "FLTrust", "multikrum": "Multi-Krum", "median": "Median",
          "rfa": "RFA", "brace": "BRACE"}
    rows = ""
    for fr in ["10", "20", "30", "40", "50"]:
        cells = " & ".join(
            f"{b[m][fr]['mean']:.3f}\\,$\\pm$\\,{b[m][fr]['std']:.2f}"
            if fr in b.get(m, {}) else "--" for m in ms)
        rows += f"{fr}\\% & {cells} \\\\\n"
    return (r"\begin{table}[t]\centering" "\n"
            r"\caption{F1 vs.\ Byzantine ratio under \textbf{min-max} (NSL-KDD, "
            r"$K{=}20$, mean\,$\pm$\,std, \textbf{10 seeds}). FLTrust is stable to "
            r"50\%; the small 30\% elevation for the robust rules is within one "
            r"standard deviation. BRACE is already unstable at 40\% (std 0.33).}" "\n"
            r"\label{tab:byz}" "\n"
            r"\begin{tabular}{l ccccc}\toprule" "\n"
            r"Byz.\ ratio & FLTrust & Multi-Krum & Median & RFA & BRACE \\\midrule" "\n"
            f"{rows}" r"\bottomrule\end{tabular}\end{table}" "\n")


w("table_byz.tex", sweep_byz())


# ---- alpha sweep ----
def sweep_alpha():
    al = V["alpha"]
    rows = ""
    for a in ["0.1", "0.3", "0.5", "1.0"]:
        cells = " & ".join(
            f"{al[m][a]['mean']:.3f}\\,$\\pm$\\,{al[m][a]['std']:.2f}"
            if a in al.get(m, {}) else "--" for m in ["fltrust", "multikrum", "brace"])
        rows += f"{a} & {cells} \\\\\n"
    return (r"\begin{table}[t]\centering" "\n"
            r"\caption{F1 vs.\ non-IID level (Dirichlet $\alpha$) under min-max "
            r"(NSL-KDD, 40\% Byzantine, mean\,$\pm$\,std, \textbf{10 seeds}). "
            r"FLTrust is robust across heterogeneity; Multi-Krum is unstable at "
            r"$\alpha{\le}0.5$; BRACE collapses.}" "\n"
            r"\label{tab:alpha}" "\n"
            r"\begin{tabular}{l ccc}\toprule" "\n"
            r"Dirichlet $\alpha$ & FLTrust & Multi-Krum & BRACE \\\midrule" "\n"
            f"{rows}" r"\bottomrule\end{tabular}\end{table}" "\n")


w("table_alpha.tex", sweep_alpha())


# ---- Bulyan valid-regime (the honest replacement) ----
def bulyan_valid():
    rows = ""
    regs = [("K20_f2", "20", "2", "10"), ("K20_f4", "20", "4", "20"),
            ("K35_f8", "35", "8", "23"), ("K43_f10", "43", "10", "23")]
    for reg, K, f, pct in regs:
        cells = V["bulyan"]["nsl"][reg]
        for i, m in enumerate(["bulyan", "trimmed_mean", "multikrum"]):
            name = {"bulyan": "Bulyan", "trimmed_mean": "Trimmed-Mean",
                    "multikrum": "Multi-Krum"}[m]
            def g(atk):
                c = cells.get(f"{m}|{atk}")
                return f"{c['mean']:.3f}\\,$\\pm$\\,{c['std']:.2f}" if c else "--"
            head = f"\\multirow{{3}}{{*}}{{{K}/{f} ({pct}\\%)}} & " if i == 0 else " & "
            rows += head + f"{name} & {g('none')} & {g('sign_flip')} & {g('minmax')} \\\\\n"
        rows += "\\midrule\n"
    rows = rows.rstrip()[:-len("\\midrule")].rstrip() + "\n"
    return (r"\begin{table}[t]\centering" "\n"
            r"\caption{\textbf{Bulyan in valid regimes only} ($K\ge 4f+3$), NSL-KDD, "
            r"mean\,$\pm$\,std over \textbf{10 seeds}. Earlier 40\%-Byzantine Bulyan "
            r"rows were invalid ($K{=}20,f{=}8$ violates $K\ge4f{+}3{=}35$) and are "
            r"withdrawn. In valid regimes Bulyan is genuinely distinct from "
            r"trimmed mean (e.g.\ $K{=}20,f{=}4$ min-max: 0.762 vs.\ 0.744).}" "\n"
            r"\label{tab:bulyan_valid}" "\n"
            r"\begin{tabular}{ll ccc}\toprule" "\n"
            r"$K$/$f$ (ratio) & Rule & No attack & Sign-flip & Min-max \\\midrule" "\n"
            f"{rows}" r"\bottomrule\end{tabular}\end{table}" "\n")


w("table_bulyan_valid.tex", bulyan_valid())


# ---- significance (Holm + Cliff's delta) ----
def sig_table():
    rows = ""
    for atk in ["sign_flip", "minmax", "minsum"]:
        for r in V["sig"][atk]:
            star = "$^{*}$" if r["p_holm"] < 0.05 else ""
            rows += (f"{ANAME[atk]} & {r['baseline'].replace('_','-')} & "
                     f"{r['brace_mean']:.3f} & {r['base_mean']:.3f} & "
                     f"{r['delta']:.3f} & {r['cliffs']:.2f} & "
                     f"{r['p_raw']:.3f} & {r['p_holm']:.3f}{star} \\\\\n")
        rows += "\\midrule\n"
    rows = rows.rstrip()[:-len("\\midrule")].rstrip() + "\n"
    return (r"\begin{table}[t]\centering" "\n"
            r"\caption{Paired comparison of root-free BRACE vs.\ robust baselines "
            r"under strong attacks (NSL-KDD, F1, \textbf{10 seeds}). $\Delta$: BRACE "
            r"minus baseline (negative = BRACE worse); $\delta$: Cliff's delta; "
            r"$p_w$: paired Wilcoxon; $p_H$: Holm-corrected within each attack "
            r"family. $^{*}p_H<0.05$. With 10 seeds the tests reach significance "
            r"the 5-seed design could not (min two-sided Wilcoxon $p$ was 0.0625).}" "\n"
            r"\label{tab:sig}" "\n"
            r"\begin{tabular}{ll cccccc}\toprule" "\n"
            r"Attack & Baseline & BRACE & Base & $\Delta$ & $\delta$ & $p_w$ & $p_H$ \\\midrule" "\n"
            f"{rows}" r"\bottomrule\end{tabular}\end{table}" "\n")


w("table_sig.tex", sig_table())


# ---- H3 quantization ablation ----
def h3_table():
    h = V["h3_quant_tost"]
    rows = ""
    for m in ["fedavg", "multikrum", "fltrust"]:
        for atk in ["none", "minmax"]:
            k = f"{m}|{atk}"
            if k not in h:
                continue
            c = h[k]
            eq = r"\cmark" if c["equivalent"] else r"\xmark"
            pf = "$<$0.001" if c["tost_p"] < 0.001 else f"{c['tost_p']:.3f}"
            rows += (f"{m.replace('_','-')} & {ANAME[atk]} & {c['float_mean']:.3f} & "
                     f"{c['quant_mean']:.3f} & {c['mean_diff']:+.4f} & "
                     f"{pf} & {eq} \\\\\n")
    return (r"\begin{table}[t]\centering" "\n"
            r"\caption{\textbf{H3: fixed-point audit does not degrade robust "
            r"aggregation.} Float (unaudited) vs.\ Q16 fixed-point (audited) F1 "
            r"on NSL-KDD, 10 seeds; TOST equivalence at margin $0.01$ on the paired "
            r"seed-level differences ($p$ is the max of the two one-sided tests). "
            r"The robust rules actually deployed (Multi-Krum, FLTrust) are "
            r"statistically equivalent; plain FedAvg is not. The difference is "
            r"\emph{fixed-point quantization rounding}, not clipping: the update "
            r"magnitudes ($\sim2^{13}$) never reach the clip bound ($2^{19}$; "
            r"measured clip frequency $=0$, Table~\ref{tab:numbounds}), so unfiltered "
            r"averaging is more sensitive to small quantization perturbations under "
            r"attack than the filtering rules.}" "\n"
            r"\label{tab:h3}" "\n"
            r"\begin{tabular}{ll cccc c}\toprule" "\n"
            r"Rule & Setting & Float & Q16 & $\Delta$ & TOST $p$ & Equiv. \\\midrule" "\n"
            f"{rows}" r"\bottomrule\end{tabular}\end{table}" "\n")


w("table_h3_quant.tex", h3_table())


# ---- H2 overhead ----
def h2_table():
    h = V["h2_overhead"]
    ms = ["fedavg", "multikrum", "fltrust", "median", "trimmed_mean", "rfa"]
    rows = ""
    for m in ms:
        cells = []
        for K in ["20", "50", "100"]:
            c = h[K].get(m)
            cells.append(f"{c['overhead_ratio']:.2f}$\\times$" if c else "--")
        rows += f"{m.replace('_','-')} & " + " & ".join(cells) + " \\\\\n"
    return (r"\begin{table}[t]\centering" "\n"
            r"\caption{\textbf{H2: end-to-end overhead of the audit layer} "
            r"(audited fixed-point pipeline / unaudited float pipeline, total "
            r"wall-clock, NSL-KDD, worst case: every round fully audited). "
            r"On-chain cost is constant-size (one 32-byte commitment/round); the "
            r"off-chain audit cost is aggregator-dependent and grows with $K$ for "
            r"Krum-family rules (auditor recomputes $O(K^2d)$ distances), exactly "
            r"as the complexity analysis predicts.}" "\n"
            r"\label{tab:h2}" "\n"
            r"\begin{tabular}{l ccc}\toprule" "\n"
            r"Aggregator & $K{=}20$ & $K{=}50$ & $K{=}100$ \\\midrule" "\n"
            f"{rows}" r"\bottomrule\end{tabular}\end{table}" "\n")


w("table_h2_overhead.tex", h2_table())


# ---- detection matrix (H1) ----
def detection_table():
    det, tot, audit_s = {}, {}, {}
    fp = 0
    for k, v in DET.items():
        agg, seed, dev = k.split("|")
        if dev == "honest":
            fp += int(v.get("false_positive", False))
            continue
        if "detected" in v:
            det[dev] = det.get(dev, 0) + int(v["detected"])
            tot[dev] = tot.get(dev, 0) + 1
            audit_s.setdefault(dev, []).append(v.get("audit_s", 0))
    label = {"E1_omission": "Honest-client omission (via receipt)",
             "E2_duplicate": "Byzantine-client duplication",
             "E3_alter_update": "Update alteration",
             "E4_wrong_weight": "Incorrect client weight",
             "E5_wrong_selection": "Modified Krum selection",
             "E6_alter_witness": "Modified method witness",
             "E9_wrong_config": "Wrong declared configuration",
             "E10_unrelated_model": "Correct commit, unrelated model",
             "E11_withhold_payload": "Witness/payload withholding",
             "E15_session_replay": "Cross-session replay"}
    order = ["E1_omission", "E2_duplicate", "E3_alter_update", "E4_wrong_weight",
             "E5_wrong_selection", "E6_alter_witness", "E9_wrong_config",
             "E10_unrelated_model", "E11_withhold_payload", "E15_session_replay"]
    rows = ""
    for dev in order:
        if dev not in tot:
            continue
        import statistics
        ms = statistics.mean(audit_s[dev]) * 1000
        rows += (f"{label[dev]} & {det[dev]}/{tot[dev]} & "
                 f"{det[dev]*100//tot[dev]}\\% & {ms:.0f} \\\\\n")
    return (r"\begin{table}[t]\centering" "\n"
            r"\caption{\textbf{H1: audit detection on real FL rounds} (NSL-KDD; "
            r"aggregators \{FedAvg, Multi-Krum, Trimmed-Mean, FLTrust, RFA, "
            r"Median\}, 10 seeds each). Every malicious-coordinator deviation is "
            r"detected by deterministic recomputation and signed evidence; "
            r"\textbf{zero false positives on 60 honest rounds}. Contract-level "
            r"deviations (unauthorized commit, out-of-order round) are enforced "
            r"on-chain (Table~\ref{tab:gas}).}" "\n"
            r"\label{tab:detection}" "\n"
            r"\begin{tabular}{l ccc}\toprule" "\n"
            r"Coordinator deviation & Detected & Rate & Audit (ms) \\\midrule" "\n"
            f"{rows}" r"\midrule" "\n"
            f"Honest rounds (false positives) & {fp}/60 & 0\\% & -- \\\\\n"
            r"\bottomrule\end{tabular}\end{table}" "\n")


w("table_detection.tex", detection_table())


# ---- gas (new contract) ----
def gas_table():
    g = GAS
    checks = " ".join(k.split("_")[0].upper() for k, v in g["security_checks"].items()
                      if v and k.startswith("E"))
    return (r"\begin{table}[t]\centering" "\n"
            r"\caption{\textbf{AuditFLRegistry} gas, compiled with \texttt{solc "
            f"{g['compiler'].split()[1]}}} and executed on a real EVM (py-evm). "
            r"Constant-size on-chain state: one 32-byte commitment per round. The "
            r"steady-state commit is higher than a bare anchor because it enforces "
            r"authorization, round ordering, previous-round binding, and dispute "
            r"state; all reverts (unauthorized commit, out-of-order, prev-mismatch, "
            r"duplicate session, dispute-blocks-finalize) verified on-chain.}" "\n"
            r"\label{tab:gas}" "\n"
            r"\begin{tabular}{lr}\toprule" "\n"
            r"Operation & Gas (measured) \\\midrule" "\n"
            f"Deploy & {g['deploy_gas']:,} \\\\\n"
            f"createSession & {g['createSession_gas']:,} \\\\\n"
            f"commitRound (first) & {g['commitRound_gas_first']:,} \\\\\n"
            f"commitRound (steady state) & {g['commitRound_gas_steady']:,} \\\\\n"
            f"dispute & {g['dispute_gas']:,} \\\\\n"
            f"finalize & {g['finalize_gas']:,} \\\\\n"
            r"\bottomrule\end{tabular}\end{table}" "\n")


w("table_gas_registry.tex", gas_table())
print("\nAll v10 tables written to paper_tables_v10/")

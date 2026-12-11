"""Regenerate table_detection.tex with SEPARATED outcome buckets (Issue 11):
computation deviations detected by recomputation, cryptographic checks,
completeness via receipts, and availability failures identified -- not lumped
together. Also emits table_gas_registry.tex for the V2 contract.
"""
import json

nsl = json.load(open("results/detection.json"))
edge = json.load(open("results/edge_detection.json"))
ton = json.load(open("results/toniot_detection.json"))
cic = json.load(open("results/ciciot_detection.json"))

# family -> bucket
BUCKET = {
    "E1_omission": "receipt", "E2_duplicate": "recompute", "E4_wrong_weight": "recompute",
    "E5_wrong_selection": "recompute", "E6_alter_witness": "recompute",
    "E9_wrong_config": "recompute", "E10_unrelated_model": "recompute",
    "E3_alter_update": "crypto", "E15_session_replay": "crypto",
    "E11_withhold_payload": "availability",
}
LABEL = {"recompute": "Computation deviations (recomputation)",
         "crypto": "Cryptographic violations (signature/replay)",
         "receipt": "Accepted-update omission (signed receipt)",
         "availability": "Availability failures identified"}


def tally(d):
    det = {}; tot = {}; fp = 0; honest = 0
    for k, v in d.items():
        _, _, dev = k.split("|")
        if dev == "honest":
            honest += 1; fp += int(v.get("false_positive", False)); continue
        if "detected" not in v: continue
        b = BUCKET[dev]
        det[b] = det.get(b, 0) + int(v["detected"]); tot[b] = tot.get(b, 0) + 1
    return det, tot, fp, honest


dn, tn, fpn, hn = tally(nsl)
de, te, fpe, he = tally(edge)
dt_, tt_, fpt, ht = tally(ton)
dc, tc, fpc, hc = tally(cic)
buckets = ["recompute", "crypto", "receipt", "availability"]
rows = ""
tot_all = 0; det_all = 0
for b in buckets:
    d = dn.get(b, 0) + de.get(b, 0) + dt_.get(b, 0) + dc.get(b, 0)
    t = tn.get(b, 0) + te.get(b, 0) + tt_.get(b, 0) + tc.get(b, 0)
    tot_all += t; det_all += d
    rows += (f"{LABEL[b]} & {dn.get(b,0)}/{tn.get(b,0)} & {de.get(b,0)}/{te.get(b,0)} & "
             f"{dt_.get(b,0)}/{tt_.get(b,0)} & {dc.get(b,0)}/{tc.get(b,0)} & {d}/{t} \\\\\n")

open("tables/table_detection.tex", "w").write(
    r"\begin{table*}[t]\centering" "\n"
    r"\caption{Audit outcomes on real FL rounds, \textbf{by category} (NSL-KDD, "
    r"Edge-IIoTset, TON-IoT, and CICIoT2023; six aggregators $\times$ 10 seeds each). "
    r"Availability failures (withholding) are reported \emph{separately} from "
    r"proven computation deviations: the auditor correctly flags the round as "
    r"unauditable, which is weaker than proving misaggregation. Contract-prevented "
    r"deviations (unauthorized commit, out-of-order round) are enforced on-chain "
    r"(Table~\ref{tab:gas}) and not counted here.}" "\n"
    r"\label{tab:detection}" "\n"
    r"\begin{tabular}{l ccccc}\toprule" "\n"
    r"Outcome category & NSL-KDD & Edge & TON-IoT & CICIoT & Total \\\midrule" "\n"
    + rows + r"\midrule" "\n"
    + f"\\textbf{{All auditor-flagged}} & & & & & \\textbf{{{det_all}/{tot_all}}} \\\\\n"
    + f"Honest (false pos.) & {fpn}/{hn} & {fpe}/{he} & {fpt}/{ht} & {fpc}/{hc} & {fpn+fpe+fpt+fpc}/{hn+he+ht+hc} \\\\\n"
    + r"\bottomrule\end{tabular}\end{table*}" "\n")
print(f"detection: {det_all}/{tot_all} flagged, {fpn+fpe}/{hn+he} FP")

# ---- gas table (V4: attempt-indexed history) ----
g = json.load(open("results/evm_gas_registry_v4.json"))["gas"]
open("tables/table_gas_registry.tex", "w").write(
    r"\begin{table}[t]\centering" "\n"
    r"\caption{\textbf{AuditFLRegistryV4} gas (solc 0.8.24, real py-evm). Per-round "
    r"commit is $O(1)$ in $K,d$ (the rise vs.\ a bare anchor is the cost of "
    r"attempt-indexed history and the previous-round binding). Verified on-chain: "
    r"a \emph{distinct} second challenge is accepted (no first-challenger griefing); "
    r"duplicate/ no-bond/ queue-full/ out-of-order/ unauthorized calls revert; and "
    r"after an upheld challenge the invalidated attempt \emph{and} the corrected "
    r"re-commit both remain on-chain, with exactly one canonical finalized attempt "
    r"per logical round.}" "\n"
    r"\label{tab:gas}" "\n"
    r"\begin{tabular}{lr}\toprule" "\n"
    r"Operation & Gas (measured) \\\midrule" "\n"
    + f"Deploy & {g['deploy']:,} \\\\\n"
    + f"createSession & {g['createSession']:,} \\\\\n"
    + f"commitRound (steady) & {g['commitRound_steady']:,} \\\\\n"
    + f"challenge (bonded) & {g['challenge']:,} \\\\\n"
    + r"\bottomrule\end{tabular}\end{table}" "\n")
print("wrote table_detection.tex + table_gas_registry.tex")

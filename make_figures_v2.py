"""Protocol figures (vector PDF + 600-dpi PNG), IEEE-column readable (>= 8 pt).
Design conventions distilled from ten IEEE IoT-J FL papers (see
paper_design_audit.md): standalone architecture (one figure), standalone
workflow/sequence, standalone state machine, no internal chart titles (captions
carry titles), grouped logical containers rather than many tiny boxes.
  fig_arch3        -- AuditFL system architecture (3 planes, grouped commitment record)
  fig_sequence     -- attempt-indexed round protocol sequence (6 actors)
  fig_statemachine -- AuditFLRegistryV4 round-attempt state machine
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans",
                     "pdf.fonttype": 42, "ps.fonttype": 42})

TRAIN = "#33517a"; AUDIT = "#9a5555"; VERIFY = "#4a7a4a"; GOV = "#b06a00"


def box(ax, x, y, w, h, text, fc="#eef3fb", ec=TRAIN, fs=8.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight=weight)


def arrow(ax, x1, y1, x2, y2, text="", color="#333", style="-|>", rad=0.0, fs=8, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                 color=color, lw=1.1, ls=ls, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", va="bottom", fontsize=fs, color=color)


def savefig(name):
    plt.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    plt.savefig(f"figures/{name}.png", dpi=600, bbox_inches="tight")
    plt.close()
    print("wrote", name)


# ================= Figure 1: architecture (3 planes) =================
fig, ax = plt.subplots(figsize=(11, 5.9)); ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")
# plane backgrounds
ax.add_patch(plt.Rectangle((0.1, 4.9), 11.8, 2.0, fc="#f7fafc", ec="#c9d4e0", lw=1))
ax.text(0.25, 6.7, "Training plane", fontsize=8, color="#5b6b7d", style="italic")
ax.add_patch(plt.Rectangle((0.1, 2.35), 11.8, 2.4, fc="#fbf7f7", ec="#e0c9c9", lw=1))
ax.text(0.25, 4.55, "Accountability-evidence plane", fontsize=8, color="#7d5b5b", style="italic")
ax.add_patch(plt.Rectangle((0.1, 0.15), 11.8, 2.05, fc="#f7fbf7", ec="#c9e0c9", lw=1))
ax.text(0.25, 2.0, "Verification / governance plane", fontsize=8, color="#5b7d5b", style="italic")

# training plane
box(ax, 0.5, 5.5, 2.1, 1.0, "Registered IoT clients\n(keys, local IDS data)")
box(ax, 4.9, 5.5, 2.5, 1.0, "Coordinator (untrusted)\ndeterministic fixed-point\naggregation kernel", fc="#fdeeee", ec=AUDIT)
box(ax, 9.4, 5.5, 2.1, 1.0, "Previous global\nmodel $\\theta^t$")
arrow(ax, 2.6, 6.15, 4.9, 6.15, "signed $\\Delta_i$ (Q16)", fs=8)
ax.add_patch(FancyArrowPatch((4.9, 5.65), (2.6, 5.65), arrowstyle="-|>", mutation_scale=12, color=AUDIT, lw=1.1))
ax.text(3.75, 5.42, "signed acceptance receipt", ha="center", va="top", fontsize=8, color=AUDIT)
arrow(ax, 9.4, 6.0, 7.4, 6.0, "$\\theta^t$")

# accountability plane: ONE structured off-chain record, grouped fields
box(ax, 0.55, 2.7, 6.35, 1.7,
    "Off-chain round record $R$\n\n"
    "Merkle roots:  participant $\\cdot$ signed-update $\\cdot$ decision $\\cdot$ witness\n"
    "hashes:  aggregate $\\bar\\Delta^t$ $\\cdot$ next model $\\theta^{t+1}$\n"
    "chaining:  previous-round commitment $C_{t-1}$",
    fc="#fff4f4", ec=AUDIT, fs=8)
ax.text(3.72, 4.16, "structured record (full, off-chain)", ha="center", fontsize=7.2, color=AUDIT, style="italic")
box(ax, 8.1, 3.05, 2.9, 1.0, "$C_{t,a}=H(\\mathrm{DS}\\,\\|\\,R)$\n$\\mathbf{32}$ bytes, on-chain", fc="#fce6e6", ec=AUDIT, fs=8.5)
arrow(ax, 6.9, 3.55, 8.1, 3.55, "hash", color=AUDIT)
arrow(ax, 6.2, 5.5, 6.2, 4.4, "aggregate,\ndecisions, witnesses", color=AUDIT)

# verification plane
box(ax, 0.5, 0.6, 2.4, 1.15, "Witness store\n(signed updates,\ndecisions, witnesses)", fc="#f0faf0", ec=VERIFY)
box(ax, 4.6, 0.6, 3.0, 1.15, "AuditFLRegistryV4 contract\ncommit / challenge /\nrespond / resolve / finalize", fc="#eef3fb", ec=TRAIN, fs=8)
box(ax, 9.2, 0.6, 2.3, 1.15, "Auditor / challenger\n+ adjudicator\n(recompute, dispute)", fc="#f0faf0", ec=VERIFY, fs=8)
arrow(ax, 9.5, 3.05, 6.1, 1.75, "commit $C_{t,a}$", color=AUDIT, rad=0.15)
arrow(ax, 2.0, 2.7, 1.6, 1.75, "witness payload", color=VERIFY, rad=-0.1)
arrow(ax, 9.2, 1.35, 7.6, 1.35, "read $C_{t,a}$", color=VERIFY)
ax.add_patch(FancyArrowPatch((2.9, 0.78), (9.2, 0.66), arrowstyle="-|>", mutation_scale=12, color=VERIFY, lw=1.1, connectionstyle="arc3,rad=-0.08"))
ax.text(6.0, 0.32, "fetch witnesses + recompute", ha="center", va="center", fontsize=8, color=VERIFY)
arrow(ax, 10.3, 1.75, 10.5, 3.05, "challenge /\nresponse /\nverdict", color=GOV, rad=0.15, ls="--")
savefig("fig_arch3")

# ================= Figure 2: sequence (6 actors) =================
# Enlarged ~30% vertically, larger labels, wider message spacing, shorter text,
# dispute arrows dashed + orange to visually separate them from normal execution.
fig, ax = plt.subplots(figsize=(12.5, 7.9)); ax.set_xlim(0, 13.5); ax.set_ylim(0, 12.2); ax.axis("off")
actors = ["Client $i$", "Coordinator", "Witness\nstore", "Contract", "Auditor /\nchallenger", "Adjudicator"]
xs = [1.1, 3.7, 6.1, 8.2, 10.3, 12.4]
for a, x in zip(actors, xs):
    box(ax, x - 0.9, 11.0, 1.8, 0.95, a, fc="#eef3fb", fs=12)
    ax.plot([x, x], [0.4, 11.0], color="#bbb", lw=1, ls=(0, (4, 3)))
NORM = "#33517a"; DISP = "#b06a00"
# (from, to, y, text, side, color, dashed?)
steps = [
    (1, 0, 10.15, "broadcast $\\theta^t$", "l", NORM, 0), (0, 1, 9.30, "signed update $\\Delta_i$", "r", NORM, 0),
    (1, 0, 8.45, "accept receipt", "l", NORM, 0), (1, 2, 7.60, "publish record $R$", "r", NORM, 0),
    (1, 3, 6.75, "commit $C_{t,a}$", "r", NORM, 0), (4, 3, 5.90, "read $C_{t,a}$", "l", NORM, 0),
    (4, 2, 5.05, "fetch witnesses", "l", NORM, 0), (4, 4, 4.20, "rebuild, re-execute, compare", "s", NORM, 0),
    (4, 3, 3.35, "challenge (bond)", "r", DISP, 1), (1, 3, 2.50, "respond (bond)", "r", DISP, 1),
    (5, 3, 1.65, "verdict (uphold / reject)", "l", DISP, 1), (3, 3, 0.85, "finalize / invalidate; recommit $a{+}1$", "s2", DISP, 1),
]
for a1, a2, y, txt, side, col, dashed in steps:
    aprops = dict(arrowstyle="-|>", color=col, lw=1.4, ls="--" if dashed else "-")
    if side in ("s", "s2"):
        x = xs[a1]
        ax.annotate("", xy=(x + 0.5, y - 0.14), xytext=(x + 0.5, y + 0.14), arrowprops=aprops)
        ax.text(x + 0.72, y, txt, fontsize=11.5, va="center", color=col)
    else:
        x1, x2 = xs[a1], xs[a2]
        ax.annotate("", xy=(x2, y), xytext=(x1, y), arrowprops=aprops)
        ax.text((x1 + x2) / 2, y + 0.14, txt, fontsize=11.5, ha="center", color=col)
savefig("fig_sequence")

# ================= Figure 3: state machine =================
# Enlarged with wider node spacing and larger labels; rollback edge carries only a
# short "recommit (s,t,a+1)" tag, with the full explanation moved to the caption.
fig, ax = plt.subplots(figsize=(9.8, 4.6)); ax.set_xlim(0, 14.4); ax.set_ylim(-0.4, 5.0); ax.axis("off")
st = {"NONE": (0.3, 2.4), "COMMITTED": (3.0, 2.4), "CHALLENGED": (5.9, 2.4), "RESPONDED": (8.8, 2.4),
      "FINALIZED": (11.8, 4.0), "INVALIDATED": (11.8, 0.8)}
fcmap = {"FINALIZED": "#e3f2e3", "INVALIDATED": "#fbe0e0"}
ecmap = {"FINALIZED": VERIFY, "INVALIDATED": AUDIT}
for name, (x, y) in st.items():
    box(ax, x, y - 0.40, 2.15, 0.80, name, fc=fcmap.get(name, "#eef3fb"), ec=ecmap.get(name, TRAIN), fs=10)
arrow(ax, 2.45, 2.4, 3.0, 2.4, "commit", fs=9.5)
arrow(ax, 5.15, 2.4, 5.9, 2.4, "challenge", fs=9.5)
arrow(ax, 8.05, 2.4, 8.8, 2.4, "respond", fs=9.5)
# to FINALIZED (green): no-challenge finalization + reject
arrow(ax, 4.05, 2.80, 11.8, 4.15, "no challenge, window closes", fs=9.0, rad=0.20, color=VERIFY)
ax.add_patch(FancyArrowPatch((10.95, 2.68), (11.8, 3.80), arrowstyle="-|>", mutation_scale=13,
             color=VERIFY, lw=1.2, connectionstyle="arc3,rad=0.12"))
ax.text(10.8, 3.18, "reject", fontsize=9.0, color=VERIFY, ha="right")
# to INVALIDATED (red): uphold / coordinator default
arrow(ax, 10.95, 2.05, 11.8, 0.90, "uphold /\ncoord. default", fs=9.0, rad=-0.12, color=AUDIT)
# corrected-attempt loop: INVALIDATED -> COMMITTED (a+1)
ax.add_patch(FancyArrowPatch((11.8, 0.60), (3.3, 1.95), arrowstyle="-|>", mutation_scale=13,
             color=AUDIT, lw=1.3, ls="--", connectionstyle="arc3,rad=0.32"))
ax.text(7.4, 0.15, "recommit $(s,t,a{+}1)$", fontsize=9.5, ha="center", color=AUDIT, style="italic")
savefig("fig_statemachine")

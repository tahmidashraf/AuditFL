"""Aggregate the 10-seed Direction-B results (results/v10_partial.json) into
results/v10_final.json with defensible statistics:

- mean, std, and 95% bootstrap CI (10k resamples) per cell;
- paired comparisons (root-free BRACE vs each robust baseline) with paired
  Wilcoxon signed-rank + Holm correction within the declared family, plus
  Cliff's delta effect size;
- H3 quantization-vs-float TOST (equivalence, margin 0.01 F1);
- H2 overhead ratios (audited fl3 vs unaudited fl2).

Seeds are paired across methods (identical seed => identical partition +
malicious-client assignment), so per-seed differences remove shared variance.
"""
import json
import numpy as np
from scipy import stats

RNG = np.random.default_rng(0)
raw = json.load(open("results/v10_partial.json"))


def parse(k):
    p = k.split("|")
    return dict(tag=p[0], pipe=p[1], ds=p[2], m=p[3], atk=p[4],
                f=int(p[5][1:]), K=int(p[6][1:]), s=int(p[7][1:]),
                a=float(p[8][1:]), R=int(p[9][1:]))


def collect(pred, field="f1"):
    """seed-ordered list of `field` for all records matching pred(meta)."""
    out = {}
    for k, v in raw.items():
        if "error" in v:
            continue
        m = parse(k)
        if pred(m) and field in v:
            out[m["s"]] = v[field]
    return [out[s] for s in sorted(out)]


def boot_ci(x, n=10000, alpha=0.05):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float(x.mean()) if len(x) else 0.0] * 2
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [float(lo), float(hi)]


def cell(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "std": float(x.std()),
            "n": int(len(x)), "ci95": boot_ci(x)}


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    gt = sum((ai > b).sum() for ai in a)
    lt = sum((ai < b).sum() for ai in a)
    return (gt - lt) / (len(a) * len(b))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, preserving input order."""
    idx = np.argsort(pvals)
    adj = np.empty(len(pvals))
    prev = 0.0
    for rank, i in enumerate(idx):
        val = (len(pvals) - rank) * pvals[i]
        prev = max(prev, min(val, 1.0))
        adj[i] = prev
    return adj.tolist()


ATTACKS = ["none", "label_flip", "sign_flip", "alie", "minmax", "minsum"]
MAIN = ["fedavg", "krum", "multikrum", "trimmed_mean", "median", "rfa",
        "fltrust", "brace"]

out = {}

# ---------- A: main robustness matrix ----------
main = {}
for ds in ["nsl", "unsw"]:
    main[ds] = {}
    for atk in ATTACKS:
        main[ds][atk] = {}
        for m in MAIN:
            x = collect(lambda z, ds=ds, atk=atk, m=m:
                        z["tag"] == "A" and z["ds"] == ds and z["atk"] == atk
                        and z["m"] == m)
            if x:
                main[ds][atk][m] = cell(x)
out["main"] = main

# ---------- Significance: BRACE vs baselines (NSL, strong attacks) ----------
sig = {}
for atk in ["sign_flip", "minmax", "minsum"]:
    brace = collect(lambda z, atk=atk: z["tag"] == "A" and z["ds"] == "nsl"
                    and z["atk"] == atk and z["m"] == "brace")
    rows, pvals = [], []
    for base in ["median", "trimmed_mean", "fltrust", "krum", "multikrum"]:
        b = collect(lambda z, atk=atk, base=base: z["tag"] == "A"
                    and z["ds"] == "nsl" and z["atk"] == atk and z["m"] == base)
        n = min(len(brace), len(b))
        ba, bb = np.array(brace[:n]), np.array(b[:n])
        diff = ba - bb
        try:
            p = stats.wilcoxon(ba, bb).pvalue if np.any(diff) else 1.0
        except ValueError:
            p = 1.0
        rows.append({"baseline": base, "brace_mean": float(ba.mean()),
                     "base_mean": float(bb.mean()), "delta": float(diff.mean()),
                     "cliffs": cliffs_delta(ba, bb), "p_raw": float(p)})
        pvals.append(p)
    for r, pa in zip(rows, holm(pvals)):
        r["p_holm"] = float(pa)
    sig[atk] = rows
out["sig"] = sig

# ---------- C: Byzantine-ratio sweep ----------
byz = {}
for atk in ["sign_flip", "minmax"]:
    byz[atk] = {}
    for m in ["fltrust", "multikrum", "median", "rfa", "brace"]:
        byz[atk][m] = {}
        for f in [2, 4, 6, 8, 10]:
            x = collect(lambda z, atk=atk, m=m, f=f: z["tag"] == "C"
                        and z["atk"] == atk and z["m"] == m and z["f"] == f)
            if x:
                byz[atk][m][str(f * 5)] = cell(x)
out["byz"] = byz

# ---------- D: alpha sweep ----------
alpha = {}
for m in ["fltrust", "multikrum", "brace"]:
    alpha[m] = {}
    for a in [0.1, 0.3, 0.5, 1.0]:
        x = collect(lambda z, m=m, a=a: z["tag"] == "D" and z["m"] == m
                    and abs(z["a"] - a) < 1e-9)
        if x:
            alpha[m][str(a)] = cell(x)
out["alpha"] = alpha

# ---------- B: Bulyan valid-regime grid ----------
bul = {}
for ds in ["nsl", "unsw"]:
    bul[ds] = {}
    for (K, f) in [(20, 2), (20, 4), (35, 8), (43, 10)]:
        bul[ds][f"K{K}_f{f}"] = {}
        for m in ["bulyan", "trimmed_mean", "multikrum"]:
            for atk in ["none", "sign_flip", "minmax"]:
                x = collect(lambda z, ds=ds, K=K, f=f, m=m, atk=atk:
                            z["tag"] == "B" and z["ds"] == ds and z["K"] == K
                            and z["f"] == f and z["m"] == m and z["atk"] == atk)
                if x:
                    bul[ds][f"K{K}_f{f}"][f"{m}|{atk}"] = cell(x)
# sanity: confirm bulyan != trimmed_mean in a valid regime
b = collect(lambda z: z["tag"] == "B" and z["ds"] == "nsl" and z["K"] == 20
            and z["f"] == 4 and z["m"] == "bulyan" and z["atk"] == "minmax")
t = collect(lambda z: z["tag"] == "B" and z["ds"] == "nsl" and z["K"] == 20
            and z["f"] == 4 and z["m"] == "trimmed_mean" and z["atk"] == "minmax")
out["bulyan_distinct_from_trimmed"] = {
    "bulyan_mean": float(np.mean(b)) if b else None,
    "trimmed_mean_mean": float(np.mean(t)) if t else None,
    "identical": bool(b and t and np.allclose(b, t))}
out["bulyan"] = bul

# ---------- E: H3 quantization ablation (TOST equivalence, margin 0.01) ----------
h3 = {}
MARGIN = 0.01
for m in ["fedavg", "multikrum", "fltrust"]:
    for atk in ["none", "minmax"]:
        q = collect(lambda z, m=m, atk=atk: z["tag"] == "E" and z["m"] == m
                    and z["atk"] == atk)
        fl = collect(lambda z, m=m, atk=atk: z["tag"] == "A" and z["ds"] == "nsl"
                     and z["m"] == m and z["atk"] == atk)
        n = min(len(q), len(fl))
        if n < 2:
            continue
        diff = np.array(q[:n]) - np.array(fl[:n])
        sd = diff.std(ddof=1)
        se = sd / np.sqrt(n) if sd > 0 else 1e-12
        # two one-sided t-tests
        t_lo = (diff.mean() - (-MARGIN)) / se
        t_hi = (diff.mean() - MARGIN) / se
        p_lo = stats.t.sf(t_lo, n - 1)          # H0: diff <= -margin
        p_hi = stats.t.cdf(t_hi, n - 1)         # H0: diff >= +margin
        h3[f"{m}|{atk}"] = {"quant_mean": float(np.mean(q[:n])),
                            "float_mean": float(np.mean(fl[:n])),
                            "mean_diff": float(diff.mean()),
                            "tost_p": float(max(p_lo, p_hi)),
                            "equivalent": bool(max(p_lo, p_hi) < 0.05)}
out["h3_quant_tost"] = h3

# ---------- F: H2 overhead (audited vs unaudited) ----------
h2 = {}
for K in [20, 50, 100]:
    h2[str(K)] = {}
    for m in ["fedavg", "multikrum", "fltrust", "median", "trimmed_mean", "rfa"]:
        qs, fs, cs, aus, wb = [], [], [], [], []
        for k, v in raw.items():
            if "error" in v:
                continue
            z = parse(k)
            if z["tag"] != "F" or z["K"] != K or z["m"] != m:
                continue
            if z["pipe"] == "quant":
                o = v["overhead"]
                qs.append(o["total_s"]); cs.append(o["commit_s"])
                aus.append(o["audit_s"]); wb.append(o["witness_bytes"])
            else:
                fs.append(v.get("total_s", np.nan))
        if qs and fs:
            qm, fm = np.nanmean(qs), np.nanmean(fs)
            h2[str(K)][m] = {
                "audited_s": float(qm), "unaudited_s": float(fm),
                "overhead_ratio": float(qm / fm) if fm else None,
                "commit_s": float(np.mean(cs)), "audit_s": float(np.mean(aus)),
                "witness_bytes_per_run": float(np.mean(wb))}
out["h2_overhead"] = h2

json.dump(out, open("results/v10_final.json", "w"), indent=1)

# ---------- console summary ----------
print("=== A: NSL main F1 (mean) ===")
for atk in ATTACKS:
    print(f"  {atk:11s}", {m: round(main['nsl'][atk][m]['mean'], 3)
                           for m in MAIN if m in main['nsl'][atk]})
print("\n=== Bulyan distinct from trimmed mean? ===", out["bulyan_distinct_from_trimmed"])
print("\n=== H3 quantization equivalence (TOST, margin 0.01) ===")
for k, v in h3.items():
    print(f"  {k:18s} diff={v['mean_diff']:+.4f}  equiv={v['equivalent']}  p={v['tost_p']:.4f}")
print("\n=== H2 overhead ratio (audited/unaudited) ===")
for K in ["20", "50", "100"]:
    print(f"  K={K}:", {m: round(h2[K][m]['overhead_ratio'], 2)
                        for m in h2[K]})
print("\n=== Sig: BRACE vs baselines, min-max (Holm) ===")
for r in sig["minmax"]:
    print(f"  {r['baseline']:13s} d={r['delta']:+.3f} cliffs={r['cliffs']:+.2f} "
          f"p_raw={r['p_raw']:.4f} p_holm={r['p_holm']:.4f}")
print("\nwrote results/v10_final.json")

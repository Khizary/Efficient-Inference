"""Task 1 report assets: python -m analysis.task1"""
import glob
import math
import os

import matplotlib
import matplotlib.ticker
import numpy as np
import matplotlib.pyplot as plt

from analysis.common import R, SEQ, boot_ci, exists, jd, pm, save, style, wjson, write_table

D = f"{R}/task1"
PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ORDER = ["fp16", "P1_mag_25", "P1_mag_50", "P1_mag_75", "P2_wanda_25", "P2_wanda_50", "P2_wanda_75", "P3_nonuni_50", "P3_nonuni_75",
         "P2_wanda_24", "Q1_rtn_8", "Q1_rtn_4", "Q1_rtn_3", "Q2_awq_8", "Q2_awq_4", "Q2_awq_3", "Q3_mixed_int4budget", "Q3_mixed_int3budget"]
LABEL = {"fp16": "FP16", "P2_wanda_24": "Wanda 2:4", "Q3_mixed_int4budget": "Mixed (INT4 budget)", "Q3_mixed_int3budget": "Mixed (INT3 budget)"}


def lab(c):
    if c in LABEL:
        return LABEL[c]
    a, m, v = c.split("_")
    name = {"mag": "Magnitude", "wanda": "Wanda", "nonuni": "Nonuniform", "rtn": "RTN", "awq": "AWQ"}[m]
    return f"{a} {name} {v}%" if a.startswith("P") else f"{a} {name} INT{v}"


def load():
    C = {c: jd(f"{D}/conds/{c}.json") for c in ORDER if exists(f"{D}/conds/{c}.json")}
    P = {c: jd(f"{D}/per_example/{c}.json.gz") for c in C}
    return C, P


def pooled_ppl(per, idx):
    nll = sum(per[i][0] for i in idx)
    n = sum(per[i][1] for i in idx)
    return math.exp(nll / n)


def paired(P, a, b, n_hs=None):
    """b - a on both perplexity suites (resample windows, pooled NLL) and HellaSwag acc_norm (resample examples)"""
    out = {}
    for s in ("wikitext2", "c4"):
        wa, wb = P[a][s], P[b][s]
        n = len(wa)
        d = pooled_ppl(wb, range(n)) - pooled_ppl(wa, range(n))
        lo, hi = boot_ci(lambda ix: pooled_ppl(wb, ix) - pooled_ppl(wa, ix), n)
        out[s] = (d, lo, hi)
    ha, hb = P[a]["hellaswag"], P[b]["hellaswag"]
    n = min(len(ha), len(hb)) if n_hs is None else n_hs
    ca = np.array([e["pred_norm"] == e["gold"] for e in ha[:n]], float)
    cb = np.array([e["pred_norm"] == e["gold"] for e in hb[:n]], float)
    ra = np.array([e["pred"] == e["gold"] for e in ha[:n]], float)
    rb = np.array([e["pred"] == e["gold"] for e in hb[:n]], float)
    out["hs_acc_norm"] = (float((cb - ca).mean()),) + boot_ci(lambda ix: (cb[ix] - ca[ix]).mean(), n)
    out["hs_acc"] = (float((rb - ra).mean()),) + boot_ci(lambda ix: (rb[ix] - ra[ix]).mean(), n)
    out["hs_n"] = n
    return out


def summary(C, P):
    rows = []
    base = C["fp16"]
    for c, r in C.items():
        st = r.get("storage", {})
        nhs = r["hellaswag"]["n"]
        nd = r["hellaswag_diag512"]["n"]
        # paired delta on the diagnostic subset (first 512 manifest IDs), which every condition has
        dn = np.mean([(e["pred_norm"] == e["gold"]) - (b["pred_norm"] == b["gold"])
                      for e, b in zip(P[c]["hellaswag"][:nd], P["fp16"]["hellaswag"][:nd])])
        rows.append({"cond": lab(c), "key": c, "wiki_ppl": r["wikitext2"]["ppl"], "c4_ppl": r["c4"]["ppl"],
                     "d_wiki": r["wikitext2"]["ppl"] - base["wikitext2"]["ppl"], "d_c4": r["c4"]["ppl"] - base["c4"]["ppl"],
                     "wiki_nll": r["wikitext2"]["mean_nll"], "c4_nll": r["c4"]["mean_nll"],
                     "hs_acc": 100 * r["hellaswag"]["acc"], "hs_acc_norm": 100 * r["hellaswag"]["acc_norm"], "hs_n": nhs,
                     "hs512_acc_norm": 100 * r["hellaswag_diag512"]["acc_norm"], "d_hs_norm_pp": 100 * dn,
                     "hs2000_acc_norm": 100 * r["hellaswag"]["acc_norm"] if nhs >= 2000 else None,
                     "dev_ppl": r["dev"]["ppl"], "sparsity": st.get("eligible_sparsity"),
                     "eligible_MB": (st.get("packed_eligible_bytes") or st.get("sparse16_eligible_bytes") or 2 * st["eligible_params"]) / 1e6,
                     "total_MB": (st.get("packed_total_bytes") or st.get("sparse16_total_bytes") or st["dense_fp16_bytes"]) / 1e6,
                     "bits_per_w": st.get("bits_per_eligible_weight"), "calib_rel_err": r.get("mean_rel_layer_error"),
                     "compress_s": r["compress_s"], "prefill2048_ms": 1000 * r["latency"]["prefill_2048"]["median_s"],
                     "prefill512_ms": 1000 * r["latency"]["prefill_512"]["median_s"],
                     "decode_ms_tok": r["latency"]["decode64_after512"]["ms_per_token"],
                     "peak_gb": r["latency"]["prefill_2048"]["peak_alloc_gb"]})
    f2 = lambda v: f"{v:.2f}"
    write_table(rows, ["cond", "wiki_ppl", "c4_ppl", "hs512_acc_norm", "d_hs_norm_pp", "hs2000_acc_norm", "sparsity", "total_MB", "bits_per_w"],
                "t1_summary", {"wiki_ppl": f2, "c4_ppl": f2, "hs512_acc_norm": f2, "hs2000_acc_norm": f2, "d_hs_norm_pp": lambda v: f"{v:+.2f}",
                               "sparsity": lambda v: f"{100 * v:.1f}%", "total_MB": lambda v: f"{v:.0f}", "bits_per_w": f2},
                {"cond": "Condition", "wiki_ppl": "Wiki PPL", "c4_ppl": "C4 PPL", "hs512_acc_norm": "HS-512 norm",
                 "d_hs_norm_pp": "$\\Delta$ vs FP16 (pp)", "hs2000_acc_norm": "HS-2000 norm", "sparsity": "Sparsity", "total_MB": "MB", "bits_per_w": "bits/w"})
    write_table(rows, ["cond", "compress_s", "prefill512_ms", "prefill2048_ms", "decode_ms_tok", "peak_gb", "eligible_MB", "total_MB"],
                "t1_resources", {"compress_s": lambda v: f"{v:.0f}", "prefill512_ms": lambda v: f"{v:.1f}", "prefill2048_ms": lambda v: f"{v:.1f}",
                                 "decode_ms_tok": lambda v: f"{v:.1f}", "peak_gb": f2, "eligible_MB": lambda v: f"{v:.0f}", "total_MB": lambda v: f"{v:.0f}"})
    return rows


def cis(C, P):
    res, rows = {}, []
    for a, b in [("P2_wanda_50", "P3_nonuni_50"), ("P2_wanda_75", "P3_nonuni_75"), ("Q2_awq_4", "Q3_mixed_int4budget"),
                 ("Q2_awq_3", "Q3_mixed_int3budget"), ("P1_mag_50", "P2_wanda_50"), ("Q1_rtn_4", "Q2_awq_4"), ("Q1_rtn_3", "Q2_awq_3"),
                 ("P2_wanda_50", "P2_wanda_24")]:
        if a in P and b in P:
            r = paired(P, a, b)
            res[f"{b} - {a}"] = r
            rows.append({"comparison": f"{lab(b)} $-$ {lab(a)}", "wiki": pm(*r["wikitext2"]), "c4": pm(*r["c4"]),
                         "hs_norm_pp": pm(*r["hs_acc_norm"], scale=100), "hs_n": r["hs_n"]})
    wjson(res, "t1_paired_bootstrap")
    write_table(rows, ["comparison", "wiki", "c4", "hs_norm_pp", "hs_n"], "t1_paired_ci",
                header={"wiki": "$\\Delta$ Wiki PPL", "c4": "$\\Delta$ C4 PPL", "hs_norm_pp": "$\\Delta$ HS norm (pp)", "hs_n": "n"})


def tradeoff(C):
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3))
    fam = {"P1": ("Magnitude", 0), "P2": ("Wanda", 1), "P3": ("Nonuniform Wanda", 2)}
    for k, (name, i) in fam.items():
        cs = [c for c in C if c.startswith(k) and "24" not in c]
        xs = [C[c]["storage"]["eligible_sparsity"] for c in cs]
        for j, s in enumerate(("wikitext2", "c4")):
            ax[j].plot(xs, [C[c][s]["ppl"] for c in cs], label=name, **style(i))
    if "P2_wanda_24" in C:
        for j, s in enumerate(("wikitext2", "c4")):
            ax[j].scatter([0.5], [C["P2_wanda_24"][s]["ppl"]], marker="X", color="#6250d6", zorder=5, label="Wanda 2:4" if j == 0 else None)
    for j, s in enumerate(("WikiText-2", "C4 validation")):
        ax[j].axhline(C["fp16"][["wikitext2", "c4"][j]]["ppl"], color="#8a8984", lw=0.8, ls=":")
        ax[j].set_yscale("log")
        ax[j].set_xlabel("eligible-weight sparsity")
        ax[j].set_ylabel(f"{s} perplexity (log)")
    ax[0].legend()
    famq = {"Q1": ("RTN", 3), "Q2": ("AWQ-style", 4), "Q3": ("Mixed precision", 5)}
    for k, (name, i) in famq.items():
        cs = sorted([c for c in C if c.startswith(k)], key=lambda c: C[c]["storage"]["packed_total_bytes"])
        ax[2].plot([C[c]["storage"]["packed_total_bytes"] / 1e9 for c in cs], [C[c]["c4"]["ppl"] for c in cs], label=name, **style(i))
    ax[2].axhline(C["fp16"]["c4"]["ppl"], color="#8a8984", lw=0.8, ls=":")
    ax[2].set_yscale("log")
    ax[2].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax[2].yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if str(int(v))[0] in "1235" else ""))
    ax[2].set_xlabel("packed model bytes incl. metadata (GB)")
    ax[2].set_ylabel("C4 perplexity (log)")
    ax[2].legend()
    fig.tight_layout()
    save(fig, "t1_tradeoff")


def maps(C):
    """sparsity and bit-width maps (layer x projection) + the sensitivities they came from"""
    panels = []
    for c in ("P3_nonuni_50", "P3_nonuni_75"):
        if c in C:
            panels.append((f"{lab(c)}: sparsity", np.array([[C[c]["proj_sparsity"][f"L{l:02d}.{p}"] for p in PROJS] for l in range(28)]), "sp"))
    for c in ("Q3_mixed_int4budget", "Q3_mixed_int3budget"):
        if c in C:
            panels.append((f"{lab(c)}: bits", np.array([[C[c]["bits"][f"L{l:02d}.{p}"] for p in PROJS] for l in range(28)]), "bits"))
    if not panels:
        return
    fig, ax = plt.subplots(1, len(panels), figsize=(1.9 * len(panels), 3.4))
    ax = np.atleast_1d(ax)
    for a, (t, m, kind) in zip(ax, panels):
        im = a.imshow(m, aspect="auto", cmap=SEQ, vmin=0.1 if kind == "sp" else 2, vmax=0.85 if kind == "sp" else 8)
        a.set_title(t, fontsize=7)
        a.set_xticks(range(7))
        a.set_xticklabels([p.split("_")[0] for p in PROJS], rotation=90)
        a.set_ylabel("block")
        a.grid(False)
        fig.colorbar(im, ax=a, fraction=0.05)
    fig.tight_layout()
    save(fig, "t1_alloc_maps")
    # sensitivities
    sens = []
    if exists(f"{D}/wanda_score_stats.json"):
        ws = jd(f"{D}/wanda_score_stats.json")
        sens.append(("OWL LOD (M=5) per block", [ws["per_block"][str(l)]["LOD_M5"] for l in range(28)], None))
    if "P2_wanda_50" in C:
        e = C["P2_wanda_50"]["layer_errors"]
        sens.append(("isolated rel. output error, Wanda 50%", None, np.array([[e[f"L{l:02d}.{p}"]["rel"] for p in PROJS] for l in range(28)])))
    if exists(f"{D}/q3_sensitivity.json"):
        q = jd(f"{D}/q3_sensitivity.json")["per_bits"]
        for b in ("3", "2"):
            if b in q:
                sens.append((f"AWQ INT{b} rel. output error", None, np.array([[q[b]["errors"][f"L{l:02d}.{p}"]["rel"] for p in PROJS] for l in range(28)])))
    if sens:
        fig, ax = plt.subplots(1, len(sens), figsize=(1.9 * len(sens) + 0.4, 3.4))
        ax = np.atleast_1d(ax)
        for a, (t, vec, mat) in zip(ax, sens):
            if vec is not None:
                a.barh(range(28), vec, color="#2a78d6", height=0.8)
                a.invert_yaxis()
                a.set_xlabel("outlier ratio")
            else:
                im = a.imshow(np.log10(mat + 1e-12), aspect="auto", cmap=SEQ)
                a.set_xticks(range(7))
                a.set_xticklabels([p.split("_")[0] for p in PROJS], rotation=90)
                a.grid(False)
                fig.colorbar(im, ax=a, fraction=0.05, label="log10")
            a.set_title(t, fontsize=7)
            a.set_ylabel("block")
        fig.tight_layout()
        save(fig, "t1_sensitivity")


def selection_tables():
    rows = []
    for f, kind in [(f"{D}/selection_p3.json", "P3"), (f"{D}/selection_q3.json", "Q3")]:
        if not exists(f):
            continue
        sel = jd(f)
        for key, v in sel.items():
            for i, c in enumerate(v["candidates"]):
                rows.append({"method": kind, "budget": key, "candidate": (c.get("family", "") + " " + str(c.get("hp", ""))) if kind == "P3" else c["sensitivity"],
                             "dev_ppl": c["dev_ppl"], "calib_err": c.get("calib_mean_rel_err_32seq"), "chosen": "yes" if i == v["chosen"] else "",
                             "time_s": c["time_s"], "hist": str(c.get("bit_histogram", "")), "range": f"{c.get('sparsity_min', 0):.2f}-{c.get('sparsity_max', 0):.2f}" if kind == "P3" else ""})
    if rows:
        write_table(rows, ["method", "budget", "candidate", "dev_ppl", "calib_err", "range", "hist", "chosen", "time_s"], "t1_selection",
                    {"dev_ppl": lambda v: f"{v:.3f}", "calib_err": lambda v: f"{v:.4f}", "time_s": lambda v: f"{v:.0f}"})


def calib_vs_heldout(C):
    """does a lower calibration criterion carry over? candidates (dev) + final conditions (test)"""
    xs, ys, labels = [], [], []
    for c, r in C.items():
        if r.get("mean_rel_layer_error"):
            xs.append(r["mean_rel_layer_error"])
            ys.append(r["c4"]["ppl"])
            labels.append(c)
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.3))
    fams = sorted({l[:2] for l in labels})
    for i, f in enumerate(fams):
        idx = [k for k, l in enumerate(labels) if l.startswith(f)]
        ax[0].scatter([xs[k] for k in idx], [ys[k] for k in idx], color=style(i)["color"], marker=style(i)["marker"], s=14, label=f)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("mean isolated rel. layer-output error (calibration)")
    ax[0].set_ylabel("C4 test perplexity")
    ax[0].legend(ncol=2)
    if exists(f"{D}/selection_p3.json"):
        sel = jd(f"{D}/selection_p3.json")
        for i, (key, v) in enumerate(sel.items()):
            ax[1].scatter([c["calib_mean_rel_err_32seq"] for c in v["candidates"]], [c["dev_ppl"] for c in v["candidates"]], s=14,
                          color=style(i)["color"], marker=style(i)["marker"], label=f"P3 candidates {key}")
        ax[1].set_xlabel("calibration rel. layer error (32 seq)")
        ax[1].set_ylabel("C4 development perplexity (log)")
        ax[1].set_yscale("log")
        ax[1].legend()
    fig.tight_layout()
    save(fig, "t1_calib_vs_heldout")
    r = np.corrcoef(np.log(xs), np.log(ys))[0, 1] if len(xs) > 2 else None
    wjson({"log_calib_err_vs_log_c4_ppl_pearson": r, "points": dict(zip(labels, zip(xs, ys)))}, "t1_calib_vs_heldout")


def rq1(C):
    """magnitude/Wanda mask overlap by projection type and sparsity; activation outlier statistics"""
    rows = []
    for s in (25, 50, 75):
        c = f"P2_wanda_{s}"
        if c not in C or "mask_overlap_with_magnitude" not in C[c]:
            continue
        ov = C[c]["mask_overlap_with_magnitude"]
        e2, e1 = C[c]["layer_errors"], C.get(f"P1_mag_{s}", {}).get("layer_errors", {})
        for p in PROJS:
            ks = [k for k in ov if k.endswith(p)]
            rows.append({"sparsity": s, "proj": p, "overlap": float(np.mean([ov[k] for k in ks])),
                         "err_wanda": float(np.mean([e2[k]["rel"] for k in ks])), "err_mag": float(np.mean([e1[k]["rel"] for k in ks])) if e1 else None})
    ws = jd(f"{D}/wanda_score_stats.json") if exists(f"{D}/wanda_score_stats.json") else None
    if ws:
        for r in rows:
            ks = [k for k in ws["per_projection"] if k.endswith(r["proj"])]
            r["act_max_over_median"] = float(np.median([ws["per_projection"][k]["act_norm_max_over_median"] for k in ks]))
    if rows:
        write_table(rows, ["sparsity", "proj", "overlap", "err_mag", "err_wanda", "act_max_over_median"], "t1_rq1_overlap",
                    {"overlap": lambda v: f"{v:.3f}", "err_mag": lambda v: f"{v:.4f}", "err_wanda": lambda v: f"{v:.4f}", "act_max_over_median": lambda v: f"{v:.1f}"})


def qualitative(C, P):
    """selection rule: the first 4 diagnostic-subset examples (order) on which FP16 is right and at least one of
    {Magnitude 50%, Wanda 50%, RTN INT3, AWQ INT3} flips, plus the first 2 examples where FP16 is wrong and some condition is right"""
    keys = [k for k in ["fp16", "P1_mag_50", "P2_wanda_50", "P3_nonuni_50", "P2_wanda_24", "Q1_rtn_3", "Q2_awq_3", "Q3_mixed_int3budget"] if k in P]
    hs = {k: {e["order"]: e for e in P[k]["hellaswag"]} for k in keys}
    flips, rescues = [], []
    for o in sorted(hs["fp16"])[:512]:
        b = hs["fp16"][o]
        others = [hs[k][o]["pred_norm"] == hs[k][o]["gold"] for k in keys[1:] if o in hs[k]]
        if b["pred_norm"] == b["gold"] and not all(others) and len(flips) < 4:
            flips.append(o)
        if b["pred_norm"] != b["gold"] and any(others) and len(rescues) < 2:
            rescues.append(o)
    out = []
    for o in flips + rescues:
        e = {"order": o, "gold": hs["fp16"][o]["gold"], "configs": {}}
        for k in keys:
            if o in hs[k]:
                x = hs[k][o]
                e["configs"][lab(k)] = {"pred_norm": x["pred_norm"], "ll_per_char": [l / n for l, n in zip(x["ll"], x["char_len"])]}
        out.append(e)
    wjson({"rule": qualitative.__doc__, "cases": out, "continuations": {lab(k): C[k]["continuations"] for k in keys}}, "t1_qualitative")


def main():
    C, P = load()
    if "fp16" not in C:
        print("no task1 results")
        return
    summary(C, P)
    cis(C, P)
    tradeoff(C)
    maps(C)
    selection_tables()
    calib_vs_heldout(C)
    rq1(C)
    qualitative(C, P)
    extra = {}
    for f in ("awq_fold_check.json", "setup.json"):
        if exists(f"{D}/{f}"):
            extra[f] = jd(f"{D}/{f}") if f != "setup.json" else {k: v for k, v in jd(f"{D}/{f}").items() if k in ("enumeration", "eval", "quantizer", "revision")}
    wjson(extra, "t1_checks")
    print("task1 assets written:", sorted(os.path.basename(p) for p in glob.glob(f"{R}/tables/t1_*")))


if __name__ == "__main__":
    main()

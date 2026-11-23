"""Task 2 report assets: python -m analysis.task2"""
import glob
import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

from analysis.common import R, SEQ, boot_ci, exists, jd, jl, pm, save, style, wjson, write_table

D = f"{R}/task2"


# ------------------------------------------------------------------ Part A
def part_a():
    p = f"{D}/partA/bench.json"
    if not exists(p):
        return
    b = jd(p)
    rows = b["rows"]
    impls = ["dense", "tiled", "sdpa_default", "sdpa_efficient", "sdpa_math", "sdpa_flash", "sdpa_cudnn"]
    tab = []
    for r in rows:
        e = r.get("error", {})
        tab.append({"impl": r["impl"], "dtype": r["dtype"], "L": r["L"], "status": r["status"], "ref": "dense" if r.get("reference", "").startswith("dense") else "tiled",
                    "out_err": e.get("out", {}).get("max_abs"), "dq_err": e.get("dq", {}).get("rel_fro"), "dv_err": e.get("dv", {}).get("rel_fro"),
                    "fwd_ms": r.get("fwd", {}).get("ms_median"), "fwdbwd_ms": r.get("fwd_bwd", {}).get("ms_median"),
                    "fwd_mb": r.get("fwd", {}).get("peak_alloc_mb"), "fwdbwd_mb": r.get("fwd_bwd", {}).get("peak_alloc_mb")})
    sci = lambda v: f"{v:.1e}"
    write_table(tab, ["impl", "dtype", "L", "status", "ref", "out_err", "dq_err", "dv_err", "fwd_ms", "fwdbwd_ms", "fwd_mb", "fwdbwd_mb"], "t2a_full",
                {"out_err": sci, "dq_err": sci, "dv_err": sci, "fwd_ms": lambda v: f"{v:.2f}", "fwdbwd_ms": lambda v: f"{v:.2f}",
                 "fwd_mb": lambda v: f"{v:.0f}", "fwdbwd_mb": lambda v: f"{v:.0f}"})
    # backend / unsupported table
    bk = []
    for dt in ("float32", "float16"):
        for im in impls:
            rr = [r for r in rows if r["impl"] == im and r["dtype"] == dt]
            ok = [r["L"] for r in rr if r["status"] == "ok"]
            bad = sorted({f"{r['status']}@{r['L']}" for r in rr if r["status"] != "ok"})
            msg = next((r.get("message", "") for r in rr if r["status"] == "unsupported"), "")
            bk.append({"impl": im, "dtype": dt, "ok_L": f"{min(ok)}-{max(ok)}" if ok else "none", "failures": "; ".join(bad[:3]) or "-", "message": msg[:80]})
    default = sorted({(x["dtype"], x["default_backend"]) for x in b["backends"]})
    write_table(bk, ["impl", "dtype", "ok_L", "failures", "message"], "t2a_backends")
    wjson({"default_dispatch": default, "checks": b.get("checks")}, "t2a_checks")
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for i, im in enumerate(["dense", "tiled", "sdpa_default", "sdpa_math", "sdpa_efficient"]):
        for dt, ls in (("float16", "-"), ("float32", ":")):
            rr = sorted([r for r in rows if r["impl"] == im and r["dtype"] == dt and r["status"] == "ok"], key=lambda r: r["L"])
            if not rr:
                continue
            st = style(i)
            st["linestyle"] = ls
            L = [r["L"] for r in rr]
            ax[0].plot(L, [r["fwd"]["ms_median"] for r in rr], label=im if dt == "float16" else None, **st)
            ax[1].plot(L, [r["fwd_bwd"]["ms_median"] for r in rr], **st)
            ax[2].plot(L, [r["fwd_bwd"]["peak_alloc_mb"] for r in rr], **st)
    for a, t in zip(ax, ["forward latency (ms)", "forward+backward (ms)", "peak allocated, fwd+bwd (MB)"]):
        a.set_xscale("log", base=2)
        a.set_yscale("log")
        a.set_xlabel("sequence length L")
        a.set_ylabel(t)
    h, lb = ax[0].get_legend_handles_labels()
    fig.legend(h, lb + [], loc="upper center", ncol=5, fontsize=6, bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax[1].text(0.02, 0.95, "solid FP16, dotted FP32", transform=ax[1].transAxes, fontsize=6, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "t2a_latency_memory")


# ------------------------------------------------------------------ Part B
MECH = ["dense", "window", "dilated", "linear", "hybrid"]


def part_b():
    runs = [jd(p) for p in sorted(glob.glob(f"{D}/partB/runs/*.json"))]
    if not runs:
        return
    by = defaultdict(list)
    for r in runs:
        by[r["run"]].append(r)
    names = sorted(by, key=lambda n: (MECH.index(by[n][0]["kind"]), by[n][0]["train_regime"], by[n][0]["train_K"]))
    # learning curves
    fig, axs = plt.subplots(1, 5, figsize=(7.2, 1.9), sharey=True)
    for ai, m in enumerate(MECH):
        a = axs[ai]
        for i, n in enumerate([n for n in names if by[n][0]["kind"] == m]):
            rs = by[n]
            u = [c["update"] for c in rs[0]["curve"]]
            k, reg = rs[0]["train_K"], rs[0]["train_regime"]
            acc = np.array([[c["dev"][f"{reg}_K{k}"]["acc"] for c in r["curve"]] for r in rs])
            a.plot(u, acc.mean(0), label=f"K{k} {reg}", **style(i))
            if len(rs) > 1:
                a.fill_between(u, acc.min(0), acc.max(0), color=style(i)["color"], alpha=0.15, lw=0)
        a.set_title(m)
        a.set_xlabel("update")
        a.legend(fontsize=5.5)
    axs[0].set_ylabel("dev accuracy (trained K, regime)")
    fig.tight_layout()
    save(fig, "t2b_curves")
    # main accuracy table (mean +- sd over seeds) on near/far/mixed at the training K
    rows = []
    for n in names:
        rs = by[n]
        k = rs[0]["train_K"]
        row = {"model": n, "kind": rs[0]["kind"], "train": f"K{k} {rs[0]['train_regime']}", "seeds": len(rs), "params": rs[0]["params"],
               "ms_per_update": np.mean([r["s_per_update"] for r in rs]) * 1000, "peak_mb": 1024 * np.mean([r["peak_alloc_gb"] for r in rs])}
        for reg in ("near", "far", "mixed"):
            v = [r["test"][f"{reg}_K{k}"]["acc"] for r in rs]
            row[reg] = f"{100 * np.mean(v):.1f} $\\pm$ {100 * np.std(v):.1f}"
            row[f"{reg}_mean"] = float(np.mean(v))
        if rs[0].get("controls"):
            for ck in ("test_time_window", "test_time_topk"):
                v = [r["controls"][ck][f"mixed_K{k}"]["acc"] for r in rs]
                row[ck] = f"{100 * np.mean(v):.1f}"
        rows.append(row)
    write_table(rows, ["model", "train", "seeds", "near", "far", "mixed", "test_time_window", "test_time_topk", "ms_per_update", "peak_mb", "params"], "t2b_accuracy",
                {"ms_per_update": lambda v: f"{v:.1f}", "peak_mb": lambda v: f"{v:.0f}"},
                {"ms_per_update": "ms/update", "peak_mb": "peak MB", "test_time_window": "dense+W64 mask (test)", "test_time_topk": "dense+top-64 (test)"})
    # distance-by-load heatmaps: mixed-regime test sets, per distance bin x K, every model
    bins = ["[0,32)", "[32,64)", "[64,128)", "[128,256)"]
    sel = names
    fig, axs = plt.subplots(2, (len(sel) + 1) // 2, figsize=(7.2, 3.3))
    axs = np.array(axs).reshape(-1)
    heat = {}
    for a, n in zip(axs, sel):
        rs = by[n]
        m = np.array([[np.mean([r["test"][f"mixed_K{k}"]["bins"][b]["acc"] or np.nan for r in rs]) for b in bins] for k in (4, 8, 16)])
        heat[n] = m.tolist()
        a.imshow(m, vmin=0, vmax=1, cmap=SEQ, aspect="auto")
        for i in range(3):
            for j in range(4):
                a.text(j, i, f"{100 * m[i, j]:.0f}", ha="center", va="center", fontsize=5, color="white" if m[i, j] > 0.6 else "black")
        a.set_title(f"{n}\n(trained K{rs[0]['train_K']})", fontsize=5.5)
        a.set_yticks(range(3))
        a.set_yticklabels(["K4", "K8", "K16"])
        a.set_xticks(range(4))
        a.set_xticklabels(["<32", "32-63", "64-127", "128+"], fontsize=5, rotation=90)
        a.grid(False)
    for a in axs[len(sel):]:
        a.axis("off")
    fig.tight_layout()
    save(fig, "t2b_heatmaps")
    wjson(heat, "t2b_heatmaps")
    # full grid (every model x test K x regime) for the supplementary file
    grid = [{"model": n, "seed": r["seed"], "test": key, **{"acc": v["acc"], "loss": v["loss"]}} for n in names for r in by[n] for key, v in r["test"].items()]
    write_table(grid, ["model", "seed", "test", "acc", "loss"], "t2b_full_grid")
    # resources: theory vs measured
    if exists(f"{D}/partB/sweep.json"):
        sw = jd(f"{D}/partB/sweep.json")
        th = sw["theory_T256"]
        tr = [{"kind": k, "pairs_per_head": sum(v["pairs_per_head_by_type"].values()) / len(v["pairs_per_head_by_type"]),
               "max_positions": max(v["max_positions_per_query"].values()), "state_bytes_layer": v["state_bytes_fp32_per_layer_T256"]} for k, v in th.items()]
        for t in tr:
            for T in (256, 1024, 4096, 8192):
                x = next((r for r in sw["sweep"] if r["kind"] == t["kind"] and r["T"] == T), None)
                t[f"ms_T{T}"] = x.get("ms_median") if x and x["status"] == "ok" else (x["status"] if x else None)
                t[f"mb_T{T}"] = x.get("peak_alloc_mb") if x and x["status"] == "ok" else None
        write_table(tr, ["kind", "pairs_per_head", "max_positions", "state_bytes_layer", "ms_T256", "ms_T1024", "ms_T4096", "ms_T8192", "mb_T8192"],
                    "t2b_resources", {k: (lambda v: v if isinstance(v, str) else f"{v:.2f}") for k in ("ms_T256", "ms_T1024", "ms_T4096", "ms_T8192")} |
                    {"mb_T8192": lambda v: f"{v:.0f}", "pairs_per_head": lambda v: f"{v:.0f}"})
    if exists(f"{D}/partB/data_checks.json"):
        wjson(jd(f"{D}/partB/data_checks.json"), "t2b_data_checks")


# ------------------------------------------------------------------ Part C
METH = ["fp16", "sink_recent", "qaware", "int4_token", "int4_kivi", "hybrid"]
MLAB = {"fp16": "FP16 (full)", "sink_recent": "Sink+recent FP16", "qaware": "Question-aware FP16", "int4_token": "INT4 token-wise K/V",
        "int4_kivi": "INT4 ch-K / tok-V", "hybrid": "Hybrid FP16 + INT2"}


def part_c():
    p = f"{D}/partC/per_prompt.jsonl"
    if not exists(p):
        return
    rows = jl(p)
    by = defaultdict(dict)
    for r in rows:
        by[r["id"]][r["method"]] = r
    ids = sorted(by)
    ref_ok = {i: by[i]["fp16"]["correct"] for i in ids}
    tab = []
    for m in METH:
        rs = [by[i][m] for i in ids]
        cond = [by[i][m]["correct"] for i in ids if ref_ok[i]]
        tab.append({"method": MLAB[m], "acc": 100 * np.mean([r["correct"] for r in rs]), "acc_ref_correct": 100 * np.mean(cond) if cond else None,
                    "nll": np.mean([r["ref_nll"] for r in rs]), "kl_post": np.mean([r["kl_post_prefill"] for r in rs]),
                    "kl_tf": np.mean([r["kl_teacher_forced_mean"] for r in rs]),
                    "evid": 100 * np.mean([r["evidence_retained_mean"] for r in rs]) if "evidence_retained_mean" in rs[0] else None,
                    "frac_fp16": 100 * np.mean([r["fraction_of_fp16"] for r in rs]), "frac_budget": 100 * np.mean([r["fraction_of_budget"] for r in rs]),
                    "K_err": np.mean([r["K_rel_fro"] for r in rs]) if "K_rel_fro" in rs[0] else None,
                    "V_err": np.mean([r["V_rel_fro"] for r in rs]) if "V_rel_fro" in rs[0] else None,
                    "compress_ms": 1000 * np.mean([r["compress_s"] for r in rs]), "suffix_ms": 1000 * np.mean([r["suffix_s"] for r in rs]),
                    "decode_ms": 1000 * np.mean([r["decode_s"] for r in rs]), "peak_gb": np.mean([r["peak_alloc_gb"] for r in rs])})
    f1 = lambda v: f"{v:.1f}"
    write_table(tab, ["method", "acc", "acc_ref_correct", "nll", "kl_post", "kl_tf", "evid", "frac_fp16", "K_err", "V_err"], "t2c_main",
                {"acc": f1, "acc_ref_correct": f1, "nll": lambda v: f"{v:.2f}", "kl_post": lambda v: f"{v:.3f}", "kl_tf": lambda v: f"{v:.3f}",
                 "evid": f1, "frac_fp16": f1, "K_err": lambda v: f"{v:.3f}", "V_err": lambda v: f"{v:.3f}"},
                {"acc": "EM (%)", "acc_ref_correct": "EM | ref ok", "nll": "ref NLL", "kl_post": "KL post-prefill", "kl_tf": "KL TF",
                 "evid": "evidence kept (%)", "frac_fp16": "bytes / FP16 (%)", "K_err": "K rel err", "V_err": "V rel err"})
    pre = {"prefill_ms": 1000 * np.mean([by[i]["fp16"]["prefill_s"] for i in ids]), "scoring_ms": 1000 * np.mean([by[i]["fp16"]["question_scoring_s"] for i in ids]),
           "prefill_peak_gb": np.mean([by[i]["fp16"]["prefill_peak_alloc_gb"] for i in ids])}
    write_table(tab, ["method", "frac_budget", "compress_ms", "suffix_ms", "decode_ms", "peak_gb"], "t2c_systems",
                {"frac_budget": f1, "compress_ms": f1, "suffix_ms": f1, "decode_ms": f1, "peak_gb": lambda v: f"{v:.2f}"})
    # breakdowns
    br = []
    for fac in ("target_tokens", "position", "distractors"):
        for lv in sorted({by[i]["fp16"][fac] for i in ids}, key=str):
            sel = [i for i in ids if by[i]["fp16"][fac] == lv]
            br.append({"factor": fac, "level": lv, "n": len(sel), **{m: 100 * np.mean([by[i][m]["correct"] for i in sel]) for m in METH}})
    write_table(br, ["factor", "level", "n"] + METH, "t2c_breakdown", {m: f1 for m in METH})
    # paired bootstrap over prompts (2,000 resamples) for principal differences
    pairs = [("qaware", "sink_recent"), ("int4_kivi", "int4_token"), ("hybrid", "qaware"), ("hybrid", "int4_kivi"), ("int4_kivi", "qaware"),
             ("sink_recent", "fp16"), ("qaware", "fp16"), ("int4_token", "fp16"), ("int4_kivi", "fp16"), ("hybrid", "fp16")]
    ci = []
    for a, b in pairs:
        x = np.array([by[i][a]["correct"] for i in ids], float)
        y = np.array([by[i][b]["correct"] for i in ids], float)
        d = x - y
        lo, hi = boot_ci(lambda ix: d[ix].mean(), len(d), B=2000)
        nl = np.array([by[i][a]["ref_nll"] - by[i][b]["ref_nll"] for i in ids])
        lo2, hi2 = boot_ci(lambda ix: nl[ix].mean(), len(nl), B=2000)
        ci.append({"comparison": f"{MLAB[a]} $-$ {MLAB[b]}", "d_em_pp": pm(d.mean(), lo, hi, 1, 100), "d_nll": pm(nl.mean(), lo2, hi2, 2),
                   "wins": int(((x == 1) & (y == 0)).sum()), "losses": int(((x == 0) & (y == 1)).sum())})
    write_table(ci, ["comparison", "d_em_pp", "d_nll", "wins", "losses"], "t2c_paired_ci",
                header={"d_em_pp": "$\\Delta$ EM (pp) [95% CI]", "d_nll": "$\\Delta$ ref NLL [95% CI]"})
    lens = {tt: np.mean([by[i]["fp16"]["L_ctx"] for i in ids if by[i]["fp16"]["target_tokens"] == tt]) for tt in (2048, 4096)}
    wjson({"prefill_and_scoring": pre, "mean_L_ctx": lens, "L_ctx_range": [min(by[i]["fp16"]["L_ctx"] for i in ids), max(by[i]["fp16"]["L_ctx"] for i in ids)],
           "n_prompts": len(ids), "fp16_reference_accuracy": float(np.mean(list(ref_ok.values()))),
           "c1": jd(f"{D}/partC/c1_checks.json")["c1"] if exists(f"{D}/partC/c1_checks.json") else None,
           "budget_bytes_mean": {m: float(np.mean([by[i][m]["bytes"] for i in ids])) for m in METH},
           "decode_tail_bytes_mean": {m: float(np.mean([by[i][m]["decode_tail_bytes"] for i in ids])) for m in METH}}, "t2c_extra")
    # accuracy by length x method figure
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.2))
    for j, fac in enumerate(("position", "distractors")):
        lv = sorted({by[i]["fp16"][fac] for i in ids}, key=lambda v: ["start", "middle", "end"].index(v) if isinstance(v, str) else v)
        for k, m in enumerate(METH):
            ax[j].plot(range(len(lv)), [100 * np.mean([by[i][m]["correct"] for i in ids if by[i]["fp16"][fac] == l]) for l in lv], label=MLAB[m], **style(k))
        ax[j].set_xticks(range(len(lv)))
        ax[j].set_xticklabels([str(v) for v in lv])
        ax[j].set_xlabel("evidence position" if fac == "position" else "distractor records")
        ax[j].set_ylabel("exact match (%)")
    ax[1].legend(fontsize=5.5, loc="lower left")
    fig.tight_layout()
    save(fig, "t2c_breakdown")
    if exists(f"{D}/partC/pack_bench.json"):
        pb = jd(f"{D}/partC/pack_bench.json")["rows"]
        write_table([{"layout": r["layout"], "B": r["B"], "L": r["L"], "MB": r["serialized_bytes"] / 1e6, "fp16_MB": r["fp16_bytes"] / 1e6,
                      "match": r["serialized_bytes"] == r["formula_bytes"], "enc_ms": r["encode"]["ms_median"], "dec_ms": r["decode"]["ms_median"],
                      "step_fp16_ms": r["step_fp16"]["ms_median"], "step_unpack_ms": r["step_unpack"]["ms_median"],
                      "peak_fp16_gb": r["step_fp16"]["peak_alloc_gb"], "peak_unpack_gb": r["step_unpack"]["peak_alloc_gb"]} for r in pb],
                    ["layout", "B", "L", "MB", "fp16_MB", "match", "enc_ms", "dec_ms", "step_fp16_ms", "step_unpack_ms", "peak_fp16_gb", "peak_unpack_gb"],
                    "t2c_pack_bench", {k: (lambda v: f"{v:.2f}") for k in ("MB", "fp16_MB", "enc_ms", "dec_ms", "step_fp16_ms", "step_unpack_ms", "peak_fp16_gb", "peak_unpack_gb")})


def main():
    part_a()
    part_b()
    part_c()
    print("task2 assets:", sorted(os.path.basename(p) for p in glob.glob(f"{R}/tables/t2*")))


if __name__ == "__main__":
    main()

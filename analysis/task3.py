"""Task 3 report assets: python -m analysis.task3"""
import csv
import glob
import gzip
import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

from analysis.common import R, boot_ci, exists, jd, jl, pm, save, style, wjson, write_table

D = f"{R}/task3"
DRAFTS = ["original", "off_s6304", "off_s6305", "on_s6304", "on_s6305"]
DLAB = {"original": "Original 0.5B", "off_s6304": "Off-policy s6304", "off_s6305": "Off-policy s6305", "on_s6304": "On-policy s6304",
        "on_s6305": "On-policy s6305", "target": "Target 1.5B"}
PBINS = [(1, 16), (17, 32), (33, 64), (65, 192)]


def predicted_speedup(alpha, gamma, c, v):
    """S_hat = (1 + sum_j alpha^j) / (gamma c + v_gamma)  (same formula as task3_specdec.spec)"""
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even(gamma, c, v):
    rhs = gamma * c + v
    if 1 + gamma <= rhs:
        return None
    if 1 > rhs:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        m = (lo + hi) / 2
        if 1 + sum(m ** j for j in range(1, gamma + 1)) > rhs:
            hi = m
        else:
            lo = m
    return hi


def validation():
    out = {}
    if exists(f"{D}/validation/toy_markov.json"):
        t = jd(f"{D}/validation/toy_markov.json")
        write_table([{"sampler": r["sampler"], "chi2": r["chi2"], "dof": r["dof"], "p": r["p_value"], "rejected": r["rejected_at_0.01"],
                      "max_dev": r["max_abs_dev"], "rounds": r["mean_rounds"]} for r in t["runs"]],
                    ["sampler", "chi2", "dof", "p", "rejected", "max_dev", "rounds"], "t3_toy",
                    {"chi2": lambda v: f"{v:.1f}", "p": lambda v: f"{v:.3g}", "max_dev": lambda v: f"{v:.4f}", "rounds": lambda v: f"{v:.2f}"})
        seqs = list(t["exact_joint"])
        fig, ax = plt.subplots(figsize=(6.8, 1.9))
        x = np.arange(len(seqs))
        ax.bar(x - 0.27, [t["exact_joint"][s] for s in seqs], 0.27, color="#8a8984", label="exact target joint")
        for i, r in enumerate([r for r in t["runs"] if r["sampler"] in ("spec_g2", "WRONG_residual_replaced_by_p_g2")]):
            ax.bar(x + 0.27 * i, [r["empirical_joint"][s] for s in seqs], 0.27, color=style(i)["color"], label=r["sampler"].replace("_", " "))
        ax.set_xticks(x)
        ax.set_xticklabels(seqs, rotation=90, fontsize=5.5)
        ax.set_ylabel("P(x1 x2 x3)")
        ax.legend(fontsize=6)
        save(fig, "t3_toy_joint")
        out["toy"] = {"pass": t["pass"], "min_expected": t["min_expected_count"]}
    if exists(f"{D}/validation/real_checks.json"):
        rc = jd(f"{D}/validation/real_checks.json")
        out["real"] = {k: rc[k] for k in ("tokenizer", "pass", "split_prefill", "cache_consistency", "bonus_path_draft_equals_target")}
        out["real"]["misc"] = rc["misc"]
    wjson(out, "t3_validation")


def distill():
    runs = [r for r in DRAFTS[1:] if exists(f"{D}/distill/{r}.json")]
    if not runs:
        return
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.2))
    rows = []
    for i, r in enumerate(runs):
        u = jl(f"{D}/distill/{r}_updates.jsonl")
        x = [e["cum_scored"] for e in u]
        y = np.array([e["kl_per_token"] for e in u])
        k = 8
        ys = np.convolve(y, np.ones(k) / k, mode="valid") if len(y) > k else y
        ax[0].plot(x[len(x) - len(ys):], ys, label=DLAB[r], **{**style(i), "marker": None})
        s = jd(f"{D}/distill/{r}.json")
        pres = jl(f"{D}/distill/{r}_presentations.jsonl")
        mc = s.get(f"{r}_merge") or (jd(f"{D}/distill/{r}_merge_check.json") if exists(f"{D}/distill/{r}_merge_check.json") else {})
        c = s["cost_s"]
        rows.append({"run": DLAB[r], "updates": s["updates"], "skipped": s["skipped_updates"], "presentations": s["presentations"],
                     "math_tok": s["used"]["math"], "short_tok": s["used"]["short"], "teacher_gen_min": c["teacher_generation_s"] / 60,
                     "student_roll_min": c["student_rollout_s"] / 60, "teacher_score_min": c["teacher_scoring_s"] / 60,
                     "train_min": (c["student_fwd_bwd_s"] + c["optimizer_s"]) / 60, "total_min": s["total_incl_collection_s"] / 60,
                     "merge_s": mc.get("merge_s"), "merge_maxdiff": mc.get("max_abs_logit_diff"), "peak_gb": s["peak_alloc_gb"],
                     "adapter_params": s["params"]["adapter"], "math_len": np.mean([p["scored_tokens"] for p in pres if p["cat"] == "math"]),
                     "short_len": np.mean([p["scored_tokens"] for p in pres if p["cat"] == "short"]),
                     "final_kl": float(np.mean(y[-10:])), "first_kl": float(np.mean(y[:5]))})
    ax[0].set_xlabel("teacher-scored response tokens")
    ax[0].set_ylabel("forward KL per token (8-update mean)")
    ax[0].legend()
    for i, r in enumerate(runs):
        pres = jl(f"{D}/distill/{r}_presentations.jsonl")
        ax[1].hist([p["scored_tokens"] for p in pres if p["cat"] == "math"], bins=24, range=(0, 192), histtype="step", color=style(i)["color"],
                   linestyle=style(i)["linestyle"], label=DLAB[r])
    ax[1].set_xlabel("math response tokens per presentation")
    ax[1].set_ylabel("count")
    fig.tight_layout()
    save(fig, "t3_distill_curves")
    f2 = lambda v: f"{v:.2f}"
    write_table(rows, ["run", "updates", "skipped", "presentations", "math_tok", "short_tok", "math_len", "short_len", "teacher_gen_min", "student_roll_min",
                       "teacher_score_min", "train_min", "total_min", "merge_s", "merge_maxdiff", "peak_gb", "first_kl", "final_kl"], "t3_distill",
                {k: f2 for k in ("teacher_gen_min", "student_roll_min", "teacher_score_min", "train_min", "total_min", "merge_s", "peak_gb", "math_len", "short_len")}
                | {"merge_maxdiff": lambda v: f"{v:.3g}", "first_kl": lambda v: f"{v:.3f}", "final_kl": lambda v: f"{v:.3f}"})


def load_align():
    p = f"{D}/alignment/common_prefix_metrics.csv.gz"
    if not exists(p):
        return None
    with gzip.open(p, "rt") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("fkl", "rkl", "tv", "exp_accept", "target_entropy"):
            r[k] = float(r[k])
        r["agree"] = int(r["agree"])
        r["position"] = int(r["position"])
        r["next_token_target_logp"] = float(r["next_token_target_logp"]) if r["next_token_target_logp"] else None
    return rows


def alignment():
    rows = load_align()
    if rows is None:
        return
    banks = sorted({r["bank"] for r in rows})
    drafts = [d for d in DRAFTS if any(r["draft"] == d for r in rows)]
    idx = defaultdict(list)
    for r in rows:
        idx[(r["bank"], r["draft"])].append(r)
    tab = []
    for b in banks:
        for d in drafts:
            rs = idx[(b, d)]
            if not rs:
                continue
            tab.append({"bank": b, "draft": DLAB[d], "n": len(rs), **{k: float(np.mean([r[k] for r in rs])) for k in ("fkl", "rkl", "tv", "agree", "exp_accept")}})
    f3 = lambda v: f"{v:.3f}"
    write_table(tab, ["bank", "draft", "n", "fkl", "rkl", "tv", "agree", "exp_accept"], "t3_alignment", {k: f3 for k in ("fkl", "rkl", "tv", "agree", "exp_accept")})
    # breakdown by workload and response position (teacher bank + each student's own bank)
    br = []
    for b in ["teacher", "original_draft", "exact_spec_original_gamma4"] + [f"student_{d}" for d in DRAFTS[1:]]:
        for d in drafts:
            for sub in ("math", "familiar", "shifted"):
                for lo, hi in PBINS:
                    rs = [r for r in idx[(b, d)] if r["sub"] == sub and lo <= r["position"] <= hi]
                    if rs:
                        br.append({"bank": b, "draft": d, "sub": sub, "pos": f"{lo}-{hi}", "n": len(rs), "exp_accept": float(np.mean([r["exp_accept"] for r in rs])),
                                   "fkl": float(np.mean([r["fkl"] for r in rs])), "agree": float(np.mean([r["agree"] for r in rs]))})
    write_table(br, ["bank", "draft", "sub", "pos", "n", "exp_accept", "fkl", "agree"], "t3_alignment_breakdown", {k: f3 for k in ("exp_accept", "fkl", "agree")})
    # seed dispersion and paired differences (prompt-level bootstrap) on the teacher bank
    def per_prompt(b, d, k="exp_accept"):
        g = defaultdict(list)
        for r in idx[(b, d)]:
            g[r["prompt_id"]].append(r[k])
        return g
    diffs = []
    for b in ["teacher", "original_draft", "exact_spec_original_gamma4"] + [f"student_{d}" for d in DRAFTS[1:]]:
        if not idx[(b, "original")]:
            continue
        base = per_prompt(b, "original")
        for d in drafts[1:]:
            pp = per_prompt(b, d)
            pids = sorted(set(base) & set(pp))
            if not pids:
                continue
            num = np.array([sum(pp[p]) - sum(base[p]) for p in pids])
            den = np.array([len(pp[p]) for p in pids])
            m = num.sum() / den.sum()
            lo, hi = boot_ci(lambda ix: num[ix].sum() / den[ix].sum(), len(pids))
            diffs.append({"bank": b, "draft": DLAB[d], "d_exp_accept": pm(m, lo, hi, 3), "prompts": len(pids)})
    write_table(diffs, ["bank", "draft", "d_exp_accept", "prompts"], "t3_alignment_paired", header={"d_exp_accept": "$\\Delta$(1-TV) vs original [95% CI]"})
    # distributional consistency: teacher vs exact-speculative bank (both should follow the target law)
    cons = {}
    for b in ("teacher", "exact_spec_original_gamma4", "original_draft"):
        rs = [r for r in idx[(b, "original")] if r["next_token_target_logp"] is not None]
        if not rs:
            continue
        # E[log p(x_t) + H_t] = 0 when x_t ~ p (target law); negative when tokens come from another policy
        g = defaultdict(list)
        for r in rs:
            g[r["prompt_id"]].append(r["next_token_target_logp"] + r["target_entropy"])
        pids = sorted(g)
        num = np.array([sum(g[p]) for p in pids])
        den = np.array([len(g[p]) for p in pids])
        m = num.sum() / den.sum()
        lo, hi = boot_ci(lambda ix: num[ix].sum() / den[ix].sum(), len(pids))
        ea = defaultdict(list)
        for r in idx[(b, "original")]:
            ea[r["prompt_id"]].append(r["exp_accept"])
        n2 = np.array([sum(ea[p]) for p in pids])
        d2 = np.array([len(ea[p]) for p in pids])
        lo2, hi2 = boot_ci(lambda ix: n2[ix].sum() / d2[ix].sum(), len(pids))
        cons[b] = {"logp_plus_entropy": [m, lo, hi], "orig_draft_exp_accept": [n2.sum() / d2.sum(), lo2, hi2], "positions": int(den.sum()),
                   "mean_target_entropy": float(np.mean([r["target_entropy"] for r in rs]))}
    if exists(f"{D}/alignment/disagreements.json"):
        cons["disagreements_top"] = jd(f"{D}/alignment/disagreements.json")[:12]
    wjson(cons, "t3_consistency")
    return idx


def bench(idx):
    runs = {d: jl(f"{D}/bench/{d}_runs.jsonl") for d in DRAFTS if exists(f"{D}/bench/{d}_runs.jsonl")}
    if not runs:
        return
    rows, pred = [], []
    for d, rs in runs.items():
        meta = jd(f"{D}/bench/{d}.json")
        costs = meta["step_costs"]
        for g in (2, 4):
            sel = [r for r in rs if r["suite"] == "primary_eos64" and r["gamma"] == g]
            S = [r["spec"] for r in sel]
            T = [r["target"] for r in sel]
            acc, exm, prop = sum(s["accepted"] for s in S), sum(s["examined"] for s in S), sum(s["proposed"] for s in S)
            ntok = sum(s["n"] for s in S)
            sp = np.array([r["speedup"] for r in sel])
            lo, hi = boot_ci(lambda ix: sp[ix].mean(), len(sp))
            # aggregate throughput ratio: total tokens / total time
            tps_s = np.array([s["n"] / s["total_s"] for s in S])
            tps_t = np.array([t["n"] / t["total_s"] for t in T])
            al = acc / max(1, exm)
            ar = acc / max(1, prop)
            lo_a, hi_a = boot_ci(lambda ix: sum(S[i]["accepted"] for i in ix) / max(1, sum(S[i]["examined"] for i in ix)), len(S))
            tt = {k: sum(s["time"][k] for s in S) for k in ("draft", "verify", "accept", "cache")}
            tot = sum(s["total_s"] for s in S)
            c = float(np.median([x["c"] for x in costs]))
            v = float(np.median([x[f"v_g{g}"] for x in costs]))
            row = {"draft": DLAB[d], "gamma": g, "acc_examined": al, "acc_ci": f"[{lo_a:.3f}, {hi_a:.3f}]", "acc_proposed": ar,
                   "accepted_prefix": acc / max(1, sum(s["rounds"] for s in S)), "target_passes_per_tok": sum(s["target_passes"] for s in S) / ntok,
                   "target_only_passes_per_tok": sum(t["target_passes"] for t in T) / sum(t["n"] for t in T),
                   "draft_passes_per_tok": sum(s["draft_passes"] for s in S) / ntok, "tps_spec": tps_s.mean(), "tps_target": tps_t.mean(),
                   "speedup": sp.mean(), "speedup_ci": f"[{lo:.3f}, {hi:.3f}]", "agg_speedup": (ntok / tot) / (sum(t["n"] for t in T) / sum(t["total_s"] for t in T)),
                   "peak_spec_gb": max(s["peak_alloc_gb"] for s in S), "peak_target_gb": max(t["peak_alloc_gb"] for t in T),
                   "eos_frac": np.mean([s["eos"] for s in S]), "cap_frac": np.mean([s["hit_cap"] for s in S]),
                   **{f"t_{k}": tt[k] / tot for k in tt}, "t_prefill": sum(s["prefill_target_s"] + s["prefill_draft_s"] for s in S) / tot,
                   "t_host": sum(s["host_overhead_s"] for s in S) / tot, "c": c, "v": v, "S_hat": predicted_speedup(al, g, c, v), "break_even": break_even(g, c, v)}
            rows.append(row)
            # workload / length breakdown
            for sub in ("math", "familiar", "shifted"):
                ss = [r for r in sel if r["sub"] == sub]
                if not ss:
                    continue
                ea = None
                if idx is not None:
                    tb = [x["exp_accept"] for x in idx[("teacher", d)] if x["sub"] == sub]
                    ea = float(np.mean(tb)) if tb else None
                pred.append({"draft": DLAB[d], "gamma": g, "sub": sub, "n": len(ss), "emp_accept": sum(r["spec"]["accepted"] for r in ss) / max(1, sum(r["spec"]["examined"] for r in ss)),
                             "bank_exp_accept": ea, "speedup": float(np.mean([r["speedup"] for r in ss])), "mean_tokens": float(np.mean([r["spec"]["n"] for r in ss])),
                             "target_passes_per_tok": sum(r["spec"]["target_passes"] for r in ss) / sum(r["spec"]["n"] for r in ss)})
    f3 = lambda v: f"{v:.3f}"
    write_table(rows, ["draft", "gamma", "acc_examined", "acc_ci", "acc_proposed", "accepted_prefix", "target_passes_per_tok", "draft_passes_per_tok",
                       "tps_target", "tps_spec", "speedup", "speedup_ci", "peak_spec_gb", "eos_frac"], "t3_spec",
                {k: f3 for k in ("acc_examined", "acc_proposed", "accepted_prefix", "target_passes_per_tok", "draft_passes_per_tok", "speedup", "peak_spec_gb", "eos_frac")}
                | {"tps_target": lambda v: f"{v:.1f}", "tps_spec": lambda v: f"{v:.1f}"})
    write_table(rows, ["draft", "gamma", "t_draft", "t_verify", "t_accept", "t_cache", "t_prefill", "t_host", "c", "v", "acc_examined", "S_hat", "speedup", "agg_speedup", "break_even"],
                "t3_cost_model", {k: f3 for k in ("t_draft", "t_verify", "t_accept", "t_cache", "t_prefill", "t_host", "c", "v", "acc_examined", "S_hat", "speedup", "agg_speedup")}
                | {"break_even": lambda v: "none" if v is None else f"{v:.3f}"})
    write_table(pred, ["draft", "gamma", "sub", "n", "bank_exp_accept", "emp_accept", "target_passes_per_tok", "mean_tokens", "speedup"], "t3_workload",
                {k: f3 for k in ("bank_exp_accept", "emp_accept", "target_passes_per_tok", "speedup")} | {"mean_tokens": lambda v: f"{v:.1f}"})
    # fixed-64 diagnostic + length bins
    fx = []
    for d, rs in runs.items():
        for g in (2, 4):
            sel = [r for r in rs if r["suite"] == "fixed64_ignore_eos" and r["gamma"] == g]
            if sel:
                fx.append({"draft": DLAB[d], "gamma": g, "suite": "fixed64 (no EOS)", "len_bin": "all", "n": len(sel), "speedup": float(np.mean([r["speedup"] for r in sel])),
                           "acc_examined": sum(r["spec"]["accepted"] for r in sel) / max(1, sum(r["spec"]["examined"] for r in sel)),
                           "tps_spec": float(np.mean([r["tps_spec"] for r in sel])), "tps_target": float(np.mean([r["tps_target"] for r in sel]))})
            for lo, hi in [(1, 8), (9, 32), (33, 63), (64, 64)]:
                ss = [r for r in rs if r["suite"] == "primary_eos64" and r["gamma"] == g and lo <= r["spec"]["n"] <= hi]
                if ss:
                    fx.append({"draft": DLAB[d], "gamma": g, "suite": "primary (EOS)", "n": len(ss), "len_bin": f"{lo}-{hi}", "speedup": float(np.mean([r["speedup"] for r in ss])),
                               "acc_examined": sum(r["spec"]["accepted"] for r in ss) / max(1, sum(r["spec"]["examined"] for r in ss))})
    write_table(fx, ["draft", "gamma", "suite", "len_bin", "n", "acc_examined", "speedup", "tps_spec", "tps_target"], "t3_fixed64_lengths",
                {k: f3 for k in ("acc_examined", "speedup")} | {"tps_spec": lambda v: f"{v:.1f}", "tps_target": lambda v: f"{v:.1f}"})
    # predicted vs measured figure + per-round decomposition
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3))
    seen = set()
    for i, r in enumerate(rows):
        di = DRAFTS.index(next(k for k, v in DLAB.items() if v == r["draft"]))
        ax[0].scatter(r["S_hat"], r["speedup"], color=style(di)["color"], marker="o" if r["gamma"] == 2 else "s", s=16,
                      label=r["draft"] if r["draft"] not in seen else None, edgecolor="white", linewidth=0.6)
        seen.add(r["draft"])
    ax[0].legend(fontsize=5.5, loc="upper left")
    vals = [x for r in rows for x in (r["S_hat"], r["speedup"])]
    lim = [np.floor(min(vals) * 20) / 20 - 0.05, max(1.05, np.ceil(max(vals) * 20) / 20 + 0.05)]
    ax[0].plot(lim, lim, color="#8a8984", lw=0.8, ls=":")
    ax[0].set_xlim(lim)
    ax[0].set_ylim(lim)
    ax[0].axhline(1, color="#8a8984", lw=0.6)
    ax[0].set_xlabel("model-projected speedup $\\hat S_\\gamma$")
    ax[0].set_ylabel("measured speedup (paired mean)")
    ax[0].set_title("circle $\\gamma$=2, square $\\gamma$=4", fontsize=6.5)
    short = {"Original 0.5B": "orig", "Off-policy s6304": "off-04", "Off-policy s6305": "off-05", "On-policy s6304": "on-04", "On-policy s6305": "on-05"}
    labels = [f"{short.get(r['draft'], r['draft'])} $\\gamma${r['gamma']}" for r in rows]
    bottom = np.zeros(len(rows))
    for j, k in enumerate(("t_draft", "t_verify", "t_accept", "t_cache", "t_prefill", "t_host")):
        v = np.array([r[k] for r in rows])
        ax[1].bar(range(len(rows)), v, bottom=bottom, color=style(j)["color"], label=k[2:], edgecolor="white", linewidth=0.5)
        bottom += v
    ax[1].set_xticks(range(len(rows)))
    ax[1].set_xticklabels(labels, rotation=90, fontsize=5)
    ax[1].set_ylabel("share of speculative wall time")
    ax[1].legend(fontsize=5.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "t3_speedup")
    # expected (bank) vs empirical acceptance
    if pred and any(p["bank_exp_accept"] for p in pred):
        fig, ax = plt.subplots(figsize=(3.0, 2.4))
        for j, sub in enumerate(("math", "familiar", "shifted")):
            ps = [p for p in pred if p["sub"] == sub and p["bank_exp_accept"] is not None]
            ax.scatter([p["bank_exp_accept"] for p in ps], [p["emp_accept"] for p in ps], color=style(j)["color"], marker=style(j)["marker"], s=14, label=sub)
        vals = [x for p in pred if p["bank_exp_accept"] is not None for x in (p["bank_exp_accept"], p["emp_accept"])]
        lim = [np.floor(min(vals) * 20) / 20 - 0.025, min(1.0, np.ceil(max(vals) * 20) / 20 + 0.025)]
        ax.plot(lim, lim, color="#8a8984", lw=0.8, ls=":")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("expected 1-TV on teacher bank")
        ax.set_ylabel("empirical accepted / examined")
        ax.legend()
        save(fig, "t3_expected_vs_empirical")
    # deployment break-even with the measured per-request saving
    dep = []
    for d in DRAFTS[1:]:
        if not exists(f"{D}/distill/{d}.json") or d not in runs:
            continue
        s = jd(f"{D}/distill/{d}.json")
        mc = jd(f"{D}/distill/{d}_merge_check.json") if exists(f"{D}/distill/{d}_merge_check.json") else {"merge_s": 0, "save_s": 0}
        cost = s["total_incl_collection_s"] + mc.get("merge_s", 0)
        for g in (2, 4):
            sel = [r for r in runs[d] if r["suite"] == "primary_eos64" and r["gamma"] == g]
            base = [r for r in runs["original"] if r["suite"] == "primary_eos64" and r["gamma"] == g] if "original" in runs else []
            save_vs_target = np.mean([r["target"]["total_s"] - r["spec"]["total_s"] for r in sel])
            save_vs_orig = (np.mean([r["spec"]["total_s"] for r in base]) - np.mean([r["spec"]["total_s"] for r in sel])) if base else None
            dep.append({"draft": DLAB[d], "gamma": g, "train_cost_s": cost, "saving_vs_target_s": save_vs_target,
                        "requests_to_break_even_vs_target": cost / save_vs_target if save_vs_target > 0 else "never",
                        "saving_vs_original_draft_s": save_vs_orig,
                        "requests_to_break_even_vs_original": (cost / save_vs_orig) if save_vs_orig and save_vs_orig > 0 else "never"})
    if dep:
        write_table(dep, ["draft", "gamma", "train_cost_s", "saving_vs_target_s", "requests_to_break_even_vs_target", "saving_vs_original_draft_s",
                          "requests_to_break_even_vs_original"], "t3_deployment",
                    {"train_cost_s": lambda v: f"{v:.0f}", "saving_vs_target_s": lambda v: f"{v:+.3f}", "saving_vs_original_draft_s": lambda v: f"{v:+.3f}",
                     "requests_to_break_even_vs_target": lambda v: v if isinstance(v, str) else f"{v:.0f}",
                     "requests_to_break_even_vs_original": lambda v: v if isinstance(v, str) else f"{v:.0f}"})
    # matched-prompt continuations (rep 0, every 10th prompt, gamma 4)
    ex = []
    for d, rs in runs.items():
        for r in rs:
            if r["suite"] == "primary_eos64" and r["gamma"] == 4 and "text_spec" in r and r["prompt_id"] in ("GSM8K-0000", "SHORT-familiar-0000", "SHORT-shifted-0000"):
                ex.append({"draft": d, "prompt_id": r["prompt_id"], "spec": r["text_spec"], "target_only": r["text_target"], "accepted": r["spec"]["accepted"],
                           "examined": r["spec"]["examined"], "speedup": r["speedup"]})
    wjson(ex, "t3_examples")
    if exists(f"{D}/bench/unmerged_off_s6304.json"):
        u = jd(f"{D}/bench/unmerged_off_s6304.json")
        wjson({k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in u.items()}, "t3_unmerged")


def quality():
    rows = []
    for m in ["target"] + DRAFTS:
        p = f"{D}/quality/{m}.json"
        if exists(p):
            q = jd(p)
            pc = lambda v: None if v is None else 100 * v
            rows.append({"model": DLAB[m], "math_acc": 100 * q["math"]["acc"], "math_trunc": 100 * q["math"]["truncated"], "math_unextract": 100 * q["math"]["unextractable"],
                         "math_tokens": q["math"]["mean_tokens"], "fam_acc": pc(q["familiar"]["acc"]), "fam_format": pc(q["familiar"]["format_compliant"]),
                         "shift_acc": pc(q["shifted"]["acc"]), "shift_format": pc(q["shifted"]["format_compliant"])})
    if rows:
        f1 = lambda v: f"{v:.1f}"
        write_table(rows, list(rows[0]), "t3_quality", {k: f1 for k in rows[0] if k != "model"})


def main():
    validation()
    distill()
    idx = alignment()
    bench(idx)
    quality()
    print("task3 assets:", sorted(os.path.basename(p) for p in glob.glob(f"{R}/tables/t3*")))


if __name__ == "__main__":
    main()

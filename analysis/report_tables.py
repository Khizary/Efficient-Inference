"""Compact main-text tables for the report, built only from the CSVs that analysis.task1/2/3 write.

python -m analysis.report_tables      (after analysis.task1, analysis.task2, analysis.task3)
Writes results/tables/r_*.tex (full tabular environments).
"""
import csv

from analysis.common import TAB


def rows(name):
    with open(f"{TAB}/{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    return None if v in (None, "") else float(v)


def tex(s):
    return str(s).replace("%", "\\%").replace("_", "\\_")


def write(name, spec, header, body, groups=()):
    """groups: row indices before which a \\midrule is inserted"""
    with open(f"{TAB}/{name}.tex", "w") as f:
        f.write(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n")
        for i, r in enumerate(body):
            if i in groups:
                f.write("\\midrule\n")
            f.write(" & ".join(r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def ppl(v):
    v = num(v)
    if v >= 1e5:
        e = len(str(int(v))) - 1
        return f"${v / 10 ** e:.1f}{{\\times}}10^{{{e}}}$"
    return f"{v:,.0f}" if v >= 1000 else (f"{v:.1f}" if v >= 100 else f"{v:.2f}")


def t1():
    body = []
    for r in rows("t1_summary"):
        sp, b = num(r["sparsity"]), num(r["bits_per_w"])
        budget = "--" if sp is None and b is None else (f"{100 * sp:.0f}\\%" if sp is not None else f"{b:.2f} b")
        d = num(r["d_hs_norm_pp"])
        h2 = num(r["hs2000_acc_norm"])
        body.append([tex(r["cond"]), budget, f"{num(r['total_MB']):,.0f}", ppl(r["wiki_ppl"]), ppl(r["c4_ppl"]),
                     f"{num(r['hs512_acc_norm']):.1f}", "--" if r["cond"] == "FP16" else f"{d:+.1f}", "--" if h2 is None else f"{h2:.1f}"])
    write("r_t1_main", "lrrrrrrr", ["Condition", "Budget", "MB", "Wiki", "C4", "HS-512", "$\\Delta$", "HS-2k"], body, groups=(1, 10))

    lab = {"P3 Nonuniform 50% $-$ P2 Wanda 50%": "P3 $-$ P2, 50\\%", "P3 Nonuniform 75% $-$ P2 Wanda 75%": "P3 $-$ P2, 75\\%",
           "Mixed (INT4 budget) $-$ Q2 AWQ INT4": "Q3 $-$ Q2, INT4 bytes", "Mixed (INT3 budget) $-$ Q2 AWQ INT3": "Q3 $-$ Q2, INT3 bytes",
           "P2 Wanda 50% $-$ P1 Magnitude 50%": "Wanda $-$ magnitude, 50\\%", "Q2 AWQ INT4 $-$ Q1 RTN INT4": "AWQ $-$ RTN, INT4",
           "Q2 AWQ INT3 $-$ Q1 RTN INT3": "AWQ $-$ RTN, INT3", "Wanda 2:4 $-$ P2 Wanda 50%": "2:4 $-$ unstructured, 50\\%"}
    body = []
    for r in rows("t1_paired_ci"):
        def short(s):
            import re
            v = float(s.split(" ", 1)[0])
            if abs(v) < 1000:
                return s
            return re.sub(r"[-+]?\d+\.\d+", lambda m: f"{float(m.group()):+,.0f}".replace("+", "") if m.start() else f"{float(m.group()):+,.0f}", s)
        body.append([lab.get(r["comparison"], tex(r["comparison"])), short(r["wiki"]), short(r["c4"]), r["hs_norm_pp"], r["hs_n"]])
    write("r_t1_ci", "lllll", ["Comparison", "$\\Delta$ Wiki PPL", "$\\Delta$ C4 PPL", "$\\Delta$ HS (pp)", "$n_{\\mathrm{HS}}$"], body)


def t2():
    res = {r["kind"]: r for r in rows("t2b_resources")}
    names = {"dense": "Dense", "window": "Window $W{=}64$", "dilated": "Local/dilated", "linear": "Linear (ELU+1)", "hybrid": "B3 hybrid"}
    body, prev = [], None
    groups = []
    for r in rows("t2b_accuracy"):
        kind = r["model"].split("_")[0]
        if kind != prev:
            groups.append(len(body))
            prev = kind
        k = res[kind]
        tw, tk = num(r["test_time_window"]), num(r["test_time_topk"])
        body.append([names[kind], r["train"], r["near"], r["far"], r["mixed"], "--" if tw is None else f"{tw:.1f}",
                     "--" if tk is None else f"{tk:.1f}", f"{int(float(k['max_positions']))}", f"{int(float(k['state_bytes_layer'])):,}",
                     f"{num(k['ms_T8192']):.1f}"])
    write("r_t2b", "llrrrrrrrr", ["Model", "Train", "Near", "Far", "Mixed", "+W64", "+top64", "Pos.", "State B", "ms@8k"], body,
          groups=tuple(groups[1:]))


def t3():
    al = rows("t3_alignment")
    order = ["Original 0.5B", "Off-policy s6304", "Off-policy s6305", "On-policy s6304", "On-policy s6305"]
    own = {"Original 0.5B": "original_draft", "Off-policy s6304": "student_off_s6304", "Off-policy s6305": "student_off_s6305",
           "On-policy s6304": "student_on_s6304", "On-policy s6305": "student_on_s6305"}
    get = lambda bank, d: next(r for r in al if r["bank"] == bank and r["draft"] == d)
    pr = {(r["bank"], r["draft"]): r["d_exp_accept"] for r in rows("t3_alignment_paired")}
    body = []
    for d in order:
        t = get("teacher", d)
        body.append([d, f"{num(t['fkl']):.3f}", f"{num(t['rkl']):.3f}", f"{num(t['tv']):.3f}", f"{num(t['agree']):.3f}",
                     f"{num(t['exp_accept']):.3f}", pr.get(("teacher", d), "--"), f"{num(get('original_draft', d)['exp_accept']):.3f}",
                     f"{num(get('exact_spec_original_gamma4', d)['exp_accept']):.3f}", f"{num(get(own[d], d)['exp_accept']):.3f}"])
    write("r_t3_align", "lrrrrrlrrr", ["Draft", "fKL", "rKL", "TV", "Agree", "$1{-}$TV", "$\\Delta(1{-}$TV$)$ vs orig.", "Orig.\\ bank",
                                         "Spec bank", "Own bank"], body)

    cm = {(r["draft"], r["gamma"]): r for r in rows("t3_cost_model")}
    body = []
    for r in rows("t3_spec"):
        c = cm[(r["draft"], r["gamma"])]
        body.append([r["draft"] if r["gamma"] == "2" else "", r["gamma"], f"{num(r['acc_examined']):.3f}", f"{num(r['acc_proposed']):.3f}",
                     f"{num(r['accepted_prefix']):.2f}", f"{num(r['target_passes_per_tok']):.3f}", f"{num(c['c']):.3f}", f"{num(c['v']):.3f}",
                     f"{num(c['break_even']):.3f}", f"{num(c['S_hat']):.3f}", f"{num(r['speedup']):.3f} {r['speedup_ci']}", f"{num(c['agg_speedup']):.3f}"])
    write("r_t3_spec", "lrrrrrrrrrlr", ["Draft", "$\\gamma$", "Acc/exam", "Acc/prop", "Prefix", "Tgt/tok", "$c$", "$v_\\gamma$",
                                          "$\\alpha^*$", "$\\hat S_\\gamma$", "$S$ [95\\% CI]", "$S_{\\mathrm{agg}}$"], body,
          groups=(2, 4, 6, 8))


def t2a():
    body = []
    for r in rows("t2a_full"):
        if r["L"] not in ("1024", "8192") or r["status"] != "ok":
            continue
        e = lambda k: "--" if r[k] in ("", None) or float(r[k]) == 0 else f"{float(r[k]):.1e}"
        body.append([tex(r["impl"]), "FP32" if r["dtype"] == "float32" else "FP16", r["L"], e("out_err"), e("dq_err"), e("dv_err"),
                     f"{num(r['fwd_ms']):.1f}", f"{num(r['fwdbwd_ms']):.1f}", f"{num(r['fwd_mb']):,.1f}", f"{num(r['fwdbwd_mb']):,.1f}"])
    write("t2a_excerpt", "llrrrrrrrr", ["Impl.", "dtype", "$L$", "out err", "dQ err", "dV err", "fwd ms", "fwd+bwd ms", "fwd MB",
                                         "fwd+bwd MB"], body)


if __name__ == "__main__":
    t1()
    t2()
    t3()
    t2a()
    print("report tables: r_t1_main r_t1_ci r_t2b r_t3_align r_t3_spec")

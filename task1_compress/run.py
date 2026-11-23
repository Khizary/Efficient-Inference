"""Task 1 driver: every P1/P2/P3, 2:4, Q1/Q2/Q3 condition from one FP16 snapshot, resumable per condition.

python -m task1_compress.run [--smoke]
results/task1/conds/<cond>.json            summary (quality, dev ppl, layer errors, storage, latency, timings)
results/task1/per_example/<cond>.json.gz   per-window NLL sums + per-HellaSwag-example candidate log-likelihoods
results/task1/selection_{p3,q3}.json        dev-set candidate tables (fixed before any test evaluation)
"""
import argparse
import gzip
import json
import os
import time

import torch

from common.data import OUTPUTS, RESULTS, load_model, load_tokenizer, model_rev, revisions
from common.utils import env_info, free_cuda, jdump, jload, log, seed_all
from task1_compress import methods as M
from task1_compress.core import (Evaluator, Snapshot, calib_stats, calib_tensor, eligible, enumeration_checks,
                                 layer_errors, measure_latency, storage)

OUT = RESULTS / "task1"
FULL_HS = {"fp16", "P1_mag_50", "P2_wanda_50", "P3_nonuni_50", "Q1_rtn_4", "Q1_rtn_3", "Q2_awq_4", "Q2_awq_3",
           "Q3_mixed_int4budget", "Q3_mixed_int3budget"}
P3_CANDIDATES = ([("owl", {"M": Mv, "lam": lam}) for Mv in (5, 7) for lam in (0.04, 0.08, 0.12)] +
                 [("err", {"lam": lam}) for lam in (0.05, 0.10, 0.15)])
Q3_CANDIDATES = ["abs", "rel"]


def cond_path(name):
    return OUT / "conds" / f"{name}.json"


class Runner:
    def __init__(self, smoke):
        self.smoke = smoke
        seed_all()
        self.tok = load_tokenizer("base")
        t0 = time.time()
        self.model = load_model("base")
        self.load_s = time.time() - t0
        self.checks = enumeration_checks(self.model)
        self.snap = Snapshot(self.model)
        self.ev = Evaluator(self.tok, smoke)
        self.calib, self.calib_rows = calib_tensor(8 if smoke else None)
        self.err_ids = self.calib
        self.elig = eligible(self.model)
        self.sizes = {n: m.weight.numel() for n, m in self.elig}
        self.shapes = {n: tuple(m.weight.shape) for n, m in self.elig}
        self.lat_reps = 2 if smoke else 5
        st = OUTPUTS / "task1" / "calib_stats.pt"
        if st.exists():
            d = torch.load(st)
            self.stats, self.bi, self.calib_s = d["stats"], d["bi"], d["time_s"]
        else:
            t0 = time.time()
            self.stats, self.bi, ntok = calib_stats(self.model, self.calib)
            self.calib_s = time.time() - t0
            os.makedirs(st.parent, exist_ok=True)
            torch.save({"stats": self.stats, "bi": self.bi, "time_s": self.calib_s, "ntok": ntok}, st)
        self.write_setup()

    def write_setup(self):
        ev = self.ev
        jdump({"model": "Qwen/Qwen2.5-1.5B", "revision": model_rev("base"), "source_revisions": revisions(),
               "env": env_info(self.model), "enumeration": self.checks, "load_s": self.load_s,
               "calibration": {"n_seq": int(self.calib.shape[0]), "seq_len": int(self.calib.shape[1]), "c4_train_rows": self.calib_rows,
                               "stats_time_s": self.calib_s, "block_influence": self.bi},
               "development": {"n_seq": int(ev.dev_ids.shape[0]), "c4_train_rows": ev.dev_rows},
               "eval": {"wikitext2_windows": len(ev.wiki), "wikitext2_scored": sum(w["scored_tokens"] for w in ev.wiki),
                        "c4_windows": len(ev.c4), "c4_scored": sum(w["scored_tokens"] for w in ev.c4),
                        "hellaswag_n": len(ev.hs), "hellaswag_diag_n": ev.n_diag,
                        "hellaswag_format": "lm-eval-harness hellaswag v1.0: context = preprocess(activity_label + ': ' + ctx_a + ' ' + "
                                            "ctx_b.capitalize()), continuation = ' ' + preprocess(ending); acc_norm divides by len(ending) chars",
                        "hellaswag_first_items": [{k: it[k] for k in ("order", "query", "choices", "gold")} for it in ev.hs[:3]]},
               "quantizer": {"group": 128, "scheme": "asymmetric uniform, round-to-nearest, no clipping search",
                             "scale": "(max-min)/(2^b-1) stored FP16", "zero_point": "round(-min/s) clipped to [0,2^b-1], stored uint8",
                             "packing": "row-major bit-packed codes, byte-aligned per matrix; no padding needed (d_in in {1536, 8960} divisible by 128)"},
               "awq_grid": M.GRID if not self.smoke else [0.0, 0.5, 1.0], "p3_candidates": P3_CANDIDATES, "q3_candidates": Q3_CANDIDATES,
               "smoke": self.smoke}, str(OUT / "setup.json"))

    # ------------------------------------------------------------------ one condition
    def run(self, name, build, family, extra=None):
        p = cond_path(name)
        if p.exists():
            log(f"skip {name} (done)")
            return jload(str(p))
        log(f"=== {name}")
        self.snap.restore()
        free_cuda()
        t0 = time.time()
        comp, info = build()
        comp_s = time.time() - t0
        errs = layer_errors(self.model, self.snap, comp, self.err_ids) if comp else {}
        self.snap.load(comp)
        del comp
        free_cuda()
        dev = self.ev.dev_ppl(self.model)
        res, per = self.ev.full(self.model, name in FULL_HS or self.smoke)
        lat = measure_latency(self.model, reps=self.lat_reps)
        cont = self.ev.continuations(self.model)
        out = {"cond": name, "family": family, "compress_s": comp_s, "dev": dev, **res, "latency": lat, "continuations": cont,
               "layer_errors": errs, "mean_rel_layer_error": (sum(e["rel"] for e in errs.values()) / len(errs)) if errs else 0.0,
               **(info or {}), **(extra or {})}
        os.makedirs(OUT / "per_example", exist_ok=True)
        with gzip.open(OUT / "per_example" / f"{name}.json.gz", "wt") as f:
            json.dump(per, f)
        jdump(out, str(p))
        log(f"{name}: wiki {res['wikitext2']['ppl']:.3f} c4 {res['c4']['ppl']:.3f} hs {res['hellaswag']['acc_norm']:.4f} "
            f"(n={res['hellaswag']['n']}) dev {dev['ppl']:.3f} comp {comp_s:.0f}s")
        self.snap.restore()
        return out

    # ------------------------------------------------------------------ pruning
    def pruned(self, kind, counts, extra_fn=None):
        def build():
            comp, nnz = M.prune(self.model, self.snap, self.stats, kind, counts)
            info = {"storage": storage(self.model, n_nonzero={n: int(torch.count_nonzero(w)) for n, w in comp.items()}),
                    "pruned_counts": counts, "proj_sparsity": {n: counts[n] / self.sizes[n] for n in counts}}
            if extra_fn:
                info.update(extra_fn())
            return comp, info
        return build

    def stage_prune(self):
        res = {}
        self.run("fp16", lambda: ({}, {"storage": storage(self.model)}), "baseline")
        for s in (0.25, 0.50, 0.75):
            counts, _, T = M.exact_counts(self.sizes, s)
            tag = int(s * 100)
            res[f"P1_{tag}"] = self.run(f"P1_mag_{tag}", self.pruned("magnitude", counts), "P1",
                                        {"target_sparsity": s, "target_pruned": T})
            ov = lambda counts=counts: {"mask_overlap_with_magnitude": M.mask_overlap(self.model, self.snap, self.stats, counts)}
            res[f"P2_{tag}"] = self.run(f"P2_wanda_{tag}", self.pruned("wanda", counts, ov), "P2",
                                        {"target_sparsity": s, "target_pruned": T})
        sp = OUT / "wanda_score_stats.json"
        if not sp.exists():
            per, block = M.wanda_score_stats(self.model, self.snap, self.stats)
            jdump({"per_projection": per, "per_block": block}, str(sp))

        def build24():
            comp, nnz = M.prune_24(self.model, self.snap, self.stats)
            return comp, {"storage": storage(self.model, n_nonzero={n: int(torch.count_nonzero(w)) for n, w in comp.items()}),
                          "structure": "2:4 along input channels (keep top-2 Wanda scores per 4 contiguous inputs)"}
        self.run("P2_wanda_24", build24, "2:4", {"target_sparsity": 0.5})

    def stage_p3(self):
        sel_path = OUT / "selection_p3.json"
        sel = jload(str(sel_path)) if sel_path.exists() else {}
        block = jload(str(OUT / "wanda_score_stats.json"))["per_block"]
        block = {int(k): v for k, v in block.items()}
        cands = P3_CANDIDATES if not self.smoke else [P3_CANDIDATES[0], P3_CANDIDATES[-1]]
        for S in (0.50, 0.75):
            tag = int(S * 100)
            key = f"S{tag}"
            if key not in sel or "chosen" not in sel[key]:
                p2 = jload(str(cond_path(f"P2_wanda_{tag}")))
                rows = []
                for fam, hp in cands:
                    t0 = time.time()
                    s_u = M.alloc_owl(block, self.sizes, S, hp["M"], hp["lam"]) if fam == "owl" else M.alloc_err(p2["layer_errors"], self.sizes, S, hp["lam"])
                    counts, frac, T = M.exact_counts(self.sizes, S, s_u, M.S_MIN, M.S_MAX)
                    self.snap.restore()
                    comp, _ = M.prune(self.model, self.snap, self.stats, "wanda", counts)
                    errs = layer_errors(self.model, self.snap, comp, self.err_ids[:32])
                    self.snap.load(comp)
                    del comp
                    dev = self.ev.dev_ppl(self.model)
                    self.snap.restore()
                    rows.append({"family": fam, "hp": hp, "dev_ppl": dev["ppl"], "dev_nll": dev["mean_nll"],
                                 "calib_mean_rel_err_32seq": sum(e["rel"] for e in errs.values()) / len(errs),
                                 "sparsity_min": min(frac.values()), "sparsity_max": max(frac.values()),
                                 "pruned": sum(counts.values()), "target_pruned": T, "time_s": time.time() - t0})
                    log(f"P3 S={S} {fam} {hp}: dev ppl {dev['ppl']:.3f}")
                best = min(range(len(rows)), key=lambda i: rows[i]["dev_ppl"])
                sel[key] = {"candidates": rows, "chosen": best, "rule": "lowest C4-development perplexity (32 x 512 tokens)",
                            "p2_uniform_dev_ppl": p2["dev"]["ppl"]}
                jdump(sel, str(sel_path))
            fam, hp = cands[sel[key]["chosen"]]
            p2 = jload(str(cond_path(f"P2_wanda_{tag}")))
            s_u = M.alloc_owl(block, self.sizes, S, hp["M"], hp["lam"]) if fam == "owl" else M.alloc_err(p2["layer_errors"], self.sizes, S, hp["lam"])
            counts, frac, T = M.exact_counts(self.sizes, S, s_u, M.S_MIN, M.S_MAX)
            self.run(f"P3_nonuni_{tag}", self.pruned("wanda", counts), "P3",
                     {"target_sparsity": S, "target_pruned": T, "allocation": {"family": fam, "hp": hp, "unit": "projection" if fam == "err" else "block",
                                                                              "desired": s_u}})

    # ------------------------------------------------------------------ quantization
    def quantized(self, kind, bits_map):
        def build():
            if kind == "rtn":
                comp = M.rtn(self.model, self.snap, bits_map)
                rec, cs = None, 0
            else:
                grid = M.GRID if not self.smoke else [0.0, 0.5, 1.0]
                comp, rec = M.awq(self.model, self.calib, bits_map, grid=grid, n_search=4 if self.smoke else 32, log_fn=log)
                cs = rec["comp_scale_elems"]
            # actual packed bytes for the integer codes (computed from the codes of the un-scaled RTN weights for rtn;
            # for AWQ the packed size is identical since only scales differ)
            st = storage(self.model, bits=bits_map, comp_scale_elems=cs)
            n0 = self.elig[0][0]
            q, s, z = M.quant_codes(self.snap.gpu(n0), bits_map[n0])
            packed = M.pack_codes(q, bits_map[n0])
            st["pack_check"] = {"matrix": n0, "bits": bits_map[n0], "packed_bytes": int(packed.numel()),
                                "formula_bytes": int(-(-q.numel() * bits_map[n0] // 8)),
                                "roundtrip_ok": bool((M.unpack_codes(packed, bits_map[n0], q.numel()) == q.reshape(-1).long()).all())}
            return comp, {"storage": st, "bits": bits_map, "awq": rec}
        return build

    def stage_quant(self):
        names = [n for n, _ in self.elig]
        for b in (8, 4, 3):
            self.run(f"Q1_rtn_{b}", self.quantized("rtn", {n: b for n in names}), "Q1", {"bits_uniform": b})
            out = self.run(f"Q2_awq_{b}", self.quantized("awq", {n: b for n in names}), "Q2", {"bits_uniform": b})
            if b == 4 and not (OUT / "awq_fold_check.json").exists():
                self.snap.restore()
                jdump(M.verify_fold(self.model, self.snap, self.calib, out["awq"]), str(OUT / "awq_fold_check.json"))

    def sensitivity_q3(self):
        """per-projection isolated calibration output error of AWQ uniform quantization at every allowed bit width"""
        p = OUT / "q3_sensitivity.json"
        if p.exists():
            return jload(str(p))
        names = [n for n, _ in self.elig]
        sens, t0 = {}, time.time()
        for b in (2, 3, 4, 8):
            if b in (3, 4, 8) and cond_path(f"Q2_awq_{b}").exists():
                errs = jload(str(cond_path(f"Q2_awq_{b}")))["layer_errors"]
                dev = jload(str(cond_path(f"Q2_awq_{b}")))["dev"]["ppl"]
            else:
                self.snap.restore()
                comp, rec = M.awq(self.model, self.calib, {n: b for n in names}, grid=M.GRID if not self.smoke else [0.0, 0.5, 1.0],
                                  n_search=4 if self.smoke else 32, log_fn=log)
                errs = layer_errors(self.model, self.snap, comp, self.err_ids)
                self.snap.load(comp)
                del comp
                dev = self.ev.dev_ppl(self.model)["ppl"]
                self.snap.restore()
            sens[str(b)] = {"errors": errs, "dev_ppl": dev}
        out = {"per_bits": sens, "time_s": time.time() - t0,
               "note": "uniform-bit AWQ errors measured on original-model calibration inputs (isolated per projection); "
                       "the 2-bit run is a sensitivity probe only (dev perplexity, no test evaluation)"}
        jdump(out, str(p))
        return out

    def stage_q3(self):
        names = [n for n, _ in self.elig]
        sens = self.sensitivity_q3()
        sel_path = OUT / "selection_q3.json"
        sel = jload(str(sel_path)) if sel_path.exists() else {}
        for bud_b in (4, 3):
            key = f"int{bud_b}"
            budget = sum(M.matrix_bytes(self.shapes[n], bud_b) for n in names)
            if key not in sel or "chosen" not in sel[key]:
                rows = []
                for c in Q3_CANDIDATES:
                    cost = {n: {int(b): sens["per_bits"][b]["errors"][n]["err_sq" if c == "abs" else "rel"] for b in sens["per_bits"]} for n in names}
                    bits, used = M.knapsack_bits(names, self.shapes, cost, budget)
                    t0 = time.time()
                    self.snap.restore()
                    comp, rec = M.awq(self.model, self.calib, bits, grid=M.GRID if not self.smoke else [0.0, 0.5, 1.0],
                                      n_search=4 if self.smoke else 32)
                    self.snap.load(comp)
                    del comp
                    dev = self.ev.dev_ppl(self.model)
                    self.snap.restore()
                    hist = {b: sum(1 for n in names if bits[n] == b) for b in (2, 3, 4, 8)}
                    rows.append({"sensitivity": c, "dev_ppl": dev["ppl"], "dev_nll": dev["mean_nll"], "eligible_bytes": used,
                                 "budget_bytes": budget, "bit_histogram": hist, "bits": bits, "time_s": time.time() - t0})
                    log(f"Q3 {key} {c}: dev ppl {dev['ppl']:.3f} hist {hist} used {used}/{budget}")
                best = min(range(len(rows)), key=lambda i: rows[i]["dev_ppl"])
                sel[key] = {"candidates": rows, "chosen": best, "rule": "lowest C4-development perplexity (32 x 512 tokens)",
                            "budget": f"eligible packed bytes (codes + group metadata) of Q2 uniform INT{bud_b}; AWQ o_proj "
                                      "compensation scales and uncompressed parameters are identical across allocations"}
                jdump(sel, str(sel_path))
            row = sel[key]["candidates"][sel[key]["chosen"]]
            self.run(f"Q3_mixed_int{bud_b}budget", self.quantized("awq", row["bits"]), "Q3",
                     {"budget_bits": bud_b, "sensitivity": row["sensitivity"], "budget_bytes": budget})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", default="all", choices=["all", "prune", "p3", "quant", "q3"])
    a = ap.parse_args()
    r = Runner(a.smoke)
    if a.stage in ("all", "prune"):
        r.stage_prune()
    if a.stage in ("all", "p3"):
        r.stage_p3()
    if a.stage in ("all", "quant"):
        r.stage_quant()
    if a.stage in ("all", "q3"):
        r.stage_q3()
    log("task1 done")


if __name__ == "__main__":
    main()

"""Task 3 Steps 2, 6, 7: speculative decoding benchmark and standalone draft quality.

python -m task3_specdec.bench spec --draft original|off_s6304|... [--smoke]
python -m task3_specdec.bench unmerged --run off_s6304 [--smoke]     # wrapper-overhead timing (not the primary comparison)
python -m task3_specdec.bench quality --model target|original|off_s6304|... [--smoke]

spec: 120 held-out prompts x gamma {2,4} x 2 paired repetitions, 64-new-token cap, EOS-aware. Every speculative run has an
adjacent target-only run with the same seed; their order alternates (counterbalanced). Plus a 24-prompt fixed-64-token
throughput diagnostic that ignores EOS for timing only, and isolated draft/target step and verification costs.
quality: temperature-1 sampling (2 repetitions), 512-token cap for mathematics and 32 for extraction.
"""
import argparse
import re
import time

import torch

from common.data import RESULTS, load_model, load_tokenizer, t3_test_prompts
from common.utils import env_info, free_cuda, gpu_mem, jdump, jsonl_write, log, reset_peak
from task3_specdec.distill import batch_generate, chat_ids, load_draft
from task3_specdec.spec import speculative, step_costs, target_only

OUT = RESULTS / "task3" / "bench"
QOUT = RESULTS / "task3" / "quality"


def one(kind, target, draft, ids, gamma, max_new, seed, ignore_eos):
    reset_peak()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if kind == "target":
        r = target_only(target, ids, max_new, gen, ignore_eos)
    else:
        r = speculative(target, draft, ids, gamma, max_new, gen, ignore_eos)
        r["acc_per_round"] = [x["accepted"] for x in r.pop("round_log")]
    r["peak_alloc_gb"] = gpu_mem()["peak_alloc_gb"]
    return r


def paired(target, draft, tok, prompts, gammas, reps, max_new, ignore_eos, label, keep_text=False):
    rows = []
    for rep in range(reps):
        for gamma in gammas:
            for j, p in enumerate(prompts):
                ids = chat_ids(tok, p["prompt"])
                seed = 6304 + 1000 * j + 10 * rep + gamma
                order = ["target", "spec"] if (j + rep + gamma // 2) % 2 == 0 else ["spec", "target"]
                res = {}
                for kind in order:
                    res[kind] = one(kind, target, draft, ids, gamma, max_new, seed, ignore_eos)
                t, s = res["target"], res["spec"]
                row = {"suite": label, "prompt_id": p["id"], "domain": p["domain"], "sub": p["sub"], "rep": rep, "gamma": gamma, "order": order,
                       "prompt_len": len(ids), "target": {k: v for k, v in t.items() if k != "tokens"},
                       "spec": {k: v for k, v in s.items() if k != "tokens"},
                       "tps_target": t["n"] / t["total_s"], "tps_spec": s["n"] / s["total_s"],
                       "speedup": (s["n"] / s["total_s"]) / (t["n"] / t["total_s"])}
                if keep_text or (rep == 0 and j % 10 == 0):
                    row["text_target"] = tok.decode(t["tokens"])
                    row["text_spec"] = tok.decode(s["tokens"])
                rows.append(row)
            log(f"{label} rep {rep} gamma {gamma}: mean speedup {sum(r['speedup'] for r in rows if r['rep'] == rep and r['gamma'] == gamma) / len(prompts):.3f}, "
                f"acc/exam {sum(r['spec']['accepted'] for r in rows if r['rep'] == rep and r['gamma'] == gamma) / max(1, sum(r['spec']['examined'] for r in rows if r['rep'] == rep and r['gamma'] == gamma)):.3f}")
    return rows


def spec(draft_name, smoke):
    path = OUT / f"{draft_name}.json"
    if path.exists():
        log(f"skip bench {draft_name}")
        return
    t0 = time.time()
    tok = load_tokenizer("target")
    target = load_model("target")
    draft = load_draft(draft_name)
    load_s = time.time() - t0
    prompts = t3_test_prompts()
    if smoke:
        prompts = prompts[:3] + prompts[60:63]
    t0 = time.time()
    for p in prompts[:2]:
        ids = chat_ids(tok, p["prompt"])
        one("spec", target, draft, ids, 4, 32, 1, False)
        one("target", target, draft, ids, 4, 32, 1, False)
    warm_s = time.time() - t0
    rows = paired(target, draft, tok, prompts, (2, 4), 1 if smoke else 2, 64, False, "primary_eos64")
    math24 = [p for p in prompts if p["domain"] == "math"][: (2 if smoke else 24)]
    rows += paired(target, draft, tok, math24, (2, 4), 1 if smoke else 2, 64, True, "fixed64_ignore_eos")
    costs = step_costs(target, draft, reps=3 if smoke else 10)
    jsonl_write(rows, str(OUT / f"{draft_name}_runs.jsonl"))
    jdump({"draft": draft_name, "n_prompts": len(prompts), "gammas": [2, 4], "reps": 1 if smoke else 2, "max_new": 64, "load_s": load_s,
           "warm_setup_s": warm_s, "step_costs": costs, "env": env_info(target), "smoke": smoke,
           "notes": "batch 1, temperature 1, top-p 1; CUDA-synchronised per-round timers (draft / verify / accept+residual / cache); "
                    "speedup = spec tokens/s over the adjacent target-only tokens/s on the same prompt and seed"}, str(path))


def unmerged(run, smoke):
    path = OUT / f"unmerged_{run}.json"
    if path.exists():
        return
    tok = load_tokenizer("target")
    target = load_model("target")
    prompts = [p for p in t3_test_prompts() if p["domain"] == "math"][: (2 if smoke else 24)]
    out = {}
    for name in (run, f"unmerged:{run}"):
        draft = load_draft(name)
        rows = paired(target, draft, tok, prompts, (4,), 1, 64, True, f"wrapper_{name}")
        costs = step_costs(target, draft, prompt_lens=(256,), reps=3 if smoke else 10)
        out[name] = {"mean_speedup": sum(r["speedup"] for r in rows) / len(rows),
                     "mean_draft_s_per_round": sum(r["spec"]["time"]["draft"] for r in rows) / max(1, sum(r["spec"]["rounds"] for r in rows)),
                     "draft_step_ms": costs[0]["draft_step"]["ms_median"], "c": costs[0]["c"], "rows": rows}
        del draft
        free_cuda()
    jdump(out, str(path))


def math_correct(text, gold):
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    cand = m[-1] if m else None
    nums = re.findall(r"-?\d[\d,]*\.?\d*", cand if cand else text)
    if not nums:
        return None
    v = nums[-1].replace(",", "").rstrip(".")
    try:
        return abs(float(v) - float(gold)) < 1e-6
    except ValueError:
        return None


def norm(s):
    return s.strip().strip(".").strip().lower()


def quality(name, smoke):
    path = QOUT / f"{name}.json"
    if path.exists():
        return
    tok = load_tokenizer("target")
    model = load_model("target") if name == "target" else load_draft(name)
    prompts = t3_test_prompts()
    if smoke:
        prompts = prompts[:4] + prompts[60:64]
    rows = []
    t0 = time.time()
    for rep in range(1 if smoke else 2):
        for dom, cap, bs in [("math", 512, 20), ("short", 32, 60)]:
            ps = [p for p in prompts if p["domain"] == dom]
            for b in range(0, len(ps), bs):
                chunk = ps[b:b + bs]
                outs = batch_generate(model, tok, [p["prompt"] for p in chunk], cap, 99991 * (rep + 1) + 31 * b + (0 if dom == "math" else 7))
                for p, (resp, term) in zip(chunk, outs):
                    text = tok.decode(resp, skip_special_tokens=True)
                    r = {"prompt_id": p["id"], "domain": dom, "sub": p["sub"], "rep": rep, "n_tokens": len(resp), "termination": term,
                         "truncated": term == "cap", "text": text, "gold": p["answer"]}
                    if dom == "math":
                        c = math_correct(text, p["answer"])
                        r.update(correct=bool(c), unextractable=c is None)
                    else:
                        r.update(correct=bool(re.search(r"\b" + re.escape(p["answer"].lower()) + r"\b", text.lower())),
                                 format_compliant=norm(text) == norm(p["answer"]))
                    rows.append(r)
    jsonl_write(rows, str(QOUT / f"{name}_outputs.jsonl"))

    def agg(sel):
        return {"n": len(sel), "acc": sum(r["correct"] for r in sel) / max(1, len(sel)),
                "truncated": sum(r["truncated"] for r in sel) / max(1, len(sel)),
                "unextractable": sum(r.get("unextractable", False) for r in sel) / max(1, len(sel)),
                "format_compliant": (sum(r.get("format_compliant", False) for r in sel) / max(1, len(sel))) if sel and sel[0]["domain"] == "short" else None,
                "mean_tokens": sum(r["n_tokens"] for r in sel) / max(1, len(sel))}
    jdump({"model": name, "math": agg([r for r in rows if r["domain"] == "math"]), "familiar": agg([r for r in rows if r["sub"] == "familiar"]),
           "shifted": agg([r for r in rows if r["sub"] == "shifted"]), "time_s": time.time() - t0,
           "settings": "temperature 1, top-p 1, caps 512 (math) / 32 (short), 2 repetitions; math: last \\boxed{} or last number vs gold; "
                       "short: whole-word answer match (accuracy) and exact normalised match (format compliance)"}, str(path))
    log(f"quality {name}: math {sum(r['correct'] for r in rows if r['domain'] == 'math') / max(1, sum(r['domain'] == 'math' for r in rows)):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["spec", "unmerged", "quality"])
    ap.add_argument("--draft")
    ap.add_argument("--run")
    ap.add_argument("--model")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "spec":
        spec(a.draft, a.smoke)
    elif a.cmd == "unmerged":
        unmerged(a.run, a.smoke)
    else:
        quality(a.model, a.smoke)


if __name__ == "__main__":
    main()

"""Task 3 Steps 3-4 (+ merging for Step 6): LoRA distillation of Qwen2.5-0.5B-Instruct towards Qwen2.5-1.5B-Instruct.

python -m task3_specdec.distill train --method off|on --seed 6304|6305 [--smoke]
python -m task3_specdec.distill merge --run off_s6304 [--smoke]

Objective: forward token KL  sum_h KL(p_T(.|h) || q_phi(.|h)) over the full 151,936-token vocabulary at every supervised
response prefix h, divided by the number of supervised tokens in each optimizer update (exactly 256, last update shorter).
A response that crosses an update boundary is split: its remaining positions are re-scored by the student after the
update (the teacher distribution is computed once per presentation).
Prompt schedule: seeded permutations of the 500 GSM8K-train and 300 short-form training prompts, cycled; at every
presentation the category with the smaller consumed fraction of its quota (30,000 math / 10,000 short) is chosen.
off: the frozen teacher-response collection is generated first, in the same per-category prompt order, until each
     category's collection covers its quota; presentations consume it in order.
on:  each presentation's response is sampled from the current student (generation is not differentiated through).
"""
import argparse
import os
import random
import time

import torch

from common.data import EOS_IDS, OUTPUTS, RESULTS, gsm8k, load_model, load_tokenizer, short_form, t3_test_prompts
from common.lora import attach_factors, factors, inject_lora, lora_params, merge_factors
from common.utils import JsonlLog, env_info, free_cuda, gpu_mem, jdump, jsonl_write, log, reset_peak

OUT = RESULTS / "task3" / "distill"
ADAPT = OUTPUTS / "task3" / "adapters"
MERGED = OUTPUTS / "task3" / "merged"
CAPS = {"math": 192, "short": 32}
QUOTA = {"math": 30000, "short": 10000}
TOK_PER_UPDATE = 256
LR, WD, R, ALPHA = 3e-4, 0.01, 8, 16


def chat_ids(tok, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)


def pool():
    test_q = {p["prompt"] for p in t3_test_prompts()}
    math = [{"id": f"GSM8K-train-{r['order']:04d}", "prompt": r["question"], "cat": "math"} for r in gsm8k("train")]
    short = [{"id": x["id"], "prompt": x["input"], "cat": "short", "family": x["family"]} for x in short_form("train")]
    assert not any(x["prompt"] in test_q for x in math + short), "training prompt overlaps the held-out set"
    return {"math": math, "short": short}


class Schedule:
    def __init__(self, seed):
        rng = random.Random(f"PA4-distill-schedule:{seed}")
        p = pool()
        self.order = {c: rng.sample(v, len(v)) for c, v in p.items()}
        self.ptr = {"math": 0, "short": 0}

    def next(self, cat):
        it = self.order[cat][self.ptr[cat] % len(self.order[cat])]
        self.ptr[cat] += 1
        return it


def pick(used, quota):
    left = [c for c in ("math", "short") if used[c] < quota[c]]
    return min(left, key=lambda c: (used[c] / quota[c], c != "math"))


def cut_eos(seq):
    for i, t in enumerate(seq):
        if t in EOS_IDS:
            return seq[:i + 1], "eos"
    return seq, "cap"


@torch.no_grad()
def batch_generate(model, tok, prompts, cap, seed):
    enc = [chat_ids(tok, p) for p in prompts]
    L = max(len(e) for e in enc)
    ids = torch.full((len(enc), L), EOS_IDS[1], dtype=torch.long)
    am = torch.zeros((len(enc), L), dtype=torch.long)
    for i, e in enumerate(enc):
        ids[i, L - len(e):] = torch.tensor(e)
        am[i, L - len(e):] = 1
    torch.manual_seed(seed)
    g = model.generate(input_ids=ids.cuda(), attention_mask=am.cuda(), max_new_tokens=cap, do_sample=True, temperature=1.0, top_p=1.0,
                       top_k=0, repetition_penalty=1.0, eos_token_id=list(EOS_IDS), pad_token_id=EOS_IDS[1])
    return [cut_eos(row[L:].tolist()) for row in g]


def teacher_collection(teacher, tok, seed, quota, bs=32):
    """frozen off-policy collection, generated in each category's schedule order until it covers the quota"""
    sch = Schedule(seed)
    coll = {"math": [], "short": []}
    t0 = time.time()
    for cat in ("math", "short"):
        tot, b = 0, 0
        while tot < quota[cat]:
            items = [sch.next(cat) for _ in range(bs)]
            rs = 1_000_003 * seed + 7919 * b + (0 if cat == "math" else 500_000)
            outs = batch_generate(teacher, tok, [x["prompt"] for x in items], CAPS[cat], rs)
            for it, (resp, term) in zip(items, outs):
                coll[cat].append({"source_id": it["id"], "cat": cat, "prompt": it["prompt"], "response_ids": resp, "termination": term,
                                  "rollout_seed": rs, "length": len(resp)})
                tot += len(resp)
            b += 1
        log(f"teacher collection {cat}: {len(coll[cat])} responses, {tot} tokens")
    return coll, time.time() - t0


def train(method, seed, smoke):
    tag = f"{method}_s{seed}"
    if (OUT / f"{tag}.json").exists():
        log(f"skip {tag}")
        return
    quota = {"math": 300, "short": 100} if smoke else dict(QUOTA)
    torch.manual_seed(seed)
    tok = load_tokenizer("draft")
    teacher = load_model("target")
    student = load_model("draft")
    n_student = sum(p.numel() for p in student.parameters())
    n_teacher = sum(p.numel() for p in teacher.parameters())
    names = inject_lora(student, R, ALPHA, seed)
    params = lora_params(student)
    n_adapter = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 10)
    cost = {"teacher_generation_s": 0.0, "student_rollout_s": 0.0, "teacher_scoring_s": 0.0, "student_fwd_bwd_s": 0.0, "optimizer_s": 0.0}
    coll = None
    if method == "off":
        coll, cost["teacher_generation_s"] = teacher_collection(teacher, tok, seed, quota)
        jsonl_write([e for c in ("math", "short") for e in coll[c]], str(OUTPUTS / "task3" / "collections" / f"{tag}.jsonl"))
        cptr = {"math": 0, "short": 0}
    sch = Schedule(seed)
    os.makedirs(OUT, exist_ok=True)
    ulog = JsonlLog(str(OUT / f"{tag}_updates.jsonl"))
    plog = JsonlLog(str(OUT / f"{tag}_presentations.jsonl"))
    used = {"math": 0, "short": 0}
    upd = {"tokens": 0, "kl": 0.0, "math": 0, "short": 0}
    n_updates, skipped, n_pres = 0, 0, 0
    reset_peak()
    t_start = time.time()

    def do_update():
        nonlocal n_updates, skipped
        t0 = time.time()
        scaler.unscale_(opt)
        # backward used kl / 256, so this makes the gradient (sum of token KLs) / (supervised tokens in this update)
        for p in params:
            if p.grad is not None:
                p.grad.mul_(TOK_PER_UPDATE / upd["tokens"])
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        s0 = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        sk = scaler.get_scale() < s0
        skipped += sk
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        cost["optimizer_s"] += time.time() - t0
        n_updates += 1
        ulog.write({"update": n_updates, "tokens": upd["tokens"], "math_tokens": upd["math"], "short_tokens": upd["short"],
                    "kl_per_token": upd["kl"] / upd["tokens"], "grad_norm": gn, "skipped": bool(sk), "scale": scaler.get_scale(), "lr": LR,
                    "cum_scored": used["math"] + used["short"], "cum_math": used["math"], "cum_short": used["short"],
                    "elapsed_s": time.time() - t_start})
        if n_updates % 20 == 0:
            log(f"{tag} update {n_updates}: KL/token {upd['kl'] / upd['tokens']:.4f} gn {gn:.3f} scored {used['math'] + used['short']}")
        upd.update(tokens=0, kl=0.0, math=0, short=0)

    while used["math"] < quota["math"] or used["short"] < quota["short"]:
        cat = pick(used, quota)
        if method == "off":
            lst = coll[cat]
            e = lst[cptr[cat] % len(lst)]
            cptr[cat] += 1
            item = {"id": e["source_id"], "prompt": e["prompt"]}
            resp, term, rseed = list(e["response_ids"]), e["termination"], e["rollout_seed"]
            cycled = cptr[cat] > len(lst)
        else:
            item = sch.next(cat)
            rseed = 1_000_003 * seed + n_pres
            student.eval()
            t0 = time.time()
            (resp, term), = batch_generate(student, tok, [item["prompt"]], CAPS[cat], rseed)
            torch.cuda.synchronize()
            cost["student_rollout_s"] += time.time() - t0
            student.train()
            cycled = False
        left = quota[cat] - used[cat]
        trunc = len(resp) > left
        resp = resp[:left]
        n = len(resp)
        if n == 0:
            continue
        used[cat] += n
        p_ids = chat_ids(tok, item["prompt"])
        full = torch.tensor([p_ids + resp], device="cuda")
        t0 = time.time()
        with torch.no_grad():
            t_logp = torch.log_softmax(teacher(input_ids=full[:, :-1], logits_to_keep=n).logits[0].float(), -1)
        torch.cuda.synchronize()
        cost["teacher_scoring_s"] += time.time() - t0
        plog.write({"i": n_pres, "source_id": item["id"], "cat": cat, "rollout_seed": rseed, "response_ids": resp, "termination": term,
                    "scored_tokens": n, "quota_truncated": trunc, "collection_cycled": cycled, "producing_update": n_updates,
                    "producer": "teacher(frozen collection)" if method == "off" else f"student after {n_updates} updates"})
        n_pres += 1
        s = 0
        while s < n:
            k = min(n - s, TOK_PER_UPDATE - upd["tokens"])
            t0 = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                lg = student(input_ids=full[:, :len(p_ids) + s + k - 1], logits_to_keep=k).logits[0]
            logq = torch.log_softmax(lg.float(), -1)
            pt = t_logp[s:s + k]
            kl = (pt.exp() * (pt - logq)).sum()
            scaler.scale(kl / TOK_PER_UPDATE).backward()
            torch.cuda.synchronize()
            cost["student_fwd_bwd_s"] += time.time() - t0
            upd["tokens"] += k
            upd[cat] += k
            upd["kl"] += float(kl)
            s += k
            if upd["tokens"] == TOK_PER_UPDATE:
                do_update()
        del t_logp
    if upd["tokens"] > 0:
        do_update()
    wall = time.time() - t_start
    os.makedirs(ADAPT, exist_ok=True)
    fac = factors(student)
    torch.save({"factors": fac, "r": R, "alpha": ALPHA, "targets": names}, ADAPT / f"{tag}.pt")
    jdump({"method": method, "seed": seed, "quota": quota, "used": used, "updates": n_updates, "skipped_updates": skipped,
           "presentations": n_pres, "params": {"student": n_student, "teacher": n_teacher, "adapter": n_adapter, "lora_targets": len(names)},
           "cost_s": cost, "train_wall_s": wall, "total_incl_collection_s": wall + cost["teacher_generation_s"], **gpu_mem(),
           "settings": {"lr": LR, "weight_decay": WD, "r": R, "alpha": ALPHA, "dropout": 0.0, "tokens_per_update": TOK_PER_UPDATE,
                        "caps": CAPS, "temperature": 1.0, "top_p": 1.0, "precision": "FP16 frozen backbones, FP32 adapters + AdamW states, "
                        "FP16 autocast, dynamic GradScaler (init 2^10) on KL/256, unscale -> x256/tokens -> clip 1.0"},
           "collection": ({c: {"responses": len(coll[c]), "tokens": sum(e["length"] for e in coll[c]),
                               "eos_fraction": sum(e["termination"] == "eos" for e in coll[c]) / len(coll[c])} for c in coll} if coll else None),
           "env": env_info(student), "smoke": smoke}, str(OUT / f"{tag}.json"))
    log(f"{tag} done: {n_updates} updates, {n_pres} presentations, {wall / 60:.1f} min")


@torch.no_grad()
def merge(run, smoke):
    dst = MERGED / run
    if (dst / "merge_check.json").exists():
        log(f"skip merge {run}")
        return
    ck = torch.load(ADAPT / f"{run}.pt")
    tok = load_tokenizer("draft")
    t0 = time.time()
    merged = load_model("draft")
    load_s = time.time() - t0
    t0 = time.time()
    n = merge_factors(merged, ck["factors"], ck["alpha"] / ck["r"])
    torch.cuda.synchronize()
    merge_s = time.time() - t0
    unmerged = attach_factors(load_model("draft"), ck["factors"], ck["r"], ck["alpha"])
    prompts = [p["prompt"] for p in t3_test_prompts()][::15]
    diffs, kls, agree, ntok = [], [], [], 0
    for p in prompts:
        ids = torch.tensor([chat_ids(tok, p) + tok("The answer is 42 because", add_special_tokens=False)["input_ids"]], device="cuda")
        a = merged(input_ids=ids).logits[0].float()
        b = unmerged(input_ids=ids).logits[0].float()
        diffs.append(float((a - b).abs().max()))
        la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
        kls.append(float((lb.exp() * (lb - la)).sum(-1).mean()))
        agree.append(float((a.argmax(-1) == b.argmax(-1)).float().mean()))
        ntok += ids.shape[1]
    os.makedirs(dst, exist_ok=True)
    t0 = time.time()
    from transformers import GenerationConfig
    merged.generation_config = GenerationConfig(bos_token_id=151643, eos_token_id=list(EOS_IDS), pad_token_id=151643)
    merged.save_pretrained(dst, safe_serialization=True)
    tok.save_pretrained(dst)
    save_s = time.time() - t0
    res = {"run": run, "merged_modules": n, "load_s": load_s, "merge_s": merge_s, "save_s": save_s, "n_prompts": len(prompts), "n_tokens": ntok,
           "max_abs_logit_diff": max(diffs), "mean_kl_unmerged_to_merged": sum(kls) / len(kls), "top1_agreement": sum(agree) / len(agree)}
    jdump(res, str(dst / "merge_check.json"))
    jdump(res, str(OUT / f"{run}_merge_check.json"))
    log(f"merged {run}: max |dlogit| {max(diffs):.4f}, top1 agree {res['top1_agreement']:.4f}")


def load_draft(name):
    """'original' or a merged run name (off_s6304, ...); 'unmerged:<run>' attaches the adapter without merging"""
    if name == "original":
        return load_model("draft")
    if name.startswith("unmerged:"):
        ck = torch.load(ADAPT / f"{name.split(':', 1)[1]}.pt")
        return attach_factors(load_model("draft"), ck["factors"], ck["r"], ck["alpha"]).eval()
    from common.utils import load_causal_lm
    return load_causal_lm(str(MERGED / name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "merge"])
    ap.add_argument("--method", choices=["off", "on"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--run")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.method, a.seed, a.smoke)
    else:
        merge(a.run, a.smoke)
    free_cuda()


if __name__ == "__main__":
    main()

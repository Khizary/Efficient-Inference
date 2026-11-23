"""Task 2 Part C: pretrained KV memory on Qwen2.5-1.5B-Instruct (FP16, SDPA, greedy).

python -m task2_attention.partC run [--smoke]     # C1 checks + C2/C3/C4 policies on the 180 frozen prompts
python -m task2_attention.partC bench [--smoke]   # C5 packed-cache encode/decode + decode-step timing, batch 1 and 8

Per prompt: the chat-templated prompt is split right before "QUESTION_BEGIN"; the pre-question context (L tokens) is
prefilled once in FP16, compressed by each policy at the case-specific budget M_4(L) (uniform INT4 channel-wise-K /
token-wise-V size), then the identical question suffix and the answer are processed on top of the compressed cache with
the original absolute rotary positions (position_ids) and a consistent physical cache length (cache_position).
"""
import argparse
import re
import time

import numpy as np
import torch

from common.data import EOS_IDS, RESULTS, kv_cases, load_model, load_tokenizer, model_rev
from common.utils import env_info, free_cuda, gpu_mem, jdump, jsonl_write, log, reset_peak, sync
from task2_attention.kvcache import (G, ResidualQuantizer, bytes_quant, cache_kv, channels, compress, dequant_channelwise,
                                     dequant_tokenwise, make_cache, nbytes, quant_channelwise, quant_tokenwise,
                                     question_scores)

OUT = RESULTS / "task2" / "partC"
METHODS = ["fp16", "sink_recent", "qaware", "int4_token", "int4_kivi", "hybrid"]
MAX_NEW = 8


def build(tok, case):
    text = tok.apply_chat_template([{"role": "user", "content": case["user_text"]}], tokenize=False, add_generation_prompt=True)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    ref = tok.apply_chat_template([{"role": "user", "content": case["user_text"]}], tokenize=True, add_generation_prompt=True)
    assert ids == list(ref), "offset tokenization differs from apply_chat_template"
    cq = text.index("QUESTION_BEGIN")
    split = next(i for i, (a, b) in enumerate(offs) if a >= cq)
    assert offs[split - 1][1] <= cq
    base = text.index(case["user_text"])
    es, ee = base + case["evidence_char_start"], base + case["evidence_char_end"]
    assert text[es:ee] == case["evidence_text"]
    evid = [i for i, (a, b) in enumerate(offs) if a < ee and b > es]
    assert evid and max(evid) < split
    gold = tok(case["code"], add_special_tokens=False)["input_ids"] + [EOS_IDS[0]]
    return ids, split, evid, gold, text


def extract(text):
    m = re.search(r"\d{5}", text)
    return m.group(0) if m else None


@torch.no_grad()
def forward(model, cache, ids, abs_start, phys_start, keep):
    n = ids.shape[1]
    pos = torch.arange(abs_start, abs_start + n, device="cuda")
    out = model(input_ids=ids, past_key_values=cache, position_ids=pos[None],
                cache_position=torch.arange(phys_start, phys_start + n, device="cuda"), use_cache=True, logits_to_keep=keep)
    return out.logits.float()


@torch.no_grad()
def teacher_forced(model, kv, L, phys, suffix, gold):
    """logits predicting each gold answer token (first = post-prefill next-token distribution)"""
    cache = make_cache(kv)
    x = torch.cat([suffix, torch.tensor([gold[:-1]], device="cuda")], 1)
    return forward(model, cache, x, L, phys, len(gold))[0]


@torch.no_grad()
def greedy(model, kv, L, phys, suffix, tok, rq=None):
    cache = make_cache(kv)
    sync()
    t0 = time.perf_counter()
    lg = forward(model, cache, suffix, L, phys, 1)
    if rq:
        rq(cache)
    sync()
    t_suffix = time.perf_counter() - t0
    out = []
    nxt = int(lg[0, -1].argmax())
    a, p = L + suffix.shape[1], phys + suffix.shape[1]
    t1 = time.perf_counter()
    while True:
        out.append(nxt)
        if nxt in EOS_IDS or len(out) >= MAX_NEW:
            break
        lg = forward(model, cache, torch.tensor([[nxt]], device="cuda"), a, p, 1)
        a, p = a + 1, p + 1
        if rq:
            rq(cache)
        nxt = int(lg[0, -1].argmax())
    sync()
    return out, {"suffix_s": t_suffix, "decode_s": time.perf_counter() - t1, "final_phys_len": cache.layers[0].keys.shape[2]}


def kl(p_logits, q_logits):
    p, q = torch.log_softmax(p_logits, -1), torch.log_softmax(q_logits, -1)
    return (p.exp() * (p - q)).sum(-1)


def recon(kv0, kv1):
    num_k = den_k = num_v = den_v = 0.0
    for (k0, v0), (k1, v1) in zip(kv0, kv1):
        num_k += float((k1.float() - k0.float()).pow(2).sum())
        den_k += float(k0.float().pow(2).sum())
        num_v += float((v1.float() - v0.float()).pow(2).sum())
        den_v += float(v0.float().pow(2).sum())
    return {"K_rel_fro": (num_k / den_k) ** 0.5, "V_rel_fro": (num_v / den_v) ** 0.5}


@torch.no_grad()
def c1_checks(model, tok, cases):
    """direct full forward vs split prefill/decode; 100% retention through the cache-editing path vs generate()"""
    out = []
    for case in cases:
        ids, split, evid, gold, _ = build(tok, case)
        x = torch.tensor([ids], device="cuda")
        full = model(input_ids=x, logits_to_keep=1).logits.float()[0, -1]
        from transformers import DynamicCache
        c = DynamicCache()
        model(input_ids=x[:, :split], past_key_values=c, use_cache=True, logits_to_keep=1)
        kv = [(k.clone(), v.clone()) for k, v in cache_kv(c)]
        split_lg = forward(model, c, x[:, split:], split, split, 1)[0, -1]
        gen = model.generate(x, max_new_tokens=MAX_NEW, do_sample=False, eos_token_id=list(EOS_IDS), pad_token_id=EOS_IDS[1])
        gen = gen[0, len(ids):].tolist()
        # 100% retention: gather every position through the eviction indexing path
        idx = torch.arange(split, device="cuda")
        kv_all = [(k[:, :, idx].contiguous(), v[:, :, idx].contiguous()) for k, v in kv]
        ours, _ = greedy(model, kv_all, split, split, x[:, split:], tok)
        lg_tf = teacher_forced(model, kv_all, split, split, x[:, split:], gold)
        out.append({"id": case["id"], "L_ctx": split, "full_vs_split_max_abs_logit": float((full - split_lg).abs().max()),
                    "full_vs_split_argmax_equal": bool(full.argmax() == split_lg.argmax()),
                    "generate_tokens": gen, "edit_path_tokens": ours, "tokens_equal": gen == ours,
                    "logits_finite": bool(torch.isfinite(full).all() and torch.isfinite(split_lg).all() and torch.isfinite(lg_tf).all())})
        log(f"C1 {case['id']}: max|full-split| {out[-1]['full_vs_split_max_abs_logit']:.4f} tokens_equal {out[-1]['tokens_equal']}")
    return out


@torch.no_grad()
def run(smoke):
    torch.manual_seed(6304)
    tok = load_tokenizer("target")
    model = load_model("target")
    cfg = model.config
    nl, nkv, dh = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
    CH = channels(nl, nkv, dh)
    cases = kv_cases()
    if smoke:
        cases = [c for c in cases if c["id"].endswith("-00")][:6]
    checks = c1_checks(model, tok, [c for c in cases if c["id"].endswith("-00")][:6 if not smoke else 2])
    jdump({"c1": checks, "env": env_info(model), "revision": model_rev("target")}, str(OUT / "c1_checks.json"))
    rows, gens = [], []
    for ci, case in enumerate(cases):
        ids, split, evid, gold, text = build(tok, case)
        x = torch.tensor([ids], device="cuda")
        ctx, suffix = x[:, :split], x[:, split:]
        L = split
        from transformers import DynamicCache
        free_cuda()
        reset_peak()
        c = DynamicCache()
        sync()
        t0 = time.perf_counter()
        model(input_ids=ctx, past_key_values=c, use_cache=True, logits_to_keep=1)
        sync()
        prefill_s = time.perf_counter() - t0
        prefill_peak = gpu_mem()["peak_alloc_gb"]
        kv = cache_kv(c)
        sync()
        t0 = time.perf_counter()
        scores = question_scores(model, kv, suffix, L)
        sync()
        score_s = time.perf_counter() - t0
        ref_tf = None
        base = {"id": case["id"], "target_tokens": case["target_tokens"], "position": case["position"], "distractors": case["distractors"],
                "L_ctx": L, "L_suffix": suffix.shape[1], "L_total": len(ids), "n_evidence_tokens": len(evid), "prefill_s": prefill_s,
                "prefill_peak_alloc_gb": prefill_peak, "question_scoring_s": score_s, "budget_bytes": bytes_quant(L, 4, CH)}
        for m in METHODS:
            free_cuda()
            reset_peak()
            sync()
            t0 = time.perf_counter()
            comp = compress(m, kv, L, scores, CH, nl)
            sync()
            comp_s = time.perf_counter() - t0
            phys = comp["kv"][0][0].shape[2]
            tf = teacher_forced(model, comp["kv"], L, phys, suffix, gold)
            if m == "fp16":
                ref_tf = tf
            rq = ResidualQuantizer(m, L)
            toks, tm = greedy(model, comp["kv"], L, phys, suffix, tok, rq if rq.layout else None)
            text_out = tok.decode(toks, skip_special_tokens=True)
            pred = extract(text_out)
            logp = torch.log_softmax(tf, -1)
            gold_t = torch.tensor(gold, device="cuda")
            kls = kl(ref_tf, tf)
            row = dict(base, method=m, phys_len=phys, compress_s=comp_s, **tm, peak_alloc_gb=gpu_mem()["peak_alloc_gb"],
                       pred=pred, correct=pred == case["code"], output=text_out, n_gen=len(toks), eos=toks[-1] in EOS_IDS,
                       ref_nll=float(-logp.gather(1, gold_t[:, None]).sum()), ref_nll_code_only=float(-logp[:-1].gather(1, gold_t[:-1, None]).sum()),
                       kl_post_prefill=float(kls[0]), kl_teacher_forced_mean=float(kls.mean()),
                       first_token_argmax_equal_fp16=bool(tf[0].argmax() == ref_tf[0].argmax()), **comp["info"])
            if comp["positions"] is not None:
                ev = set(evid)
                fr = [len(ev & set(p.tolist())) / len(ev) for p in comp["positions"]]
                row.update(evidence_retained_mean=float(np.mean(fr)), evidence_retained_min=float(np.min(fr)),
                           evidence_retained_by_layer=fr)
            if m in ("int4_token", "int4_kivi", "hybrid"):
                row.update(recon(kv, comp["kv"]))
            if rq.layout:
                row["decode_tail_bytes"] = rq.tail_bytes(tm["final_phys_len"], CH)
            else:
                row["decode_tail_bytes"] = 2 * CH * (tm["final_phys_len"] - phys)
            row["total_live_cache_bytes"] = row["bytes"] + row["decode_tail_bytes"]
            rows.append(row)
            if ci < 12 or m == "qaware" and not row["correct"]:
                g = {"id": case["id"], "method": m, "output": text_out, "code": case["code"], "evidence_tokens": evid,
                     "evidence_text": case["evidence_text"]}
                if comp["positions"] is not None:
                    g["kept_positions_layer0"] = comp["positions"][0].tolist()
                    g["kept_positions_layer14"] = comp["positions"][len(comp["positions"]) // 2].tolist()
                    g["kept_positions_last"] = comp["positions"][-1].tolist()
                    g["evidence_kept_layer0"] = [e in set(comp["positions"][0].tolist()) for e in evid]
                gens.append(g)
            del comp
        if ci == 0:
            # aligned score profile for the qualitative figure
            jdump({"id": case["id"], "L": L, "evidence": evid, "scores_layer0": scores[0].tolist(), "scores_mid": scores[nl // 2].tolist(),
                   "scores_last": scores[-1].tolist()}, str(OUT / "score_profile_example.json"))
        del kv, c, scores
        msg = " ".join(f"{r['method']}={'Y' if r['correct'] else 'n'}" for r in rows[-len(METHODS):])
        log(f"[{ci + 1}/{len(cases)}] {case['id']} L={L}: {msg}")
        if (ci + 1) % 20 == 0:
            jsonl_write(rows, str(OUT / "per_prompt.jsonl"))
    jsonl_write(rows, str(OUT / "per_prompt.jsonl"))
    jsonl_write(gens, str(OUT / "aligned_generations.jsonl"))
    acc = {m: float(np.mean([r["correct"] for r in rows if r["method"] == m])) for m in METHODS}
    jdump({"accuracy": acc, "n_prompts": len(cases), "methods": METHODS, "max_new_tokens": MAX_NEW, "group": G,
           "sink": 8, "recent": 64, "extractor": "first 5-digit run in the decoded greedy output",
           "prompt_format": "Qwen chat template (default system prompt), user = user_text, add_generation_prompt",
           "split": "pre-question context = tokens before the first token starting at 'QUESTION_BEGIN'",
           "retention_parameters": "fixed by the brief (8 sink, 64 recent); no development tuning",
           "smoke": smoke}, str(OUT / "summary.json"))
    log(f"partC accuracy: {acc}")


@torch.no_grad()
def bench(smoke):
    tok = load_tokenizer("target")
    model = load_model("target")
    cfg = model.config
    CH = channels(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads)
    reps, warm = (3, 1) if smoke else (10, 3)
    rows = []
    for tl in (2048, 4096):
        case = next(c for c in kv_cases() if c["target_tokens"] == tl)
        ids, split, *_ = build(tok, case)
        from transformers import DynamicCache
        c = DynamicCache()
        model(input_ids=torch.tensor([ids[:split]], device="cuda"), past_key_values=c, use_cache=True, logits_to_keep=1)
        kv1 = [(k.clone(), v.clone()) for k, v in cache_kv(c)]
        del c
        L = split
        Lq = (L // G) * G
        for B in (1, 8):
            kv = [(k.expand(B, -1, -1, -1).contiguous(), v.expand(B, -1, -1, -1).contiguous()) for k, v in kv1]
            nxt = torch.full((B, 1), 151645, device="cuda", dtype=torch.long)
            for layout, bits in [("int4_kivi", 4), ("int4_token", 4), ("int2_kivi", 2)]:
                kq = (lambda x: quant_channelwise(x, bits)) if "kivi" in layout else (lambda x: quant_tokenwise(x, bits))
                kd = dequant_channelwise if "kivi" in layout else dequant_tokenwise

                def encode():
                    return [(kq(k[:, :, :Lq]), quant_tokenwise(v[:, :, :Lq], bits), k[:, :, Lq:].clone(), v[:, :, Lq:].clone()) for k, v in kv]

                packed = encode()
                shp = kv[0][0][:, :, :Lq].shape

                def decode():
                    return [(torch.cat([kd(a, shp), r1], 2), torch.cat([dequant_tokenwise(b, shp), r2], 2)) for a, b, r1, r2 in packed]

                ser = sum(nbytes(a) + nbytes(b) + 2 * (r1.numel() + r2.numel()) for a, b, r1, r2 in packed)

                def step_fp16():
                    cache = make_cache(kv)
                    model(input_ids=nxt, past_key_values=cache, position_ids=torch.full((B, 1), L, device="cuda"), use_cache=True)

                def step_packed():
                    cache = make_cache(decode())
                    model(input_ids=nxt, past_key_values=cache, position_ids=torch.full((B, 1), L, device="cuda"), use_cache=True)

                res = {}
                for nm, fn in [("encode", encode), ("decode", decode), ("step_fp16", step_fp16), ("step_unpack", step_packed)]:
                    for _ in range(warm):
                        fn()
                    sync()
                    free_cuda()
                    reset_peak()
                    ts = []
                    for _ in range(reps):
                        sync()
                        t0 = time.perf_counter()
                        fn()
                        sync()
                        ts.append(time.perf_counter() - t0)
                    res[nm] = {"ms_median": 1000 * float(np.median(ts)), "ms_all": [1000 * t for t in ts], "peak_alloc_gb": gpu_mem()["peak_alloc_gb"]}
                rows.append({"layout": layout, "bits": bits, "B": B, "L": L, "target_tokens": tl, "serialized_bytes": ser,
                             "formula_bytes": B * bytes_quant(L, bits, CH), "fp16_bytes": B * 2 * CH * L, **res, "reps": reps, "warmup": warm})
                log(f"bench L={L} B={B} {layout}: enc {res['encode']['ms_median']:.2f} ms dec {res['decode']['ms_median']:.2f} ms "
                    f"step fp16 {res['step_fp16']['ms_median']:.2f} vs unpack {res['step_unpack']['ms_median']:.2f}")
            free_cuda()
    jdump({"rows": rows, "env": env_info(model),
           "notes": "encode = quantize + bit-pack all 28 layers' K and V (complete 64-token blocks; FP16 tail copied); decode = unpack + "
                    "dequantize to FP16; step_fp16 = build a DynamicCache from FP16 tensors + one decode step; step_unpack = decode + build + "
                    "one decode step (dequantized values then go through ordinary SDPA, so allocated GPU memory is that of FP16)"},
          str(OUT / "pack_bench.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "bench"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(a.smoke) if a.cmd == "run" else bench(a.smoke)


if __name__ == "__main__":
    main()

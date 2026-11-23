"""Task 1 shared pieces: eligible-projection enumeration, weight snapshot/restore, calibration statistics,
perplexity / HellaSwag scoring, latency/memory measurement and storage accounting.

Every compression condition starts from the same in-memory FP16 snapshot of the unchanged checkpoint
(`Snapshot.restore`), and every condition is scored by the functions in this file.
"""
import math
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from common.data import t1_calibration, t1_development, t1_hellaswag, t1_windows
from common.utils import cuda_time, gpu_mem, reset_peak, sync

PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTN = {"q_proj", "k_proj", "v_proj", "o_proj"}
GROUP = 128           # quantization group size along input columns
META_BYTES = 3        # per group: FP16 scale (2 B) + uint8 integer zero-point (1 B)
SEQ = 512


def proj_module(layer, p):
    return getattr(layer.self_attn if p in ATTN else layer.mlp, p)


def eligible(model):
    """[(name, nn.Linear)] for every eligible projection, in a fixed order (layer-major)"""
    out = []
    for i, layer in enumerate(model.model.layers):
        for p in PROJS:
            out.append((f"L{i:02d}.{p}", proj_module(layer, p)))
    return out


def unique_params(model):
    """parameters counted once (tied lm_head / embeddings share storage)"""
    seen, out = set(), []
    for n, p in model.named_parameters(remove_duplicate=False):
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        out.append((n, p))
    return out


def enumeration_checks(model):
    elig = eligible(model)
    n_lin = sum(1 for _, m in model.model.layers.named_modules() if isinstance(m, torch.nn.Linear))
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    up = unique_params(model)
    n_total = sum(p.numel() for _, p in up)
    n_elig = sum(m.weight.numel() for _, m in elig)
    elig_ptrs = {m.weight.data_ptr() for _, m in elig}
    uncompressed = [(n, p.numel()) for n, p in up if p.data_ptr() not in elig_ptrs]
    by_kind = {}
    for n, k in uncompressed:
        kind = "embed/lm_head (tied)" if "embed" in n else "norm" if "norm" in n else "bias" if n.endswith("bias") else "other"
        by_kind[kind] = by_kind.get(kind, 0) + k
    res = {"n_eligible_matrices": len(elig), "n_linear_in_blocks": n_lin, "tied_embeddings": tied,
           "unique_params": n_total, "eligible_params": n_elig, "uncompressed_params": n_total - n_elig,
           "uncompressed_by_kind": by_kind,
           "eligible_shapes": {p: list(proj_module(model.model.layers[0], p).weight.shape) for p in PROJS},
           "eligible_have_bias": {p: proj_module(model.model.layers[0], p).bias is not None for p in PROJS},
           "dense_fp16_bytes": 2 * n_total}
    assert len(elig) == n_lin == 7 * len(model.model.layers), res
    assert tied, "Qwen2.5-1.5B is expected to tie lm_head and embeddings"
    assert not any(n.endswith(p + ".weight") for n, _ in uncompressed for p in PROJS), "eligible weight left out"
    return res


class Snapshot:
    """CPU copy of the unchanged eligible FP16 weights; restore() before every condition"""

    def __init__(self, model):
        self.elig = eligible(model)
        self.w = {n: m.weight.detach().to("cpu", copy=True) for n, m in self.elig}
        self.checksum = self.compute_checksum()

    @torch.no_grad()
    def compute_checksum(self):
        return float(sum(m.weight.float().abs().sum().item() for _, m in self.elig))

    @torch.no_grad()
    def restore(self, verify=True):
        for n, m in self.elig:
            m.weight.data.copy_(self.w[n].to(m.weight.device, non_blocking=True))
        sync()
        if verify:
            c = self.compute_checksum()
            assert abs(c - self.checksum) <= 1e-6 * abs(self.checksum), (c, self.checksum)

    def gpu(self, name):
        return self.w[name].to("cuda")

    @torch.no_grad()
    def load(self, weights):
        """write a {name: tensor} dict of compressed weights into the model"""
        for n, m in self.elig:
            if n in weights:
                m.weight.data.copy_(weights[n].to(m.weight.device, m.weight.dtype))
        sync()


# ---------------------------------------------------------------- calibration data / statistics
def calib_tensor(n=None, dev=False):
    rows = t1_development() if dev else t1_calibration()
    if n is not None:
        rows = rows[:n]
    ids = torch.tensor([r["token_ids"] for r in rows], dtype=torch.long)
    assert ids.shape[1] == SEQ
    return ids, [r["source_row"] for r in rows]


@torch.no_grad()
def calib_stats(model, ids, bs=8):
    """per eligible projection: sum of squared inputs per feature (Wanda ||X_j||_2^2), sum |x| (AWQ),
    plus per-block influence BI = 1 - mean cos(h_in, h_out) (ShortGPT)"""
    elig = eligible(model)
    d = {n: {"sumsq": torch.zeros(m.in_features, device="cuda", dtype=torch.float64),
             "sumabs": torch.zeros(m.in_features, device="cuda", dtype=torch.float64)} for n, m in elig}
    bi = torch.zeros(len(model.model.layers), dtype=torch.float64)
    hooks = []

    def mk(n):
        def h(mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            d[n]["sumsq"] += x.pow(2).sum(0).double()
            d[n]["sumabs"] += x.abs().sum(0).double()
        return h

    def mkb(i):
        def h(mod, inp, out):
            hin = (inp[0] if inp else None)
            hout = out[0] if isinstance(out, tuple) else out
            c = F.cosine_similarity(hin.float(), hout.float(), dim=-1)
            bi[i] += (1 - c).sum().double().cpu()
        return h

    for n, m in elig:
        hooks.append(m.register_forward_hook(mk(n)))
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_hook(mkb(i)))
    ntok = 0
    try:
        for s in range(0, len(ids), bs):
            x = ids[s:s + bs].cuda()
            model.model(input_ids=x)
            ntok += x.numel()
    finally:
        for h in hooks:
            h.remove()
    out = {n: {"act_norm": v["sumsq"].sqrt().float().cpu(), "act_meanabs": (v["sumabs"] / ntok).float().cpu()} for n, v in d.items()}
    return out, (bi / ntok).float().tolist(), ntok


@torch.no_grad()
def layer_errors(model, snap, comp, ids, bs=8):
    """isolated layer-output error on calibration activations: the model holds the ORIGINAL weights; for each
    eligible projection y = W x and y_c = W_c x are compared on the same original-model input x.
    comp: {name: compressed weight (GPU fp16)}. Returns {name: {err_sq, ref_sq, rel}}."""
    snap.restore(verify=False)
    elig = eligible(model)
    acc = {n: [0.0, 0.0] for n, _ in elig}
    hooks = []

    def mk(n, m):
        Wc = comp[n]

        def h(mod, inp, out):
            yc = F.linear(inp[0], Wc, mod.bias)
            diff = (yc.float() - out.float())
            acc[n][0] += float(diff.pow(2).sum())
            acc[n][1] += float(out.float().pow(2).sum())
        return h

    for n, m in elig:
        if n in comp:
            hooks.append(m.register_forward_hook(mk(n, m)))
    try:
        for s in range(0, len(ids), bs):
            model.model(input_ids=ids[s:s + bs].cuda())
    finally:
        for h in hooks:
            h.remove()
    return {n: {"err_sq": a[0], "ref_sq": a[1], "rel": a[0] / max(a[1], 1e-30)} for n, a in acc.items() if n in comp}


# ---------------------------------------------------------------- quality evaluation
@torch.no_grad()
def score_windows(model, windows, max_tokens=8192):
    """per-window summed NLL of the scored targets (token_ids[1:n+1]); no state carried across windows"""
    order = sorted(range(len(windows)), key=lambda i: -len(windows[i]["token_ids"]))
    res = [None] * len(windows)
    i = 0
    while i < len(order):
        L = len(windows[order[i]]["token_ids"])
        bs = max(1, max_tokens // L)
        batch = order[i:i + bs]
        i += bs
        ids = torch.full((len(batch), L), 0, dtype=torch.long)
        am = torch.zeros((len(batch), L), dtype=torch.long)
        for r, j in enumerate(batch):
            t = windows[j]["token_ids"]
            ids[r, :len(t)] = torch.tensor(t)
            am[r, :len(t)] = 1
        h = model.model(input_ids=ids.cuda(), attention_mask=am.cuda()).last_hidden_state
        for r, j in enumerate(batch):
            w = windows[j]
            a, b = w["score_target_offsets"]
            n = w["scored_tokens"]
            assert b - a == n and a == 1
            logits = model.lm_head(h[r, a - 1:b - 1]).float()
            tgt = torch.tensor(w["token_ids"][a:b], device="cuda")
            nll = F.cross_entropy(logits, tgt, reduction="sum")
            res[j] = (float(nll), n)
    return res


def ppl_summary(per_window):
    nll = sum(x[0] for x in per_window)
    n = sum(x[1] for x in per_window)
    return {"scored_tokens": n, "mean_nll": nll / n, "ppl": math.exp(nll / n), "windows": len(per_window)}


def hs_preprocess(text):
    # lm-evaluation-harness hellaswag (task version 1.0) preprocessing
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def hs_build(tok, rows):
    """context = preprocess(activity_label: ctx_a + ' ' + ctx_b.capitalize()); continuation = ' ' + preprocess(ending);
    lm-eval pair encoding: cont = enc(ctx + cont)[len(enc(ctx)):]"""
    items = []
    for r in rows:
        ex = r["example"]
        ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
        query = hs_preprocess(ex["activity_label"] + ": " + ctx)
        choices = [hs_preprocess(e) for e in ex["endings"]]
        ctx_enc = tok(query, add_special_tokens=False)["input_ids"]
        conts = []
        for c in choices:
            whole = tok(query + " " + c, add_special_tokens=False)["input_ids"]
            conts.append(whole[len(ctx_enc):])
        items.append({"order": r["order"], "row": r["source_row_index"], "ind": ex.get("ind"), "gold": int(ex["label"]),
                      "query": query, "choices": choices, "ctx_enc": ctx_enc, "cont_enc": conts})
    return items


@torch.no_grad()
def score_hellaswag(model, items, max_tokens=8192):
    seqs = [(i, c) for i in range(len(items)) for c in range(4)]
    seqs.sort(key=lambda ic: -(len(items[ic[0]]["ctx_enc"]) + len(items[ic[0]]["cont_enc"][ic[1]])))
    ll = np.zeros((len(items), 4))
    k = 0
    while k < len(seqs):
        i0, c0 = seqs[k]
        L = len(items[i0]["ctx_enc"]) + len(items[i0]["cont_enc"][c0])
        bs = max(1, max_tokens // L)
        batch = seqs[k:k + bs]
        k += bs
        ids = torch.zeros((len(batch), L), dtype=torch.long)
        am = torch.zeros((len(batch), L), dtype=torch.long)
        for r, (i, c) in enumerate(batch):
            t = items[i]["ctx_enc"] + items[i]["cont_enc"][c]
            ids[r, :len(t)] = torch.tensor(t)
            am[r, :len(t)] = 1
        h = model.model(input_ids=ids.cuda(), attention_mask=am.cuda()).last_hidden_state
        for r, (i, c) in enumerate(batch):
            nc, nk = len(items[i]["ctx_enc"]), len(items[i]["cont_enc"][c])
            logp = torch.log_softmax(model.lm_head(h[r, nc - 1:nc + nk - 1]).float(), -1)
            tgt = torch.tensor(items[i]["cont_enc"][c], device="cuda")
            ll[i, c] = float(logp.gather(1, tgt[:, None]).sum())
    out = []
    for i, it in enumerate(items):
        lens = np.array([float(len(c)) for c in it["choices"]])
        out.append({"order": it["order"], "gold": it["gold"], "ll": ll[i].tolist(), "char_len": lens.tolist(),
                    "pred": int(np.argmax(ll[i])), "pred_norm": int(np.argmax(ll[i] / lens))})
    return out


def hs_summary(per_ex):
    n = len(per_ex)
    return {"n": n, "acc": sum(e["pred"] == e["gold"] for e in per_ex) / n,
            "acc_norm": sum(e["pred_norm"] == e["gold"] for e in per_ex) / n}


class Evaluator:
    """holds the fixed evaluation data so every condition sees identical contexts and targets"""

    def __init__(self, tok, smoke=False):
        self.wiki = t1_windows("wikitext2_test")
        self.c4 = t1_windows("c4_validation")
        hs = t1_hellaswag()
        if smoke:
            self.wiki, self.c4, hs = self.wiki[:16], self.c4[:8], hs[:24]
        self.hs = hs_build(tok, hs)
        self.n_diag = 12 if smoke else 512
        self.dev_ids, self.dev_rows = calib_tensor(4 if smoke else None, dev=True)
        self.dev_windows = [{"token_ids": r.tolist(), "score_target_offsets": [1, SEQ], "scored_tokens": SEQ - 1} for r in self.dev_ids]
        assert sum(w["scored_tokens"] for w in self.wiki) == (sum(w["scored_tokens"] for w in self.wiki) if smoke else 50000)
        assert smoke or sum(w["scored_tokens"] for w in self.c4) == 50000
        self.continuation_prompts = ["The capital of France is", "In 1905, Albert Einstein published",
                                     "def fibonacci(n):\n    ", "The three primary colors are"]
        self.tok = tok

    def dev_ppl(self, model):
        return ppl_summary(score_windows(model, self.dev_windows))

    @torch.no_grad()
    def continuations(self, model, n_new=32):
        out = []
        for p in self.continuation_prompts:
            ids = self.tok(p, return_tensors="pt").input_ids.cuda()
            g = model.generate(ids, max_new_tokens=n_new, do_sample=False, pad_token_id=self.tok.eos_token_id)
            out.append({"prompt": p, "continuation": self.tok.decode(g[0, ids.shape[1]:])})
        return out

    def full(self, model, hs_full):
        t0 = time.time()
        res, per = {}, {}
        for name, win in [("wikitext2", self.wiki), ("c4", self.c4)]:
            pw = score_windows(model, win)
            res[name] = ppl_summary(pw)
            per[name] = pw
        items = self.hs if hs_full else self.hs[:self.n_diag]
        pe = score_hellaswag(model, items)
        res["hellaswag"] = hs_summary(pe)
        res["hellaswag_diag512"] = hs_summary(pe[:self.n_diag])
        res["hellaswag_scope"] = "full" if hs_full else "diagnostic"
        per["hellaswag"] = pe
        res["eval_s"] = time.time() - t0
        return res, per


# ---------------------------------------------------------------- resources
@torch.no_grad()
def measure_latency(model, reps=5, warmup=2):
    """batch 1, fixed random prompt tokens (seed 6304). prefill = one forward over the prompt (logits for the last
    position only); decode = 64 greedy single-token steps with the KV cache after a 512-token prefill."""
    g = torch.Generator().manual_seed(6304)
    prompt = torch.randint(0, 150000, (1, 2048), generator=g).cuda()
    out = {}
    for L in (512, 2048):
        x = prompt[:, :L]
        reset_peak()
        out[f"prefill_{L}"] = cuda_time(lambda: model(input_ids=x, use_cache=True, logits_to_keep=1), reps=reps, warmup=warmup)
        out[f"prefill_{L}"]["peak_alloc_gb"] = gpu_mem()["peak_alloc_gb"]

    def decode():
        o = model(input_ids=prompt[:, :512], use_cache=True, logits_to_keep=1)
        cache, nxt = o.past_key_values, o.logits[:, -1].argmax(-1, keepdim=True)
        sync()
        t0 = time.perf_counter()
        for _ in range(64):
            o = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            cache, nxt = o.past_key_values, o.logits[:, -1].argmax(-1, keepdim=True)
        sync()
        return time.perf_counter() - t0

    for _ in range(warmup):
        decode()
    reset_peak()
    ts = [decode() for _ in range(reps)]
    out["decode64_after512"] = {"median_s": float(np.median(ts)), "mean_s": float(np.mean(ts)), "std_s": float(np.std(ts)),
                                "reps": reps, "warmup": warmup, "all_s": ts, "ms_per_token": 1000 * float(np.median(ts)) / 64,
                                "peak_alloc_gb": gpu_mem()["peak_alloc_gb"]}
    out["note"] = "dense FP16 execution (masked zeros / fake-quantized weights use the same dense kernels)"
    return out


def storage(model, n_nonzero=None, bits=None, comp_scale_elems=0):
    """byte accounting. bits: {name: b} for quantized conditions; n_nonzero: {name: nnz} for pruned ones."""
    elig = eligible(model)
    up = unique_params(model)
    elig_ptrs = {m.weight.data_ptr() for _, m in elig}
    unc = sum(p.numel() for _, p in up if p.data_ptr() not in elig_ptrs)
    n_elig = sum(m.weight.numel() for _, m in elig)
    res = {"dense_fp16_bytes": 2 * (unc + n_elig), "uncompressed_params": unc, "uncompressed_fp16_bytes": 2 * unc,
           "eligible_params": n_elig}
    if n_nonzero is not None:
        nnz = sum(n_nonzero.values())
        mask_b = sum(math.ceil(m.weight.numel() / 8) for _, m in elig)
        res.update(eligible_nonzero=nnz, eligible_sparsity=1 - nnz / n_elig, sparse_mask_bytes=mask_b,
                   sparse_values_bytes=2 * nnz,
                   sparse16_total_bytes=mask_b + 2 * nnz + 2 * unc,
                   sparse16_eligible_bytes=mask_b + 2 * nnz,
                   format="bitmask(1 bit/eligible weight, byte-aligned per matrix) + FP16 nonzeros")
    if bits is not None:
        payload = meta = 0
        for n, m in elig:
            dout, din = m.weight.shape
            payload += math.ceil(dout * din * bits[n] / 8)
            meta += dout * math.ceil(din / GROUP) * META_BYTES
        res.update(packed_payload_bytes=payload, group_meta_bytes=meta, awq_comp_scale_bytes=2 * comp_scale_elems,
                   packed_eligible_bytes=payload + meta + 2 * comp_scale_elems,
                   packed_total_bytes=payload + meta + 2 * comp_scale_elems + 2 * unc,
                   bits_per_eligible_weight=8 * (payload + meta + 2 * comp_scale_elems) / n_elig,
                   nominal_bits=sum(bits[n] * m.weight.numel() for n, m in elig) / n_elig,
                   format=f"row-major bit-packed codes per matrix (byte-aligned), groups of {GROUP} input columns, "
                          "FP16 scale + uint8 zero-point per group")
    return res

"""KV-cache compression for Task 2 Part C (Qwen2.5-1.5B-Instruct: 28 layers, 2 KV heads, head dim 128).

Quantization groups have 64 elements, FP16 scale + FP16 offset (offset = group minimum, i.e. no integer zero-point),
q = clip(round((x - offset) / scale), 0, 2^b - 1), x_hat = q * scale + offset, codes bit-packed into uint8.
Layouts: token-wise (each token's 128-dim head vector split into two 64-element groups) for keys and/or values;
channel-wise keys (each channel grouped over 64 consecutive cached tokens). Both layouts compress only complete 64-token
blocks; the trailing L mod 64 tokens stay FP16 for K and V.

Byte accounting per case (n_l = 28, H_kv = 2, d_h = 128, CH = 2 n_l H_kv d_h stored channels):
  M_b(L)  = CH * [ floor(L/64) * (64 b / 8 + 4) + 2 (L mod 64) ]
  FP16 position (K+V, all layers)  = 2 CH bytes; question-aware / hybrid indices: int16 per retained position per layer
Every method's realised bytes are measured from the stored tensors and asserted to match these formulas.
"""
import torch

G = 64
SINK, RECENT = 8, 64


def make_cache(kv):
    from transformers import DynamicCache
    c = DynamicCache()
    for i, (k, v) in enumerate(kv):
        c.update(k, v, i)
    return c


def cache_kv(cache):
    return [(l.keys, l.values) for l in cache.layers]


# ---------------------------------------------------------------- packing
def pack(q, bits):
    """q uint8 codes [..., n] (n divisible by 8/bits) -> packed uint8 [..., n*bits/8]"""
    per = 8 // bits
    q = q.view(*q.shape[:-1], q.shape[-1] // per, per).to(torch.int32)
    out = torch.zeros(q.shape[:-1], dtype=torch.int32, device=q.device)
    for i in range(per):
        out |= q[..., i] << (bits * i)
    return out.to(torch.uint8)


def unpack(p, bits):
    per = 8 // bits
    p = p.to(torch.int32)
    mask = (1 << bits) - 1
    return torch.stack([(p >> (bits * i)) & mask for i in range(per)], -1).flatten(-2).to(torch.uint8)


def quant_last(x, bits):
    """groups = last dim (64 elements)"""
    xf = x.float()
    mn, mx = xf.amin(-1, keepdim=True), xf.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    scale = ((mx - mn) / qmax).half()
    offset = mn.half()
    sc = scale.float()
    sc = torch.where(sc > 0, sc, torch.ones_like(sc))
    q = torch.clamp(torch.round((xf - offset.float()) / sc), 0, qmax).to(torch.uint8)
    return {"packed": pack(q, bits), "scale": scale, "offset": offset, "bits": bits}


def dequant_last(d):
    q = unpack(d["packed"], d["bits"]).float()
    return (q * d["scale"].float() + d["offset"].float()).half()


def nbytes(d):
    return d["packed"].numel() + 2 * d["scale"].numel() + 2 * d["offset"].numel()


def quant_tokenwise(x, bits):
    """x [B, Hk, n, dh] -> groups along dh"""
    B, Hk, n, dh = x.shape
    return quant_last(x.reshape(B, Hk, n, dh // G, G), bits)


def dequant_tokenwise(d, shape):
    return dequant_last(d).reshape(shape)


def quant_channelwise(x, bits):
    """x [B, Hk, n, dh] with n % 64 == 0 -> groups along tokens per channel"""
    B, Hk, n, dh = x.shape
    assert n % G == 0
    return quant_last(x.reshape(B, Hk, n // G, G, dh).transpose(-1, -2), bits)


def dequant_channelwise(d, shape):
    B, Hk, n, dh = shape
    return dequant_last(d).transpose(-1, -2).reshape(B, Hk, n, dh)


def qdq(x, bits, layout):
    """quantize-dequantize a complete block [B, Hk, n, dh]; returns (x_hat, bytes)"""
    if layout == "token":
        d = quant_tokenwise(x, bits)
        return dequant_tokenwise(d, x.shape), nbytes(d)
    d = quant_channelwise(x, bits)
    return dequant_channelwise(d, x.shape), nbytes(d)


# ---------------------------------------------------------------- budgets
def channels(n_layers, n_kv, dh):
    return 2 * n_layers * n_kv * dh


def bytes_quant(L, bits, CH):
    return CH * ((L // G) * (G * bits // 8 + 4) + 2 * (L % G))


def bytes_fp16(n, CH):
    return 2 * CH * n


def n_evict(budget, CH, n_layers, indexed):
    """largest number of FP16 positions whose bytes (+ int16 indices per layer, or 8 descriptor bytes) fit the budget"""
    if indexed:
        return budget // (2 * CH + 2 * n_layers)
    return (budget - 8) // (2 * CH)


def hybrid_plan(L, budget, CH, n_layers, low_bits=2):
    """FP16 positions n_fp = L - 64 g (g complete low-bit groups); smallest g that fits the budget"""
    for g in range(0, L // G + 1):
        n_fp = L - G * g
        if n_fp < SINK + RECENT:
            break
        b = 2 * CH * n_fp + 2 * n_fp * n_layers + CH * g * (G * low_bits // 8 + 4)
        if b <= budget:
            return n_fp, g, b
    raise ValueError("hybrid cannot meet the budget")


# ---------------------------------------------------------------- compression policies
def select_positions(L, n, scores=None):
    """sink + recent safeguards, then highest scores (question-aware) or most recent positions (sink+recent)"""
    n = min(n, L)
    keep = torch.zeros(L, dtype=torch.bool)
    keep[:min(SINK, L)] = True
    keep[max(0, L - RECENT):] = True
    left = n - int(keep.sum())
    if left > 0:
        if scores is None:
            cand = torch.nonzero(~keep).flatten()
            keep[cand[-left:]] = True
        else:
            s = scores.float().cpu().clone()
            s[keep] = float("-inf")
            keep[s.topk(left).indices] = True
    return torch.nonzero(keep).flatten()


def compress(method, kv, L, scores, CH, n_layers):
    """kv: list of (K, V) FP16 [1, Hk, L, dh] per layer; scores: list of per-layer importance [L] (question-aware).
    Returns dict(kv=reconstructed list, positions=per-layer kept positions or None, bytes=..., info=...)"""
    budget = bytes_quant(L, 4, CH)
    out_kv, positions, total = [], None, 0
    info = {"budget_bytes": budget, "fp16_bytes": bytes_fp16(L, CH)}
    if method == "fp16":
        out_kv = list(kv)
        total = bytes_fp16(L, CH)
    elif method in ("sink_recent", "qaware"):
        n = n_evict(budget, CH, n_layers, indexed=(method == "qaware"))
        positions = []
        for li, (k, v) in enumerate(kv):
            pos = select_positions(L, n, None if method == "sink_recent" else scores[li])
            idx = pos.to(k.device)
            out_kv.append((k[:, :, idx].contiguous(), v[:, :, idx].contiguous()))
            positions.append(pos)
            total += 2 * (out_kv[-1][0].numel() + out_kv[-1][1].numel())
            if method == "qaware":
                total += pos.to(torch.int16).numel() * 2
        if method == "sink_recent":
            total += 8
        info.update(n_kept=n, selection="shared across the 2 KV heads, independent per layer" if method == "qaware"
                    else "identical positions in every layer/head (8 sink + most recent)")
    elif method in ("int4_token", "int4_kivi"):
        Lq = (L // G) * G
        for k, v in kv:
            kh, kb = qdq(k[:, :, :Lq], 4, "token" if method == "int4_token" else "channel")
            vh, vb = qdq(v[:, :, :Lq], 4, "token")
            out_kv.append((torch.cat([kh, k[:, :, Lq:]], 2), torch.cat([vh, v[:, :, Lq:]], 2)))
            total += kb + vb + 2 * (k[:, :, Lq:].numel() + v[:, :, Lq:].numel())
        info.update(quantized_tokens=Lq, fp16_tail=L - Lq)
    elif method == "hybrid":
        n_fp, g, planned = hybrid_plan(L, budget, CH, n_layers)
        positions = []
        for li, (k, v) in enumerate(kv):
            pos = select_positions(L, n_fp, scores[li])
            low = torch.ones(L, dtype=torch.bool)
            low[pos] = False
            low_idx = torch.nonzero(low).flatten().to(k.device)
            assert len(low_idx) == G * g
            kh, vh = k.clone(), v.clone()
            if g > 0:
                kl, kb = qdq(k[:, :, low_idx], 2, "channel")
                vl, vb = qdq(v[:, :, low_idx], 2, "token")
                kh[:, :, low_idx], vh[:, :, low_idx] = kl, vl
                total += kb + vb
            total += 2 * 2 * k.shape[1] * k.shape[3] * len(pos) + pos.to(torch.int16).numel() * 2
            out_kv.append((kh, vh))
            positions.append(pos)
        assert total == planned, (total, planned)
        info.update(n_fp16=n_fp, low_groups=g, low_bits=2, n_low=G * g,
                    selection="sink 8 + recent 64 + question-aware top positions, independent per layer; rest INT2 "
                              "channel-wise K / token-wise V over the gathered low-precision positions")
    else:
        raise ValueError(method)
    if method in ("sink_recent", "qaware", "int4_token", "int4_kivi"):
        assert total <= budget or method == "fp16", (method, total, budget)
    if method in ("int4_token", "int4_kivi"):
        assert total == budget, (total, budget)
    info.update(bytes=total, fraction_of_fp16=total / bytes_fp16(L, CH), fraction_of_budget=total / budget)
    return {"kv": out_kv, "positions": positions, "info": info}


class ResidualQuantizer:
    """applies the trailing-token rule to tokens appended after compression: once 64 FP16 tokens past the last
    quantized block exist, that block is quantized (same layout) in place"""

    def __init__(self, method, L):
        self.layout = {"int4_token": "token", "int4_kivi": "channel"}.get(method)
        self.q_end = (L // G) * G
        self.groups_added = 0

    def __call__(self, cache):
        if self.layout is None:
            return
        P = cache.layers[0].keys.shape[2]
        while P - self.q_end >= G:
            a, b = self.q_end, self.q_end + G
            for layer in cache.layers:
                layer.keys[:, :, a:b] = qdq(layer.keys[:, :, a:b], 4, self.layout)[0]
                layer.values[:, :, a:b] = qdq(layer.values[:, :, a:b], 4, "token")[0]
            self.q_end = b
            self.groups_added += 1

    def tail_bytes(self, P, CH):
        """bytes of everything past the compressed context (shared decode-time component)"""
        return self.groups_added * CH * (G * 4 // 8 + 4) + 2 * CH * (P - self.q_end) if self.layout else None


# ---------------------------------------------------------------- question-aware scoring
@torch.no_grad()
def question_scores(model, kv, suffix_ids, L):
    """importance of each context position per layer = attention mass from every question-suffix query (all 12 query
    heads summed), computed in FP32 from the SDPA model's own query projections against the cached rotary-positioned
    keys (plus the suffix's own keys for normalisation). The forward itself runs the ordinary SDPA path."""
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    cache = make_cache(kv)
    S = suffix_ids.shape[1]
    scores = [None] * len(model.model.layers)
    hooks = []

    def mk(li):
        def pre(mod, args, kwargs):
            h = kwargs["hidden_states"]
            cos, sin = kwargs["position_embeddings"]
            nh, nkv, hd = mod.config.num_attention_heads, mod.config.num_key_value_heads, mod.head_dim
            q = mod.q_proj(h).view(1, S, nh, hd).transpose(1, 2)
            ks = mod.k_proj(h).view(1, S, nkv, hd).transpose(1, 2)
            q, ks = apply_rotary_pos_emb(q, ks, cos, sin)
            K = torch.cat([cache.layers[li].keys, ks], 2).repeat_interleave(nh // nkv, dim=1)
            s = (q.float() @ K.float().transpose(-1, -2)) * hd ** -0.5
            allowed = torch.ones(S, L + S, dtype=torch.bool, device=h.device)
            allowed[:, L:] = torch.ones(S, S, dtype=torch.bool, device=h.device).tril()
            s = s.masked_fill(~allowed, float("-inf"))
            scores[li] = torch.softmax(s, -1)[..., :L].sum(dim=(0, 1, 2))
        return pre

    for li, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(mk(li), with_kwargs=True))
    try:
        pos = torch.arange(L, L + S, device=suffix_ids.device)[None]
        model(input_ids=suffix_ids, past_key_values=cache, position_ids=pos, cache_position=pos[0], use_cache=True, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    return scores

"""Attention operators used by Task 2 Parts A and B. Tensors are [B, H, T, d].

dense_attention   explicit QK^T, boolean causal/extra mask, max-subtracted softmax (FP32), P V
tiled_attention   exact blockwise online softmax (running max m, normaliser l, accumulator o); never materialises the
                  T x T score matrix; pure PyTorch, backward through autograd (stores per-tile intermediates)
sdpa              torch.nn.functional.scaled_dot_product_attention, optionally with a forced backend
sparse masks      sliding window, dilated offsets, mixed local/dilated per head (explicit dense boolean masks:
                  a correctness implementation, not an efficient sparse kernel)
linear_attention  causal ELU+1 kernel attention, chunked: exact intra-chunk products + carried prefix state
topk_attention    content-selected top-k keys per query (dense scores first, then top-k: still quadratic work)
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

BACKENDS = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "math": SDPBackend.MATH, "cudnn": SDPBackend.CUDNN_ATTENTION}


def causal_mask(T, S=None, device="cuda"):
    S = S or T
    i = torch.arange(T, device=device)[:, None] + (S - T)
    j = torch.arange(S, device=device)[None, :]
    return j <= i


def dense_attention(q, k, v, mask=None, causal=True):
    """mask: optional bool [.., T, S] (True = may attend). Fully masked rows return 0 (not NaN)."""
    scale = q.shape[-1] ** -0.5
    s = (q @ k.transpose(-1, -2)).float() * scale
    allowed = causal_mask(q.shape[-2], k.shape[-2], q.device) if causal else None
    if mask is not None:
        allowed = mask if allowed is None else (allowed & mask)
    if allowed is not None:
        s = s.masked_fill(~allowed, float("-inf"))
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    p = torch.exp(s - m)
    l = p.sum(-1, keepdim=True)
    p = torch.where(l > 0, p / l.clamp(min=1e-30), torch.zeros_like(p))
    return (p.to(v.dtype) @ v)


def tiled_attention(q, k, v, block_q=128, block_k=128, causal=True, mask=None):
    """exact online-softmax attention over key/value tiles; score/P tiles and accumulators in FP32"""
    B, H, T, d = q.shape
    S = k.shape[-2]
    scale = d ** -0.5
    outs = []
    for qs in range(0, T, block_q):
        qe = min(T, qs + block_q)
        qb = q[:, :, qs:qe].float() * scale
        m = torch.full((B, H, qe - qs, 1), float("-inf"), device=q.device)
        l = torch.zeros((B, H, qe - qs, 1), device=q.device)
        o = torch.zeros((B, H, qe - qs, d), device=q.device)
        k_end = min(S, qe + (S - T)) if causal else S
        for ks in range(0, k_end, block_k):
            ke = min(k_end, ks + block_k)
            s = qb @ k[:, :, ks:ke].float().transpose(-1, -2)
            allowed = None
            if causal and ke - 1 > qs + (S - T):
                allowed = (torch.arange(ks, ke, device=q.device)[None, :] <=
                           torch.arange(qs, qe, device=q.device)[:, None] + (S - T))
            if mask is not None:
                mt = mask[..., qs:qe, ks:ke]
                allowed = mt if allowed is None else (allowed & mt)
            if allowed is not None:
                s = s.masked_fill(~allowed, float("-inf"))
            m_new = torch.maximum(m, s.amax(-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m - m_safe)
            p = torch.exp(s - m_safe)
            l = alpha * l + p.sum(-1, keepdim=True)
            o = alpha * o + p @ v[:, :, ks:ke].float()
            m = m_new
        outs.append(torch.where(l > 0, o / l.clamp(min=1e-30), torch.zeros_like(o)).to(q.dtype))
    return torch.cat(outs, dim=2)


def sdpa(q, k, v, backend=None, causal=True, mask=None):
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None)
    with sdpa_kernel([BACKENDS[backend]]):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None)


def detect_sdpa_backend(q, k, v, mask=None):
    """name of the aten SDPA op actually dispatched for these inputs (profiler)"""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        with torch.no_grad():
            sdpa(q, k, v, mask=mask)
    names = [e.name for e in prof.events() if "scaled_dot_product" in e.name]
    for key, lab in [("flash", "flash"), ("efficient", "efficient"), ("cudnn", "cudnn"), ("math", "math")]:
        if any(key in n for n in names):
            return lab, sorted(set(names))
    return "unknown", sorted(set(names))


# ---------------------------------------------------------------- sparse patterns (Part B)
_MASKS = {}


def window_mask(T, W, device="cuda"):
    key = ("w", T, W, str(device))
    if key not in _MASKS:
        i = torch.arange(T, device=device)[:, None]
        j = torch.arange(T, device=device)[None, :]
        _MASKS[key] = (j <= i) & (i - j < W)
    return _MASKS[key]


def dilated_mask(T, n_pos=64, stride=4, device="cuda"):
    """offsets {0, stride, ..., stride*(n_pos-1)} back from the query, causal"""
    key = ("d", T, n_pos, stride, str(device))
    if key not in _MASKS:
        i = torch.arange(T, device=device)[:, None]
        j = torch.arange(T, device=device)[None, :]
        off = i - j
        _MASKS[key] = (off >= 0) & (off % stride == 0) & (off < stride * n_pos)
    return _MASKS[key]


def local_dilated_mask(T, H, W=64, device="cuda"):
    """heads 0..H/2-1: preceding W positions; heads H/2..H-1: 64 positions at offsets 0,4,...,252"""
    key = ("ld", T, H, W, str(device))
    if key not in _MASKS:
        loc, dil = window_mask(T, W, device), dilated_mask(T, 64, 4, device)
        _MASKS[key] = torch.stack([loc] * (H // 2) + [dil] * (H - H // 2))[None]
    return _MASKS[key]


def elu1(x):
    return F.elu(x) + 1


def linear_attention(q, k, v, chunk=64, eps=1e-6):
    """causal ELU+1 linear attention: a_t = phi(q_t)^T S_t / (phi(q_t)^T z_t + eps), S_t = sum_{j<=t} phi(k_j) v_j^T.
    Chunked evaluation: exact masked products inside a chunk plus the state carried from previous chunks
    (materialises one d x d state per chunk, not per token)."""
    B, H, T, d = q.shape
    dv = v.shape[-1]
    pad = (-T) % chunk
    fq, fk = elu1(q.float()), elu1(k.float())
    vv = v.float()
    if pad:
        fq = F.pad(fq, (0, 0, 0, pad))
        fk = F.pad(fk, (0, 0, 0, pad))
        vv = F.pad(vv, (0, 0, 0, pad))
    n = (T + pad) // chunk
    fq = fq.view(B, H, n, chunk, d)
    fk = fk.view(B, H, n, chunk, d)
    vv = vv.view(B, H, n, chunk, dv)
    tri = torch.tril(torch.ones(chunk, chunk, device=q.device, dtype=torch.bool))
    a = (fq @ fk.transpose(-1, -2)).masked_fill(~tri, 0.0)               # [B,H,n,C,C]
    intra_num = a @ vv
    intra_den = a.sum(-1, keepdim=True)
    kv = fk.transpose(-1, -2) @ vv                                       # [B,H,n,d,dv]
    S_prev = torch.cumsum(kv, dim=2) - kv                                # exclusive prefix state
    z_prev = torch.cumsum(fk.sum(-2), dim=2) - fk.sum(-2)                # [B,H,n,d]
    num = intra_num + fq @ S_prev
    den = intra_den + (fq * z_prev[:, :, :, None, :]).sum(-1, keepdim=True)
    out = (num / (den + eps)).reshape(B, H, n * chunk, dv)[:, :, :T]
    return out.to(q.dtype)


def linear_attention_recurrent(q, k, v, eps=1e-6):
    """token-by-token recurrence (reference for the chunked form)"""
    B, H, T, d = q.shape
    S = torch.zeros(B, H, d, v.shape[-1], device=q.device)
    z = torch.zeros(B, H, d, device=q.device)
    outs = []
    fq, fk = elu1(q.float()), elu1(k.float())
    for t in range(T):
        S = S + fk[:, :, t, :, None] * v[:, :, t, None, :].float()
        z = z + fk[:, :, t]
        num = (fq[:, :, t, None, :] @ S).squeeze(-2)
        den = (fq[:, :, t] * z).sum(-1, keepdim=True)
        outs.append(num / (den + eps))
    return torch.stack(outs, 2).to(q.dtype)


def topk_attention(q, k, v, topk=64):
    """causal attention restricted to the top-k query-key scores per query (dense scores computed first)"""
    T = q.shape[-2]
    scale = q.shape[-1] ** -0.5
    s = (q @ k.transpose(-1, -2)).float() * scale
    s = s.masked_fill(~causal_mask(T, T, q.device), float("-inf"))
    kk = min(topk, T)
    thr = s.topk(kk, dim=-1).values[..., -1:]
    s = s.masked_fill(s < thr, float("-inf"))
    return (torch.softmax(s, -1).to(v.dtype) @ v)


def attention_op(kind, q, k, v, W=64, W_hybrid=16, topk=64):
    T, H = q.shape[-2], q.shape[1]
    if kind == "dense":
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if kind == "window":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=window_mask(T, W, q.device))
    if kind == "dilated":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=local_dilated_mask(T, H, W, q.device))
    if kind == "linear":
        return linear_attention(q, k, v)
    if kind == "hybrid":
        h = H // 2
        loc = F.scaled_dot_product_attention(q[:, :h], k[:, :h], v[:, :h], attn_mask=window_mask(T, W_hybrid, q.device))
        lin = linear_attention(q[:, h:], k[:, h:], v[:, h:])
        return torch.cat([loc, lin], 1)
    if kind == "topk":
        return topk_attention(q, k, v, topk)
    raise ValueError(kind)


def accessible_positions(kind, T, W=64, W_hybrid=16, topk=64):
    """per-query count of key positions each head type can attend to (theoretical pair counts, one head)"""
    i = torch.arange(T)
    if kind in ("dense", "linear"):
        return {"all": (i + 1)}
    if kind == "window":
        return {"local": torch.clamp(i + 1, max=W)}
    if kind == "dilated":
        return {"local": torch.clamp(i + 1, max=W), "dilated": torch.clamp(i // 4 + 1, max=64)}
    if kind == "hybrid":
        return {"local": torch.clamp(i + 1, max=W_hybrid), "linear": (i + 1)}
    if kind == "topk":
        return {"all": torch.clamp(i + 1, max=topk)}
    raise ValueError(kind)


def state_elements(kind, d=32, H=4, W=64, W_hybrid=16, T=256):
    """persistent per-layer decoding state (elements) after T tokens: KV buffer or recurrent state"""
    if kind == "dense" or kind == "topk":
        return H * T * 2 * d
    if kind == "window":
        return H * min(T, W) * 2 * d
    if kind == "dilated":
        return (H // 2) * min(T, W) * 2 * d + (H - H // 2) * min(T, 253) * 2 * d
    if kind == "linear":
        return H * (d * d + d)
    if kind == "hybrid":
        return (H // 2) * min(T, W_hybrid) * 2 * d + (H - H // 2) * (d * d + d)
    raise ValueError(kind)

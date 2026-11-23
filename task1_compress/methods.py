"""Pruning and weight-quantization methods for Task 1 (all post-training, no weight updates).

Pruning: per-output-row unstructured masks ranked by |W| (magnitude) or |W| * ||X_j||_2 (Wanda), exact eligible-weight
budgets (integer rounding handled by a largest-remainder fix-up), nonuniform allocations (OWL outlier ratio per block,
or isolated calibration output error per projection), and a 2:4 Wanda mask.

Quantization: group-wise asymmetric RTN (group 128 along input columns, FP16 scale, integer zero-point in [0, 2^b-1]),
AWQ-style activation-aware per-channel scaling searched on calibration activations, real bit packing for byte checks,
and a greedy multiple-choice-knapsack bit allocation for mixed precision.
"""
import math

import numpy as np
import torch

from task1_compress.core import GROUP, META_BYTES, eligible

S_MIN, S_MAX = 0.10, 0.85


# ================================================================ pruning
def scores(snap, stats, name, kind):
    W = snap.gpu(name).float()
    if kind == "magnitude":
        return W.abs()
    if kind == "wanda":
        return W.abs() * stats[name]["act_norm"].cuda()[None, :]
    raise ValueError(kind)


def row_counts(dout, total):
    k, extra = divmod(int(total), dout)
    c = torch.full((dout,), k, dtype=torch.long)
    c[:extra] += 1
    return c


def rowwise_mask(score, counts):
    """keep-mask that zeros the counts[r] lowest-score weights of each output row r"""
    order = score.argsort(dim=1)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(score.shape[1], device=score.device).expand_as(order))
    return ranks >= counts.to(score.device)[:, None]


def exact_counts(sizes, target, s=None, lo=0.0, hi=1.0):
    """per-unit pruned-weight counts whose sum equals round(target * N) exactly.
    sizes: {u: numel}; s: {u: desired sparsity} (uniform target if None). A common shift c is found by bisection so that
    sum_u n_u clip(s_u + c, lo, hi) = target N; then rounding is repaired by the largest-remainder method."""
    units = list(sizes)
    n = np.array([sizes[u] for u in units], dtype=np.float64)
    N = n.sum()
    T = int(round(target * N))
    base = np.array([target if s is None else s[u] for u in units], dtype=np.float64)

    def tot(c):
        return (n * np.clip(base + c, lo, hi)).sum()

    a, b = -1.0, 1.0
    for _ in range(200):
        m = (a + b) / 2
        if tot(m) < T:
            a = m
        else:
            b = m
    frac = np.clip(base + (a + b) / 2, lo, hi)
    raw = n * frac
    cnt = np.floor(raw).astype(np.int64)
    rem = raw - cnt
    diff = T - cnt.sum()
    order = np.argsort(-rem) if diff > 0 else np.argsort(rem)
    i = 0
    while diff != 0:
        u = order[i % len(order)]
        step = 1 if diff > 0 else -1
        new = cnt[u] + step
        if lo * n[u] - 1 <= new <= hi * n[u] + 1:
            cnt[u] = new
            diff -= step
        i += 1
    assert cnt.sum() == T
    return {u: int(c) for u, c in zip(units, cnt)}, {u: float(c / sizes[u]) for u, c in zip(units, cnt)}, T


@torch.no_grad()
def prune(model, snap, stats, kind, counts):
    """returns ({name: pruned FP16 weight on GPU}, {name: nnz})"""
    out, nnz = {}, {}
    for name, m in eligible(model):
        sc = scores(snap, stats, name, kind)
        mask = rowwise_mask(sc, row_counts(sc.shape[0], counts[name]))
        W = snap.gpu(name)
        out[name] = W * mask.to(W.dtype)
        nnz[name] = int(mask.sum())
        assert out[name].numel() - nnz[name] == counts[name] or (W == 0).any(), name
    return out, nnz


@torch.no_grad()
def prune_24(model, snap, stats):
    """2:4 along input channels: keep the 2 highest-Wanda-score weights in every group of 4 contiguous inputs"""
    out, nnz = {}, {}
    for name, m in eligible(model):
        sc = scores(snap, stats, name, "wanda")
        dout, din = sc.shape
        g = sc.view(dout, din // 4, 4)
        keep_idx = g.topk(2, dim=-1).indices
        mask = torch.zeros_like(g, dtype=torch.bool).scatter_(-1, keep_idx, True).view(dout, din)
        W = snap.gpu(name)
        out[name] = W * mask.to(W.dtype)
        nnz[name] = int(mask.sum())
    return out, nnz


@torch.no_grad()
def mask_overlap(model, snap, stats, counts):
    """fraction of the Wanda-pruned set that magnitude pruning also removes (same per-row counts)"""
    res = {}
    for name, m in eligible(model):
        c = row_counts(m.weight.shape[0], counts[name])
        mm = ~rowwise_mask(scores(snap, stats, name, "magnitude"), c)
        mw = ~rowwise_mask(scores(snap, stats, name, "wanda"), c)
        res[name] = float((mm & mw).sum() / mw.sum().clamp(min=1))
    return res


@torch.no_grad()
def wanda_score_stats(model, snap, stats, M_list=(3, 5, 7)):
    """per-projection Wanda-score distribution summaries and per-block outlier ratios (OWL LOD)"""
    per, block = {}, {}
    qs = torch.tensor([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99], device="cuda")
    for i, layer in enumerate(model.model.layers):
        names = [f"L{i:02d}.{p}" for p in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]]
        tot, cnt = 0.0, 0
        scs = {}
        for n in names:
            sc = scores(snap, stats, n, "wanda")
            scs[n] = sc
            tot += float(sc.sum())
            cnt += sc.numel()
            flat = sc.flatten()
            samp = flat[torch.randperm(flat.numel(), device="cuda", generator=torch.Generator("cuda").manual_seed(6304))[:200000]]
            an = stats[n]["act_norm"]
            per[n] = {"wanda_quantiles": torch.quantile(samp, qs).tolist(), "wanda_mean": float(sc.mean()),
                      "absW_mean": float(snap.w[n].float().abs().mean()),
                      "act_norm_max_over_median": float(an.max() / an.median().clamp(min=1e-12)),
                      "act_norm_top1pct_share": float(an.pow(2).sort(descending=True).values[:max(1, len(an) // 100)].sum() / an.pow(2).sum())}
        mean = tot / cnt
        block[i] = {}
        for M in M_list:
            out = sum(int((scs[n] > M * mean).sum()) for n in names)
            block[i][f"LOD_M{M}"] = out / cnt
            for n in names:
                per[n][f"outlier_ratio_M{M}"] = float((scs[n] > M * mean).float().mean())
        del scs
    return per, block


def alloc_owl(block_stats, sizes, S, M, lam):
    """OWL: blocks with a larger outlier ratio get lower sparsity, s_l in [S-lam, S+lam] before budget matching"""
    L = len(block_stats)
    lod = np.array([block_stats[i][f"LOD_M{M}"] for i in range(L)])
    z = (lod - lod.min()) / max(lod.max() - lod.min(), 1e-12)
    s_block = S + lam - 2 * lam * z
    return {u: float(s_block[int(u[1:3])]) for u in sizes}


def alloc_err(errors, sizes, S, lam):
    """projection-level: higher isolated calibration output error at sparsity S -> lower sparsity (rank-based)"""
    units = list(sizes)
    e = np.array([errors[u]["rel"] for u in units])
    r = e.argsort().argsort() / max(len(units) - 1, 1)  # 0 = least sensitive
    return {u: float(S + lam * (1 - 2 * r[i])) for i, u in enumerate(units)}


# ================================================================ quantization
def quant_codes(W, bits, group=GROUP):
    """asymmetric uniform quantizer: s = (max-min)/(2^b-1) stored in FP16, integer zero-point z = round(-min/s) clipped
    to [0, 2^b-1], q = clip(round(w/s) + z, 0, 2^b-1); dequant w_hat = s (q - z). Round-to-nearest, no clipping search."""
    dout, din = W.shape
    assert din % group == 0
    Wg = W.float().reshape(dout, din // group, group)
    wmin, wmax = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    s = ((wmax - wmin) / qmax).clamp(min=1e-8).half().float()
    z = torch.round(-wmin / s).clamp(0, qmax)
    q = torch.clamp(torch.round(Wg / s) + z, 0, qmax)
    return q, s, z


def fake_quant(W, bits, group=GROUP):
    q, s, z = quant_codes(W, bits, group)
    return (s * (q - z)).reshape(W.shape).to(W.dtype)


def pack_codes(q, bits):
    """real bit packing of integer codes (row-major) into a uint8 stream: 8 codes -> b bytes"""
    flat = q.reshape(-1).to(torch.int64)
    shifts = torch.arange(bits, device=flat.device)
    bitstream = ((flat[:, None] >> shifts) & 1).to(torch.uint8).reshape(-1)
    pad = (-bitstream.numel()) % 8
    if pad:
        bitstream = torch.cat([bitstream, bitstream.new_zeros(pad)])
    w = (2 ** torch.arange(8, device=flat.device)).to(torch.uint8)
    return (bitstream.reshape(-1, 8) * w).sum(-1).to(torch.uint8)


def unpack_codes(packed, bits, n):
    bitstream = ((packed[:, None].to(torch.int64) >> torch.arange(8, device=packed.device)) & 1).reshape(-1)[:n * bits]
    return (bitstream.reshape(n, bits) << torch.arange(bits, device=packed.device)).sum(-1)


@torch.no_grad()
def serialized_bytes(W_codes_list):
    """W_codes_list: [(q, s, z, bits)] -> bytes of the actual packed tensors (codes + FP16 scales + uint8 zeros)"""
    tot = 0
    for q, s, z, b in W_codes_list:
        tot += pack_codes(q, b).numel() + s.half().numel() * 2 + z.to(torch.uint8).numel()
    return tot


@torch.no_grad()
def rtn(model, snap, bits_map):
    return {n: fake_quant(snap.gpu(n), bits_map[n]) for n, _ in eligible(model)}


GRID = [i / 10 for i in range(11)]  # AWQ alpha grid (published code uses 20 points in [0, 1))


class _swap:
    """temporarily replace linear weights"""

    def __init__(self, mods, weights):
        self.mods, self.weights = mods, weights

    def __enter__(self):
        self.old = [m.weight.data for m in self.mods]
        for m, w in zip(self.mods, self.weights):
            m.weight.data = w
        return self

    def __exit__(self, *a):
        for m, w in zip(self.mods, self.old):
            m.weight.data = w


@torch.no_grad()
def awq(model, calib_ids, bits_map, grid=GRID, n_search=32, bs=8, log_fn=None):
    """AWQ-style activation-aware scaling + the RTN quantizer above.

    For each block and each scaling group (input_layernorm -> q,k,v | v -> o_proj | post_attention_layernorm -> gate,up |
    up -> down) search alpha in `grid`: s = mean|x|^alpha normalised by sqrt(max*min); candidate weights
    W_eff = Q(W diag(s)) diag(s)^-1; objective = MSE of the inspected module output (self_attn, o_proj, mlp, down_proj)
    on the first `n_search` calibration sequences. Statistics mean|x| use all calibration sequences.
    Block inputs come from the unchanged FP16 model (scaling is function-preserving before rounding).

    Returns ({name: W_eff}, record). W_eff is numerically identical to folding diag(s)^-1 into the preceding RMSNorm
    (qkv, gate/up) or into up_proj rows (down); o_proj's diag(s)^-1 cannot be folded into v_proj under GQA, so its
    FP16 scales are counted as serialized compensation scales.
    """
    m = model.model
    N = calib_ids.shape[0]
    h = torch.cat([m.embed_tokens(calib_ids[i:i + bs].cuda()) for i in range(0, N, bs)])
    pos = torch.arange(calib_ids.shape[1], device="cuda")[None]
    cos, sin = m.rotary_emb(h[:1], pos)
    eff, rec = {}, {"grid": list(grid), "n_search_seqs": n_search, "groups": {}}
    for li, layer in enumerate(m.layers):
        att, mlp = layer.self_attn, layer.mlp
        cap = {}

        def hook(key):
            def f(mod, inp, out):
                cap.setdefault(key, []).append(inp[0])
            return f

        hs = [att.q_proj.register_forward_hook(hook("qkv")), att.o_proj.register_forward_hook(hook("o")),
              mlp.gate_proj.register_forward_hook(hook("gu")), mlp.down_proj.register_forward_hook(hook("down"))]
        outs = []
        for i in range(0, N, bs):
            outs.append(layer(h[i:i + bs], attention_mask=None, position_ids=pos, position_embeddings=(cos, sin)))
        for x in hs:
            x.remove()
        outs = [o[0] if isinstance(o, tuple) else o for o in outs]
        X = {k: torch.cat(v) for k, v in cap.items()}
        cap.clear()
        groups = [("qkv", [att.q_proj, att.k_proj, att.v_proj], ["q_proj", "k_proj", "v_proj"],
                   lambda x: att(hidden_states=x, position_embeddings=(cos, sin), attention_mask=None)[0]),
                  ("o", [att.o_proj], ["o_proj"], lambda x: att.o_proj(x)),
                  ("gu", [mlp.gate_proj, mlp.up_proj], ["gate_proj", "up_proj"], lambda x: mlp(x)),
                  ("down", [mlp.down_proj], ["down_proj"], lambda x: mlp.down_proj(x))]
        for key, mods, pnames, fn in groups:
            x_all = X[key]
            xmean = x_all.reshape(-1, x_all.shape[-1]).float().abs().mean(0)
            xs = x_all[:n_search]
            ref = torch.cat([fn(xs[i:i + bs]) for i in range(0, len(xs), bs)]).float()
            names = [f"L{li:02d}.{p}" for p in pnames]
            W0 = [md.weight.data for md in mods]
            losses, best = [], (float("inf"), None, None)
            for a in grid:
                s = xmean.pow(a).clamp(min=1e-4)
                s = s / (s.max() * s.min()).sqrt()
                cand = [(fake_quant((w.float() * s[None]), bits_map[n]).float() / s[None]).to(w.dtype) for w, n in zip(W0, names)]
                with _swap(mods, cand):
                    out = torch.cat([fn(xs[i:i + bs]) for i in range(0, len(xs), bs)]).float()
                loss = float((out - ref).pow(2).mean())
                losses.append(loss)
                if loss < best[0]:
                    best = (loss, a, cand)
            for n, w in zip(names, best[2]):
                eff[n] = w
            rec["groups"][f"L{li:02d}.{key}"] = {"alpha": best[1], "loss": best[0], "loss_alpha0_rtn": losses[0], "losses": losses,
                                                 "bits": [bits_map[n] for n in names]}
            del ref
        h = torch.cat(outs)
        del X, outs
        if log_fn and li % 7 == 0:
            log_fn(f"awq layer {li}: " + ", ".join(f"{k}={rec['groups'][f'L{li:02d}.{k}']['alpha']}" for k in ['qkv', 'o', 'gu', 'down']))
    rec["comp_scale_elems"] = sum(md.self_attn.o_proj.in_features for md in m.layers)
    return eff, rec


@torch.no_grad()
def verify_fold(model, snap, calib_ids, alpha_rec, bs=2):
    """apply the selected AWQ scales WITHOUT rounding by actually folding diag(s)^-1 into RMSNorm weights / up_proj rows
    (o_proj: explicit x/s compensation via W s and a scaled input), compare logits with the unchanged model."""
    m = model.model
    ids = calib_ids[:bs].cuda()
    ref = model(input_ids=ids).logits.float()
    saved = {}
    handles = []
    N = calib_ids.shape[0]
    # recompute the per-channel statistics used for s from the same calibration set
    stats = {}

    def hk(key, li):
        def f(mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float().abs()
            st = stats.setdefault((li, key), [0, 0])
            st[0] = st[0] + x.sum(0)
            st[1] += x.shape[0]
        return f
    for li, layer in enumerate(m.layers):
        handles += [layer.self_attn.q_proj.register_forward_hook(hk("qkv", li)), layer.self_attn.o_proj.register_forward_hook(hk("o", li)),
                    layer.mlp.gate_proj.register_forward_hook(hk("gu", li)), layer.mlp.down_proj.register_forward_hook(hk("down", li))]
    for i in range(0, N, 8):
        m(input_ids=calib_ids[i:i + 8].cuda())
    for hd in handles:
        hd.remove()

    def svec(li, key):
        a = alpha_rec["groups"][f"L{li:02d}.{key}"]["alpha"]
        xm = stats[(li, key)][0] / stats[(li, key)][1]
        s = xm.pow(a).clamp(min=1e-4)
        return s / (s.max() * s.min()).sqrt()

    o_hooks = []
    for li, layer in enumerate(m.layers):
        att, mlp = layer.self_attn, layer.mlp
        for t in [layer.input_layernorm.weight, layer.post_attention_layernorm.weight]:
            saved[t] = t.data.clone()
        s = svec(li, "qkv")
        layer.input_layernorm.weight.data = (layer.input_layernorm.weight.float() / s).half()
        for md in [att.q_proj, att.k_proj, att.v_proj]:
            md.weight.data = (md.weight.float() * s[None]).half()
        s = svec(li, "gu")
        layer.post_attention_layernorm.weight.data = (layer.post_attention_layernorm.weight.float() / s).half()
        for md in [mlp.gate_proj, mlp.up_proj]:
            md.weight.data = (md.weight.float() * s[None]).half()
        s = svec(li, "down")
        mlp.up_proj.weight.data = (mlp.up_proj.weight.float() / s[:, None]).half()
        mlp.down_proj.weight.data = (mlp.down_proj.weight.float() * s[None]).half()
        s = svec(li, "o")
        att.o_proj.weight.data = (att.o_proj.weight.float() * s[None]).half()
        inv = (1 / s).half()
        o_hooks.append(att.o_proj.register_forward_pre_hook(lambda mod, inp, inv=inv: (inp[0] * inv,)))
    out = model(input_ids=ids).logits.float()
    for hd in o_hooks:
        hd.remove()
    for t, v in saved.items():
        t.data = v
    snap.restore()
    p, q = torch.log_softmax(ref, -1), torch.log_softmax(out, -1)
    kl = float((p.exp() * (p - q)).sum(-1).mean())
    return {"max_abs_logit_diff": float((out - ref).abs().max()), "mean_abs_logit_diff": float((out - ref).abs().mean()),
            "ref_logit_abs_mean": float(ref.abs().mean()), "kl_ref_to_folded": kl,
            "top1_agreement": float((out.argmax(-1) == ref.argmax(-1)).float().mean()), "n_tokens": int(ids.numel()),
            "note": "FP16 fold of RMSNorm/up_proj scales and W*s, no rounding; differences are FP16 rounding only"}


def matrix_bytes(shape, b):
    dout, din = shape
    return math.ceil(dout * din * b / 8) + dout * math.ceil(din / GROUP) * META_BYTES


def knapsack_bits(units, shapes, cost, budget, allowed=(2, 3, 4, 8)):
    """greedy multiple-choice knapsack: start every unit at the lowest bit width, repeatedly apply the upgrade with the
    largest cost reduction per extra byte that still fits in `budget` (eligible packed bytes incl. group metadata).
    cost[u][b] = sensitivity of unit u at b bits (lower is better)."""
    bits = {u: min(allowed) for u in units}
    used = sum(matrix_bytes(shapes[u], bits[u]) for u in units)
    assert used <= budget, "budget below the all-2-bit allocation"
    while True:
        best = None
        for u in units:
            cb = bits[u]
            for nb in allowed:
                if nb <= cb:
                    continue
                db = matrix_bytes(shapes[u], nb) - matrix_bytes(shapes[u], cb)
                if used + db > budget:
                    continue
                gain = cost[u][cb] - cost[u][nb]
                r = gain / db
                if best is None or r > best[0]:
                    best = (r, u, nb, db)
        if best is None or best[0] <= 0:
            break
        _, u, nb, db = best
        bits[u] = nb
        used += db
    return bits, used

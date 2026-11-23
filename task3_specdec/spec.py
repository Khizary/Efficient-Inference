"""Exact speculative sampling (Leviathan et al. 2023) and target-only ancestral sampling, batch size 1.

Temperature 1, top-p 1: p_t = softmax(target logits), q_t = softmax(draft logits) over the full vocabulary.
Round with proposal length g:
  draft:  g autoregressive single-token passes, x_j ~ q_j
  target: one pass over [pending tokens, x_1..x_g] -> p_1..p_{g+1}
  accept x_j while u_j < min(1, p_j(x_j)/q_j(x_j)); at the first rejection sample y ~ norm([p_j - q_j]_+);
  if all g accepted sample the bonus y ~ p_{g+1}
  caches: target keeps [pending, x_1..x_a] (crop), draft keeps the same prefix (crop) or, after a full acceptance,
  is advanced next round with [x_g, y]; the emitted token y is the pending token of both models next round.
Final rounds use g = min(gamma, remaining - 1) so at most `max_new` tokens are emitted (g = 0 is a plain target step).
Generation stops after an EOS token unless ignore_eos (throughput diagnostic only).
"""
import time

import torch
from transformers import DynamicCache

from common.data import EOS_IDS


def probs(logits):
    return torch.softmax(logits.float(), -1)


def verify(p, q, xs, gen, residual=True):
    """p [g+1, V], q [g, V], xs [g] -> (n_accepted, next token tensor, n_examined).
    residual=False is the deliberately wrong sampler (resamples from p after a rejection)."""
    g = xs.shape[0]
    if g > 0:
        idx = torch.arange(g, device=p.device)
        ratio = p[idx, xs] / q[idx, xs]
        u = torch.rand(g, generator=gen, device=p.device)
        acc = (u < ratio).tolist()
        n = next((j for j, a in enumerate(acc) if not a), g)
    else:
        n = 0
    if n < g:
        if residual:
            r = (p[n] - q[n]).clamp(min=0)
            z = r.sum()
            dist = r / z if float(z) > 0 else p[n]
        else:
            dist = p[n]
        y = torch.multinomial(dist, 1, generator=gen)
        return n, y, n + 1
    return g, torch.multinomial(p[g], 1, generator=gen), g


class Clock:
    def __init__(self, on):
        self.on = on
        self.t = {"draft": 0.0, "verify": 0.0, "accept": 0.0, "cache": 0.0}

    def tick(self):
        if self.on:
            torch.cuda.synchronize()
        return time.perf_counter()

    def add(self, k, t0):
        self.t[k] += self.tick() - t0


@torch.no_grad()
def _step(model, ids, cache, keep=1):
    return model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=keep).logits[0]


@torch.no_grad()
def speculative(target, draft, prompt, gamma, max_new, gen, ignore_eos=False, timing=True, record=False, residual=True):
    dev = "cuda"
    clk = Clock(timing)
    t_start = clk.tick()
    tc, dc = DynamicCache(), DynamicCache()
    pre = torch.tensor([prompt[:-1]], device=dev)
    t0 = clk.tick()
    target(input_ids=pre, past_key_values=tc, use_cache=True, logits_to_keep=1)
    t_pre_target = clk.tick() - t0
    t0 = clk.tick()
    draft(input_ids=pre, past_key_values=dc, use_cache=True, logits_to_keep=1)
    t_pre_draft = clk.tick() - t0
    t_pend, d_pend = [prompt[-1]], [prompt[-1]]
    out, rounds = [], []
    st = {"draft_passes": 0, "target_passes": 0, "proposed": 0, "examined": 0, "accepted": 0}
    rec_t, rec_d = [], []
    stop_eos = False
    while len(out) < max_new and not stop_eos:
        g = min(gamma, max_new - len(out) - 1)
        base_out = len(out)
        t0 = clk.tick()
        xs, qs = [], []
        inp = torch.tensor([d_pend], device=dev)
        d_before = dc.get_seq_length()
        for j in range(g):
            qd = probs(_step(draft, inp, dc)[-1])
            x = torch.multinomial(qd, 1, generator=gen)
            xs.append(x)
            qs.append(qd)
            inp = x.view(1, 1)
            st["draft_passes"] += 1
        clk.add("draft", t0)
        t0 = clk.tick()
        t_before = tc.get_seq_length()
        tin = torch.cat([torch.tensor(t_pend, device=dev)] + xs).view(1, -1)
        p = probs(_step(target, tin, tc, keep=g + 1))
        st["target_passes"] += 1
        clk.add("verify", t0)
        t0 = clk.tick()
        xs_t = torch.cat(xs) if xs else torch.zeros(0, dtype=torch.long, device=dev)
        n_acc, y, examined = verify(p, torch.stack(qs) if qs else None, xs_t, gen, residual)
        emitted = xs_t[:n_acc].tolist() + [int(y)]
        clk.add("accept", t0)
        if record:
            for j in range(n_acc + 1):
                rec_t.append((base_out + j, p[j].clone()))
            for j in range(min(n_acc + 1, g)):
                rec_d.append((base_out + j, qs[j].clone()))
        t0 = clk.tick()
        tc.crop(t_before + len(t_pend) + n_acc)
        keep = d_pend + xs_t[:n_acc].tolist()
        processed = len(d_pend) + g - 1 if g >= 1 else 0
        if processed >= len(keep):
            dc.crop(d_before + len(keep))
            d_pend = [int(y)]
        else:
            d_pend = keep[processed:] + [int(y)]
        t_pend = [int(y)]
        clk.add("cache", t0)
        st["proposed"] += g
        st["examined"] += examined
        st["accepted"] += n_acc
        n_emit = 0
        for tkn in emitted:
            out.append(tkn)
            n_emit += 1
            if tkn in EOS_IDS and not ignore_eos:
                stop_eos = True
                break
        rounds.append({"g": g, "accepted": n_acc, "examined": examined, "emitted": n_emit})
    total = clk.tick() - t_start
    res = {"tokens": out, "n": len(out), "eos": bool(out and out[-1] in EOS_IDS), "hit_cap": len(out) >= max_new and not (out and out[-1] in EOS_IDS),
           "rounds": len(rounds), "round_log": rounds, **st, "prefill_target_s": t_pre_target, "prefill_draft_s": t_pre_draft,
           "time": dict(clk.t), "total_s": total,
           "host_overhead_s": total - t_pre_target - t_pre_draft - sum(clk.t.values()),
           "accepted_prefix_mean": st["accepted"] / max(1, len(rounds))}
    if record:
        res["rec_target"], res["rec_draft"] = rec_t, rec_d
    return res


@torch.no_grad()
def target_only(model, prompt, max_new, gen, ignore_eos=False):
    """ancestral sampling, one target pass per token (the reference the speculative sampler must match in law)"""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cache = DynamicCache()
    lg = _step(model, torch.tensor([prompt], device="cuda"), cache)[-1]
    torch.cuda.synchronize()
    t_pre = time.perf_counter() - t0
    out, passes = [], 1
    while True:
        y = int(torch.multinomial(probs(lg), 1, generator=gen))
        out.append(y)
        if len(out) >= max_new or (y in EOS_IDS and not ignore_eos):
            break
        lg = _step(model, torch.tensor([[y]], device="cuda"), cache)[-1]
        passes += 1
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    return {"tokens": out, "n": len(out), "eos": out[-1] in EOS_IDS, "hit_cap": len(out) >= max_new and out[-1] not in EOS_IDS,
            "target_passes": passes, "prefill_s": t_pre, "decode_s": total - t_pre, "total_s": total}


@torch.no_grad()
def step_costs(target, draft, prompt_lens=(64, 256, 512, 1024), gammas=(2, 4), reps=10, warm=3):
    """isolated single-step decode costs (draft, target) and target verification of gamma+1 tokens on a fixed cache"""
    out = []
    g = torch.Generator().manual_seed(6304)
    for L in prompt_lens:
        ids = torch.randint(1000, 100000, (1, L), generator=g).cuda()
        row = {"prompt_len": L}
        for name, model, n_in in [("target_step", target, 1), ("draft_step", draft, 1)] + [(f"target_verify_g{gm}", target, gm + 1) for gm in gammas] \
                + [(f"target_verify_g{gm}_only", target, gm) for gm in gammas]:
            cache = DynamicCache()
            model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            x = torch.randint(1000, 100000, (1, n_in), generator=g).cuda()
            ts = []
            for r in range(warm + reps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=n_in)
                torch.cuda.synchronize()
                if r >= warm:
                    ts.append(time.perf_counter() - t0)
                cache.crop(L)
            row[name] = {"ms_median": 1000 * float(torch.tensor(ts).median()), "ms_all": [1000 * t for t in ts]}
        row["c"] = row["draft_step"]["ms_median"] / row["target_step"]["ms_median"]
        for gm in gammas:
            row[f"v_g{gm}"] = row[f"target_verify_g{gm}"]["ms_median"] / row["target_step"]["ms_median"]
        out.append(row)
    return out


def predicted_speedup(alpha, gamma, c, v):
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even(gamma, c, v):
    """smallest alpha in [0, 1] with 1 + sum alpha^j > gamma c + v (None if even alpha = 1 does not suffice)"""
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

"""Task 2 Part B: multi-query associative recall with small decoder-only Transformers.

python -m task2_attention.mqar data [--smoke]              # training streams + generator invariant checks (CPU)
python -m task2_attention.mqar train --run <name> --seed S  # one training run (+ final test evaluation and controls)
python -m task2_attention.mqar sweep [--smoke]              # forward-only inference sweep + theoretical pair/state counts

Architecture (identical for every attention kind): learned token embeddings (vocab 256) + sinusoidal positions,
2 pre-LN blocks, d=128, 4 heads x 32, GELU MLP 4x, final LN, a 64-way head over the value IDs 128..191.
Loss: cross-entropy at the K marked query positions only (query-position classification, not next-token LM).
Training stream for (K, regime, seed): make_example('train', K, regime, i) for i in [(seed-6304)*N, (seed-6304+1)*N),
N = 4,500 x 32, so the three seeds see disjoint training examples and every attention kind sees the same examples.
"""
import argparse
import importlib.util
import os
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.data import DATA_REPO, OUTPUTS, RESULTS, mqar_split
from common.utils import env_info, gpu_mem, jdump, log, reset_peak
from task2_attention.ops import accessible_positions, attention_op, state_elements

T, D, H, NL, VOCAB, NCLS = 256, 128, 4, 2, 256, 64
UPDATES, BATCH, WARMUP, LR, WD, FINAL_FRAC = 4500, 32, 200, 8e-4, 0.01, 0.15
CKPTS = [500, 1000, 1500, 2000, 3000, 4500]
SEEDS = [6304, 6305, 6306]
BINS = [(0, 32), (32, 64), (64, 128), (128, 256)]
OUT = RESULTS / "task2" / "partB"
DATA = OUTPUTS / "task2" / "mqar_train"

# name -> (attention kind, training K, training regime)
RUNS = {f"dense_mixed_K{k}": ("dense", k, "mixed") for k in (4, 8, 16)}
RUNS["dense_near_K16"] = ("dense", 16, "near")
RUNS.update({f"window_near_K{k}": ("window", k, "near") for k in (4, 8, 16)})
RUNS["window_mixed_K16"] = ("window", 16, "mixed")
RUNS.update({f"linear_mixed_K{k}": ("linear", k, "mixed") for k in (4, 8, 16)})
RUNS.update({f"dilated_mixed_K{k}": ("dilated", k, "mixed") for k in (4, 16)})
RUNS["hybrid_mixed_K16"] = ("hybrid", 16, "mixed")   # B3 intervention (see README / report)


def generator():
    spec = importlib.util.spec_from_file_location("mqar_generator", DATA_REPO / "scripts/mqar_generator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- data
def _gen_chunk(args):
    k, regime, start, n = args
    g = generator()
    toks = np.zeros((n, T), np.uint8)
    qp = np.zeros((n, k), np.uint8)
    ans = np.zeros((n, k), np.uint8)
    src = np.zeros((n, k), np.uint8)
    for r in range(n):
        ex = g.make_example("train", k, regime, start + r)
        toks[r] = ex["tokens"]
        qp[r] = ex["query_positions"]
        ans[r] = ex["answer_ids"]
        src[r] = ex["source_positions"]
    return toks, qp, ans, src


def stream_path(k, regime, seed):
    return DATA / f"{regime}_K{k}_s{seed}.npz"


def make_streams(smoke):
    n = (40 if smoke else UPDATES) * BATCH
    need = sorted({(k, reg) for _, k, reg in RUNS.values()})
    os.makedirs(DATA, exist_ok=True)
    jobs = []
    for seed in SEEDS:
        for k, reg in need:
            if stream_path(k, reg, seed).exists():
                continue
            start = (seed - 6304) * UPDATES * BATCH
            chunks = [(k, reg, start + i, min(4000, n - i)) for i in range(0, n, 4000)]
            jobs.append((k, reg, seed, chunks))
    t0 = time.time()
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:  # leave cores for the GPU job queues
        for k, reg, seed, chunks in jobs:
            parts = pool.map(_gen_chunk, chunks)
            arr = [np.concatenate([p[i] for p in parts]) for i in range(4)]
            np.savez_compressed(stream_path(k, reg, seed), tokens=arr[0], qpos=arr[1], ans=arr[2], src=arr[3])
            log(f"stream {reg} K{k} seed {seed}: {len(arr[0])} examples ({time.time() - t0:.0f}s)")
    # invariant checks: the supplied generator's own validation over the frozen test indices, and equality of the
    # frozen test/dev files with the generator
    g = generator()
    t1 = time.time()
    test = mqar_split("test")
    dev = mqar_split("development")
    mism = 0
    for ex in (test[::97] if smoke else test):
        g.validate(ex)
        re = g.make_example("test", ex["K"], ex["regime"], int(ex["id"].split("-")[-1]))
        mism += re["tokens"] != ex["tokens"] or re["query_positions"] != ex["query_positions"]
    for ex in dev:
        g.validate(ex)
    stats = {}
    for ex in test:
        key = f"{ex['regime']}_K{ex['K']}"
        s = stats.setdefault(key, {"n": 0, "queries": 0, "dmin": 999, "dmax": 0, "bins": [0, 0, 0, 0]})
        s["n"] += 1
        s["queries"] += len(ex["distances"])
        for d in ex["distances"]:
            s["dmin"], s["dmax"] = min(s["dmin"], d), max(s["dmax"], d)
            s["bins"][next(i for i, (a, b) in enumerate(BINS) if a <= d < b)] += 1
        assert not any(128 <= t < 192 for t in ex["tokens"][2 * ex["K"]:]), "value id outside the key-value prefix"
    far_mult4 = sum(1 for ex in test if ex["regime"] == "far" for d in ex["distances"] if d % 4 == 0)
    far_all = sum(len(ex["distances"]) for ex in test if ex["regime"] == "far")
    jdump({"test_checked": len(test) if not smoke else len(test[::97]), "test_regenerated_mismatches": int(mism),
           "dev_checked": len(dev), "test_stats": stats, "far_distance_multiple_of_4_fraction": far_mult4 / max(far_all, 1),
           "train_streams": {f"{reg}_K{k}": n for k, reg in need}, "train_index_rule": "(seed-6304)*4500*32 + i",
           "gen_time_s": time.time() - t0, "check_time_s": time.time() - t1}, str(OUT / "data_checks.json"))
    assert mism == 0


def load_stream(k, regime, seed):
    z = np.load(stream_path(k, regime, seed))
    return {key: torch.from_numpy(z[key].astype(np.int64)) for key in ("tokens", "qpos", "ans")}


def pack_eval(rows):
    """frozen dev/test records grouped by (K, regime) as tensors"""
    groups = {}
    for ex in rows:
        groups.setdefault((ex["K"], ex["regime"]), []).append(ex)
    out = {}
    for key, exs in groups.items():
        out[key] = {"tokens": torch.tensor([e["tokens"] for e in exs]), "qpos": torch.tensor([e["query_positions"] for e in exs]),
                    "ans": torch.tensor([e["answer_ids"] for e in exs]), "dist": torch.tensor([e["distances"] for e in exs]),
                    "ids": [e["id"] for e in exs]}
    return out


# ---------------------------------------------------------------- model
def sinusoid(Tn, d, device):
    pos = torch.arange(Tn, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, device=device, dtype=torch.float32)
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(Tn, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.fc1, self.fc2 = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)

    def forward(self, x, kind):
        Bn, Tn, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(Bn, Tn, 3, H, D // H).permute(2, 0, 3, 1, 4)
        a = attention_op(kind, q, k, v).transpose(1, 2).reshape(Bn, Tn, D)
        x = x + self.proj(a)
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class MQARModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(VOCAB, D)
        self.blocks = nn.ModuleList([Block() for _ in range(NL)])
        self.ln_f = nn.LayerNorm(D)
        self.head = nn.Linear(D, NCLS)

    def forward(self, tokens, kind=None):
        x = self.emb(tokens) + sinusoid(tokens.shape[1], D, tokens.device)[None]
        for b in self.blocks:
            x = b(x, kind or self.kind)
        return self.head(self.ln_f(x))


def query_logits(model, tokens, qpos, kind=None):
    lg = model(tokens, kind)
    return lg.gather(1, qpos[..., None].expand(-1, -1, NCLS))


@torch.no_grad()
def evaluate(model, groups, kind=None, bs=256, keep=False):
    model.eval()
    res, per = {}, {}
    for (k, reg), g in sorted(groups.items()):
        corr, loss = [], 0.0
        for i in range(0, len(g["tokens"]), bs):
            tok, qp, ans = (g[x][i:i + bs].cuda() for x in ("tokens", "qpos", "ans"))
            lg = query_logits(model, tok, qp, kind)
            loss += float(F.cross_entropy(lg.reshape(-1, NCLS), (ans - 128).reshape(-1), reduction="sum"))
            corr.append((lg.argmax(-1) == ans - 128).cpu())
        c = torch.cat(corr)
        d = g["dist"]
        key = f"{reg}_K{k}"
        res[key] = {"acc": float(c.float().mean()), "loss": loss / c.numel(), "n_seq": len(c), "n_query": int(c.numel()),
                    "bins": {f"[{a},{b})": {"acc": float(c[(d >= a) & (d < b)].float().mean()) if ((d >= a) & (d < b)).any() else None,
                                            "n": int(((d >= a) & (d < b)).sum())} for a, b in BINS}}
        if keep:
            per[key] = c.numpy().astype(np.uint8)
    model.train()
    return res, per


def lr_at(u):
    if u <= WARMUP:
        return LR * u / WARMUP
    return LR * (1 - (1 - FINAL_FRAC) * (u - WARMUP) / (UPDATES - WARMUP))


def train(run, seed, smoke):
    kind, K, regime = RUNS[run]
    tag = f"{run}_s{seed}"
    outp = OUT / "runs" / f"{tag}.json"
    if outp.exists():
        log(f"skip {tag}")
        return
    updates = 40 if smoke else UPDATES
    ckpts = [20, 40] if smoke else CKPTS
    torch.manual_seed(seed)
    model = MQARModel(kind).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, betas=(0.9, 0.999))
    data = load_stream(K, regime, seed)
    dev = pack_eval(mqar_split("development"))
    curve, losses = [], []
    reset_peak()
    t_train, t0 = 0.0, time.time()
    for u in range(1, updates + 1):
        for gp in opt.param_groups:
            gp["lr"] = lr_at(u) if not smoke else LR
        sl = slice((u - 1) * BATCH, u * BATCH)
        tok, qp, ans = data["tokens"][sl].cuda(), data["qpos"][sl].cuda(), data["ans"][sl].cuda()
        torch.cuda.synchronize()
        ts = time.perf_counter()
        lg = query_logits(model, tok, qp)
        loss = F.cross_entropy(lg.reshape(-1, NCLS), (ans - 128).reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        torch.cuda.synchronize()
        t_train += time.perf_counter() - ts
        losses.append(float(loss))
        if u in ckpts:
            ev, _ = evaluate(model, dev)
            curve.append({"update": u, "train_loss": float(np.mean(losses[-100:])), "grad_norm": gn, "lr": lr_at(u), "dev": ev,
                          "dev_mean_acc": float(np.mean([v["acc"] for v in ev.values()]))})
            log(f"{tag} u={u} loss {curve[-1]['train_loss']:.3f} dev mean acc {curve[-1]['dev_mean_acc']:.3f} "
                f"(trained-K {regime}: {ev[f'{regime}_K{K}']['acc']:.3f})")
    mem = gpu_mem()
    os.makedirs(OUTPUTS / "task2" / "mqar_ckpt", exist_ok=True)
    torch.save(model.state_dict(), OUTPUTS / "task2" / "mqar_ckpt" / f"{tag}.pt")
    test = pack_eval(mqar_split("test"))
    te, per = evaluate(model, test, keep=True)
    controls = {}
    if kind == "dense":
        for ck in ("window", "topk"):
            controls[f"test_time_{ck}"], _ = evaluate(model, test, kind=ck)
    os.makedirs(OUT / "per_query", exist_ok=True)
    np.savez_compressed(OUT / "per_query" / f"{tag}.npz", **per)
    jdump({"run": run, "seed": seed, "kind": kind, "train_K": K, "train_regime": regime, "updates": updates, "params": n_params,
           "curve": curve, "train_loss_every_update": losses[::10], "test": te, "controls": controls,
           "train_time_s": t_train, "wall_s": time.time() - t0, "s_per_update": t_train / updates, **mem,
           "checkpoint": f"outputs/task2/mqar_ckpt/{tag}.pt", "selection": "final checkpoint (no checkpoint selection)",
           "chance_label_space": 1 / 64, "chance_present_values": 1 / K, "smoke": smoke}, str(outp))
    log(f"{tag} done: test mixed_K{K} {te[f'mixed_K{K}']['acc']:.3f} near_K{K} {te[f'near_K{K}']['acc']:.3f} far_K{K} {te[f'far_K{K}']['acc']:.3f}")


def train_all(smoke, only=None):
    names = [only] if only else list(RUNS)
    for run in names:
        for seed in (SEEDS[:1] if smoke else SEEDS):
            train(run, seed, smoke)


# ---------------------------------------------------------------- inference sweep + theory
@torch.no_grad()
def sweep(smoke):
    Ts = [256, 1024] if smoke else [256, 1024, 4096, 8192]
    Bn, reps, warm = 4, (3 if smoke else 10), (1 if smoke else 3)
    rows = []
    for Tn in Ts:
        g = torch.Generator(device="cuda").manual_seed(6304 + Tn)
        q, k, v = (torch.randn(Bn, H, Tn, D // H, device="cuda", generator=g) for _ in range(3))
        for kind in ("dense", "window", "dilated", "linear", "hybrid", "topk"):
            row = {"kind": kind, "T": Tn, "B": Bn, "H": H, "d": D // H, "dtype": "float32"}
            try:
                for _ in range(warm):
                    attention_op(kind, q, k, v)
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                ts = []
                for _ in range(reps):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    attention_op(kind, q, k, v)
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t0)
                row.update(ms_median=1000 * float(np.median(ts)), ms_all=[1000 * x for x in ts],
                           peak_alloc_mb=(torch.cuda.max_memory_allocated() - base) / 2**20, status="ok", reps=reps)
            except Exception as e:
                row.update(status="oom" if "out of memory" in str(e).lower() else "error", message=str(e)[:200])
            torch.cuda.empty_cache()
            rows.append(row)
            log(f"sweep T={Tn} {kind}: {row.get('ms_median', row['status'])}")
    theory = {}
    for kind in ("dense", "window", "dilated", "linear", "hybrid", "topk"):
        acc = accessible_positions(kind, T)
        theory[kind] = {"pairs_per_head_by_type": {k: int(v.sum()) for k, v in acc.items()},
                        "max_positions_per_query": {k: int(v.max()) for k, v in acc.items()},
                        "state_elements_per_layer_T256": state_elements(kind, T=T),
                        "state_bytes_fp32_per_layer_T256": 4 * state_elements(kind, T=T)}
    jdump({"sweep": rows, "theory_T256": theory,
           "implementation": {"dense": "SDPA is_causal", "window/dilated/hybrid-local": "SDPA with an explicit dense T x T boolean mask "
                              "(materialised; O(T^2) memory)", "linear": "chunked ELU+1 (chunk 64): per-chunk d x d prefix states",
                              "topk": "dense FP32 scores then top-k threshold (quadratic)"},
           "env": env_info()}, str(OUT / "sweep.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "train", "sweep"])
    ap.add_argument("--run", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "data":
        make_streams(a.smoke)
    elif a.cmd == "train":
        if a.seed is not None:
            train(a.run, a.seed, a.smoke)
        else:
            train_all(a.smoke, a.run)
    else:
        sweep(a.smoke)


if __name__ == "__main__":
    main()

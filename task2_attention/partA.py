"""Task 2 Part A: dense vs tiled online-softmax vs PyTorch SDPA on identical synthetic Q, K, V.

python -m task2_attention.partA [--smoke]
B=2, H=4, d=64, L in {256..8192}, FP32/FP16. Output/gradient error against a dense FP32 reference (or the FP32 tiled
implementation where the dense FP32 reference does not fit), forward and forward+backward timing (10 warmed-up,
CUDA-synchronised repetitions), peak allocated/reserved memory, dispatched SDPA backend, causality and edge cases.
"""
import argparse
import time

import torch

from common.data import RESULTS
from common.utils import env_info, free_cuda, jdump, log
from task2_attention.ops import (BACKENDS, dense_attention, detect_sdpa_backend, sdpa, tiled_attention)

B, H, D = 2, 4, 64
OUT = RESULTS / "task2" / "partA"


def make(L, dtype, seed=6304):
    g = torch.Generator(device="cuda").manual_seed(seed + L)
    q, k, v = (torch.randn(B, H, L, D, device="cuda", generator=g, dtype=torch.float32) for _ in range(3))
    do = torch.randn(B, H, L, D, device="cuda", generator=g, dtype=torch.float32)
    return [t.to(dtype) for t in (q, k, v, do)]


def impls():
    out = {"dense": lambda q, k, v: dense_attention(q, k, v),
           "tiled": lambda q, k, v: tiled_attention(q, k, v, 128, 128),
           "sdpa_default": lambda q, k, v: sdpa(q, k, v)}
    for b in BACKENDS:
        out[f"sdpa_{b}"] = (lambda b: (lambda q, k, v: sdpa(q, k, v, backend=b)))(b)
    return out


def run_fwd_bwd(fn, q, k, v, do):
    q, k, v = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    o = fn(q, k, v)
    o.backward(do)
    return o.detach(), [t.grad.detach() for t in (q, k, v)]


def errs(o, g, ro, rg):
    def e(a, b):
        a, b = a.float(), b.float()
        return {"max_abs": float((a - b).abs().max()), "rel_fro": float((a - b).norm() / b.norm().clamp(min=1e-30)),
                "finite": bool(torch.isfinite(a).all())}
    return {"out": e(o, ro), "dq": e(g[0], rg[0]), "dk": e(g[1], rg[1]), "dv": e(g[2], rg[2])}


def timed(fn, reps, warm, backward, q, k, v, do):
    if backward:
        qq, kk, vv = (t.detach().clone().requires_grad_(True) for t in (q, k, v))

        def step():
            o = fn(qq, kk, vv)
            o.backward(do)
            qq.grad = kk.grad = vv.grad = None
    else:
        def step():
            with torch.no_grad():
                fn(q, k, v)
    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        a.record()
        step()
        b.record()
    torch.cuda.synchronize()
    ts = [a.elapsed_time(b) for a, b in ev]
    # memory of one call
    free_cuda()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    step()
    torch.cuda.synchronize()
    return {"ms_median": float(torch.tensor(ts).median()), "ms_mean": float(torch.tensor(ts).mean()), "ms_all": ts, "reps": reps,
            "warmup": warm, "peak_alloc_mb": (torch.cuda.max_memory_allocated() - base) / 2**20,
            "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20}


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    Ls = [256, 512, 1024] if a.smoke else [256, 512, 1024, 2048, 4096, 8192]
    reps, warm = (3, 1) if a.smoke else (10, 3)
    rows, backends = [], []
    for dtype in (torch.float32, torch.float16):
        dn = str(dtype).split(".")[-1]
        for L in Ls:
            q, k, v, do = make(L, dtype)
            q32, k32, v32, do32 = (t.float() for t in (q, k, v, do))
            ref_kind = "dense_fp32"
            try:
                ro, rg = run_fwd_bwd(lambda a_, b_, c_: dense_attention(a_, b_, c_), q32, k32, v32, do32)
            except Exception as e:
                if not is_oom(e):
                    raise
                free_cuda()
                ref_kind = "tiled_fp32 (dense FP32 reference out of memory)"
                ro, rg = run_fwd_bwd(lambda a_, b_, c_: tiled_attention(a_, b_, c_, 256, 256), q32, k32, v32, do32)
            free_cuda()
            try:
                lab, names = detect_sdpa_backend(q, k, v)
            except Exception as e:
                lab, names = f"error: {e}", []
            backends.append({"dtype": dn, "L": L, "default_backend": lab, "ops": names})
            for name, fn in impls().items():
                row = {"impl": name, "dtype": dn, "L": L, "reference": ref_kind}
                try:
                    o, g = run_fwd_bwd(fn, q, k, v, do)
                    row["error"] = errs(o, g, ro, rg)
                    del o, g
                    free_cuda()
                    row["fwd"] = timed(fn, reps, warm, False, q, k, v, do)
                    free_cuda()
                    row["fwd_bwd"] = timed(fn, reps, warm, True, q, k, v, do)
                    row["status"] = "ok"
                except Exception as e:
                    row["status"] = "oom" if is_oom(e) else "unsupported"
                    row["message"] = str(e).split("\n")[0][:300]
                free_cuda()
                rows.append(row)
                log(f"{dn} L={L} {name}: {row['status']} " + (f"fwd {row['fwd']['ms_median']:.2f} ms, fwd+bwd {row['fwd_bwd']['ms_median']:.2f} ms, "
                                                             f"out err {row['error']['out']['max_abs']:.2e}" if row["status"] == "ok" else row.get("message", "")))
            del ro, rg, q, k, v, do, q32, k32, v32, do32
            free_cuda()
            jdump({"rows": rows, "backends": backends}, str(OUT / "bench.json"))

    # ---------------- tile-size sweep, causality, edge cases
    checks = {"tile_sweep": [], "causality": [], "edge": []}
    for dtype in (torch.float32, torch.float16):
        dn = str(dtype).split(".")[-1]
        for L in [256, 1000]:
            q, k, v, _ = make(L, dtype, seed=7)
            ref = dense_attention(q.float(), k.float(), v.float())
            for bq, bk in [(32, 32), (64, 128), (128, 64), (128, 128), (256, 256)]:
                o = tiled_attention(q, k, v, bq, bk)
                checks["tile_sweep"].append({"dtype": dn, "L": L, "block_q": bq, "block_k": bk,
                                             "max_abs_vs_dense_fp32": float((o.float() - ref).abs().max()),
                                             "tile_scores_elems": B * H * bq * bk, "dense_scores_elems": B * H * L * L})
            i0 = L // 2
            q2, k2, v2 = q.clone(), k.clone(), v.clone()
            k2[:, :, i0 + 1:] += torch.randn_like(k2[:, :, i0 + 1:]) * 5
            v2[:, :, i0 + 1:] += torch.randn_like(v2[:, :, i0 + 1:]) * 5
            for name, fn in impls().items():
                try:
                    with torch.no_grad():
                        d = (fn(q, k, v)[:, :, :i0 + 1].float() - fn(q2, k2, v2)[:, :, :i0 + 1].float()).abs().max()
                    checks["causality"].append({"impl": name, "dtype": dn, "L": L, "max_change_at_or_before_i0": float(d)})
                except Exception as e:
                    checks["causality"].append({"impl": name, "dtype": dn, "L": L, "status": "unsupported", "message": str(e)[:200]})
        # extreme scores: scale q and k by c
        q, k, v, _ = make(512, dtype, seed=11)
        for c in [1, 10, 30, 100]:
            ref = dense_attention((q.float() * c), (k.float() * c), v.float())
            for name, fn in impls().items():
                try:
                    with torch.no_grad():
                        o = fn((q.float() * c).to(dtype), (k.float() * c).to(dtype), v)
                    checks["edge"].append({"case": f"scores x{c * c}", "impl": name, "dtype": dn, "finite": bool(torch.isfinite(o).all()),
                                           "max_abs_vs_fp32": float((o.float() - ref).nan_to_num(1e9).abs().max())})
                except Exception as e:
                    checks["edge"].append({"case": f"scores x{c * c}", "impl": name, "dtype": dn, "status": "unsupported", "message": str(e)[:200]})
        # fully masked query rows via an explicit boolean mask (rows 0..3 attend to nothing)
        L = 256
        q, k, v, _ = make(L, dtype, seed=13)
        mask = torch.ones(L, L, dtype=torch.bool, device="cuda").tril()
        mask[:4] = False
        for name, fn in [("dense", lambda: dense_attention(q, k, v, mask=mask, causal=False)),
                         ("tiled", lambda: tiled_attention(q, k, v, 64, 64, causal=False, mask=mask)),
                         ("sdpa_default", lambda: sdpa(q, k, v, mask=mask, causal=False)),
                         ("sdpa_math", lambda: sdpa(q, k, v, backend="math", mask=mask, causal=False)),
                         ("sdpa_efficient", lambda: sdpa(q, k, v, backend="efficient", mask=mask, causal=False))]:
            try:
                with torch.no_grad():
                    o = fn()
                checks["edge"].append({"case": "all-masked rows 0-3", "impl": name, "dtype": dn,
                                       "masked_rows_finite": bool(torch.isfinite(o[:, :, :4]).all()),
                                       "masked_rows_abs_max": float(o[:, :, :4].float().nan_to_num(float('nan')).abs().max()),
                                       "other_rows_finite": bool(torch.isfinite(o[:, :, 4:]).all())})
            except Exception as e:
                checks["edge"].append({"case": "all-masked rows 0-3", "impl": name, "dtype": dn, "status": "unsupported", "message": str(e)[:200]})
    jdump({"rows": rows, "backends": backends, "checks": checks, "env": env_info(), "shape": {"B": B, "H": H, "d": D},
           "notes": {"dense": "QK^T in input dtype, softmax in FP32 with max subtraction, explicit L x L scores",
                     "tiled": "pure-PyTorch loops over 128x128 tiles, FP32 tile scores/accumulators; backward via autograd keeps every tile's "
                              "intermediates, so it is NOT a fused FlashAttention kernel",
                     "timing": "CUDA events, median of reps after warmup; fwd = no_grad forward, fwd_bwd = forward + backward(dO)",
                     "memory": "peak allocated above the inputs for one call; reserved = allocator high-water mark"},
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}, str(OUT / "bench.json"))
    log("partA done")


if __name__ == "__main__":
    main()

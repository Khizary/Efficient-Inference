import json
import os
import random
import time

import numpy as np
import torch

SEED = 6304


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seed_all(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def jdump(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_default)
    os.replace(tmp, path)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    return str(o)


def jload(path):
    with open(path) as f:
        return json.load(f)


def jsonl_write(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=_default) + "\n")
    os.replace(tmp, path)


def jsonl_read(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


class JsonlLog:
    """append-only jsonl, flushed every line so a killed session keeps its logs"""

    def __init__(self, path, fresh=True):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.f = open(path, "w" if fresh else "a")

    def write(self, d):
        self.f.write(json.dumps(d, default=_default) + "\n")
        self.f.flush()


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    """CUDA-synchronised wall timer: with Timer() as t: ...; t.s"""

    def __enter__(self):
        sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        sync()
        self.s = time.perf_counter() - self.t0


def gpu_mem():
    if not torch.cuda.is_available():
        return {}
    return {"peak_alloc_gb": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30}


def reset_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def free_cuda():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def deadline():
    d = os.environ.get("PA4_DEADLINE")
    return float(d) if d else None


def past_deadline(margin=0.0):
    d = deadline()
    return d is not None and time.time() + margin > d


def autocast_on():
    try:
        return torch.is_autocast_enabled("cuda")
    except TypeError:
        return torch.is_autocast_enabled()


def load_causal_lm(name, dtype=torch.float16, revision=None, device="cuda"):
    """fp16 + SDPA; handles the torch_dtype -> dtype rename in transformers 4.56"""
    import transformers
    from transformers import AutoModelForCausalLM

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kw = {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}
    if revision:
        kw["revision"] = revision
    m = AutoModelForCausalLM.from_pretrained(name, attn_implementation="sdpa", **kw).to(device).eval()
    assert next(m.parameters()).dtype == dtype, f"model loaded as {next(m.parameters()).dtype}, wanted {dtype}"
    # never inherit sampling defaults (Qwen instruct ships repetition_penalty=1.1, top_k=20, ...)
    gc = m.generation_config
    gc.repetition_penalty, gc.top_k, gc.top_p, gc.temperature = 1.0, 0, 1.0, 1.0
    return m


def env_info(model=None):
    import platform

    import transformers

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "capability": [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())],
    }
    for mod in ["huggingface_hub", "datasets", "numpy", "scipy", "safetensors"]:
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    if model is not None:
        info["attn_implementation"] = model.config._attn_implementation
        info["model_dtype"] = str(next(model.parameters()).dtype)
    return info


def cuda_time(fn, reps=10, warmup=3):
    """median/mean/std seconds of fn() over reps after warmup, CUDA-synchronised per call"""
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    a = np.array(ts)
    return {"median_s": float(np.median(a)), "mean_s": float(a.mean()), "std_s": float(a.std()), "reps": reps,
            "warmup": warmup, "all_s": [float(x) for x in a]}

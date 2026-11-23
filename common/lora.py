"""Plain LoRA linear wrapper (adapted from our PA3 implementation).

W = W0 + (alpha / r) B A,  A in R^{r x d_in} ~ kaiming-uniform (PEFT default), B = 0. Frozen FP16 base, FP32 factors.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.utils import autocast_on

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, A_init):
        super().__init__()
        self.base = base
        self.r, self.alpha, self.scaling = r, alpha, alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(A_init.to(dev, torch.float32).clone())
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))

    def forward(self, x):
        out = self.base(x)
        h = x if autocast_on() else x.to(self.lora_A.dtype)
        return out + (F.linear(F.linear(h, self.lora_A), self.lora_B) * self.scaling).to(out.dtype)


def init_A(shape, gen):
    bound = 1.0 / math.sqrt(shape[1])
    return (torch.rand(shape, generator=gen) * 2 - 1) * bound


def inject_lora(model, r=8, alpha=16, seed=6304, targets=TARGETS):
    """replace target linears in deterministic module order; A from a CPU generator seeded with `seed`"""
    for p in model.parameters():
        p.requires_grad_(False)
    gen = torch.Generator().manual_seed(seed)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.split(".")[-1] in targets]
    for n in names:
        mod = model.get_submodule(n)
        parent = model.get_submodule(n.rsplit(".", 1)[0])
        setattr(parent, n.rsplit(".", 1)[1], LoRALinear(mod, r, alpha, init_A((r, mod.in_features), gen)))
    return names


def lora_modules(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def lora_params(model):
    return [p for m in lora_modules(model).values() for p in (m.lora_A, m.lora_B)]


def factors(model):
    out = {}
    for n, m in lora_modules(model).items():
        out[n + ".lora_A"] = m.lora_A.detach().float().cpu().contiguous()
        out[n + ".lora_B"] = m.lora_B.detach().float().cpu().contiguous()
    return out


@torch.no_grad()
def merge_factors(model, fac, scaling):
    """W <- W0 + scaling B A on a fresh backbone (FP32 product, cast back to the model dtype)"""
    names = sorted({k.rsplit(".", 1)[0] for k in fac})
    for n in names:
        lin = model.get_submodule(n)
        A = fac[n + ".lora_A"].to(lin.weight.device, torch.float32)
        B = fac[n + ".lora_B"].to(lin.weight.device, torch.float32)
        lin.weight.data = (lin.weight.data.float() + scaling * (B @ A)).to(lin.weight.dtype)
    return len(names)


def attach_factors(model, fac, r=8, alpha=16):
    """unmerged adapter model from saved factors"""
    gen = torch.Generator().manual_seed(0)
    names = sorted({k.rsplit(".", 1)[0] for k in fac})
    for n in names:
        mod = model.get_submodule(n)
        new = LoRALinear(mod, r, alpha, init_A((r, mod.in_features), gen))
        new.lora_A.data.copy_(fac[n + ".lora_A"])
        new.lora_B.data.copy_(fac[n + ".lora_B"])
        parent = model.get_submodule(n.rsplit(".", 1)[0])
        setattr(parent, n.rsplit(".", 1)[1], new)
    for p in model.parameters():
        p.requires_grad_(False)
    return model

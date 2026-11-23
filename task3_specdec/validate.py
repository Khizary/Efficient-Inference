"""Task 3 Step 1: sampler validation.

python -m task3_specdec.validate toy            # CPU: 3-symbol Markov chi-square test, correct vs wrong sampler
python -m task3_specdec.validate real [--smoke] # GPU: tokenizer/template agreement, split prefill, cache rollback,
                                                #      bonus path, EOS, truncation, variable gamma, reproducibility
"""
import argparse
import itertools
import time

import numpy as np
import torch

from common.data import EOS_IDS, RESULTS, gsm8k, load_model, load_tokenizer, short_form, t3_test_prompts
from common.utils import env_info, jdump, log
from task3_specdec.spec import probs, speculative, target_only, verify

OUT = RESULTS / "task3" / "validation"

P0 = torch.tensor([0.5, 0.3, 0.2])
PT = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.3, 0.3, 0.4]])
Q0 = torch.tensor([0.2, 0.6, 0.2])
QT = torch.tensor([[0.2, 0.2, 0.6], [0.6, 0.2, 0.2], [0.1, 0.7, 0.2]])


def tp(prefix):
    return P0 if not prefix else PT[prefix[-1]]


def tq(prefix):
    return Q0 if not prefix else QT[prefix[-1]]


def toy_spec(gamma, n_len, gen, residual=True):
    out, rounds = [], 0
    while len(out) < n_len:
        g = min(gamma, n_len - len(out) - 1)
        xs = []
        qs = []
        for j in range(g):
            qd = tq(out + xs)
            xs.append(int(torch.multinomial(qd, 1, generator=gen)))
            qs.append(qd)
        p = torch.stack([tp(out + xs[:j]) for j in range(g + 1)])
        n, y, _ = verify(p, torch.stack(qs) if qs else None, torch.tensor(xs, dtype=torch.long), gen, residual)
        out += xs[:n] + [int(y)]
        rounds += 1
    return tuple(out[:n_len]), rounds


def toy(n=100000, strict=True):
    from scipy.stats import chisquare
    seqs = list(itertools.product(range(3), repeat=3))
    exact = np.array([float(P0[a] * PT[a, b] * PT[b, c]) for a, b, c in seqs])
    res = {"vocab": 3, "length": 3, "n": n, "target_init": P0.tolist(), "target_transition": PT.tolist(), "draft_init": Q0.tolist(),
           "draft_transition": QT.tolist(), "exact_joint": dict(zip(["".join(map(str, s)) for s in seqs], exact.tolist())),
           "min_expected_count": float(exact.min() * n), "runs": []}
    for name, gamma, residual in [("target_only", 0, True), ("spec_g1", 1, True), ("spec_g2", 2, True), ("spec_g4_truncated", 4, True),
                                  ("WRONG_residual_replaced_by_p_g2", 2, False)]:
        gen = torch.Generator().manual_seed(6304)
        t0 = time.time()
        counts = dict.fromkeys(seqs, 0)
        rounds = 0
        for _ in range(n):
            if gamma == 0:
                s = []
                for _ in range(3):
                    s.append(int(torch.multinomial(tp(s), 1, generator=gen)))
                s, r = tuple(s), 3
            else:
                s, r = toy_spec(gamma, 3, gen, residual)
            counts[s] += 1
            rounds += r
        obs = np.array([counts[s] for s in seqs])
        chi = chisquare(obs, exact / exact.sum() * obs.sum())
        res["runs"].append({"sampler": name, "gamma": gamma, "residual": residual, "chi2": float(chi.statistic), "dof": len(seqs) - 1,
                            "p_value": float(chi.pvalue), "rejected_at_0.01": bool(chi.pvalue < 0.01), "mean_rounds": rounds / n,
                            "empirical_joint": dict(zip(["".join(map(str, s)) for s in seqs], (obs / n).tolist())),
                            "max_abs_dev": float(np.abs(obs / n - exact).max()), "time_s": time.time() - t0})
        log(f"toy {name}: chi2 {chi.statistic:.1f} p {chi.pvalue:.3g}")
    ok = all(not r["rejected_at_0.01"] for r in res["runs"] if r["residual"]) and all(r["rejected_at_0.01"] for r in res["runs"] if not r["residual"])
    res["pass"] = ok
    jdump(res, str(OUT / "toy_markov.json"))
    assert ok or not strict, "toy sampler test failed"


def chat_ids(tok, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)


@torch.no_grad()
def real(smoke):
    tt, dt = load_tokenizer("target"), load_tokenizer("draft")
    target, draft = load_model("target"), load_model("draft")
    res = {"env": env_info(target)}
    prompts = [p["prompt"] for p in t3_test_prompts()] + [r["question"] for r in gsm8k("train")[:20]] + [x["input"] for x in short_form("train")[:20]]
    same = [chat_ids(tt, p) == chat_ids(dt, p) for p in prompts]
    res["tokenizer"] = {"n_prompts": len(prompts), "chat_ids_identical": all(same), "vocab_target": len(tt), "vocab_draft": len(dt),
                        "lm_head_rows_target": target.lm_head.weight.shape[0], "lm_head_rows_draft": draft.lm_head.weight.shape[0],
                        "eos_ids": list(EOS_IDS), "example_template": tt.apply_chat_template([{"role": "user", "content": "Q?"}], tokenize=False,
                                                                                            add_generation_prompt=True)}
    assert all(same) and target.lm_head.weight.shape[0] == draft.lm_head.weight.shape[0]
    tests = t3_test_prompts()
    sel = [tests[0], tests[1], tests[2], tests[60], tests[75], tests[95]][: (2 if smoke else 6)]
    # split prefill
    sp = []
    for t in sel:
        ids = chat_ids(tt, t["prompt"])
        x = torch.tensor([ids], device="cuda")
        for nm, m in [("target", target), ("draft", draft)]:
            full = m(input_ids=x).logits[0, -1].float()
            from transformers import DynamicCache
            c = DynamicCache()
            m(input_ids=x[:, :-1], past_key_values=c, use_cache=True)
            stp = m(input_ids=x[:, -1:], past_key_values=c, use_cache=True).logits[0, -1].float()
            sp.append({"id": t["id"], "model": nm, "max_abs_logit": float((full - stp).abs().max()), "argmax_equal": bool(full.argmax() == stp.argmax()),
                       "tv": float(0.5 * (probs(full) - probs(stp)).abs().sum())})
    res["split_prefill"] = sp
    # cache rollback / advancement: recorded verification and proposal distributions vs a fresh full forward
    cc = []
    for t in sel:
        ids = chat_ids(tt, t["prompt"])
        for gamma in (2, 4):
            gen = torch.Generator(device="cuda").manual_seed(6304)
            r = speculative(target, draft, ids, gamma, 48, gen, record=True)
            full_ids = torch.tensor([ids + r["tokens"]], device="cuda")
            tf = probs(target(input_ids=full_ids).logits[0])
            df = probs(draft(input_ids=full_ids).logits[0])
            # rows recorded after an EOS emitted mid-round predict tokens that were never output: compare emitted positions only
            et = [float(0.5 * (row - tf[len(ids) - 1 + k]).abs().sum()) for k, row in r["rec_target"] if k < r["n"]]
            ed = [float(0.5 * (row - df[len(ids) - 1 + k]).abs().sum()) for k, row in r["rec_draft"] if k < r["n"]]
            cc.append({"id": t["id"], "gamma": gamma, "n": r["n"], "rounds": r["rounds"], "full_accept_rounds": sum(x["accepted"] == x["g"] and x["g"] > 0 for x in r["round_log"]),
                       "target_rows": len(et), "target_tv_max": max(et), "target_tv_mean": float(np.mean(et)),
                       "draft_rows": len(ed), "draft_tv_max": max(ed) if ed else None, "draft_tv_mean": float(np.mean(ed)) if ed else None})
            log(f"cache check {t['id']} g={gamma}: target TV max {max(et):.2e}, draft TV max {max(ed) if ed else 0:.2e}")
    res["cache_consistency"] = cc
    # bonus path: draft = target -> (almost) every proposal accepted, bonus token every round
    bonus = []
    for t in sel[:2]:
        ids = chat_ids(tt, t["prompt"])
        gen = torch.Generator(device="cuda").manual_seed(6305)
        r = speculative(target, target, ids, 4, 40, gen, record=True)
        full_ids = torch.tensor([ids + r["tokens"]], device="cuda")
        tf = probs(target(input_ids=full_ids).logits[0])
        et = [float(0.5 * (row - tf[len(ids) - 1 + k]).abs().sum()) for k, row in r["rec_target"] if k < r["n"]]
        bonus.append({"id": t["id"], "accepted_over_examined": r["accepted"] / max(1, r["examined"]),
                      "full_accept_rounds": sum(x["accepted"] == x["g"] and x["g"] > 0 for x in r["round_log"]), "rounds": r["rounds"],
                      "target_tv_max": max(et)})
    res["bonus_path_draft_equals_target"] = bonus
    # EOS, truncation, one-token rounds, variable gamma, reproducibility
    misc = []
    short = [t for t in tests if t["domain"] == "short"][:3]
    for t in short:
        ids = chat_ids(tt, t["prompt"])
        gen = torch.Generator(device="cuda").manual_seed(1)
        r = speculative(target, draft, ids, 4, 64, gen)
        misc.append({"case": "eos", "id": t["id"], "n": r["n"], "last_is_eos": r["eos"], "eos_count": sum(x in EOS_IDS for x in r["tokens"]),
                     "text": tt.decode(r["tokens"])})
    ids = chat_ids(tt, tests[0]["prompt"])
    for mx in (1, 2, 3, 5):
        for gamma in (1, 2, 3, 4, 6):
            gen = torch.Generator(device="cuda").manual_seed(mx * 10 + gamma)
            r = speculative(target, draft, ids, gamma, mx, gen, ignore_eos=True)
            misc.append({"case": "truncation", "max_new": mx, "gamma": gamma, "n": r["n"], "ok": r["n"] == mx,
                         "proposal_lengths": [x["g"] for x in r["round_log"]]})
    a = speculative(target, draft, ids, 4, 32, torch.Generator(device="cuda").manual_seed(9))["tokens"]
    b = speculative(target, draft, ids, 4, 32, torch.Generator(device="cuda").manual_seed(9))["tokens"]
    misc.append({"case": "reproducible_same_seed", "equal": a == b})
    tgt = target_only(target, ids, 32, torch.Generator(device="cuda").manual_seed(9))
    misc.append({"case": "target_only_reference", "n": tgt["n"], "target_passes": tgt["target_passes"]})
    misc.append({"case": "padding", "note": "the sampler runs one sequence at a time (batch 1), so no padding tokens enter either cache"})
    res["misc"] = misc
    res["pass"] = {"split_prefill": all(x["argmax_equal"] for x in sp), "cache_tv_max_below_0.05_fp16": all(x["target_tv_max"] < 5e-2 and (x["draft_tv_max"] or 0) < 5e-2 for x in cc),
                   "split_prefill_tv_max": max(x["tv"] for x in sp),
                   "truncation": all(x["ok"] for x in misc if x["case"] == "truncation"),
                   "eos": all(x["last_is_eos"] and x["eos_count"] == 1 for x in misc if x["case"] == "eos"),
                   "reproducible": a == b}
    jdump(res, str(OUT / "real_checks.json"))
    log(f"real checks: {res['pass']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["toy", "real"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.cmd == "toy":
        toy(2000, strict=False) if a.smoke else toy(100000)
    else:
        real(a.smoke)


if __name__ == "__main__":
    main()

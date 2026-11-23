"""Task 3 prefix banks and Step 5 distribution comparison on common prefixes.

python -m task3_specdec.banks supplied [--smoke]      # course setup_data.py --prefix-banks (teacher, original_draft)
python -m task3_specdec.banks spec [--smoke]          # exact speculative sampling, original draft, gamma=4
python -m task3_specdec.banks student --run off_s6304 # a trained student's own rollouts (merged checkpoint)
python -m task3_specdec.banks align [--smoke]         # fwd/rev KL, TV, greedy agreement, 1-TV for every draft x bank

Every bank uses the course rule for positions: per prompt, 8/8/16 positions sampled from response positions [1,16],
[17,32], [33,64] and 16 from [65,192] with random.Random(f"PA4-banks-v1:6304:{prompt_id}:{bank}"); a record at
position t holds the response prefix of length t-1 and the metrics compare p(.|prefix) with q(.|prefix).

Note on the supplied script: it calls generate(temperature=1, top_p=1, top_k=0) but inherits repetition_penalty=1.1
from the Qwen2.5-Instruct generation_config, which would make the "teacher" bank differ from the temperature-1 target
law. We run it unchanged except that the loaded models' generation_config.repetition_penalty is reset to 1.0.
"""
import argparse
import csv
import gzip
import importlib.util
import os
import random

import torch

from common.data import DATA_REPO, OUTPUTS, RESULTS, load_model, load_tokenizer, prefix_banks, records, t3_test_prompts
from common.utils import env_info, jdump, log
from task3_specdec.distill import chat_ids, load_draft
from task3_specdec.spec import speculative, target_only

BANKS = OUTPUTS / "task3" / "banks"
OUT = RESULTS / "task3" / "alignment"
DRAFTS = ["original", "off_s6304", "off_s6305", "on_s6304", "on_s6305"]
BINS = [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]


def positions(seq, pid, bank):
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{bank}")
    out = []
    for lo, hi, n in BINS:
        cand = list(range(lo, min(hi, len(seq)) + 1))
        out.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return out


def to_records(seq, p, bank, seed, extra=None):
    return [dict(prompt_id=p["id"], domain=p["domain"], bank=bank, position=pos, prompt=p["prompt"], response_prefix_token_ids=seq[:pos - 1],
                 source_length=len(seq), source_generation_seed=seed, **(extra or {})) for pos in positions(seq, p["id"], bank)]


def save_bank(name, recs, full):
    os.makedirs(BANKS, exist_ok=True)
    with gzip.open(BANKS / f"{name}.jsonl.gz", "wt") as f:
        for r in recs:
            f.write(__import__("json").dumps(r) + "\n")
    jdump(full, str(BANKS / f"{name}_sequences.json"))


def supplied(smoke):
    dest = DATA_REPO / "data/prefix_banks/prefix_banks_locked.jsonl.gz"
    if dest.exists():
        log("supplied banks exist")
        return
    import transformers
    orig = transformers.AutoModelForCausalLM
    seen = []

    class Patched:
        @staticmethod
        def from_pretrained(*a, **kw):
            m = orig.from_pretrained(*a, **kw)
            seen.append({"model": a[0] if a else kw.get("pretrained_model_name_or_path"), "repetition_penalty_before": m.generation_config.repetition_penalty})
            m.generation_config.repetition_penalty = 1.0
            orig_generate = m.generate

            def generate(*ga, generator=None, **gkw):
                # transformers 4.57.1 rejects generate(generator=...): seed the global RNGs from it instead
                if generator is not None:
                    torch.manual_seed(generator.initial_seed())
                    torch.cuda.manual_seed_all(generator.initial_seed())
                return orig_generate(*ga, **gkw)

            m.generate = generate
            return m

    transformers.AutoModelForCausalLM = Patched
    spec = importlib.util.spec_from_file_location("setup_data", DATA_REPO / "scripts/setup_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.prefix_banks(mod.revisions(False), overwrite=False, limit=2 if smoke else None)
    transformers.AutoModelForCausalLM = orig
    jdump({"patched_generation_config": seen, "script": "scripts/setup_data.py --prefix-banks (course repo)", "smoke": smoke,
           "deviations": ["repetition_penalty reset 1.1 -> 1.0 so the teacher bank is the temperature-1 target law",
                          "generate(generator=...) is rejected by transformers 4.57.1; the same per-prompt seed is applied with "
                          "torch.manual_seed / cuda.manual_seed_all before each generate call instead"]},
          str(RESULTS / "task3" / "banks_supplied_provenance.json"))


def spec_bank(smoke):
    name = "exact_spec_original_gamma4"
    if (BANKS / f"{name}.jsonl.gz").exists():
        return
    target, draft = load_model("target"), load_model("draft")
    tok = load_tokenizer("target")
    prompts = t3_test_prompts()[:2] if smoke else t3_test_prompts()
    recs, full = [], {}
    for j, p in enumerate(prompts):
        seed = 6304 + 10007 * j + 777
        r = speculative(target, draft, chat_ids(tok, p["prompt"]), 4, 192, torch.Generator(device="cuda").manual_seed(seed), timing=False)
        recs += to_records(r["tokens"], p, name, seed)
        full[p["id"]] = {"tokens": r["tokens"], "accepted": r["accepted"], "examined": r["examined"], "eos": r["eos"]}
        if j % 20 == 0:
            log(f"spec bank {j}/{len(prompts)}")
    save_bank(name, recs, full)


def student_bank(run, smoke):
    name = f"student_{run}"
    if (BANKS / f"{name}.jsonl.gz").exists():
        return
    model = load_draft(run)
    tok = load_tokenizer("draft")
    prompts = t3_test_prompts()[:2] if smoke else t3_test_prompts()
    recs, full = [], {}
    for j, p in enumerate(prompts):
        seed = 6304 + 10007 * j + 4242
        r = target_only(model, chat_ids(tok, p["prompt"]), 192, torch.Generator(device="cuda").manual_seed(seed))
        recs += to_records(r["tokens"], p, name, seed, {"producer": f"merged checkpoint {run}"})
        full[p["id"]] = {"tokens": r["tokens"], "eos": r["eos"]}
    save_bank(name, recs, full)


def load_all_banks(smoke):
    banks = {}
    for r in prefix_banks():
        banks.setdefault(r["bank"], []).append(r)
    for f in sorted(BANKS.glob("*.jsonl.gz")):
        for r in records(f):
            banks.setdefault(r["bank"], []).append(r)
    return banks


@torch.no_grad()
def align(smoke):
    tok = load_tokenizer("target")
    target = load_model("target")
    drafts = {d: load_draft(d) for d in DRAFTS if d == "original" or (OUTPUTS / "task3" / "merged" / d).exists()}
    meta = {p["id"]: p for p in t3_test_prompts()}
    banks = load_all_banks(smoke)
    os.makedirs(OUT, exist_ok=True)
    fields = ["bank", "prompt_id", "domain", "sub", "position", "draft", "fkl", "rkl", "tv", "agree", "exp_accept", "target_entropy",
              "next_token_target_logp", "next_token_draft_logp"]
    f = gzip.open(OUT / "common_prefix_metrics.csv.gz", "wt", newline="")
    w = csv.writer(f)
    w.writerow(fields)
    examples, n_rows, checks = [], 0, {}
    for bank, recs in sorted(banks.items()):
        by = {}
        for r in recs:
            by.setdefault(r["prompt_id"], []).append(r)
        bad = 0
        for pid, rs in sorted(by.items()):
            rs.sort(key=lambda r: r["position"])
            longest = rs[-1]["response_prefix_token_ids"]
            bad += sum(r["response_prefix_token_ids"] != longest[:len(r["response_prefix_token_ids"])] for r in rs)
            prompt = chat_ids(tok, rs[0]["prompt"])
            ids = torch.tensor([prompt + longest], device="cuda")
            pos = [r["position"] for r in rs]
            idx = torch.tensor([len(prompt) + p - 2 for p in pos], device="cuda")
            nxt = [longest[p - 1] if p - 1 < len(longest) else -1 for p in pos]
            lt = torch.log_softmax(target.lm_head(target.model(input_ids=ids).last_hidden_state[0, idx]).float(), -1)
            pt = lt.exp()
            ent = -(pt * lt).sum(-1)
            nt = torch.tensor([max(x, 0) for x in nxt], device="cuda")
            for dn, dm in drafts.items():
                ld = torch.log_softmax(dm.lm_head(dm.model(input_ids=ids).last_hidden_state[0, idx]).float(), -1)
                pd = ld.exp()
                fkl = (pt * (lt - ld)).sum(-1)
                rkl = (pd * (ld - lt)).sum(-1)
                tv = 0.5 * (pt - pd).abs().sum(-1)
                agree = lt.argmax(-1) == ld.argmax(-1)
                ntl, ndl = lt.gather(1, nt[:, None])[:, 0], ld.gather(1, nt[:, None])[:, 0]
                for i, p in enumerate(pos):
                    w.writerow([bank, pid, meta[pid]["domain"], meta[pid]["sub"], p, dn, f"{fkl[i]:.6g}", f"{rkl[i]:.6g}", f"{tv[i]:.6g}", int(agree[i]),
                                f"{1 - tv[i]:.6g}", f"{ent[i]:.6g}", f"{ntl[i]:.6g}" if nxt[i] >= 0 else "", f"{ndl[i]:.6g}" if nxt[i] >= 0 else ""])
                    n_rows += 1
                if bank == "teacher" and dn != "original":
                    top = tv.topk(min(2, len(pos))).indices.tolist()
                    for i in top:
                        p = pos[i]
                        tail = longest[max(0, p - 1 - 24):p - 1]
                        examples.append({"draft": dn, "prompt_id": pid, "position": p, "tv": float(tv[i]), "prefix_tail": tok.decode(tail),
                                         "target_top5": [(tok.decode([int(t)]), float(v)) for v, t in zip(*pt[i].topk(5))],
                                         "draft_top5": [(tok.decode([int(t)]), float(v)) for v, t in zip(*pd[i].topk(5))]})
        checks[bank] = {"prompts": len(by), "records": len(recs), "non_prefix_records": bad}
        log(f"aligned bank {bank}: {len(by)} prompts, {len(recs)} records")
    f.close()
    examples.sort(key=lambda e: -e["tv"])
    jdump({"banks": checks, "drafts": list(drafts), "rows": n_rows, "env": env_info(target),
           "metric_defs": {"fkl": "KL(p_target || q_draft)", "rkl": "KL(q_draft || p_target)", "tv": "0.5 sum |p - q|",
                           "agree": "argmax p == argmax q", "exp_accept": "1 - TV (expected one-token acceptance)"}},
          str(OUT / "summary.json"))
    jdump(examples[:60], str(OUT / "disagreements.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["supplied", "spec", "student", "align"])
    ap.add_argument("--run")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"supplied": lambda: supplied(a.smoke), "spec": lambda: spec_bank(a.smoke), "student": lambda: student_bank(a.run, a.smoke),
     "align": lambda: align(a.smoke)}[a.cmd]()


if __name__ == "__main__":
    main()

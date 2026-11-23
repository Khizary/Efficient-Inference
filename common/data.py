"""Paths and loaders for the course data repository (github.com/AbDu11aHHH/atml-pa4-datasets).

The repository is expected at $PA4_DATA_REPO (default: ./data_repo). Its `data/local_source_revisions.json`
pins every Hugging Face dataset/model commit used here.
"""
import gzip
import json
import os
from pathlib import Path

DATA_REPO = Path(os.environ.get("PA4_DATA_REPO", "data_repo"))
PUBLIC = DATA_REPO / "data/public_locked"
RESULTS = Path(os.environ.get("PA4_RESULTS", "results"))
OUTPUTS = Path(os.environ.get("PA4_OUTPUTS", "outputs"))  # large artefacts, not committed

MODELS = {"base": "Qwen/Qwen2.5-1.5B", "target": "Qwen/Qwen2.5-1.5B-Instruct", "draft": "Qwen/Qwen2.5-0.5B-Instruct"}
REV_KEY = {"base": "model_base", "target": "model_target", "draft": "model_draft"}
EOS_IDS = (151645, 151643)  # <|im_end|>, <|endoftext|> (Qwen2.5-Instruct generation_config)


def records(path):
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def revisions():
    return json.loads((DATA_REPO / "data/local_source_revisions.json").read_text())["revisions"]


def model_rev(key):
    return revisions()[REV_KEY[key]]


def load_model(key, **kw):
    from common.utils import load_causal_lm
    return load_causal_lm(MODELS[key], revision=model_rev(key), **kw)


def load_tokenizer(key):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODELS[key], revision=model_rev(key), use_fast=True)


# ---------------- Task 1 ----------------
def t1_windows(name):
    """name in {wikitext2_test, c4_validation}: token windows with score_target_offsets [1, n+1]"""
    return records(PUBLIC / f"{name}_windows_locked.jsonl.gz")


def t1_calibration():
    return records(PUBLIC / "c4_calibration_locked.jsonl.gz")


def t1_development():
    return records(PUBLIC / "c4_development_locked.jsonl.gz")


def t1_hellaswag():
    rows = records(PUBLIC / "hellaswag_val_locked.jsonl.gz")
    return sorted(rows, key=lambda r: r["order"])


# ---------------- Task 2 ----------------
def mqar_split(split):
    return records(DATA_REPO / f"data/mqar/mqar_{split}.jsonl.gz")


def kv_cases():
    return records(DATA_REPO / "data/kv_retrieval/kv_retrieval_cases.jsonl.gz")


# ---------------- Task 3 ----------------
def gsm8k(split):
    """split in {train, test}; locked rows if setup_data --public was run, otherwise loaded at the pinned revision"""
    p = PUBLIC / f"gsm8k_{split}_locked.jsonl.gz"
    if p.exists():
        rows = sorted(records(p), key=lambda r: r["order"])
        return [dict(order=r["order"], row_index=r["source_row_index"], **r["example"]) for r in rows]
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split, revision=revisions()["gsm8k"])
    man = records(DATA_REPO / f"data/public_manifests/gsm8k_{split}_ids.jsonl")
    return [dict(order=m["order"], row_index=m["row_index"], **ds[m["row_index"]]) for m in man]


def short_form(split):
    return records(DATA_REPO / f"data/short_form/short_{split}.jsonl")


def t3_test_prompts():
    """the 120 held-out prompts with the same ids the prefix-bank script uses"""
    out = [dict(id=f'GSM8K-{r["order"]:04d}', prompt=r["question"], domain="math", sub="math",
                answer=r["answer"].split("####")[-1].strip().replace(",", "")) for r in gsm8k("test")]
    out += [dict(id=x["id"], prompt=x["input"], domain="short", sub=x["split"], answer=x["answer"], family=x["family"])
            for x in short_form("test")]
    return out


def prefix_banks():
    return records(DATA_REPO / "data/prefix_banks/prefix_banks_locked.jsonl.gz")

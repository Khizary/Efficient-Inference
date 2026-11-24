# ATML PA4 - Model Compression, Efficient Attention / KV Memory, and Speculative Decoding

Code, configurations, selection IDs and machine-readable per-condition / per-example results for ATML PA4:

- **Task 1**: magnitude / Wanda / nonuniform (OWL- or error-based) pruning, a 2:4 Wanda mask, RTN / AWQ-style / mixed-precision
  weight quantization of `Qwen/Qwen2.5-1.5B`, with perplexity (WikiText-2, C4), zero-shot HellaSwag, storage and latency.
- **Task 2**: (A) dense, tiled online-softmax and PyTorch SDPA attention; (B) MQAR with dense, sliding-window, local/dilated,
  ELU+1 linear and a byte-matched local+linear hybrid; (C) KV-cache eviction, INT4 layouts and an FP16/INT2 hybrid on
  `Qwen/Qwen2.5-1.5B-Instruct` at a matched per-prompt byte budget.
- **Task 3**: exact speculative sampling, off- and on-policy LoRA distillation of `Qwen/Qwen2.5-0.5B-Instruct` towards
  `Qwen/Qwen2.5-1.5B-Instruct`, common-prefix alignment, speculative benchmarks and a cost model.

## Setup

All GPU work ran on Kaggle (GPU T4 x2, FP16) with the Kaggle image's PyTorch plus the pinned packages in `requirements.txt`
(`transformers==4.57.1`, `huggingface_hub==0.36.2`). Exact versions, CUDA device and attention backend are recorded in
every result file (`env`).

Data come from the course repository [atml-pa4-datasets](https://github.com/AbDu11aHHH/atml-pa4-datasets) at commit
`6a0a9ec9da7ef3d313ee3036cfec493886723644`, cloned to `data_repo/`. The Hugging Face snapshots are pinned in
`results/provenance/local_source_revisions.json` (copy it to `data_repo/data/` before running `setup_data.py`).

```bash
git clone https://github.com/AbDu11aHHH/atml-pa4-datasets data_repo && git -C data_repo checkout 6a0a9ec9
cp results/provenance/local_source_revisions.json data_repo/data/
pip install -r requirements.txt
python data_repo/scripts/setup_data.py --public          # Task 1 windows, HellaSwag, GSM8K
python -m task3_specdec.banks supplied                   # course --prefix-banks (see deviations)
```

## Reproducing

Every script fixes seed 6304 (Task 2B/3 also 6305/6306 where the brief asks). The Kaggle runner executes the same commands
in dependency-aware queues (one per GPU + one CPU queue) and skips finished jobs/conditions (`kaggle_jobs/`):
`python kaggle_jobs/build_notebooks.py --role t12|t3` builds a self-contained notebook (code embedded as a tarball).

```bash
# Task 1 (one GPU)
python -m task1_compress.run --stage prune     # FP16 baseline, P1/P2 at 25/50/75 %, Wanda score stats, 2:4
python -m task1_compress.run --stage p3        # dev-set selection of the nonuniform allocation, then P3 at 50/75 %
python -m task1_compress.run --stage quant     # Q1 RTN and Q2 AWQ-style at 8/4/3 bits, fold check
python -m task1_compress.run --stage q3        # AWQ sensitivities at 2/3/4/8 bits, knapsack allocations, Q3
# Task 2
python -m task2_attention.partA
python -m task2_attention.mqar data && python -m task2_attention.mqar train && python -m task2_attention.mqar sweep
python -m task2_attention.partC run && python -m task2_attention.partC bench
# Task 3
python -m task3_specdec.validate toy && python -m task3_specdec.validate real
python -m task3_specdec.banks spec
python -m task3_specdec.distill train --method off --seed 6304     # also on / 6305
python -m task3_specdec.distill merge --run off_s6304
python -m task3_specdec.banks student --run off_s6304
python -m task3_specdec.banks align
python -m task3_specdec.bench spec --draft original                # and each merged run
python -m task3_specdec.bench quality --model target               # and original + merged runs
python -m task3_specdec.bench unmerged --run off_s6304
# report tables / figures (CPU)
python -m analysis.task1 && python -m analysis.task2 && python -m analysis.task3 && python -m analysis.report_tables
```

## Results layout

| Path | Contents |
| --- | --- |
| `results/task1/` | `setup.json` (revisions, enumeration checks, calibration/dev row IDs, prompt format), `conds/<cond>.json` (quality, dev PPL, layer errors, storage, latency, continuations), `per_example/<cond>.json.gz` (per-window NLL, per-HellaSwag candidate log-likelihoods), `selection_{p3,q3}.json`, `q3_sensitivity.json`, `wanda_score_stats.json`, `awq_fold_check.json` |
| `results/task2/partA/` | `bench.json` (errors, timing, memory, dispatched backend, causality/edge checks) |
| `results/task2/partB/` | `data_checks.json`, `runs/<model>_s<seed>.json` (curves, test by K/regime/distance bin, test-time mask controls), `per_query/*.npz`, `sweep.json` |
| `results/task2/partC/` | `c1_checks.json`, `per_prompt.jsonl` (180 prompts x 6 policies), `aligned_generations.jsonl`, `score_profile_example.json`, `pack_bench.json` |
| `results/task3/` | `validation/`, `distill/` (per-update logs, per-presentation logs with response IDs, cost summaries, merge checks), `alignment/` (per-prefix metrics CSV), `bench/` (per-run speculative + target-only measurements, step costs), `quality/` |
| `results/tables/`, `results/figures/` | everything used in the report |
| `results/logs/` | per-job Kaggle logs |

## Implementation notes and deviations

- **Task 1 storage**: packed codes are counted at exactly b bits per weight (row-major, byte-aligned per matrix), plus an FP16 scale
  and a uint8 zero-point per 128-column group; AWQ's o_proj compensation scales (FP16, 1,536 per block) are counted because they
  cannot be folded into v_proj under GQA. The quantized and pruned models are evaluated as dense FP16 weights (fake quantization /
  zeros); no low-bit or sparse kernel is used, so measured latency is that of dense FP16.
- **AWQ-style**: per-group alpha grid {0, 0.1, ..., 1}, objective = MSE of the inspected module (self-attention, o_proj, MLP, down_proj)
  on 32 calibration sequences, statistics on all 128. No weight-clipping search (the quantizer stays identical to RTN).
  This reproduces AWQ's activation-aware scale search, not its optimized inference kernels.
- **Task 2C**: question-aware selection is a simplified SnapKV-style rule (suffix attention summed over all query heads, per layer,
  shared across the 2 KV heads, no pooling). Quantized values are dequantized to FP16 before ordinary SDPA.
- **Task 3 prefix banks**: the course `setup_data.py --prefix-banks` inherits `repetition_penalty=1.1` from the Qwen2.5-Instruct
  generation config and passes `generator=` to `generate()`, which `transformers==4.57.1` rejects. We run the script unchanged except
  that the penalty is reset to 1.0 and the same seed is applied via `torch.manual_seed` (`task3_specdec/banks.py`).
- **Task 3 updates**: responses that cross a 256-token update boundary are split; the remaining positions are re-scored by the
  updated student (teacher distributions are computed once per presentation).

## Attribution

- Models: Qwen2.5-1.5B, Qwen2.5-1.5B-Instruct, Qwen2.5-0.5B-Instruct (Hugging Face). Data: course repository atml-pa4-datasets
  (C4, WikiText-2, HellaSwag, GSM8K selections, MQAR generator, KV retrieval cases, short-form prompts).
- HellaSwag preprocessing and acc_norm follow EleutherAI lm-evaluation-harness (task v1.0); `common/lora.py` is adapted from our
  own PA3 implementation. Method references: Wanda, AWQ, OWL, HAWQ-V2, FlashAttention, Longformer, Linear Transformers, Zoology/Based,
  SnapKV, KIVI, speculative sampling (Leviathan et al.), DistillSpec, GKD.
- LLM coding assistants were used while writing and debugging the code, as the course policy allows. Experimental design
  choices, result interpretation and the report are our own.

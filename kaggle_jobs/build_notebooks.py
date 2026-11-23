"""Build the Kaggle runner notebooks. Code and the course data repository are embedded as a base64 tarball, so every
pushed version is self-contained and exactly reproducible.

python kaggle_jobs/build_notebooks.py --role t12|t3 [--smoke] [--resume-from khizaryy/<slug>]
writes kaggle_deploy/<slug>/{runner.ipynb,kernel-metadata.json}; push with  kaggle kernels push -p kaggle_deploy/<slug>
"""
import argparse
import base64
import io
import json
import os
import tarfile

USER = "khizaryy"
CODE = ["common", "task1_compress", "task2_attention", "task3_specdec", "kaggle_jobs", "requirements.txt"]
DATA_REPO = "localonly/atml-pa4-datasets"
DATA_URL = "https://github.com/AbDu11aHHH/atml-pa4-datasets.git"
DATA_COMMIT = "6a0a9ec9da7ef3d313ee3036cfec493886723644"  # pinned course data repository commit
DEADLINE_H = 11.3


def bundle():
    buf = io.BytesIO()
    skip = lambda ti: None if ("__pycache__" in ti.name or ti.name.endswith(".pyc") or "/.git" in ti.name) else ti
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for p in CODE:
            t.add(p, filter=skip)
        # only our HF revision lock; the course repository itself is cloned at DATA_COMMIT inside the notebook
        t.add(f"{DATA_REPO}/data/local_source_revisions.json", arcname="data_repo/data/local_source_revisions.json")
    return base64.b64encode(buf.getvalue()).decode()


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


def build(role, smoke, slug, resume_from):
    title = {"t12": "Task 1 (compression) + Task 2 (attention / KV cache)", "t3": "Task 3 (distillation + speculative decoding)"}[role]
    b64 = bundle()
    cells = [
        cell(f"# ATML PA4 runner: {title}{' [SMOKE]' if smoke else ''}\n"
             "Headless on GPU T4 x2: one job queue per GPU plus a CPU queue. Resumable: attach a previous output of this notebook "
             "as an input and rerun; finished jobs and finished conditions are skipped.", "markdown"),
        cell(f"""import os, time, sys, subprocess, glob
T0 = time.time()
ROLE, SMOKE = {role!r}, {smoke!r}
DEADLINE = T0 + {DEADLINE_H if not smoke else 2.0} * 3600
WORK = '/kaggle/working/pa4'
os.makedirs(WORK, exist_ok=True)
os.environ.update(PA4_DEADLINE=str(DEADLINE), PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false', HF_HOME='/tmp/hf',
                  PA4_DATA_REPO='data_repo', PA4_RESULTS='results', PA4_OUTPUTS='outputs', HF_HUB_DISABLE_PROGRESS_BARS='1',
                  TRANSFORMERS_VERBOSITY='error', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
print('role', ROLE, 'smoke', SMOKE)"""),
        cell(f"""# course data repository at a pinned commit, then the embedded code (+ our HF revision lock) on top
import base64, io, tarfile
if not os.path.exists(f'{{WORK}}/data_repo/.git'):
    subprocess.check_call(f'git clone -q {DATA_URL} {{WORK}}/data_repo && git -C {{WORK}}/data_repo checkout -q {DATA_COMMIT}', shell=True)
print(subprocess.check_output(f'git -C {{WORK}}/data_repo rev-parse HEAD', shell=True).decode())
CODE_B64 = {b64!r}
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE_B64)), mode='r:gz').extractall(WORK)
os.chdir(WORK)
print(sorted(os.listdir(WORK)))"""),
        cell("""# restore a previous session's progress if its output is attached as an input
for st in sorted(glob.glob('/kaggle/input/**/pa4/state/status.json', recursive=True)):
    src = os.path.dirname(os.path.dirname(st))
    print('restoring from', src)
    for sub in ['outputs', 'results', 'state', 'logs', 'data_repo/data']:
        if os.path.exists(os.path.join(src, sub)):
            os.makedirs(os.path.dirname(os.path.join(WORK, sub)) or WORK, exist_ok=True)
            subprocess.call(f'cp -rn {src}/{sub} {os.path.dirname(os.path.join(WORK, sub))}/', shell=True)
print('done markers:', sorted(os.listdir('state/done')) if os.path.exists('state/done') else 'none')"""),
        cell("""# environment: pinned transformers / huggingface_hub (course requirement), Kaggle torch as-is
subprocess.call('pip install -q "transformers==4.57.1" "huggingface_hub==0.36.2" 2>&1 | tail -3', shell=True)
subprocess.call('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv', shell=True)
subprocess.call('python -c "from common.utils import env_info; import json; print(json.dumps(env_info(), indent=1))"', shell=True)
subprocess.call('df -h /kaggle/working /tmp | cat; free -g; nproc', shell=True)"""),
        cell("""# run the job queues (per-job logs in logs/<job>.log)
rc = subprocess.call(f'python -m kaggle_jobs.run --role {ROLE}' + (' --smoke' if SMOKE else ''), shell=True)
print('orchestrator exit code', rc)"""),
        cell("""# summary
print(open('state/status.json').read() if os.path.exists('state/status.json') else 'no status')
subprocess.call('du -sh outputs/* results/* 2>/dev/null; du -sh /kaggle/working', shell=True)
print('session hours', (time.time() - T0) / 3600)"""),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    d = f"kaggle_deploy/{slug}"
    os.makedirs(d, exist_ok=True)
    json.dump(nb, open(f"{d}/runner.ipynb", "w"), indent=1)
    meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": "runner.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [resume_from] if resume_from else [], "model_sources": []}
    json.dump(meta, open(f"{d}/kernel-metadata.json", "w"), indent=2)
    print(f"built {d}: {os.path.getsize(f'{d}/runner.ipynb') / 1024:.0f} KB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=["t12", "t3"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--slug", default=None)
    ap.add_argument("--resume-from", default=None)
    a = ap.parse_args()
    build(a.role, a.smoke, a.slug or f"atml-pa4-{a.role}{'-smoke' if a.smoke else ''}", a.resume_from)

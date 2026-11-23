"""Kaggle orchestrator: one job queue per T4 plus a CPU queue, dependency-aware, resumable, deadline-aware.

python -m kaggle_jobs.run --role t12|t3 [--smoke]
A finished job writes state/done/<job>.json, so a rerun of the notebook with the previous output attached skips it.
Scripts are themselves resumable at condition/run granularity (they skip result files that already exist).
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

STATE, LOGS, H = "state", "logs", 3600


def jobs_t12(sm):
    s = " --smoke" if sm else ""
    gpu0 = [("t1_prune", f"python -m task1_compress.run --stage prune{s}", ["prep_public"]),
            ("t1_p3", f"python -m task1_compress.run --stage p3{s}", ["t1_prune"]),
            ("t1_quant", f"python -m task1_compress.run --stage quant{s}", ["t1_prune"]),
            ("t1_q3", f"python -m task1_compress.run --stage q3{s}", ["t1_quant"])]
    if not sm:  # rerun of the Task 3 real-model checks (failed in the t3 session on an EOS-truncation index bug)
        gpu0.append(("t3_validate_real", "python -m task3_specdec.validate real", ["prep_public"]))
    gpu1 = [("t2_partA", f"python -m task2_attention.partA{s}", []),
            ("t2_partC_run", f"python -m task2_attention.partC run{s}", []),
            ("t2_partC_bench", f"python -m task2_attention.partC bench{s}", []),
            ("t2_partB_train", f"python -m task2_attention.mqar train{s}", ["t2_mqar_data"]),
            ("t2_partB_sweep", f"python -m task2_attention.mqar sweep{s}", [])]
    cpu = [("prep_public", "python data_repo/scripts/setup_data.py --public && python data_repo/scripts/check_setup.py", []),
           ("t2_mqar_data", f"python -m task2_attention.mqar data{s}", [])]
    return gpu0, gpu1, cpu


def jobs_t3(sm):
    s = " --smoke" if sm else ""
    d = lambda m, sd: (f"t3_distill_{m}_{sd}", f"python -m task3_specdec.distill train --method {m} --seed {sd}{s}", [])
    mg = lambda r: (f"t3_merge_{r}", f"python -m task3_specdec.distill merge --run {r}{s}", [f"t3_distill_{r.replace('_s', '_')}"])
    sb = lambda r: (f"t3_sbank_{r}", f"python -m task3_specdec.banks student --run {r}{s}", [f"t3_merge_{r}"])
    be = lambda r: (f"t3_bench_{r}", f"python -m task3_specdec.bench spec --draft {r}{s}", [f"t3_merge_{r}"] if r != "original" else [])
    runs = ["off_s6304", "on_s6304", "off_s6305", "on_s6305"]
    gpu0 = [("t3_banks_supplied", f"python -m task3_specdec.banks supplied{s}", []),
            ("t3_validate_real", f"python -m task3_specdec.validate real{s}", []),
            d("off", 6304), d("on", 6304), mg("off_s6304"), mg("on_s6304"), sb("off_s6304"), sb("on_s6304"),
            be("off_s6304"), be("on_s6304"),
            ("t3_align", f"python -m task3_specdec.banks align{s}",
             ["t3_banks_supplied", "t3_spec_bank"] + [f"t3_sbank_{r}" for r in runs])]
    gpu1 = [("t3_spec_bank", f"python -m task3_specdec.banks spec{s}", []),
            be("original"), d("off", 6305), d("on", 6305), mg("off_s6305"), mg("on_s6305"), sb("off_s6305"), sb("on_s6305"),
            be("off_s6305"), be("on_s6305")]
    gpu1 += [(f"t3_quality_{m}", f"python -m task3_specdec.bench quality --model {m}{s}", [f"t3_merge_{m}"] if m.startswith(("off", "on")) else [])
             for m in ["target", "original"] + runs]
    gpu1 += [("t3_unmerged", f"python -m task3_specdec.bench unmerged --run off_s6304{s}", ["t3_merge_off_s6304"])]
    cpu = [("t3_toy", f"python -m task3_specdec.validate toy{s}", [])]
    return gpu0, gpu1, cpu


class Runner:
    def __init__(self, deadline):
        self.deadline = deadline
        self.lock = threading.Lock()
        self.status = {}
        os.makedirs(f"{STATE}/done", exist_ok=True)
        os.makedirs(LOGS, exist_ok=True)

    def done(self, j):
        return os.path.exists(f"{STATE}/done/{j}.json")

    def say(self, msg):
        with self.lock:
            print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def save_status(self):
        with self.lock:
            json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": self.status, "remaining_h": (self.deadline - time.time()) / H},
                      open(f"{STATE}/status.json", "w"), indent=2)

    def run_job(self, name, cmd, gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu))
        t0 = time.time()
        self.status[name] = {"state": "running", "gpu": gpu, "cmd": cmd, "start": time.strftime("%H:%M:%S")}
        self.save_status()
        self.say(f">>> [{'cpu' if gpu is None else f'gpu{gpu}'}] {name}: {cmd}")
        with open(f"{LOGS}/{name}.log", "a") as lf:
            p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                lf.write(line)
                lf.flush()
                if line.startswith("[") or "Error" in line or "Traceback" in line or "error" in line.lower()[:40]:
                    self.say(f"[{name}] {line.rstrip()[:400]}")
            rc = p.wait()
        dt = time.time() - t0
        st = "done" if rc == 0 else "failed"
        self.status[name].update(state=st, rc=rc, minutes=round(dt / 60, 1))
        if rc == 0:
            json.dump({"job": name, "minutes": dt / 60, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, open(f"{STATE}/done/{name}.json", "w"))
        self.save_status()
        self.say(f"<<< {name}: {st} rc={rc} after {dt / 60:.1f} min")
        if rc != 0:
            os.system(f"tail -n 40 {LOGS}/{name}.log")
        return st

    def worker(self, gpu, queue):
        for name, cmd, deps in queue:
            if self.done(name):
                self.say(f"skip {name} (done in an earlier session)")
                self.status[name] = {"state": "done-earlier"}
                continue
            while not all(self.done(d) for d in deps):
                if any(self.status.get(d, {}).get("state") in ("failed", "skipped") for d in deps) or time.time() > self.deadline:
                    break
                time.sleep(20)
            if not all(self.done(d) for d in deps):
                self.status[name] = {"state": "skipped", "reason": "dependency not finished"}
                self.say(f"skip {name}: dependency not finished")
                continue
            if self.deadline - time.time() < 20 * 60:
                self.status[name] = {"state": "skipped", "reason": "deadline"}
                continue
            self.run_job(name, cmd, gpu)
        self.save_status()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=["t12", "t3"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    r = Runner(float(os.environ["PA4_DEADLINE"]))
    g0, g1, cpu = (jobs_t12 if a.role == "t12" else jobs_t3)(a.smoke)
    r.say(f"role={a.role} smoke={a.smoke}")
    th = [threading.Thread(target=r.worker, args=(0, g0)), threading.Thread(target=r.worker, args=(1, g1)),
          threading.Thread(target=r.worker, args=(None, cpu))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    r.save_status()
    bad = {k: v for k, v in r.status.items() if v.get("state") not in ("done", "done-earlier")}
    r.say(f"ALL QUEUES FINISHED. not done: {json.dumps(bad, indent=1) if bad else 'none'}")
    sys.exit(0)


if __name__ == "__main__":
    main()

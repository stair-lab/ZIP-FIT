#!/usr/bin/env python3
"""Exp 13 orchestrator (SNAP). nohup $PY run13.py > $W/logs/run13.log 2>&1 &
Shared GPUs: a cell starts on a GPU only if it has >= NEED_MIB free; never touches other users' processes.
Idempotent: finished cells (generations.json) are skipped; failed cells retried up to 2 times."""
import json, os, subprocess, sys, time
from common import METHODS, SEEDS
W = os.environ["W"]; OUT = f"{W}/out"; PY = sys.executable; CODE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-7B")
JUDGE = os.environ["JUDGE"]; MATHLIB = os.environ["MATHLIB"]; EXP12_OUT = os.environ["EXP12_OUT"]
GPUS = [int(g) for g in os.environ.get("GPUS", "0 1 2 3 4 5 6 7").split()]
MAXC = int(os.environ.get("MAX_CONC", "4")); NEED = int(os.environ.get("NEED_MIB", "72000")); NEED_J = int(os.environ.get("NEED_J_MIB", "80000"))


def status(msg):
    line = f"{time.strftime('%m-%d-%Y %H:%M:%S %Z')} {msg}"
    print(line, flush=True); open(f"{W}/STATUS.txt", "a").write(line + "\n")


def free_mib():
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return {int(a): int(b) - int(c) for a, b, c in (l.split(",") for l in r.stdout.strip().splitlines())}


def main():
    os.makedirs(f"{OUT}/logs", exist_ok=True); os.makedirs(f"{W}/models", exist_ok=True)
    status(f"START run13 pid {os.getpid()} model {MODEL} gpus {GPUS} maxc {MAXC} need {NEED}")
    if not os.path.exists(f"{OUT}/diagnostics/selection_summary.json"):
        status("selection start")
        r = subprocess.run([PY, "select13.py", "--exp12_out", EXP12_OUT, "--out_dir", OUT, "--tokenizer", MODEL, "--workers", "128"], cwd=CODE,
                           stdout=open(f"{OUT}/logs/select.log", "w"), stderr=subprocess.STDOUT)
        if r.returncode: status("selection FAILED"); sys.exit(1)
        status("selection done")
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL); status(f"model cached {MODEL}")
    cells = [(m, s) for m in METHODS for s in SEEDS] + [("base", 42)]  # A1: untuned base eval
    pending = [c for c in cells if not os.path.exists(f"{OUT}/runs/{c[0]}_seed{c[1]}/generations.json")]
    tries = {c: 0 for c in cells}; running = {}
    status(f"cells pending {len(pending)}/{len(cells)}")
    while pending or running:
        for g, (c, p) in list(running.items()):
            if p.poll() is not None:
                del running[g]
                ok = os.path.exists(f"{OUT}/runs/{c[0]}_seed{c[1]}/generations.json")
                status(f"cell {c[0]} seed {c[1]} on gpu {g}: {'done' if ok else 'FAILED rc=' + str(p.returncode)}")
                if not ok and tries[c] < 3: pending.append(c)
        if pending and len(running) < MAXC:
            fm = free_mib()
            for g in GPUS:
                if g in running or fm.get(g, 0) < NEED: continue
                c = pending.pop(0); tries[c] += 1
                run = f"{OUT}/runs/{c[0]}_seed{c[1]}"; os.makedirs(run, exist_ok=True); md = f"{W}/models/{c[0]}_seed{c[1]}"
                cmd = (f"{PY} train_save.py --out_dir {OUT} --model {MODEL} --method {c[0]} --seed {c[1]} --save_dir {md} > {run}/train.out 2>&1 && "
                       f"{PY} gen_vllm.py --out_dir {OUT} --model_dir {md} --method {c[0]} --seed {c[1]} > {run}/gen.out 2>&1; rc=$?; rm -rf {md}; exit $rc")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
                running[g] = (c, subprocess.Popen(["bash", "-c", cmd], cwd=CODE, env=env))
                status(f"cell {c[0]} seed {c[1]} try {tries[c]} on gpu {g} (free {fm[g]} MiB) pid {running[g][1].pid}")
                time.sleep(90)  # let it allocate before measuring free memory again
                break
        time.sleep(30)
    ng = sum(os.path.exists(f"{OUT}/runs/{m}_seed{s}/generations.json") for m, s in cells)
    status(f"generation finished {ng}/{len(cells)}")
    status("lean start")
    subprocess.run([PY, "lean_check.py", "--out_dir", OUT, "--mathlib", MATHLIB, "--workers", os.environ.get("LEAN_WORKERS", "160")], cwd=CODE,
                   stdout=open(f"{OUT}/logs/lean.log", "a"), stderr=subprocess.STDOUT)
    status("lean done: " + open(f"{OUT}/logs/lean.log").read().strip().splitlines()[-1][:300])
    for attempt in range(3):
        while True:
            fm = free_mib(); cand = [g for g in GPUS if fm.get(g, 0) >= NEED_J]
            if cand: break
            status("judge: no GPU with enough free memory, waiting"); time.sleep(300)
        g = max(cand, key=lambda x: fm[x]); status(f"judge start try {attempt+1} gpu {g} free {fm[g]}")
        r = subprocess.run([PY, "judge.py", "--out_dir", OUT, "--judge_model", JUDGE], cwd=CODE, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)),
                           stdout=open(f"{OUT}/logs/judge.log", "a"), stderr=subprocess.STDOUT)
        status(f"judge rc {r.returncode}")
        if r.returncode == 0: break
    r = subprocess.run([PY, "aggregate13.py", "--out_dir", OUT, "--results_md", f"{OUT}/results_auto.md"], cwd=CODE,
                       stdout=open(f"{OUT}/logs/aggregate.log", "w"), stderr=subprocess.STDOUT)
    status(f"aggregate rc {r.returncode}"); status("END run13")


if __name__ == "__main__":
    main()

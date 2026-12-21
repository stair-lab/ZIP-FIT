#!/usr/bin/env python3
"""Exp 15 orchestrator (SNAP): trains/generates 4 new arms x 3 seeds = 12 cells on Qwen2.5-7B,
then runs Lean 4 compile (warming from Exp 13 cache), Qwen3.6-27B judge, and unified aggregation."""
import json, os, subprocess, sys, time

W = os.environ["W"]
OUT = f"{W}/out"
EXP13_OUT = os.environ["EXP13_OUT"]
PY = sys.executable
CODE15 = os.path.dirname(os.path.abspath(__file__))
CODE13 = os.path.abspath(os.path.join(CODE15, "..", "13_lean4_7b_powered_length_structure_start_13Dec2026"))
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-7B")
JUDGE = os.environ["JUDGE"]
MATHLIB = os.environ["MATHLIB"]
GPUS = [int(g) for g in os.environ.get("GPUS", "0 1 2 3 4 5 6 7").split()]
MAXC = int(os.environ.get("MAX_CONC", "2"))
NEED = int(os.environ.get("NEED_MIB", "72000"))
NEED_J = int(os.environ.get("NEED_J_MIB", "80000"))

METHODS15 = ["zstd_dict_gain", "zstd_dict_lenstrat", "ncd_ols_resid", "embedding_knn"]
SEEDS = [42, 43, 44]

def status(msg):
    line = f"{time.strftime('%m-%d-%Y %H:%M:%S %Z')} {msg}"
    print(line, flush=True)
    open(f"{W}/STATUS.txt", "a").write(line + "\n")

def free_mib():
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return {int(a): int(b) - int(c) for a, b, c in (l.split(",") for l in r.stdout.strip().splitlines())}

def warm_cache(src, dst):
    if not os.path.exists(src):
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    seen = set()
    if os.path.exists(dst):
        for l in open(dst):
            try:
                seen.add(json.loads(l)["key"])
            except Exception:
                pass
    added = 0
    with open(dst, "a") as out_f:
        for l in open(src):
            try:
                k = json.loads(l)["key"]
                if k not in seen:
                    out_f.write(l)
                    seen.add(k)
                    added += 1
            except Exception:
                pass
    return added

def main():
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    os.makedirs(f"{W}/models", exist_ok=True)
    status(f"START run15 pid {os.getpid()} model {MODEL} gpus {GPUS} maxc {MAXC} need {NEED}")
    cells = [(m, s) for m in METHODS15 for s in SEEDS]
    pending = [c for c in cells if not os.path.exists(f"{OUT}/runs/{c[0]}_seed{c[1]}/generations.json")]
    tries = {c: 0 for c in cells}
    running = {}
    status(f"cells pending {len(pending)}/{len(cells)}")
    while pending or running:
        for g, (c, p) in list(running.items()):
            if p.poll() is not None:
                del running[g]
                ok = os.path.exists(f"{OUT}/runs/{c[0]}_seed{c[1]}/generations.json")
                status(f"cell {c[0]} seed {c[1]} on gpu {g}: {'done' if ok else 'FAILED rc=' + str(p.returncode)}")
                if not ok and tries[c] < 3:
                    pending.append(c)
        if pending and len(running) < MAXC:
            fm = free_mib()
            for g in sorted(GPUS, key=lambda x: -fm.get(x, 0)):
                if g in running or fm.get(g, 0) < NEED:
                    continue
                c = pending.pop(0)
                tries[c] += 1
                run = f"{OUT}/runs/{c[0]}_seed{c[1]}"
                os.makedirs(run, exist_ok=True)
                md = f"{W}/models/{c[0]}_seed{c[1]}"
                cmd = (
                    f"{PY} {CODE13}/train_save.py --out_dir {OUT} --model {MODEL} --method {c[0]} --seed {c[1]} --save_dir {md} > {run}/train.out 2>&1 && "
                    f"{PY} {CODE13}/gen_vllm.py --out_dir {OUT} --model_dir {md} --method {c[0]} --seed {c[1]} > {run}/gen.out 2>&1; "
                    f"rc=$?; rm -rf {md}; exit $rc"
                )
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
                running[g] = (c, subprocess.Popen(["bash", "--norc", "--noprofile", "-c", cmd], cwd=CODE13, env=env))
                status(f"cell {c[0]} seed {c[1]} try {tries[c]} on gpu {g} (free {fm[g]} MiB) pid {running[g][1].pid}")
                time.sleep(90)
                break
        time.sleep(30)
    ng = sum(os.path.exists(f"{OUT}/runs/{m}_seed{s}/generations.json") for m, s in cells)
    status(f"generation finished {ng}/{len(cells)}")
    added = warm_cache(f"{EXP13_OUT}/lean/compile_cache.jsonl", f"{OUT}/lean/compile_cache.jsonl")
    status(f"lean start (warmed {added} entries from Exp 13)")
    subprocess.run([PY, f"{CODE13}/lean_check.py", "--out_dir", OUT, "--mathlib", MATHLIB, "--workers", os.environ.get("LEAN_WORKERS", "64")], cwd=CODE13, stdout=open(f"{OUT}/logs/lean.log", "a"), stderr=subprocess.STDOUT)
    last_lean = open(f"{OUT}/logs/lean.log").read().strip().splitlines()[-1][:300]
    status(f"lean done: {last_lean}")
    j_added = warm_cache(f"{EXP13_OUT}/judge/judge_cache.jsonl", f"{OUT}/judge/judge_cache.jsonl")
    status(f"judge prep (warmed {j_added} entries from Exp 13)")
    for attempt in range(3):
        while True:
            fm = free_mib()
            cand = [g for g in GPUS if fm.get(g, 0) >= NEED_J]
            if cand:
                break
            status("judge: no GPU with enough free memory, waiting")
            time.sleep(300)
        g = max(cand, key=lambda x: fm[x])
        status(f"judge start try {attempt+1} gpu {g} free {fm[g]}")
        r = subprocess.run([PY, f"{CODE13}/judge.py", "--out_dir", OUT, "--judge_model", JUDGE], cwd=CODE13, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)), stdout=open(f"{OUT}/logs/judge.log", "a"), stderr=subprocess.STDOUT)
        status(f"judge rc {r.returncode}")
        if r.returncode == 0:
            break
    status("END run15")

if __name__ == "__main__":
    main()

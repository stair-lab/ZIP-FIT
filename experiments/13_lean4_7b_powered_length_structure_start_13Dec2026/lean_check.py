#!/usr/bin/env python3
"""Exp 12 CPU stage: compile every unique (header, candidate statement := by sorry) with Lean 4 v4.18 + Mathlib.
Success = exit code 0 and no 'error' message. Incremental cache: <out>/lean/compile_cache.jsonl.
Controls: all 186 gold ProofNet#-test statements (expected to compile) and fixed broken statements (expected to fail)."""
import argparse, glob, hashlib, json, os, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from common import load_jsonl, strip_header, LEAN_OPT

NEG = ["theorem neg1 : (1 : ℕ) = := by sorry", "theorem neg2 (x : ℝ) : x ^ 2 ≥ 0 ∧ := by sorry",
       "theorem neg3 : ∀ n : NoSuchType, n = n := by sorry", "theorem neg4 (G : Type*) [Group G] : G.card = 1 := by sorry",
       "theorem neg5 : foo_undefined_constant 3 := by sorry"]


def key(header, stmt):
    return hashlib.sha256((header + "\n\x00\n" + stmt).encode()).hexdigest()


def compile_one(args):
    k, header, stmt, mathlib, timeout = args
    with tempfile.TemporaryDirectory(dir=os.environ.get("LEAN_TMP", "/tmp")) as d:
        f = os.path.join(d, "C.lean"); open(f, "w").write(header + LEAN_OPT + stmt + "\n")
        t0 = time.time()
        try:
            r = subprocess.run(["lake", "env", "lean", f], cwd=mathlib, capture_output=True, text=True, timeout=timeout)
            msg = (r.stdout + r.stderr)
            ok = r.returncode == 0 and ": error" not in msg
            return {"key": k, "ok": ok, "rc": r.returncode, "s": round(time.time() - t0, 2), "msg": msg[-600:] if not ok else ""}
        except subprocess.TimeoutExpired:
            return {"key": k, "ok": False, "rc": "timeout", "s": timeout, "msg": "timeout"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True); ap.add_argument("--mathlib", required=True)
    ap.add_argument("--workers", type=int, default=160); ap.add_argument("--timeout", type=int, default=120)
    a = ap.parse_args()
    os.makedirs(f"{a.out_dir}/lean", exist_ok=True)
    cache_p = f"{a.out_dir}/lean/compile_cache.jsonl"
    cache = {}
    if os.path.exists(cache_p):
        for l in open(cache_p):
            r = json.loads(l); cache[r["key"]] = r
    probs = {p["id"]: p for p in load_jsonl(f"{a.out_dir}/data/eval_test.jsonl")}
    todo = {}
    ctrl = {"positive": [], "negative": []}
    hdr0 = next(iter(probs.values()))["header"]
    for p in probs.values():
        st = strip_header(p["formal"]) + " by sorry"
        k = key(p["header"], st); ctrl["positive"].append(k); todo[k] = (p["header"], st)
    for st in NEG:
        k = key(hdr0, st); ctrl["negative"].append(k); todo[k] = (hdr0, st)
    for g in sorted(glob.glob(f"{a.out_dir}/runs/*/generations.json")):
        G = json.load(open(g))
        for rec in G["problems"]:
            h = probs[rec["id"]]["header"]
            for it in [rec["greedy"]] + rec["samples"]:
                if it["ok_shape"]:
                    todo[key(h, it["stmt"])] = (h, it["stmt"])
    need = [(k, h, s, a.mathlib, a.timeout) for k, (h, s) in todo.items() if k not in cache]
    print(f"[lean] unique={len(todo)} cached={len(todo)-len(need)} to_compile={len(need)}", flush=True)
    t0 = time.time(); done = 0
    with open(cache_p, "a") as fc, ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(compile_one, need):
            fc.write(json.dumps(r) + "\n"); fc.flush(); cache[r["key"]] = r; done += 1
            if done % 500 == 0:
                print(f"[lean] {done}/{len(need)} {time.time()-t0:.0f}s", flush=True)
    pos = sum(cache[k]["ok"] for k in ctrl["positive"]); neg = sum(cache[k]["ok"] for k in ctrl["negative"])
    rep = {"positive_control_compiled": pos, "positive_total": len(ctrl["positive"]), "negative_control_compiled": neg,
           "negative_total": len(ctrl["negative"]), "unique_candidates": len(todo), "wall_s": time.time() - t0}
    json.dump(rep, open(f"{a.out_dir}/lean/controls.json", "w"), indent=1)
    print(f"[lean] controls {rep}", flush=True)


if __name__ == "__main__":
    main()

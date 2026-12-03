"""Post-hoc sensitivity (DECISIONS D2): re-check every candidate/control that compiled under Lean's default
autoImplicit=true, now with `set_option autoImplicit false`. A candidate counts as compiled in the sensitivity
analysis iff it compiled in BOTH settings. Judge verdicts are reused unchanged (same cache keys).
Usage: compile  <out_dir> <mathlib> [workers]   -> <out_dir>/lean/compile_cache_noautoimplicit.jsonl
       analyze  <out_dir> <out_json>"""
import glob, hashlib, json, os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import strip_header
from lean_check import NEG, key
OPT = "set_option autoImplicit false\n"
mode, OUT = sys.argv[1], sys.argv[2]
probs = [json.loads(l) for l in open(f"{OUT}/data/eval_test.jsonl")]; P = {p["id"]: p for p in probs}; ids = [p["id"] for p in probs]
comp = {}
for l in open(f"{OUT}/lean/compile_cache.jsonl"):
    r = json.loads(l); comp[r["key"]] = r["ok"]
src = {}
hdr0 = probs[0]["header"]
pos = [key(p["header"], strip_header(p["formal"]) + " by sorry") for p in probs]
for p in probs: src[key(p["header"], strip_header(p["formal"]) + " by sorry")] = (p["header"], strip_header(p["formal"]) + " by sorry")
negk = [key(hdr0, s) for s in NEG]
for s in NEG: src[key(hdr0, s)] = (hdr0, s)
gens = sorted(glob.glob(f"{OUT}/runs/*/generations.json"))
for g in gens:
    for rec in json.load(open(g))["problems"]:
        h = P[rec["id"]]["header"]
        for it in [rec["greedy"]] + rec["samples"]:
            if it["ok_shape"]: src[key(h, it["stmt"])] = (h, it["stmt"])
cp = f"{OUT}/lean/compile_cache_noautoimplicit.jsonl"
if mode == "compile":
    mathlib = sys.argv[3]; W = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    done = set()
    if os.path.exists(cp): done = {json.loads(l)["key"] for l in open(cp)}
    need = [k for k, (h, s) in src.items() if comp.get(k) and k not in done]
    print(f"[noAI] to_compile={len(need)} already={len(done)}", flush=True)
    def one(k):
        h, s = src[k]
        with tempfile.TemporaryDirectory(dir=os.environ.get("LEAN_TMP", "/tmp")) as d:
            f = os.path.join(d, "C.lean"); open(f, "w").write(h + OPT + s + "\n")
            try:
                r = subprocess.run(["lake", "env", "lean", f], cwd=mathlib, capture_output=True, text=True, timeout=180)
                msg = r.stdout + r.stderr; ok = r.returncode == 0 and ": error" not in msg
                return {"key": k, "ok": ok, "rc": r.returncode, "msg": msg[-400:] if not ok else ""}
            except subprocess.TimeoutExpired:
                return {"key": k, "ok": False, "rc": "timeout", "msg": "timeout"}
    t0 = time.time(); n = 0
    with open(cp, "a") as fc, ThreadPoolExecutor(W) as ex:
        for r in ex.map(one, need):
            fc.write(json.dumps(r) + "\n"); fc.flush(); n += 1
            if n % 250 == 0: print(f"[noAI] {n}/{len(need)} {time.time()-t0:.0f}s", flush=True)
    print("[noAI] END", flush=True)
else:
    noai = {}
    for l in open(cp):
        r = json.loads(l); noai[r["key"]] = r["ok"]
    jud = {}
    for l in open(f"{OUT}/judge/judge_cache.jsonl"):
        r = json.loads(l); jud[r["key"]] = r["faithful"]
    jk = lambda pid, s: hashlib.sha256((pid + "\x00" + s).encode()).hexdigest()
    missing = [k for k in src if comp.get(k) and k not in noai]
    runs = {}; lost = {}
    for g in gens:
        G = json.load(open(g)); m, sd = G["method"], G["seed"]; per = {}
        for rec in G["problems"]:
            h = P[rec["id"]]["header"]; cc = cf = 0
            for it in rec["samples"]:
                k = key(h, it["stmt"])
                c0 = it["ok_shape"] and comp.get(k, False); c = c0 and noai.get(k, False)
                f0 = bool(c0) and bool(jud.get(jk(rec["id"], it["stmt"])))
                f = bool(c) and bool(jud.get(jk(rec["id"], it["stmt"])))
                cc += bool(c); cf += f
                L = lost.setdefault(m, [0, 0, 0, 0]); L[0] += bool(c0); L[1] += bool(c0) and not c; L[2] += f0; L[3] += f0 and not f
            per[rec["id"]] = (cc / 10, cf / 10)
        runs.setdefault(m, {})[sd] = per
    rng = np.random.default_rng(20261203); idx = rng.integers(0, len(ids), (10000, len(ids)))
    pm = lambda m, j: np.array([np.mean([runs[m][s][t][j] for s in runs[m]]) for t in ids])
    out = {"missing_noai_results": len(missing),
           "controls": {"positive_compiled": sum(bool(comp.get(k)) and noai.get(k, False) for k in pos), "positive_total": len(pos),
                        "negative_compiled": sum(bool(comp.get(k)) and noai.get(k, False) for k in negk), "negative_total": len(negk)},
           "lost_samples_per_method": {m: {"compiled_default": v[0], "fail_noAI": v[1], "faithful_default": v[2], "faithful_lost": v[3]} for m, v in lost.items()},
           "per_method": {}, "vs_zipfit": {}}
    for m in runs:
        out["per_method"][m] = {k: 100 * float(pm(m, j).mean()) for j, k in ((0, "compile@1"), (1, "faithful@1"))}
        if m != "zipfit_gzip_l6":
            for j, k in ((0, "compile@1"), (1, "faithful@1")):
                d = (pm("zipfit_gzip_l6", j) - pm(m, j)) * 100; bs = d[idx].mean(1)
                out["vs_zipfit"][f"{m}|{k}"] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    json.dump(out, open(sys.argv[3], "w"), indent=1); print(json.dumps(out, indent=1))

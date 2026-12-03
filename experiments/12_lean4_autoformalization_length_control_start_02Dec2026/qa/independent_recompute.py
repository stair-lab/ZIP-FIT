"""Independent QA of Exp 12: rebuild per-problem compile/faithful counts from raw generations + caches
(own hashing code, no import of aggregate.py), compare to runs/*/result.json, rerun paired bootstrap with another RNG."""
import glob, hashlib, json, os, re, sys
import numpy as np
OUT = sys.argv[1]
probs = [json.loads(l) for l in open(f"{OUT}/data/eval_test.jsonl")]; P = {p["id"]: p for p in probs}; ids = [p["id"] for p in probs]
comp = {}; [comp.__setitem__(json.loads(l)["key"], json.loads(l)["ok"]) for l in open(f"{OUT}/lean/compile_cache.jsonl")]
jud = {}; [jud.__setitem__(json.loads(l)["key"], json.loads(l)["faithful"]) for l in open(f"{OUT}/judge/judge_cache.jsonl")]
ck = lambda h, s: hashlib.sha256((h + "\n\x00\n" + s).encode()).hexdigest()
jk = lambda pid, s: hashlib.sha256((pid + "\x00" + s).encode()).hexdigest()
issues, runs = [], {}
for g in sorted(glob.glob(f"{OUT}/runs/*/generations.json")):
    G = json.load(open(g)); m, s = G["method"], G["seed"]
    R = json.load(open(os.path.join(os.path.dirname(g), "result.json")))
    if [r["id"] for r in G["problems"]] != ids: issues.append(f"{m}/{s} problem order/ids differ")
    per = {}
    for rec in G["problems"]:
        h = P[rec["id"]]["header"]; cc = cf = 0
        if len(rec["samples"]) != 10: issues.append(f"{m}/{s}/{rec['id']} n={len(rec['samples'])}")
        for it in rec["samples"]:
            # re-derive shape check independently
            shape = bool(re.match(r"(theorem|lemma)\s+\S", it["stmt"][:-len(" := by sorry")])) and not re.search(r"\b(sorry|axiom|import|admit|native_decide)\b", it["stmt"][:-len(" := by sorry")])
            if shape != it["ok_shape"]: issues.append(f"{m}/{s} shape mismatch")
            c = shape and comp.get(ck(h, it["stmt"]), None)
            if shape and c is None: issues.append(f"{m}/{s} uncompiled candidate")
            f = bool(c) and jud.get(jk(rec["id"], it["stmt"]), None)
            if c and f is None: issues.append(f"{m}/{s} unjudged compiled candidate")
            cc += bool(c); cf += bool(f)
        per[rec["id"]] = (cc / 10, cf / 10)
        rp = R["per_problem"][rec["id"]]
        if abs(rp["compile@1"] - cc / 10) > 1e-12 or abs(rp["faithful@1"] - cf / 10) > 1e-12: issues.append(f"{m}/{s}/{rec['id']} count mismatch")
    if m != "base" and R["meta"].get("trained_tokens") != 1998848: issues.append(f"{m}/{s} trained_tokens")
    runs.setdefault(m, {})[s] = per
for m, v in runs.items():
    if len(v) != 3: issues.append(f"{m} has {len(v)} seeds")
rng = np.random.default_rng(20261203); idx = rng.integers(0, len(ids), (10000, len(ids)))
def pm(m, j): return np.array([np.mean([runs[m][s][t][j] for s in runs[m]]) for t in ids])
out = {"issues": issues[:50], "n_issues": len(issues), "per_method": {}, "vs_zipfit": {}}
for m in runs:
    out["per_method"][m] = {k: 100 * float(pm(m, j).mean()) for j, k in ((0, "compile@1"), (1, "faithful@1"))}
    if m != "zipfit_gzip_l6":
        for j, k in ((0, "compile@1"), (1, "faithful@1")):
            d = (pm("zipfit_gzip_l6", j) - pm(m, j)) * 100; bs = d[idx].mean(1)
            out["vs_zipfit"][f"{m}|{k}"] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1)[:4000])

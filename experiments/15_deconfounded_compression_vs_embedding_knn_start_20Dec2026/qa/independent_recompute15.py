#!/usr/bin/env python3
"""Independent QA recompute for Exp 15 (separate bootstrap seed 54321, reads raw caches directly)."""
import glob, hashlib, json, os, sys
import numpy as np
exp15_out, exp13_out, dst = sys.argv[1], sys.argv[2], sys.argv[3]
probs = [json.loads(l) for l in open(f"{exp15_out}/data/eval_test.jsonl")]
H = {p["id"]: p["header"] for p in probs}; ids = [p["id"] for p in probs]
ck = lambda h, s: hashlib.sha256((h + "\n\x00\n" + s).encode()).hexdigest()
jk = lambda pid, s: hashlib.sha256((pid + "\x00" + s).encode()).hexdigest()
comp, jud = {}, {}
for d in (exp13_out, exp15_out):
    if os.path.exists(f"{d}/lean/compile_cache.jsonl"):
        for l in open(f"{d}/lean/compile_cache.jsonl"):
            try: r = json.loads(l); comp[r["key"]] = r["ok"]
            except Exception: pass
    if os.path.exists(f"{d}/judge/judge_cache.jsonl"):
        for l in open(f"{d}/judge/judge_cache.jsonl"):
            try: r = json.loads(l); jud[r["key"]] = r["faithful"]
            except Exception: pass
per = {}
for d in (exp13_out, exp15_out):
    for g in sorted(glob.glob(f"{d}/runs/*/generations.json")):
        G = json.load(open(g)); m, s = G["method"], int(G["seed"])
        f1, c1 = {}, {}
        for rec in G["problems"]:
            cs, fs = [], []
            for it in rec["samples"]:
                c = bool(it["ok_shape"] and comp.get(ck(H[rec["id"]], it["stmt"]), False))
                cs.append(c); fs.append(c and bool(jud.get(jk(rec["id"], it["stmt"]), False)))
            f1[rec["id"]] = float(np.mean(fs)); c1[rec["id"]] = float(np.mean(cs))
        per.setdefault(m, {})[s] = (f1, c1)
avg = lambda m, j: np.array([np.mean([per[m][s][j][t] for s in per[m]]) for t in ids])
res = {"methods": {m: {"faithful@1": float(avg(m, 0).mean()), "compile@1": float(avg(m, 1).mean()), "seeds": sorted(per[m])} for m in sorted(per)}, "contrasts": {}}
rng = np.random.default_rng(54321)
I = rng.integers(0, len(ids), (10000, len(ids)))
pairs = [("embedding_knn", "zipfit_gzip_l6"), ("embedding_knn", "length_matched_random"), ("embedding_knn", "random"),
         ("zstd_dict_gain", "zipfit_gzip_l6"), ("zstd_dict_lenstrat", "random"), ("zstd_dict_gain", "length_matched_random"), ("zstd_dict_gain", "zstd_dict_lenstrat"), ("ncd_ols_resid", "random"), ("ncd_ols_resid", "length_matched_random")]
for A, B in pairs:
    if A in per and B in per:
        for j, nm in ((0, "faithful@1"), (1, "compile@1")):
            d = avg(A, j) - avg(B, j); bs = d[I].mean(1)
            res["contrasts"][f"{A}-{B}:{nm}"] = {"delta": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
json.dump(res, open(dst, "w"), indent=2)
print(json.dumps(res, indent=2))

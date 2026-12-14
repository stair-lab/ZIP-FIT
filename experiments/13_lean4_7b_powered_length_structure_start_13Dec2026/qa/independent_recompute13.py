#!/usr/bin/env python3
"""Exp 13 independent QA recompute: re-derives per-method faithful@1 / compile@1 and the gating contrasts straight from
generations + compile/judge caches, re-implementing the cache keys (no import from aggregate13/lean_check/judge).
Usage: python independent_recompute13.py <out_dir> <out_json>"""
import glob, hashlib, json, sys
import numpy as np
out, dst = sys.argv[1], sys.argv[2]
probs = [json.loads(l) for l in open(f"{out}/data/eval_test.jsonl")]; P = {p["id"]: p for p in probs}; ids = [p["id"] for p in probs]
ck = lambda h, s: hashlib.sha256((h + "\n\x00\n" + s).encode()).hexdigest()
jk = lambda pid, s: hashlib.sha256((pid + "\x00" + s).encode()).hexdigest()
comp = {}
for l in open(f"{out}/lean/compile_cache.jsonl"):
    r = json.loads(l); comp[r["key"]] = r["ok"]
jud = {}
for l in open(f"{out}/judge/judge_cache.jsonl"):
    r = json.loads(l); jud[r["key"]] = r["faithful"]
per = {}
for g in sorted(glob.glob(f"{out}/runs/*/generations.json")):
    G = json.load(open(g)); m, s = G["method"], G["seed"]
    f1, c1 = {}, {}
    for rec in G["problems"]:
        h = P[rec["id"]]["header"]; fs, cs = [], []
        for it in rec["samples"]:
            c = bool(it["ok_shape"]) and comp.get(ck(h, it["stmt"]), False)
            cs.append(c); fs.append(c and jud.get(jk(rec["id"], it["stmt"]), False))
        f1[rec["id"]] = np.mean(fs); c1[rec["id"]] = np.mean(cs)
    per.setdefault(m, {})[s] = (f1, c1)
avg = lambda m, j: np.array([np.mean([per[m][s][j][t] for s in per[m]]) for t in ids])
res = {"methods": {m: {"faithful@1": float(avg(m, 0).mean()), "compile@1": float(avg(m, 1).mean()), "seeds": sorted(per[m])} for m in per}, "contrasts": {}}
rng = np.random.default_rng(12345)  # different bootstrap seed from aggregate13 on purpose
I = rng.integers(0, len(ids), (10000, len(ids)))
for A, B in [("zipfit_gzip_l6", "length_matched_random"), ("zipfit_gzip_l6", "gzip_level0_control"), ("ncd_top_lenstrat", "ncd_bottom_lenstrat"), ("ncd_top_lenstrat", "random")]:
    if A in per and B in per:
        for j, name in ((0, "faithful@1"), (1, "compile@1")):
            d = avg(A, j) - avg(B, j); bs = d[I].mean(1)
            res["contrasts"][f"{A}-{B}:{name}"] = {"delta": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "ci90_upper": float(np.percentile(bs, 95))}
json.dump(res, open(dst, "w"), indent=1); print(json.dumps(res, indent=1))

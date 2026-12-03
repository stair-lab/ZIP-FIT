"""Independent QA recompute of Phase 1 (exp 11) from raw runs/*/result.json.
Recomputes unbiased pass@k from per-problem (n, c) -- does not trust stored pass@k --
then paired bootstrap over the 82 problems (seeds averaged per problem)."""
import json, glob, os, sys, hashlib
import numpy as np
from math import comb
R = sys.argv[1]
def pak(n, c, k):
    if n - c < k: return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)
runs = {}
for f in sorted(glob.glob(os.path.join(R, 'runs/*/result.json'))):
    d = json.load(open(f)); m, s = d['meta']['method'], d['meta']['seed']
    runs.setdefault(m, {})[s] = d
assert len(runs) == 11 and all(len(v) == 3 for v in runs.values()), {k: len(v) for k, v in runs.items()}
probs = None; issues = []
for m, sd in runs.items():
    for s, d in sd.items():
        pp = d['per_problem']; keys = sorted(pp)
        if probs is None: probs = keys
        if keys != probs: issues.append(f'{m}/{s} problem set differs')
        if len(keys) != 82: issues.append(f'{m}/{s} has {len(keys)} problems')
        for t, r in pp.items():
            if r['n'] != 20: issues.append(f'{m}/{s}/{t} n={r["n"]}')
            for k in (1, 10):
                if abs(pak(r['n'], r['c'], k) - r[f'pass@{k}']) > 1e-9: issues.append(f'{m}/{s}/{t} pass@{k} mismatch')
        if m != 'base' and d['meta'].get('trained_tokens') != 1998848: issues.append(f'{m}/{s} trained_tokens {d["meta"].get("trained_tokens")}')
        for k in (1, 10):
            mean = np.mean([pak(r['n'], r['c'], k) for r in pp.values()])
            if abs(mean - d['metrics'][f'pass@{k}']) > 1e-9: issues.append(f'{m}/{s} metric pass@{k} mismatch')
split = json.load(open(sys.argv[2]))
B_ids = sorted(split['B_eval_ids']); A_ids = set(split['A_target_ids'])
if B_ids != sorted(probs): issues.append('evaluated problems != frozen B_eval_ids')
if A_ids & set(B_ids): issues.append('A/B overlap')
out_split = dict(nA=len(A_ids), nB=len(B_ids), AB_overlap=len(A_ids & set(B_ids)), B_ids_sha256_recomputed=hashlib.sha256('\n'.join(split['B_eval_ids']).encode()).hexdigest(), B_ids_sha256_stored=split['B_ids_sha256'])
def mat(m, k):  # problems x seeds
    return np.array([[pak(runs[m][s]['per_problem'][t]['n'], runs[m][s]['per_problem'][t]['c'], k) for s in (42, 43, 44)] for t in probs])
rng = np.random.default_rng(20261202)
idx = rng.integers(0, 82, size=(10000, 82))
out = {'split': out_split, 'issues': issues, 'n_problems': len(probs), 'per_method': {}, 'paired': []}
for m in runs:
    for k in (1, 10):
        M = mat(m, k); seedmeans = M.mean(0) * 100
        bs = M.mean(1)[idx].mean(1) * 100
        out['per_method'].setdefault(m, {})[f'pass@{k}'] = dict(mean=float(seedmeans.mean()), sd_seeds=float(seedmeans.std(ddof=1)),
            ci95_problem_boot=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
for ref in ('zipfit_gzip_l6', 'random'):
    for m in runs:
        if m == ref: continue
        for k in (1, 10):
            d = (mat(m, k).mean(1) - mat(ref, k).mean(1)) * 100
            bs = d[idx].mean(1)
            p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
            out['paired'].append(dict(method=m, vs=ref, metric=f'pass@{k}', delta=float(d.mean()),
                ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p_boot=float(min(p, 1.0))))
# Holm over primary-vs-others pass@1
fam = [r for r in out['paired'] if r['vs'] == 'zipfit_gzip_l6' and r['metric'] == 'pass@1']
order = sorted(range(len(fam)), key=lambda i: fam[i]['p_boot']); run_max = 0
for rank, i in enumerate(order):
    run_max = max(run_max, min(1.0, (len(fam) - rank) * fam[i]['p_boot'])); fam[i]['holm_p'] = run_max
json.dump(out, open(sys.argv[3], 'w'), indent=1)
print('issues:', issues[:10], len(issues))
for m, v in sorted(out['per_method'].items(), key=lambda x: -x[1]['pass@1']['mean']):
    print(f"{m:24s} P@1 {v['pass@1']['mean']:.2f}±{v['pass@1']['sd_seeds']:.2f} CI[{v['pass@1']['ci95_problem_boot'][0]:.2f},{v['pass@1']['ci95_problem_boot'][1]:.2f}]  P@10 {v['pass@10']['mean']:.2f}±{v['pass@10']['sd_seeds']:.2f} CI[{v['pass@10']['ci95_problem_boot'][0]:.2f},{v['pass@10']['ci95_problem_boot'][1]:.2f}]")
for r in out['paired']:
    if r['vs'] == 'zipfit_gzip_l6': print(f"{r['method']:24s} - zipfit_gzip_l6 {r['metric']:7s} {r['delta']:+.2f} [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}] p={r['p_boot']:.4f} holm={r.get('holm_p','')}")

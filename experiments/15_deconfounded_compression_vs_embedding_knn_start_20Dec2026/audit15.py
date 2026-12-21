#!/usr/bin/env python3
"""Exp 15 Reviewer-2 pre-results audit: per-decile selection fractions, doc vs token-weighted lengths,
normalized exact & 13-gram overlap with the 186 ProofNet# test problems, and Exp 13/15 parity check."""
import hashlib, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
CODE13 = os.path.abspath(os.path.join(HERE, "..", "13_lean4_7b_powered_length_structure_start_13Dec2026"))
sys.path.insert(0, CODE13)
from common import load_jsonl

def norm_ws(s): return re.sub(r'\s+', ' ', s.strip().lower())
def ngrams(s, n=13):
    w = norm_ws(s).split()
    return set(' '.join(w[i:i+n]) for i in range(max(0, len(w)-n+1))) if len(w) >= n else set()

w15, w13 = sys.argv[1], sys.argv[2]
pool = load_jsonl(f"{w15}/data/pool.jsonl")
test = load_jsonl(f"{w15}/data/eval_test.jsonl")
valid = load_jsonl(f"{w15}/data/target_valid.jsonl")
ntok = np.load(f"{w13}/diagnostics/ntok.npy")

# 1. Parity SHA-256 check
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
parity = {f: (sha(f'{w13}/data/{f}') == sha(f'{w15}/data/{f}'), sha(f'{w15}/data/{f}')) for f in ('pool.jsonl', 'target_valid.jsonl', 'eval_test.jsonl')}

# 2. Test-set 13-gram & exact NL/formal overlap in pool
test_nl_norm = {norm_ws(r['nl']) for r in test}
test_13g = set()
for r in test:
    test_13g |= ngrams(r['nl'], 13)
    if r.get('formal'): test_13g |= ngrams(r['formal'], 13)
pool_contam = np.zeros(len(pool), dtype=bool)
pool_exact = np.zeros(len(pool), dtype=bool)
for i, d in enumerate(pool):
    t = d['text']
    tn = norm_ws(t)
    if any(x in tn for x in test_nl_norm if len(x) >= 30):
        pool_exact[i] = True
    if test_13g and (ngrams(t, 13) & test_13g):
        pool_contam[i] = True

# 3. Per-decile selection fractions & doc vs token-weighted length
dec_edges = np.quantile(ntok, np.linspace(0, 1, 11)[1:-1])
dec = np.digitize(ntok, dec_edges)
arms = ['zipfit_gzip_l6', 'ncd_top_lenstrat', 'ncd_ols_resid', 'zstd_dict_gain', 'zstd_dict_lenstrat', 'embedding_knn', 'length_matched_random_seed42', 'random_seed42']
arm_audit = {}
for a in arms:
    ids = np.array(json.load(open(f'{w15}/selections/{a}.json'))['ids'])
    lens = ntok[ids]
    tok_w_mean = float(np.sum(lens.astype(float)**2) / np.sum(lens))
    dec_fracs = [round(float(np.mean(dec[ids] == d)), 4) for d in range(10)]
    arm_audit[a] = {
        'n_docs': int(len(ids)),
        'doc_len_median': float(np.median(lens)),
        'doc_len_iqr': [float(np.percentile(lens, 25)), float(np.percentile(lens, 75))],
        'tok_weighted_len_mean': round(tok_w_mean, 1),
        'decile_fracs': dec_fracs,
        'test_13gram_overlap_rate': round(float(pool_contam[ids].mean()), 5),
        'test_exact_nl_overlap_n': int(pool_exact[ids].sum()),
    }
out = {'parity_exp13_exp15': parity, 'pool_test_13g_total': int(pool_contam.sum()), 'pool_test_exact_total': int(pool_exact.sum()), 'arms': arm_audit}
json.dump(out, open(f'{w15}/diagnostics/pre_audit15.json', 'w'), indent=2)
print(json.dumps(out, indent=2))

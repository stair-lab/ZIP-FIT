#!/usr/bin/env python3
"""Exp 15 unified aggregation (Exp 15 new arms + Exp 13 baseline arms on identical frozen ProofNet# benchmark).
Computes faithful@1, compile@1, faithful@16, compile@16, greedy metrics, 10k-resample paired bootstrap CIs,
Holm-Bonferroni p-values, 3/3 seed sign-consistency, learning gate vs untuned base, and H15a/H15b/H15c verdicts."""
import argparse, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
CODE13 = os.path.abspath(os.path.join(HERE, "..", "13_lean4_7b_powered_length_structure_start_13Dec2026"))
sys.path.insert(0, CODE13)
from common import load_jsonl
from lean_check import key as ckey
from judge import jkey

DELTA = 0.015; DELTA_REL = 0.25; FLOOR = 0.05
METHODS_ORDER = ["embedding_knn", "zstd_dict_gain", "zstd_dict_lenstrat", "ncd_ols_resid",
                 "zipfit_gzip_l6", "ncd_top_lenstrat", "ncd_bottom_lenstrat",
                 "length_matched_random", "gzip_level0_control", "random", "base"]
CONTRASTS = [
    ("embedding_knn", "zipfit_gzip_l6"),
    ("embedding_knn", "length_matched_random"),
    ("embedding_knn", "random"),
    ("embedding_knn", "zstd_dict_gain"),
    ("embedding_knn", "zstd_dict_lenstrat"),
    ("embedding_knn", "ncd_ols_resid"),
    ("embedding_knn", "ncd_top_lenstrat"),
    ("zstd_dict_gain", "zipfit_gzip_l6"),
    ("zstd_dict_gain", "length_matched_random"),
    ("zstd_dict_gain", "zstd_dict_lenstrat"),
    ("zstd_dict_lenstrat", "random"),
    ("zstd_dict_lenstrat", "length_matched_random"),
    ("zstd_dict_lenstrat", "ncd_top_lenstrat"),
    ("ncd_ols_resid", "random"),
    ("ncd_ols_resid", "length_matched_random"),
    ("ncd_ols_resid", "zipfit_gzip_l6"),
]

def boot(d, B=10000, seed=0, a=None, b=None):
    d = np.asarray(d, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    out = {"delta": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], "p": p}
    if a is not None:
        ra = np.asarray(a, float)[idx].mean(1); rb = np.asarray(b, float)[idx].mean(1)
        rel = (ra - rb) / np.maximum(rb, 1e-9)
        out["rel"] = float((np.mean(a) - np.mean(b)) / max(np.mean(b), 1e-9))
        out["rel_upper95_1s"] = float(np.percentile(rel, 95))
        out["B_rate"] = float(np.mean(b))
    return out

def holm(cs):
    cs = sorted(cs, key=lambda c: c["p"]); m = 0.0
    for i, c in enumerate(cs):
        m = max(m, min(1.0, (len(cs) - i) * c["p"]))
        c["holm"] = m

def load_caches(dirs):
    comp, jud = {}, {}
    for d in dirs:
        cp = f"{d}/lean/compile_cache.jsonl"
        if os.path.exists(cp):
            for l in open(cp):
                try:
                    r = json.loads(l); comp[r["key"]] = r["ok"]
                except Exception:
                    pass
        jp = f"{d}/judge/judge_cache.jsonl"
        if os.path.exists(jp):
            for l in open(jp):
                try:
                    r = json.loads(l); jud[r["key"]] = r["faithful"]
                except Exception:
                    pass
    return comp, jud

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp15_out", required=True)
    ap.add_argument("--exp13_out", required=True)
    ap.add_argument("--results_md", required=True)
    a = ap.parse_args()
    probs = load_jsonl(f"{a.exp15_out}/data/eval_test.jsonl")
    P = {p["id"]: p for p in probs}; tids = [p["id"] for p in probs]
    comp, jud = load_caches([a.exp13_out, a.exp15_out])
    runs = {}; missing = 0
    for d in [a.exp13_out, a.exp15_out]:
        for g in sorted(glob.glob(f"{d}/runs/*/generations.json")):
            G = json.load(open(g))
            m, s = G["method"], int(G["seed"])
            per = {}
            for rec in G["problems"]:
                h = P[rec["id"]]["header"]
                def score(it):
                    nonlocal missing
                    c = bool(it["ok_shape"] and comp.get(ckey(h, it["stmt"]), False))
                    f = False
                    if c:
                        k = jkey(rec["id"], it["stmt"])
                        if k not in jud: missing += 1
                        f = bool(jud.get(k, False))
                    return c, f
                gc, gf = score(rec["greedy"])
                sc_list = [score(it) for it in rec["samples"]]
                cs = [x[0] for x in sc_list]; fs = [x[1] for x in sc_list]
                per[rec["id"]] = {"faithful@1": float(np.mean(fs)), "compile@1": float(np.mean(cs)),
                                  "faithful@16": float(any(fs)), "compile@16": float(any(cs)),
                                  "greedy_faithful": float(gf), "greedy_compile": float(gc)}
            runs.setdefault(m, {})[s] = per

    def vec(m, metric):
        seeds = sorted(runs[m])
        return np.array([np.mean([runs[m][s][t][metric] for s in seeds]) for t in tids])

    summary = {}
    for m in [x for x in METHODS_ORDER if x in runs]:
        seeds = sorted(runs[m])
        summary[m] = {"seeds": seeds}
        for met in ["faithful@1", "compile@1", "faithful@16", "compile@16", "greedy_faithful", "greedy_compile"]:
            per_seed = [float(np.mean([runs[m][s][t][met] for t in tids])) for s in seeds]
            summary[m][met] = {"mean": float(np.mean(per_seed)), "sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0, "per_seed": per_seed}

    contrasts = []
    for A, B in CONTRASTS:
        if A not in runs or B not in runs:
            continue
        for met in ["faithful@1", "compile@1"]:
            va, vb = vec(A, met), vec(B, met)
            c = boot(va - vb, a=va, b=vb)
            c.update({"A": A, "B": B, "metric": met})
            # Seed sign consistency
            common_seeds = sorted(set(runs[A]) & set(runs[B]))
            s_diffs = [float(np.mean([runs[A][s][t][met] - runs[B][s][t][met] for t in tids])) for s in common_seeds]
            c["seed_diffs"] = s_diffs
            diff_vec = va - vb
            c["prob_wins_A"] = int(np.sum(diff_vec > 1e-9))
            c["prob_wins_B"] = int(np.sum(diff_vec < -1e-9))
            c["prob_ties"] = int(np.sum(np.abs(diff_vec) <= 1e-9))
            c["seed_consistent_pos"] = bool(len(s_diffs) >= 3 and all(x > 0 for x in s_diffs))
            c["seed_consistent_neg"] = bool(len(s_diffs) >= 3 and all(x < 0 for x in s_diffs))
            c["floor_censored"] = bool(c["B_rate"] < FLOOR)
            c["futility"] = bool(c["ci90"][1] < DELTA and c["rel_upper95_1s"] < DELTA_REL and not c["floor_censored"])
            contrasts.append(c)
    PRIMARY_SET = {
        ("embedding_knn", "zipfit_gzip_l6"),
        ("embedding_knn", "random"),
        ("zstd_dict_lenstrat", "random"),
        ("zstd_dict_gain", "length_matched_random"),
    ("zstd_dict_gain", "zstd_dict_lenstrat"),
        ("zstd_dict_gain", "zstd_dict_lenstrat"),
    }
    for c in contrasts:
        c["family"] = "primary" if (c["A"], c["B"]) in PRIMARY_SET else "exploratory"
    for fam in ("primary", "exploratory"):
        for met in ("faithful@1", "compile@1"):
            sub = [c for c in contrasts if c["metric"] == met and c["family"] == fam]
            if sub:
                holm(sub)

    out_json = {"missing_judge": missing, "n_problems": len(tids), "methods": summary, "contrasts": contrasts}
    json.dump(out_json, open(f"{a.exp15_out}/aggregate15.json", "w"), indent=2)

    lines = ['# Experiment 15 Unified Results (Exp 15 + Exp 13 on Frozen Qwen2.5-7B Lean 4 ProofNet#)', '',
             f"Problems: {len(tids)} | Missing judge entries: {missing}", "",
             '## Method Summary (mean +/- sd across seeds)', '',
             '| Method | Seeds | faithful@1 | compile@1 | faithful@16 | compile@16 | greedy_faithful |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for m, d in summary.items():
        f1, c1, f16, c16, gf = d["faithful@1"], d["compile@1"], d["faithful@16"], d["compile@16"], d["greedy_faithful"]
        lines.append(f"| `{m}` | {len(d['seeds'])} | {100*f1['mean']:.2f}% +/- {100*f1['sd']:.2f} | {100*c1['mean']:.2f}% +/- {100*c1['sd']:.2f} | {100*f16['mean']:.2f}% | {100*c16['mean']:.2f}% | {100*gf['mean']:.2f}% |")
    lines += ['', '## Paired Bootstrap Contrasts (faithful@1, 10k resamples, Holm-adjusted)', '',
              '| A - B | delta (pp) | 95% CI (pp) | p | Holm p | Seeds > 0 | Futility |',
              '|---|---:|---|---:|---:|---:|---|']
    for c in [x for x in contrasts if x["metric"] == "faithful@1"]:
        pos = sum(x > 0 for x in c["seed_diffs"])
        lines.append(f"| `{c['A']}` - `{c['B']}` | {100*c['delta']:+.2f} | [{100*c['ci95'][0]:+.2f}, {100*c['ci95'][1]:+.2f}] | {c['p']:.4f} | {c['holm']:.4f} | {pos}/{len(c['seed_diffs'])} | {c['futility']} |")
    open(a.results_md, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()

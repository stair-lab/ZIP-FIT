#!/usr/bin/env python3
"""Exp 13 aggregation + preregistered decisions (PREREG section 6).
Per problem: faithful@1 = fraction of the n=16 T=0.8 samples that compile (autoImplicit off) AND are judged faithful;
compile@1 likewise; @16 = any of 16. Per-problem values are averaged over the 3 training seeds, then a paired bootstrap
over the 186 problems (10k resamples) gives 95% (two-sided test) and 90% (TOST) intervals."""
import argparse, glob, json, os, time
import numpy as np
from common import load_jsonl, METHODS
from lean_check import key as ckey
from judge import jkey

BT = chr(96)
PRIMARY = "zipfit_gzip_l6"; DELTA = 0.015  # TOST equivalence margin, absolute faithful@1 (PREREG 6.1)
METRICS = ["faithful@1", "compile@1", "faithful@16", "compile@16", "greedy_faithful", "greedy_compile"]
CONTRASTS = [("zipfit_gzip_l6", "length_matched_random"), ("zipfit_gzip_l6", "gzip_level0_control"), ("zipfit_gzip_l6", "random"),
             ("ncd_top_lenstrat", "ncd_bottom_lenstrat"), ("ncd_top_lenstrat", "random"), ("ncd_bottom_lenstrat", "random"),
             ("gzip_level0_control", "length_matched_random")]


def q(x):
    return BT + x + BT


def boot(d, B=10000, seed=0):
    d = np.asarray(d, float); bs = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return {"delta": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], "p": p}


def verdict(c):
    lo, hi = c["ci95"]; l9, h9 = c["ci90"]
    c["verdict"] = "A BETTER" if lo > 0 else ("B BETTER" if hi < 0 else "NO SIGNIFICANT DIFFERENCE")
    c["equivalent_tost"] = bool(l9 > -DELTA and h9 < DELTA)
    return c


def holm(cs):
    cs = sorted(cs, key=lambda c: c["p"]); m = 0
    for i, c in enumerate(cs):
        m = max(m, min(1.0, (len(cs) - i) * c["p"])); c["holm"] = m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", required=True); ap.add_argument("--results_md", required=True)
    a = ap.parse_args(); out = a.out_dir
    probs = load_jsonl(f"{out}/data/eval_test.jsonl"); P = {p["id"]: p for p in probs}; tids = [p["id"] for p in probs]
    comp = {}
    for l in open(f"{out}/lean/compile_cache.jsonl"):
        r = json.loads(l); comp[r["key"]] = r["ok"]
    jud = {}
    if os.path.exists(f"{out}/judge/judge_cache.jsonl"):
        for l in open(f"{out}/judge/judge_cache.jsonl"):
            r = json.loads(l); jud[r["key"]] = r["faithful"]
    runs = {}; missing = [0]
    for g in sorted(glob.glob(f"{out}/runs/*/generations.json")):
        G = json.load(open(g)); m, s = G["method"], G["seed"]
        tm = json.load(open(os.path.join(os.path.dirname(g), "train_meta.json")))["meta"]
        per, lens = {}, []
        for rec in G["problems"]:
            h = P[rec["id"]]["header"]
            def score(it):
                c = bool(it["ok_shape"] and comp.get(ckey(h, it["stmt"]), False)); f = False
                if c:
                    k = jkey(rec["id"], it["stmt"])
                    if k not in jud: missing[0] += 1
                    f = bool(jud.get(k, False))
                return c, f
            sc = [score(it) for it in rec["samples"]]; gc, gf = score(rec["greedy"]); n = len(sc)
            per[rec["id"]] = {"compile@1": sum(c for c, _ in sc) / n, "faithful@1": sum(f for _, f in sc) / n,
                              "compile@16": float(any(c for c, _ in sc)), "faithful@16": float(any(f for _, f in sc)),
                              "greedy_compile": float(gc), "greedy_faithful": float(gf)}
            lens += [len(it["stmt"]) for it in rec["samples"]]
        met = {k: float(np.mean([d[k] for d in per.values()])) for k in METRICS}
        met.update({"median_stmt_chars": float(np.median(lens)), "ce_gold_test": tm.get("ce_gold_test"), "n_docs": tm.get("n_docs"),
                    "trained_tokens": tm.get("trained_tokens"), "final_train_loss": tm.get("final_train_loss")})
        runs.setdefault(m, {})[s] = {"metrics": met, "per_problem": per}
    pm = lambda m, k: np.array([np.mean([runs[m][s]["per_problem"][t][k] for s in runs[m]]) for t in tids])
    rows = {}
    for m in runs:
        rows[m] = {"seeds": sorted(runs[m])}
        for k in METRICS + ["median_stmt_chars", "ce_gold_test", "final_train_loss"]:
            v = [runs[m][s]["metrics"][k] for s in runs[m] if runs[m][s]["metrics"][k] is not None]
            rows[m][k] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0] if v else [None, None]
        for k in METRICS[:4]:
            rows[m][k + "_ci95"] = boot(pm(m, k))["ci95"]
        rows[m]["n_docs"] = next(iter(runs[m].values()))["metrics"]["n_docs"]
    comps = []
    for A, B in CONTRASTS:
        if A in runs and B in runs:
            for k in METRICS:
                c = boot(pm(A, k) - pm(B, k)); c.update({"A": A, "B": B, "metric": k}); comps.append(verdict(c))
    get = lambda A, B, k: next((c for c in comps if c["A"] == A and c["B"] == B and c["metric"] == k), None)
    fam_a = [c for c in (get(PRIMARY, "length_matched_random", "faithful@1"), get(PRIMARY, "gzip_level0_control", "faithful@1")) if c]
    holm(fam_a)
    fam_b = [c for c in (get("ncd_top_lenstrat", "ncd_bottom_lenstrat", "faithful@1"), get("ncd_top_lenstrat", "random", "faithful@1")) if c]
    holm(fam_b)
    if len(fam_a) == 2:
        if all(c["verdict"] == "A BETTER" and c["holm"] < 0.05 for c in fam_a): Ha = "CONFIRMED"
        elif any(c["verdict"] == "B BETTER" for c in fam_a): Ha = "REFUTED (a length control is better)"
        elif all(c["equivalent_tost"] for c in fam_a): Ha = "REFUTED (equivalent within +-1.5 pp to both length controls)"
        else: Ha = "INCONCLUSIVE"
    else: Ha = "INCOMPLETE"
    tb = get("ncd_top_lenstrat", "ncd_bottom_lenstrat", "faithful@1")
    if tb:
        if tb["verdict"] == "A BETTER" and tb["holm"] < 0.05: Hb = "CONFIRMED"
        elif tb["verdict"] == "B BETTER": Hb = "REFUTED (bottom-NCD better)"
        elif tb["equivalent_tost"]: Hb = "REFUTED (top ~ bottom within +-1.5 pp)"
        else: Hb = "INCONCLUSIVE"
    else: Hb = "INCOMPLETE"
    if Ha == "CONFIRMED" and Hb == "CONFIRMED": H = "CONFIRMED"
    elif Ha.startswith("REFUTED"): H = "REFUTED" + (" (but within-length NCD structure helps: H13b CONFIRMED)" if Hb == "CONFIRMED" else "")
    elif Ha == "INCOMPLETE" or Hb == "INCOMPLETE": H = "INCOMPLETE"
    else: H = "INCONCLUSIVE (mixed or underpowered; see H13a/H13b)"
    lean_c = json.load(open(f"{out}/lean/controls.json")) if os.path.exists(f"{out}/lean/controls.json") else {}
    judge_c = json.load(open(f"{out}/judge/controls.json")) if os.path.exists(f"{out}/judge/controls.json") else {}
    agg = {"H13": H, "H13a": Ha, "H13b": Hb, "delta_tost": DELTA, "rows": rows, "comparisons": comps, "lean_controls": lean_c,
           "judge_controls": judge_c, "missing_judge_for_compiled": missing[0], "n_runs": sum(len(v) for v in runs.values())}
    json.dump(agg, open(f"{out}/aggregate.json", "w"), indent=1)
    pc = lambda x: "-" if x is None else f"{100*x:.2f}"
    L = ["# Exp 13 results (auto): Qwen2.5-7B, ProofNet#-test n=186, autoImplicit off", "",
         f"As of {time.strftime('%m-%d-%Y %H:%M %Z')}. Runs: {agg['n_runs']}. Lean controls: {lean_c}. Judge controls: {judge_c}. Compiled-but-unjudged: {missing[0]}.", "",
         f"## Preregistered verdicts: H13 = **{H}**; H13a (vs length controls) = **{Ha}**; H13b (top vs bottom NCD within length) = **{Hb}**", ""]
    for c in fam_a + fam_b:
        L.append(f"- faithful@1 {q(c['A'])} - {q(c['B'])} = {100*c['delta']:+.2f} pp, 95% CI [{100*c['ci95'][0]:+.2f}, {100*c['ci95'][1]:+.2f}], 90% CI [{100*c['ci90'][0]:+.2f}, {100*c['ci90'][1]:+.2f}], Holm p {c['holm']:.4f}, TOST-equivalent(+-1.5pp) {c['equivalent_tost']}")
    L += ["", "| Method | seeds | faithful@1 [95% CI] | compile@1 [95% CI] | faithful@16 | compile@16 | greedy faithful | greedy compile | median stmt chars | CE gold | docs |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in sorted(rows, key=lambda m: -(rows[m]["faithful@1"][0] or 0)):
        r = rows[m]
        L.append(f"| {q(m)} | {len(r['seeds'])} | {pc(r['faithful@1'][0])} [{pc(r['faithful@1_ci95'][0])}, {pc(r['faithful@1_ci95'][1])}] | {pc(r['compile@1'][0])} [{pc(r['compile@1_ci95'][0])}, {pc(r['compile@1_ci95'][1])}] | {pc(r['faithful@16'][0])} | {pc(r['compile@16'][0])} | {pc(r['greedy_faithful'][0])} | {pc(r['greedy_compile'][0])} | {r['median_stmt_chars'][0]:.0f} | {r['ce_gold_test'][0]:.4f} | {r['n_docs']} |")
    L += ["", "## All contrasts (A - B, pp)", "", "| A | B | metric | delta | 95% CI | 90% CI | p | Holm | TOST eq |", "|---|---|---|---|---|---|---|---|---|"]
    for c in comps:
        L.append(f"| {q(c['A'])} | {q(c['B'])} | {c['metric']} | {100*c['delta']:+.2f} | [{100*c['ci95'][0]:+.2f}, {100*c['ci95'][1]:+.2f}] | [{100*c['ci90'][0]:+.2f}, {100*c['ci90'][1]:+.2f}] | {c['p']:.4f} | {c.get('holm', '')} | {c['equivalent_tost']} |")
    open(a.results_md, "w").write("\n".join(L) + "\n"); print("\n".join(L[:14]))


if __name__ == "__main__":
    main()

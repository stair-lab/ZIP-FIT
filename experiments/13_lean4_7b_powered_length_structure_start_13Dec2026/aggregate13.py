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
PRIMARY = "zipfit_gzip_l6"; DELTA = 0.015; DELTA_REL = 0.25; FLOOR = 0.05  # PREREG amendment A1 (section 7)
METRICS = ["faithful@1", "compile@1", "faithful@16", "compile@16", "greedy_faithful", "greedy_compile"]
CONTRASTS = [("zipfit_gzip_l6", "length_matched_random"), ("zipfit_gzip_l6", "gzip_level0_control"), ("zipfit_gzip_l6", "random"),
             ("ncd_top_lenstrat", "ncd_bottom_lenstrat"), ("ncd_top_lenstrat", "random"), ("ncd_bottom_lenstrat", "random"),
             ("gzip_level0_control", "length_matched_random")]


def q(x):
    return BT + x + BT


def boot(d, B=10000, seed=0, a=None, b=None):
    d = np.asarray(d, float); idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d))); bs = d[idx].mean(1)
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    out = {"delta": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], "p": p}
    if a is not None:  # relative lift (A-B)/B computed inside each resample (A1)
        ra = np.asarray(a, float)[idx].mean(1); rb = np.asarray(b, float)[idx].mean(1)
        rel = (ra - rb) / np.maximum(rb, 1e-9)
        out["rel"] = float((np.mean(a) - np.mean(b)) / max(np.mean(b), 1e-9)); out["rel_upper95_1s"] = float(np.percentile(rel, 95))
        out["B_rate"] = float(np.mean(b))
    return out


def verdict(c):
    lo, hi = c["ci95"]
    c["verdict"] = "A BETTER" if lo > 0 else ("B BETTER" if hi < 0 else "NO SIGNIFICANT DIFFERENCE")
    c["equivalent_tost"] = bool(c["ci90"][0] > -DELTA and c["ci90"][1] < DELTA)  # reported only
    # one-sided non-superiority (futility), A1: abs upper one-sided 95% bound < DELTA AND relative upper bound < DELTA_REL,
    # and only if the comparator is above the floor
    c["floor_censored"] = bool(c.get("B_rate", 1.0) < FLOOR)
    c["futility"] = bool(c["ci90"][1] < DELTA and c.get("rel_upper95_1s", 0.0) < DELTA_REL and not c["floor_censored"])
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
                c = boot(pm(A, k) - pm(B, k), a=pm(A, k), b=pm(B, k)); c.update({"A": A, "B": B, "metric": k})
                c["seed_diffs"] = [float(np.mean([runs[A][sd]["per_problem"][t][k] - runs[B][sd]["per_problem"][t][k] for t in tids])) for sd in sorted(set(runs[A]) & set(runs[B]))]
                c["seeds_same_sign"] = bool(len(c["seed_diffs"]) >= 3 and (all(x > 0 for x in c["seed_diffs"]) or all(x < 0 for x in c["seed_diffs"])))
                comps.append(verdict(c))
    get = lambda A, B, k: next((c for c in comps if c["A"] == A and c["B"] == B and c["metric"] == k), None)
    fam_a = [c for c in (get(PRIMARY, "length_matched_random", "faithful@1"), get(PRIMARY, "gzip_level0_control", "faithful@1")) if c]
    holm(fam_a)  # Holm used only for the disjunctive LOSS call; the WIN call is an intersection-union test (no adjustment), A1
    tb = get("ncd_top_lenstrat", "ncd_bottom_lenstrat", "faithful@1"); tr = get("ncd_top_lenstrat", "random", "faithful@1")
    fam_b = [c for c in (tb, tr) if c]
    lean_c = json.load(open(f"{out}/lean/controls.json")) if os.path.exists(f"{out}/lean/controls.json") else {}
    judge_c = json.load(open(f"{out}/judge/controls.json")) if os.path.exists(f"{out}/judge/controls.json") else {}
    sel_d = json.load(open(f"{out}/diagnostics/selection_summary.json")) if os.path.exists(f"{out}/diagnostics/selection_summary.json") else {}
    invalid = []
    if lean_c and (lean_c.get("positive_control_compiled", 0) < 170 or lean_c.get("negative_control_compiled", 1) > 0): invalid.append("lean controls")
    if judge_c and (judge_c.get("gold_faithful_rate", 0) < 0.90 or judge_c.get("mismatch_faithful_rate", 1) > 0.05 or judge_c.get("unparsed", 0) > 0.02 * judge_c.get("n_items", 1)): invalid.append("judge controls")
    if sel_d.get("top_vs_bottom_len_ks", {"stat": 0})["stat"] > 0.05: invalid.append("length match top/bottom")
    # learning gate (A1): some trained arm beats untuned base on faithful@1 (95% CI > 0) OR every trained arm has lower gold CE than base
    learned = None
    if "base" in runs:
        trained = [m for m in runs if m != "base"]
        beat = [m for m in trained if boot(pm(m, "faithful@1") - pm("base", "faithful@1"))["ci95"][0] > 0]
        ce_ok = all(rows[m]["ce_gold_test"][0] is not None and rows[m]["ce_gold_test"][0] < rows["base"]["ce_gold_test"][0] for m in trained)
        learned = bool(beat or ce_ok)
        if not learned: invalid.append("no learning vs untuned base")
    def call(c, holm_p=None):
        if c["verdict"] == "A BETTER" and c["seeds_same_sign"]:
            return "WIN-SMALL" if c["futility"] else "WIN"
        if c["verdict"] == "B BETTER" and (holm_p is None or holm_p < 0.05): return "LOSS"
        if c["futility"]: return "FUTILE"
        return "INCONCLUSIVE" + (" (floor-censored)" if c["floor_censored"] else "")
    if invalid: Ha = Hb = "INVALID (" + ", ".join(invalid) + ")"
    else:
        if len(fam_a) == 2:
            ca = [call(c, c["holm"]) for c in fam_a]
            if all(x == "WIN" for x in ca): Ha = "CONFIRMED"
            elif all(x.startswith("WIN") for x in ca): Ha = "CONFIRMED-SMALL (significant but below the practical margin)"
            elif "LOSS" in ca: Ha = "REFUTED (a length control is significantly better)"
            elif "FUTILE" in ca: Ha = "REFUTED (non-superiority: a gain over a length control beyond the margin is ruled out)"
            else: Ha = "INCONCLUSIVE"
            for c, x in zip(fam_a, ca): c["call"] = x
        else: Ha = "INCOMPLETE"
        if tb:
            x = call(tb); tb["call"] = x
            qual = ""
            if tr: qual = "" if tr["verdict"] == "A BETTER" else " [top not significantly above random: bad-tail filtering only]"
            Hb = {"WIN": "CONFIRMED", "WIN-SMALL": "CONFIRMED-SMALL", "LOSS": "REFUTED (bottom-NCD better)", "FUTILE": "REFUTED (non-superiority)"}.get(x, x) + qual
        else: Hb = "INCOMPLETE"
    if Ha.startswith("INVALID"): H = Ha
    elif Ha == "CONFIRMED" and Hb.startswith("CONFIRMED") and "bad-tail" not in Hb: H = "CONFIRMED"
    elif Ha.startswith("REFUTED") or Hb.startswith("REFUTED"): H = "REFUTED"
    elif "INCOMPLETE" in (Ha, Hb): H = "INCOMPLETE"
    else: H = "INCONCLUSIVE"
    flags = []
    for c in fam_a + fam_b:
        cc = get(c["A"], c["B"], "compile@1")
        if cc and c["verdict"] == "A BETTER" and cc["delta"] < 0: flags.append(f"{c['A']}-{c['B']}: faithful win with negative compile@1 (judge-driven)")
    agg = {"flags": flags, "learned_vs_base": learned, "invalid": invalid, "H13": H, "H13a": Ha, "H13b": Hb, "delta_tost": DELTA, "rows": rows, "comparisons": comps, "lean_controls": lean_c,
           "judge_controls": judge_c, "missing_judge_for_compiled": missing[0], "n_runs": sum(len(v) for v in runs.values())}
    json.dump(agg, open(f"{out}/aggregate.json", "w"), indent=1)
    pc = lambda x: "-" if x is None else f"{100*x:.2f}"
    L = ["# Exp 13 results (auto): Qwen2.5-7B, ProofNet#-test n=186, autoImplicit off", "",
         f"As of {time.strftime('%m-%d-%Y %H:%M %Z')}. Runs: {agg['n_runs']}. Lean controls: {lean_c}. Judge controls: {judge_c}. Compiled-but-unjudged: {missing[0]}.", "",
         f"Flags: {flags}. Learned vs untuned base: {learned}. Invalid: {invalid}.", "", f"## Preregistered verdicts (PREREG 6 + amendment A1): H13 = **{H}**; H13a (vs length controls) = **{Ha}**; H13b (top vs bottom NCD within length) = **{Hb}**", ""]
    for c in fam_a + fam_b:
        L.append(f"- faithful@1 {q(c['A'])} - {q(c['B'])} = {100*c['delta']:+.2f} pp, 95% CI [{100*c['ci95'][0]:+.2f}, {100*c['ci95'][1]:+.2f}], 90% CI [{100*c['ci90'][0]:+.2f}, {100*c['ci90'][1]:+.2f}], Holm p {c.get('holm', float('nan')):.4f}, seeds {['%+.2f' % (100*x) for x in c['seed_diffs']]}, rel {c.get('rel', 0):+.2f} (1s-95% upper {c.get('rel_upper95_1s', 0):+.2f}), futility {c['futility']}, floor {c['floor_censored']}, call {c.get('call', '')}")
    L += ["", "| Method | seeds | faithful@1 [95% CI] | compile@1 [95% CI] | faithful@16 | compile@16 | greedy faithful | greedy compile | median stmt chars | CE gold | docs |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in sorted(rows, key=lambda m: -(rows[m]["faithful@1"][0] or 0)):
        r = rows[m]
        L.append(f"| {q(m)} | {len(r['seeds'])} | {pc(r['faithful@1'][0])} [{pc(r['faithful@1_ci95'][0])}, {pc(r['faithful@1_ci95'][1])}] | {pc(r['compile@1'][0])} [{pc(r['compile@1_ci95'][0])}, {pc(r['compile@1_ci95'][1])}] | {pc(r['faithful@16'][0])} | {pc(r['compile@16'][0])} | {pc(r['greedy_faithful'][0])} | {pc(r['greedy_compile'][0])} | {r['median_stmt_chars'][0]:.0f} | {r['ce_gold_test'][0]:.4f} | {r['n_docs']} |")
    L += ["", "## All contrasts (A - B, pp)", "", "| A | B | metric | delta | 95% CI | 90% CI | p | Holm | futility | seeds same sign |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in comps:
        L.append(f"| {q(c['A'])} | {q(c['B'])} | {c['metric']} | {100*c['delta']:+.2f} | [{100*c['ci95'][0]:+.2f}, {100*c['ci95'][1]:+.2f}] | [{100*c['ci90'][0]:+.2f}, {100*c['ci90'][1]:+.2f}] | {c['p']:.4f} | {c.get('holm', '')} | {c['futility']} | {c['seeds_same_sign']} |")
    open(a.results_md, "w").write("\n".join(L) + "\n"); print("\n".join(L[:14]))


if __name__ == "__main__":
    main()

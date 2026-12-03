#!/usr/bin/env python3
"""Exp 12 aggregation: per-problem compile / faithful rates -> seed-averaged paired bootstrap, Holm, preregistered decision."""
import argparse, glob, json, os, re, time
import numpy as np
from common import load_jsonl, METHODS
from lean_check import key as ckey
from judge import jkey

PRIMARY = "zipfit_gzip_l6"
GATE = ["length_matched_random", "bm25"]


def boot(d, B=10000, seed=0):
    d = np.asarray(d); bs = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", required=True); ap.add_argument("--results_md", required=True)
    a = ap.parse_args(); out = a.out_dir
    probs = load_jsonl(f"{out}/data/eval_test.jsonl"); P = {p["id"]: p for p in probs}; tids = [p["id"] for p in probs]
    comp = {json.loads(l)["key"]: json.loads(l)["ok"] for l in open(f"{out}/lean/compile_cache.jsonl")}
    jud = {}
    if os.path.exists(f"{out}/judge/judge_cache.jsonl"):
        for l in open(f"{out}/judge/judge_cache.jsonl"):
            r = json.loads(l); jud[r["key"]] = r["faithful"]
    runs = {}
    missing_judge = 0
    for g in sorted(glob.glob(f"{out}/runs/*/generations.json")):
        G = json.load(open(g)); m, s = G["method"], G["seed"]
        tm = json.load(open(os.path.join(os.path.dirname(g), "train_meta.json")))["meta"]
        per = {}
        lens = []
        for rec in G["problems"]:
            h = P[rec["id"]]["header"]
            nonlocal_missing = []

            def score(it):
                c = bool(it["ok_shape"] and comp.get(ckey(h, it["stmt"]), False))
                f = False
                if c:
                    k = jkey(rec["id"], it["stmt"])
                    if k not in jud:
                        nonlocal_missing.append(k)
                    f = bool(jud.get(k, False))
                return c, f
            sc = [score(it) for it in rec["samples"]]; gc, gf = score(rec["greedy"])
            missing_judge += len(nonlocal_missing)
            n = len(sc)
            per[rec["id"]] = {"n": n, "c_compile": sum(c for c, _ in sc), "c_faithful": sum(f for _, f in sc),
                              "greedy_compile": gc, "greedy_faithful": gf,
                              "shape_ok": sum(it["ok_shape"] for it in rec["samples"]),
                              "mean_stmt_chars": float(np.mean([len(it["stmt"]) for it in rec["samples"]]))}
            lens += [len(it["stmt"]) for it in rec["samples"]]
        for d in per.values():
            d["compile@1"] = d["c_compile"] / d["n"]; d["faithful@1"] = d["c_faithful"] / d["n"]
            d["compile@10"] = float(d["c_compile"] > 0); d["faithful@10"] = float(d["c_faithful"] > 0)
        met = {k: float(np.mean([d[k] for d in per.values()])) for k in ("compile@1", "faithful@1", "compile@10", "faithful@10")}
        met.update({"greedy_compile": float(np.mean([d["greedy_compile"] for d in per.values()])),
                    "greedy_faithful": float(np.mean([d["greedy_faithful"] for d in per.values()])),
                    "shape_ok_rate": float(np.mean([d["shape_ok"] / d["n"] for d in per.values()])),
                    "median_stmt_chars": float(np.median(lens)), "ce_gold_test": tm.get("ce_gold_test")})
        json.dump({"meta": tm, "metrics": met, "per_problem": per}, open(os.path.join(os.path.dirname(g), "result.json"), "w"), indent=1)
        runs.setdefault(m, {})[s] = {"meta": tm, "metrics": met, "per_problem": per}
    metrics = ["faithful@1", "compile@1", "faithful@10", "compile@10"]
    def pm(m, k):
        return np.array([np.mean([runs[m][s]["per_problem"][t][k] for s in runs[m]]) for t in tids])
    rows = {}
    for m in runs:
        rows[m] = {"seeds": sorted(runs[m])}
        for k in metrics + ["greedy_compile", "greedy_faithful", "shape_ok_rate", "median_stmt_chars", "ce_gold_test"]:
            v = [runs[m][s]["metrics"][k] for s in runs[m] if runs[m][s]["metrics"][k] is not None]
            rows[m][k] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) if v else (None, None)
        rows[m]["n_docs"] = next(iter(runs[m].values()))["meta"].get("n_docs"); rows[m]["trained_tokens"] = next(iter(runs[m].values()))["meta"].get("trained_tokens")
    comps = []
    for ref in (PRIMARY, "random"):
        if ref not in runs: continue
        for m in runs:
            if m == ref: continue
            for k in metrics:
                d, lo, hi, p = boot(pm(m, k) - pm(ref, k)); comps.append({"method": m, "vs": ref, "metric": k, "delta": d, "lo": lo, "hi": hi, "p": p})
    fam = sorted([c for c in comps if c["vs"] == PRIMARY and c["metric"] == "faithful@1"], key=lambda c: c["p"])
    run_max = 0
    for i, c in enumerate(fam):
        run_max = max(run_max, min(1.0, (len(fam) - i) * c["p"])); c["holm"] = run_max
    dec = {}
    for metric in ("faithful@1", "compile@1"):
        dec[metric] = {}
        for ctl in GATE + ["random", "gzip_level0_control"]:
            c = [x for x in comps if x["method"] == ctl and x["vs"] == PRIMARY and x["metric"] == metric]
            if c:
                c = c[0]; v = "PRIMARY BETTER" if c["hi"] < 0 else ("CONTROL BETTER" if c["lo"] > 0 else "NO SIGNIFICANT DIFFERENCE")
                dec[metric][ctl] = {"primary_minus_control": -c["delta"], "ci": [-c["hi"], -c["lo"]], "verdict": v}
    g = dec.get("faithful@1", {})
    if all(ctl in g for ctl in GATE):
        if all(g[c]["verdict"] == "PRIMARY BETTER" for c in GATE): H = "SUPPORTED"
        elif any(g[c]["verdict"] == "CONTROL BETTER" for c in GATE): H = "REFUTED (a gating control is better with CI excluding 0)"
        else: H = "NOT SUPPORTED"
    else:
        H = "INCOMPLETE"
    lean_c = json.load(open(f"{out}/lean/controls.json")) if os.path.exists(f"{out}/lean/controls.json") else {}
    judge_c = json.load(open(f"{out}/judge/controls.json")) if os.path.exists(f"{out}/judge/controls.json") else {}
    agg = {"rows": rows, "comparisons": comps, "decision": dec, "H_AF": H, "lean_controls": lean_c, "judge_controls": judge_c,
           "missing_judge_for_compiled": missing_judge, "n_runs": sum(len(v) for v in runs.values())}
    json.dump(agg, open(f"{out}/aggregate.json", "w"), indent=1)
    f = lambda x: "—" if x[0] is None else f"{100*x[0]:.2f} ± {100*x[1]:.2f}"
    L = ["# Exp 12 results: Lean 4 autoformalization (ProofNet#-test, n=186)", "", f"**As of:** {time.strftime('%m-%d-%Y %H:%M %Z')}  ",
         f"**Runs:** {agg['n_runs']}  ", f"**Lean controls:** {lean_c}  ", f"**Judge controls:** {judge_c}  ",
         f"**Compiled candidates missing a judge verdict:** {missing_judge}", "",
         f"## Preregistered decision (PREREG §5): H_AF = **{H}**", ""]
    for metric, dd in dec.items():
        for ctl, v in dd.items():
            L.append(f"- {metric}: `{PRIMARY}` − `{ctl}` = {100*v['primary_minus_control']:+.2f} pp, 95% CI [{100*v['ci'][0]:+.2f}, {100*v['ci'][1]:+.2f}] → {v['verdict']}")
    L += ["", "## Per-method (mean ± SD over seeds, percent)", "", "| Method | seeds | faithful@1 | compile@1 | faithful@10 | compile@10 | greedy compile | greedy faithful | shape-ok | median stmt chars | CE gold (nats/tok) | docs |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in sorted(rows, key=lambda m: -(rows[m]["faithful@1"][0] or 0)):
        r = rows[m]
        L.append(f"| `{m}` | {len(r['seeds'])} | {f(r['faithful@1'])} | {f(r['compile@1'])} | {f(r['faithful@10'])} | {f(r['compile@10'])} | {f(r['greedy_compile'])} | {f(r['greedy_faithful'])} | {f(r['shape_ok_rate'])} | {r['median_stmt_chars'][0]:.0f} | {r['ce_gold_test'][0]:.4f} | {r['n_docs']} |")
    L += ["", "## Paired bootstrap over 186 problems (seed-averaged per problem, 10k resamples), method − reference, pp", "", "| Method | vs | Metric | Δ | 95% CI | p | Holm (faithful@1 vs primary) |", "|---|---|---|---|---|---|---|"]
    for c in comps:
        h = f"{c['holm']:.4f}" if "holm" in c else ""
        L.append(f"| `{c['method']}` | `{c['vs']}` | {c['metric']} | {100*c['delta']:+.2f} | [{100*c['lo']:+.2f}, {100*c['hi']:+.2f}] | {c['p']:.4f} | {h} |")
    open(a.results_md, "w").write("\n".join(L) + "\n"); print("\n".join(L[:30]))


if __name__ == "__main__":
    main()

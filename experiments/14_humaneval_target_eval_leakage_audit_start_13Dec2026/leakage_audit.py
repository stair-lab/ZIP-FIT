#!/usr/bin/env python3
"""Exp 14 (CPU): HumanEval 164-vs-82 leakage audit for ZIP-FIT.
Question: the original paper selected data with HumanEval as the target and evaluated on the same HumanEval problems.
How much does using the eval problems as the selection target pull eval-overlapping documents into the selection,
compared with a disjoint target (Exp 11: target A=82, eval B=82) and with random?
Pool = Exp 11's raw within-domain Python pool (codeparrot-clean-valid first 30k + python_code_instructions_18k_alpaca),
built BEFORE 13-gram decontamination so that overlap can be measured. Overlap = shares a word 13-gram (and 10-gram) with
a HumanEval-B problem's prompt + canonical solution. Budget 2M Qwen2.5 tokens, same truncation as Exp 11."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "11_tmlr_major_revision_phase1_start_29Nov2026"))
import select_and_diagnose as s11

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results")
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
BUDGET = 2_000_000


def grams(text, n):
    t = s11.word_tokens(text)
    return {tuple(t[j:j + n]) for j in range(len(t) - n + 1)}


def main():
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    probs, A, B, split = s11.load_humaneval(OUT + "/tmp")
    ref = json.load(open(os.path.join(HERE, "..", "11_tmlr_major_revision_phase1_start_29Nov2026", "splits", "humaneval_split.json")))
    assert split["A_ids_sha256"] == ref["A_ids_sha256"] and split["B_ids_sha256"] == ref["B_ids_sha256"], "split drift vs Exp 11"
    from datasets import load_dataset
    raw = []
    for i, r in enumerate(load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)):
        if i >= 30000: break
        raw.append(("codeparrot", r["content"]))
    for i, r in enumerate(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")):
        if i >= 18612: break
        txt = f"# {r['instruction'].strip()}\n" + (f"# Input: {r['input'].strip()}\n" if r.get("input") and r["input"].strip() else "") + r["output"].strip() + "\n"
        raw.append(("alpaca", txt))
    seen, pool = set(), []
    for src, txt in raw:
        txt = txt[:s11.MAX_CHARS]
        if len(txt.strip()) < 64: continue
        h = s11.sha(s11.norm_ws(txt))
        if h in seen: continue
        seen.add(h); pool.append({"src": src, "text": txt})
    texts = [d["text"] for d in pool]
    print(f"[pool] {len(texts)} docs ({time.time()-t0:.0f}s)", flush=True)
    G = {}
    for n in (13, 10):
        for name, ps in (("A", A), ("B", B)):
            g = set()
            for p in ps: g |= grams(p["prompt"] + p["canonical_solution"], n)
            G[(name, n)] = g
    perB = {n: [set() for _ in B] for n in (13, 10)}
    Bg = {n: [grams(p["prompt"] + p["canonical_solution"], n) for p in B] for n in (13, 10)}
    flags = {k: np.zeros(len(texts), bool) for k in ("A13", "B13", "A10", "B10")}
    hitB = {13: [set() for _ in texts], 10: [set() for _ in texts]}
    for i, x in enumerate(texts):
        for n in (13, 10):
            gx = grams(x, n)
            flags[f"A{n}"][i] = bool(gx & G[("A", n)]); flags[f"B{n}"][i] = bool(gx & G[("B", n)])
            if flags[f"B{n}"][i]:
                hitB[n][i] = {j for j, bg in enumerate(Bg[n]) if gx & bg}
    BP = {n: set().union(*[grams(p["prompt"], n) for p in B]) for n in (13,)}
    BS = {n: set().union(*[grams(p["canonical_solution"], n) for p in B]) for n in (13,)}
    flags["Bprompt13"] = np.array([bool(grams(x, 13) & BP[13]) for x in texts])
    flags["Bsol13"] = np.array([bool(grams(x, 13) & BS[13]) for x in texts])
    flags["all164_13"] = flags["A13"] | flags["B13"]
    src = np.array([d["src"] for d in pool])
    print("[flags] " + str({k: int(v.sum()) for k, v in flags.items()}), flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
    ntok = np.array([min(len(x), s11.MAX_TOK_PER_DOC) + 1 for x in tok(texts, add_special_tokens=False)["input_ids"]])
    tgt = lambda ps: [p["prompt"] + p["canonical_solution"] for p in ps]
    sc = {}
    for name, T in (("target_all164_legacy", tgt(probs)), ("target_A82_disjoint", tgt(A)), ("target_B82_eval_only", tgt(B))):
        w = time.time(); sc[name] = s11.zipfit_scores(texts, T, "gzip", 6, False, False, WORKERS); print(f"[score] {name} {time.time()-w:.0f}s", flush=True)
    sc["gzip0_length_only"] = s11.zipfit_scores(texts, tgt(A), "gzip", 0, False, False, WORKERS)
    sels = {}
    for k, v in sc.items():
        sels["zipfit_" + k if not k.startswith("gzip0") else k] = s11.fill_budget(np.argsort(-v, kind="stable"), ntok, BUDGET)[0]
    for s in (42, 43, 44):
        sels[f"random_seed{s}"] = s11.fill_budget(np.random.default_rng(s).permutation(len(texts)), ntok, BUDGET)[0]
    decon = ~(flags["A13"] | flags["B13"])
    for s_ in (42, 43, 44):
        idd = np.where(decon)[0]
        sels[f"random_decontaminated_seed{s_}"] = [int(idd[i]) for i in s11.fill_budget(np.random.default_rng(s_).permutation(len(idd)), ntok[idd], BUDGET)[0]]  # Exp 11 pool: drop anything overlapping any of the 164 problems
    idx_d = np.where(decon)[0]
    sd = s11.zipfit_scores([texts[i] for i in idx_d], tgt(A), "gzip", 6, False, False, WORKERS)
    sels["exp11_style_decontaminated_target_A82"] = [int(idx_d[i]) for i in s11.fill_budget(np.argsort(-sd, kind="stable"), ntok[idx_d], BUDGET)[0]]
    rep = {"pool_docs": len(texts), "pool_tokens": int(ntok.sum()), "budget": BUDGET,
           "pool_rates": {k: float(v.mean()) for k, v in flags.items()}, "pool_counts": {k: int(v.sum()) for k, v in flags.items()}, "selections": {},
           "pool_by_source": {sname: {"docs": int((src == sname).sum()), "B13_rate": float(flags["B13"][src == sname].mean()), "tok_median": float(np.median(ntok[src == sname]))} for sname in ("codeparrot", "alpaca")},
           "scoring_note": "ZIP-FIT score = mean over targets of (1 - NCD(doc, single target)); targets are never concatenated, so no 32 KB DEFLATE window issue"}
    rnd = {}
    for k, ids in sels.items():
        ids = np.array(ids)
        r = {"n_docs": int(len(ids)), "tok_median": float(np.median(ntok[ids]))}
        for n in (13, 10):
            r[f"docs_overlapping_B_{n}gram"] = int(flags[f"B{n}"][ids].sum())
            r[f"frac_docs_overlapping_B_{n}gram"] = float(flags[f"B{n}"][ids].mean())
            r[f"frac_tokens_in_B_overlap_docs_{n}gram"] = float(ntok[ids][flags[f"B{n}"][ids]].sum() / ntok[ids].sum())
            cov = set().union(*[hitB[n][i] for i in ids]) if len(ids) else set()
            r[f"B_problems_touched_{n}gram"] = len(cov)
        r["frac_docs_overlapping_all164_13gram"] = float(flags["all164_13"][ids].mean())
        r["frac_docs_Bprompt13"] = float(flags["Bprompt13"][ids].mean()); r["frac_docs_Bsolution13"] = float(flags["Bsol13"][ids].mean())
        r["count_docs_overlapping_B_13gram"] = int(flags["B13"][ids].sum())
        r["by_source"] = {sname: {"frac_of_selection": float((src[ids] == sname).mean()),
                                  "B13_rate_within_source": float(flags["B13"][ids][src[ids] == sname].mean()) if (src[ids] == sname).any() else None}
                          for sname in ("codeparrot", "alpaca")}
        rep["selections"][k] = r
    base = {n: np.mean([rep["selections"][f"random_seed{s}"][f"frac_docs_overlapping_B_{n}gram"] for s in (42, 43, 44)]) for n in (13, 10)}
    based = np.mean([rep["selections"][f"random_decontaminated_seed{s}"]["frac_docs_overlapping_B_10gram"] for s in (42, 43, 44)])
    rep["selections"]["exp11_style_decontaminated_target_A82"]["amplification_vs_decontaminated_random_10gram"] = float(rep["selections"]["exp11_style_decontaminated_target_A82"]["frac_docs_overlapping_B_10gram"] / based)
    for k, r in rep["selections"].items():
        for n in (13, 10):
            r[f"amplification_vs_random_{n}gram"] = float(r[f"frac_docs_overlapping_B_{n}gram"] / base[n]) if base[n] > 0 else None
    from scipy.stats import spearmanr
    S = {k: set(v) for k, v in sels.items()}
    rep["jaccard"] = {x: {y: len(S[x] & S[y]) / max(1, len(S[x] | S[y])) for y in S} for x in S}
    ks = list(sc)
    rep["score_spearman"] = {x: {y: float(spearmanr(sc[x], sc[y]).correlation) for y in ks} for x in ks}
    rep["score_spearman_vs_len"] = {x: float(spearmanr(sc[x], ntok).correlation) for x in ks}
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(f"{OUT}/leakage_audit.json", "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Exp 13 CPU stage. Reuses Exp 12's frozen pool / ProofNet# split / selections byte-for-byte (same Qwen2.5 tokenizer family),
and adds two length-stratified NCD arms (PREREG section 3):
  ncd_top_lenstrat    : within each of 100 pool-token-length quantile bins, take the highest ZIP-FIT (gzip-6 NCD) scores,
                        with per-bin quotas proportional to the POOL length distribution (i.e. what plain random gets).
  ncd_bottom_lenstrat : same quotas, lowest ZIP-FIT scores.
Both arms have (near-)identical length profiles to each other and to random, so length cannot separate them; any
downstream gap between them is attributable to target-aligned compression similarity within length."""
import argparse, json, os, shutil, time
import numpy as np
from common import load_jsonl, strip_header, statement_doc
import select_and_diagnose as s11

N_BINS = 100
COPY = ["zipfit_gzip_l6", "gzip_level0_control"] + [f"{m}_seed{s}" for m in ("length_matched_random", "random") for s in (42, 43, 44)]


def strat(scores, ntok, budget, top):
    edges = np.quantile(ntok, np.linspace(0, 1, N_BINS + 1)[1:-1])
    bins = np.digitize(ntok, edges)
    frac = budget / ntok.sum()
    sel, tot = [], 0
    per_bin = {}
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        o = idx[np.argsort(-scores[idx] if top else scores[idx], kind="stable")]
        quota = frac * ntok[idx].sum()
        got, t = [], 0
        for i in o:
            if t >= quota:
                break
            got.append(int(i)); t += int(ntok[i])
        per_bin[int(b)] = got
        sel += got; tot += t
    return sel, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp12_out", required=True); ap.add_argument("--out_dir", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--budget_tokens", type=int, default=2_000_000); ap.add_argument("--workers", type=int, default=128)
    a = ap.parse_args(); out = a.out_dir; t0 = time.time()
    for d in ("data", "selections", "diagnostics", "splits"):
        os.makedirs(f"{out}/{d}", exist_ok=True)
    for f in ("pool.jsonl", "target_valid.jsonl", "eval_test.jsonl"):
        shutil.copy(f"{a.exp12_out}/data/{f}", f"{out}/data/{f}")
    shutil.copy(f"{a.exp12_out}/splits/proofnet_split.json", f"{out}/splits/proofnet_split.json")
    for c in COPY:
        shutil.copy(f"{a.exp12_out}/selections/{c}.json", f"{out}/selections/{c}.json")
    pool = load_jsonl(f"{out}/data/pool.jsonl"); texts = [d["text"] for d in pool]
    valid = load_jsonl(f"{out}/data/target_valid.jsonl")
    targets = [statement_doc(r["nl"], strip_header(r["formal"])) for r in valid]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    ntok = np.array([min(len(x), s11.MAX_TOK_PER_DOC) + 1 for x in tok(texts, add_special_tokens=False)["input_ids"]])
    sc = np.asarray(s11.zipfit_scores(texts, targets, "gzip", 6, False, False, a.workers))
    # sanity: recomputed ZIP-FIT top-k must equal Exp 12's frozen ZIP-FIT selection
    z12 = json.load(open(f"{out}/selections/zipfit_gzip_l6.json"))["ids"]
    zre, _ = s11.fill_budget(np.argsort(-sc, kind="stable"), ntok, a.budget_tokens)
    same = zre == z12
    print(f"[check] recomputed zipfit selection identical to Exp 12: {same}", flush=True)
    assert same, "ZIP-FIT recompute does not match Exp 12 selection (tokenizer or pool drift)"
    np.save(f"{out}/diagnostics/zipfit_scores.npy", sc); np.save(f"{out}/diagnostics/ntok.npy", ntok)
    for name, top in (("ncd_top_lenstrat", True), ("ncd_bottom_lenstrat", False)):
        sel, tot = strat(sc, ntok, a.budget_tokens, top)
        lens = ntok[sel]
        json.dump({"method": name, "selection_seed": None, "ids": sel, "n_docs": len(sel), "tokens": int(tot),
                   "tok_len": {"mean": float(lens.mean()), "median": float(np.median(lens))}, "n_bins": N_BINS},
                  open(f"{out}/selections/{name}.json", "w"))
        print(f"[select] {name}: {len(sel)} docs {tot:,} tok median {np.median(lens):.0f}", flush=True)
    from scipy.stats import spearmanr, ks_2samp
    sels = {f[:-5]: json.load(open(f"{out}/selections/{f}"))["ids"] for f in sorted(os.listdir(f"{out}/selections"))}
    diag = {"pool_docs": len(texts), "pool_tokens": int(ntok.sum()), "spearman_zipfit_vs_len": float(spearmanr(sc, ntok).correlation), "selections": {}}
    for k, ids in sels.items():
        ids = np.array(ids)
        diag["selections"][k] = {"n_docs": int(len(ids)), "tokens": int(ntok[ids].sum()), "tok_median": float(np.median(ntok[ids])),
                                 "tok_mean": float(ntok[ids].mean()), "zipfit_score_mean": float(sc[ids].mean()),
                                 "zipfit_score_median": float(np.median(sc[ids])),
                                 "src_frac_lean_workbook": float(np.mean([pool[i]["src"] == "lean_workbook" for i in ids]))}
    top, bot = np.array(sels["ncd_top_lenstrat"]), np.array(sels["ncd_bottom_lenstrat"])
    diag["top_vs_bottom_len_ks"] = {"stat": float(ks_2samp(ntok[top], ntok[bot]).statistic), "p": float(ks_2samp(ntok[top], ntok[bot]).pvalue)}
    diag["top_vs_random42_len_ks"] = float(ks_2samp(ntok[top], ntok[np.array(sels["random_seed42"])]).statistic)
    S = {k: set(v) for k, v in sels.items()}
    diag["jaccard"] = {x: {y: len(S[x] & S[y]) / max(1, len(S[x] | S[y])) for y in S} for x in S}
    diag["top10_top_lenstrat"] = [texts[i][:200] for i in top[np.argsort(-sc[top])][:5]]
    diag["top10_bottom_lenstrat"] = [texts[i][:200] for i in bot[np.argsort(sc[bot])][:5]]
    diag["wall_s"] = time.time() - t0
    json.dump(diag, open(f"{out}/diagnostics/selection_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in diag.items() if k not in ("jaccard", "top10_top_lenstrat", "top10_bottom_lenstrat")}, indent=1), flush=True)


if __name__ == "__main__":
    main()

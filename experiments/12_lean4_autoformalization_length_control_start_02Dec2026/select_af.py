#!/usr/bin/env python3
"""Exp 12 CPU stage: build the Lean-only NL->FL pool, decontaminate it against ProofNet# (valid+test),
freeze target (ProofNet#-valid, 185) and eval (ProofNet#-test, 186), run six selectors at a matched budget.
Selector implementations are imported unchanged from Exp 11 (select_and_diagnose.py)."""
import argparse, hashlib, json, os, random, time
import numpy as np
from common import METHODS, SEEDS, strip_header, statement_doc, eval_prompt
import select_and_diagnose as s11  # Exp 11 implementations: zipfit_scores, bm25_scores, dsir_logweights, fill_budget, length_matched, word_tokens, norm_ws, sha

NGRAM = 13
POOL_SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--budget_tokens", type=int, default=2_000_000)
    ap.add_argument("--n_herald", type=int, default=120_000)
    ap.add_argument("--workers", type=int, default=128)
    a = ap.parse_args(); out = a.out_dir; t0 = time.time()
    for d in ("data", "selections", "diagnostics", "splits"):
        os.makedirs(f"{out}/{d}", exist_ok=True)
    from datasets import load_dataset
    pn = load_dataset("PAug/ProofNetSharp")
    valid = [dict(r) for r in pn["valid"]]; test = [dict(r) for r in pn["test"]]
    assert len(valid) == 185 and len(test) == 186 and not {r["id"] for r in valid} & {r["id"] for r in test}
    for name, rows in (("target_valid", valid), ("eval_test", test)):
        with open(f"{out}/data/{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "nl": r["nl_statement"], "header": r["lean4_src_header"],
                                    "formal": r["lean4_formalization"], "prompt": eval_prompt(r["nl_statement"])}) + "\n")
    split = {"source": "PAug/ProofNetSharp", "target": "valid (185)", "eval": "test (186)",
             "target_ids_sha256": s11.sha("\n".join(r["id"] for r in valid)), "eval_ids_sha256": s11.sha("\n".join(r["id"] for r in test)),
             "eval_content_sha256": s11.sha("".join(r["nl_statement"] + r["lean4_formalization"] for r in test)), "overlap": []}
    json.dump(split, open(f"{out}/splits/proofnet_split.json", "w"), indent=2)
    # decontamination index: 13-grams of NL and of formal statements, valid + test
    grams = set()
    for r in valid + test:
        for txt in (r["nl_statement"], r["lean4_formalization"]):
            t = s11.word_tokens(txt); grams.update(tuple(t[j:j + NGRAM]) for j in range(len(t) - NGRAM + 1))
    raw = []
    lw = load_dataset("internlm/Lean-Workbook", split="train")
    for r in lw:
        if r["natural_language_statement"] and r["formal_statement"]:
            raw.append(("lean_workbook", r["id"], r["natural_language_statement"], r["formal_statement"]))
    he = load_dataset("FrenzyMath/Herald_statements", split="train")
    idx = random.Random(POOL_SEED).sample(range(len(he)), a.n_herald)
    for i in sorted(idx):
        r = he[i]
        if r["informal_statement"] and r["formal_statement"]:
            raw.append(("herald", str(r["id"]), r["informal_statement"], r["formal_statement"]))
    seen, pool, st = set(), [], {"raw": len(raw), "exact_dup": 0, "proofnet_13gram": 0, "bad_shape": 0}
    for src, rid, nl, fl in raw:
        stmt = strip_header(fl)
        if not stmt.startswith(("theorem", "lemma")):
            st["bad_shape"] += 1; continue
        doc = statement_doc(nl, stmt)[:4096]
        h = s11.sha(s11.norm_ws(doc))
        if h in seen:
            st["exact_dup"] += 1; continue
        t = s11.word_tokens(nl + "\n" + stmt)
        if any(tuple(t[j:j + NGRAM]) in grams for j in range(len(t) - NGRAM + 1)):
            st["proofnet_13gram"] += 1; continue
        seen.add(h); pool.append({"id": len(pool), "src": src, "src_id": rid, "text": doc})
    st["kept"] = len(pool)
    with open(f"{out}/data/pool.jsonl", "w") as f:
        for d in pool:
            f.write(json.dumps(d) + "\n")
    print(f"[pool] {st} ({time.time()-t0:.0f}s)", flush=True)
    texts = [d["text"] for d in pool]
    targets = [statement_doc(r["nl_statement"], strip_header(r["lean4_formalization"])) for r in valid]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    ntok = np.array([min(len(x), s11.MAX_TOK_PER_DOC) + 1 for x in tok(texts, add_special_tokens=False)["input_ids"]])
    assert ntok.sum() > 3 * a.budget_tokens, f"pool too small: {ntok.sum()}"
    summ = {"pool_stats": st, "split": split, "budget_tokens": a.budget_tokens, "pool_tokens_total": int(ntok.sum()),
            "pool_tok_median": float(np.median(ntok)), "hardware": s11.hardware(), "methods": {}}
    fns = {"gzip_level0_control": lambda: s11.zipfit_scores(texts, targets, "gzip", 0, False, False, a.workers),
           "zipfit_gzip_l6": lambda: s11.zipfit_scores(texts, targets, "gzip", 6, False, False, a.workers),
           "bm25": lambda: s11.bm25_scores(texts, targets), "dsir": lambda: s11.dsir_logweights(texts, targets)}
    scores = {}
    order = ["zipfit_gzip_l6"] + [m for m in METHODS if m != "zipfit_gzip_l6"]
    for m in order:
        timing = {}
        if m in fns:
            w0 = time.time(); scores[m] = fns[m](); timing["wall_s"] = time.time() - w0
            print(f"[score] {m} {timing['wall_s']:.0f}s", flush=True)
        recs = []
        for seed in (SEEDS if m in s11.STOCHASTIC else [None]):
            if m == "random":
                sel, tot = s11.fill_budget(np.random.default_rng(seed).permutation(len(texts)), ntok, a.budget_tokens)
            elif m == "length_matched_random":
                ref = json.load(open(f"{out}/selections/zipfit_gzip_l6.json"))["ids"]
                sel, tot = s11.length_matched(ref, ntok, a.budget_tokens, seed)
            elif m == "dsir":
                g = np.random.default_rng(seed).gumbel(size=len(texts))
                sel, tot = s11.fill_budget(np.argsort(-(scores["dsir"] + g)), ntok, a.budget_tokens)
            else:
                sel, tot = s11.fill_budget(np.argsort(-scores[m], kind="stable"), ntok, a.budget_tokens)
            lens = ntok[sel]
            rec = {"method": m, "selection_seed": seed, "ids": sel, "n_docs": len(sel), "tokens": int(tot),
                   "tok_len": {"mean": float(lens.mean()), "median": float(np.median(lens))},
                   "src_frac": {s: float(np.mean([pool[i]["src"] == s for i in sel])) for s in ("lean_workbook", "herald")}, "timing": timing}
            json.dump(rec, open(f"{out}/selections/{m if seed is None else f'{m}_seed{seed}'}.json", "w"))
            recs.append({k: v for k, v in rec.items() if k != "ids"})
            print(f"[select] {m} seed={seed}: {len(sel)} docs, {tot:,} tok, median {rec['tok_len']['median']:.0f}", flush=True)
        summ["methods"][m] = recs
        if m in scores:
            from scipy.stats import spearmanr
            summ["methods"][m][0]["spearman_score_vs_len"] = float(spearmanr(scores[m], ntok).correlation)
            top = np.argsort(-scores[m], kind="stable")[:10]
            summ["methods"][m][0]["top10"] = [{"id": int(i), "tok": int(ntok[i]), "preview": texts[i][:200]} for i in top]
    sels = {f[:-5]: set(json.load(open(f"{out}/selections/{f}"))["ids"]) for f in sorted(os.listdir(f"{out}/selections"))}
    summ["jaccard"] = {x: {y: len(sels[x] & sels[y]) / max(1, len(sels[x] | sels[y])) for y in sels} for x in sels}
    summ["total_wall_s"] = time.time() - t0
    json.dump(summ, open(f"{out}/diagnostics/selection_summary.json", "w"), indent=2)
    print(f"[done] {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

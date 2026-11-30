#!/usr/bin/env python3
"""ZIP-FIT TMLR #10742 major revision, Phase 1: CPU selection + diagnostics.

Builds a clean within-domain Python pool (no C4/WikiText), decontaminates it
against all 164 HumanEval problems (13-gram overlap + exact dedup), freezes the
disjoint HumanEval-A (82 selection-target) / HumanEval-B (82 held-out eval)
split, and runs every selector at a matched token budget.

Selectors (see PREREG.md): random, length_matched_random, gzip_level0_control,
bm25, char_ngram_tfidf, embedding_knn, dsir, zipfit_gzip_l6, zipfit_lz4_l0,
zipfit_sym_gzip_l6.

Outputs (under --out_dir):
  data/pool.jsonl, data/humaneval_{A,B}.jsonl, splits/humaneval_split.json
  selections/<method>[_seed<k>].json  (selected pool ids, token counts)
  diagnostics/selection_summary.json  (length stats, timings, hardware)
"""
import argparse, gzip, hashlib, json, math, os, platform, random, re, sys, time
from multiprocessing import Pool
from typing import Dict, List

import numpy as np

SPLIT_SEED = 0
SEEDS = [42, 43, 44]
MAX_CHARS = 4096          # every pool doc is truncated to this many characters
MAX_TOK_PER_DOC = 1024    # training sequence length; budget counts truncated tokens
NGRAM_DECON = 13
STOCHASTIC = {"random", "length_matched_random", "dsir"}
ALL_METHODS = ["random", "length_matched_random", "gzip_level0_control", "bm25",
               "char_ngram_tfidf", "embedding_knn", "dsir", "zipfit_gzip_l6",
               "zipfit_lz4_l0", "zipfit_sym_gzip_l6"]


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def word_tokens(s: str) -> List[str]:
    return re.findall(r"\w+|[^\w\s]", s.lower())


# ----------------------------------------------------------------------------- data
def load_humaneval(out_dir: str):
    from datasets import load_dataset
    he = load_dataset("openai/openai_humaneval", split="test")
    probs = [dict(r) for r in he]
    ids = sorted(p["task_id"] for p in probs)
    rng = random.Random(SPLIT_SEED)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    A, B = sorted(shuffled[:82], key=lambda t: int(t.split("/")[1])), sorted(shuffled[82:], key=lambda t: int(t.split("/")[1]))
    assert len(A) == 82 and len(B) == 82 and not set(A) & set(B)
    by_id = {p["task_id"]: p for p in probs}
    os.makedirs(f"{out_dir}/data", exist_ok=True)
    os.makedirs(f"{out_dir}/splits", exist_ok=True)
    for name, idl in (("A", A), ("B", B)):
        with open(f"{out_dir}/data/humaneval_{name}.jsonl", "w") as f:
            for t in idl:
                f.write(json.dumps(by_id[t]) + "\n")
    split = {
        "split_seed": SPLIT_SEED,
        "procedure": "sorted task_ids, random.Random(0).shuffle, first 82 -> A (selection target), rest -> B (held-out eval)",
        "A_target_ids": A, "B_eval_ids": B,
        "A_ids_sha256": sha("\n".join(A)), "B_ids_sha256": sha("\n".join(B)),
        "A_content_sha256": sha("".join(by_id[t]["prompt"] + by_id[t]["canonical_solution"] for t in A)),
        "B_content_sha256": sha("".join(by_id[t]["prompt"] + by_id[t]["canonical_solution"] for t in B)),
        "overlap": sorted(set(A) & set(B)),
    }
    json.dump(split, open(f"{out_dir}/splits/humaneval_split.json", "w"), indent=2)
    return probs, [by_id[t] for t in A], [by_id[t] for t in B], split


def build_pool(probs, n_codeparrot: int, n_alpaca: int, out_dir: str):
    from datasets import load_dataset
    raw = []
    cp = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
    for i, r in enumerate(cp):
        if i >= n_codeparrot:
            break
        raw.append(("codeparrot-clean-valid", f"cp{i}", r["content"]))
    al = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    for i, r in enumerate(al):
        if i >= n_alpaca:
            break
        txt = f"# {r['instruction'].strip()}\n" + (f"# Input: {r['input'].strip()}\n" if r.get("input") and r["input"].strip() else "") + r["output"].strip() + "\n"
        raw.append(("python_code_instructions_18k_alpaca", f"al{i}", txt))
    # HumanEval 13-gram index (all 164 problems: prompt + canonical solution)
    he_grams = set()
    for p in probs:
        toks = word_tokens(p["prompt"] + p["canonical_solution"])
        he_grams.update(tuple(toks[j:j + NGRAM_DECON]) for j in range(len(toks) - NGRAM_DECON + 1))
    seen, pool, stats = set(), [], {"raw": len(raw), "too_short": 0, "exact_dup": 0, "humaneval_13gram": 0}
    for src, rid, txt in raw:
        txt = txt[:MAX_CHARS]
        if len(txt.strip()) < 64:
            stats["too_short"] += 1; continue
        h = sha(norm_ws(txt))
        if h in seen:
            stats["exact_dup"] += 1; continue
        toks = word_tokens(txt)
        if any(tuple(toks[j:j + NGRAM_DECON]) in he_grams for j in range(len(toks) - NGRAM_DECON + 1)):
            stats["humaneval_13gram"] += 1; continue
        seen.add(h)
        pool.append({"id": len(pool), "src": src, "src_id": rid, "text": txt})
    stats["kept"] = len(pool)
    with open(f"{out_dir}/data/pool.jsonl", "w") as f:
        for d in pool:
            f.write(json.dumps(d) + "\n")
    return pool, stats


# ------------------------------------------------------------------ compression
_COMP = {}

def _c(text: str, algo: str, level: int) -> int:
    b = text.encode("utf-8")
    if algo == "gzip":
        return len(gzip.compress(b, compresslevel=level, mtime=0))
    if algo == "lz4":
        import lz4.frame
        return len(lz4.frame.compress(b, compression_level=level))
    raise ValueError(algo)


def _ncd(cx, cy, cxy):
    return (cxy - min(cx, cy)) / max(cx, cy)


def _zip_worker(args):
    """Return mean ZIP-FIT similarity (1-NCD) of one pool doc vs all targets."""
    x, targets, t_sizes, algo, level, symmetric, hdr = args
    cx = _c(x, algo, level) - hdr
    sims = []
    for t, ct in zip(targets, t_sizes):
        d = _ncd(cx, ct, _c(x + t, algo, level) - hdr)
        if symmetric:
            d = 0.5 * (d + _ncd(cx, ct, _c(t + x, algo, level) - hdr))
        sims.append(1.0 - d)
    return float(np.mean(sims))


def zipfit_scores(texts, targets, algo, level, symmetric, header_subtract, workers):
    hdr = _c("", algo, level) if header_subtract else 0
    t_sizes = [_c(t, algo, level) - hdr for t in targets]
    args = [(x, targets, t_sizes, algo, level, symmetric, hdr) for x in texts]
    with Pool(workers) as p:
        return np.array(p.map(_zip_worker, args, chunksize=64))


# ------------------------------------------------------------------- baselines
def bm25_scores(texts, targets):
    from rank_bm25 import BM25Okapi
    tok = lambda s: re.findall(r"\w+", s.lower())
    bm = BM25Okapi([tok(t) for t in texts])
    acc = np.zeros(len(texts))
    for t in targets:
        s = bm.get_scores(tok(t))
        acc += s / (s.max() + 1e-12)          # per-query max-normalised, then averaged
    return acc / len(targets)


def char_tfidf_scores(texts, targets):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=2 ** 20, dtype=np.float32)
    X = vec.fit_transform(texts)                # rows L2-normalised
    T = vec.transform(targets)
    return np.asarray((X @ T.T).mean(axis=1)).ravel()   # mean cosine to targets


def embedding_scores(texts, targets, k=10):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    m.max_seq_length = 256
    X = m.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    T = m.encode(targets, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    S = X @ T.T
    k = min(k, S.shape[1])
    return np.sort(S, axis=1)[:, -k:].mean(axis=1)       # mean of k nearest targets


def _hash_feats(text, nb=10000):
    w = re.findall(r"\w+", text.lower())
    feats = w + [a + " " + b for a, b in zip(w, w[1:])]
    v = np.zeros(nb)
    for f in feats:
        v[int(hashlib.md5(f.encode()).hexdigest()[:8], 16) % nb] += 1
    return v


def dsir_logweights(texts, targets, nb=10000):
    T = np.stack([_hash_feats(t, nb) for t in targets]).sum(0) + 1.0
    X = np.stack([_hash_feats(x, nb) for x in texts])
    Q = X.sum(0) + 1.0
    lp, lq = np.log(T / T.sum()), np.log(Q / Q.sum())
    return X @ (lp - lq)


# ---------------------------------------------------------------- budget logic
def fill_budget(order, ntok, budget):
    sel, tot = [], 0
    for i in order:
        if tot >= budget:
            break
        sel.append(int(i)); tot += int(ntok[i])
    return sel, tot


def length_matched(ref_sel, ntok, budget, seed, n_bins=20):
    rng = np.random.default_rng(seed)
    edges = np.quantile(ntok, np.linspace(0, 1, n_bins + 1)[1:-1])
    bins = np.digitize(ntok, edges)
    members = {b: list(rng.permutation(np.where(bins == b)[0])) for b in np.unique(bins)}
    sel, tot, used = [], 0, set()
    ref = list(ref_sel)
    rng.shuffle(ref)
    for r in ref * 3:
        if tot >= budget:
            break
        b = bins[r]
        while members[b] and members[b][-1] in used:
            members[b].pop()
        if not members[b]:
            continue
        i = int(members[b].pop()); used.add(i); sel.append(i); tot += int(ntok[i])
    return sel, tot


def hardware():
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "node": platform.node(),
            "cpu_count": os.cpu_count(), "slurm_cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
            "slurm_job": os.environ.get("SLURM_JOB_ID")}
    try:
        info["cpu_model"] = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tokenizer", required=True, help="HF tokenizer path/name used for token budget counting")
    ap.add_argument("--budget_tokens", type=int, default=2_000_000)
    ap.add_argument("--n_codeparrot", type=int, default=30000)
    ap.add_argument("--n_alpaca", type=int, default=18612)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    a = ap.parse_args()
    out = a.out_dir
    for d in ("selections", "diagnostics"):
        os.makedirs(f"{out}/{d}", exist_ok=True)
    t0 = time.time()
    probs, A, B, split = load_humaneval(out)
    frozen = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits", "humaneval_split.json")
    if os.path.exists(frozen):
        fz = json.load(open(frozen))
        for k in ("A_ids_sha256", "B_ids_sha256", "A_content_sha256", "B_content_sha256"):
            assert fz[k] == split[k], f"split drift vs frozen PREREG split: {k}"
        print("[split] matches frozen PREREG split hashes", flush=True)
    pool, pstats = build_pool(probs, a.n_codeparrot, a.n_alpaca, out)
    print(f"[pool] {pstats}  ({time.time()-t0:.0f}s)", flush=True)
    texts = [d["text"] for d in pool]
    targets = [p["prompt"] + p["canonical_solution"] for p in A]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    ntok = np.array([min(len(x), MAX_TOK_PER_DOC) + 1 for x in tok(texts, add_special_tokens=False)["input_ids"]])
    print(f"[pool] total tokens (truncated) = {ntok.sum():,}; budget = {a.budget_tokens:,}", flush=True)
    assert ntok.sum() > 3 * a.budget_tokens, "pool too small for a selective budget"

    methods = a.methods.split(",")
    summary = {"hardware": hardware(), "pool_stats": pstats, "split": {k: v for k, v in split.items() if "ids" not in k or "sha" in k},
               "budget_tokens": a.budget_tokens, "max_chars": MAX_CHARS, "max_tok_per_doc": MAX_TOK_PER_DOC,
               "pool_tokens_total": int(ntok.sum()), "pool_tok_median": float(np.median(ntok)), "methods": {}}
    scores_cache: Dict[str, np.ndarray] = {}

    def timed(name, fn):
        w0, c0 = time.time(), time.process_time()
        s = fn()
        dt = {"wall_s": time.time() - w0, "main_proc_cpu_s": time.process_time() - c0}
        print(f"[score] {name}: wall {dt['wall_s']:.1f}s", flush=True)
        return s, dt

    score_fns = {
        "gzip_level0_control": lambda: zipfit_scores(texts, targets, "gzip", 0, False, False, a.workers),
        "zipfit_gzip_l6": lambda: zipfit_scores(texts, targets, "gzip", 6, False, False, a.workers),
        "zipfit_lz4_l0": lambda: zipfit_scores(texts, targets, "lz4", 0, False, False, a.workers),
        "zipfit_sym_gzip_l6": lambda: zipfit_scores(texts, targets, "gzip", 6, True, True, a.workers),
        "bm25": lambda: bm25_scores(texts, targets),
        "char_ngram_tfidf": lambda: char_tfidf_scores(texts, targets),
        "embedding_knn": lambda: embedding_scores(texts, targets),
        "dsir": lambda: dsir_logweights(texts, targets),
    }
    order_methods = [m for m in ALL_METHODS if m in methods and m != "zipfit_gzip_l6"]
    if "zipfit_gzip_l6" in methods or "length_matched_random" in methods:
        order_methods.insert(0, "zipfit_gzip_l6")  # length_matched_random needs its selection
    for m in order_methods:
        timing = {"wall_s": 0.0, "main_proc_cpu_s": 0.0}
        if m in score_fns:
            s, timing = timed(m, score_fns[m]); scores_cache[m] = s
            if m == "zipfit_sym_gzip_l6":
                # length control: residualise the symmetric score on log(tokens) before ranking
                L = np.log(ntok); beta = np.polyfit(L, s, 1)
                s = s - np.polyval(beta, L); scores_cache[m + "_resid"] = s
                timing["length_residual_beta"] = [float(b) for b in beta]
        runs = []
        for seed in (SEEDS if m in STOCHASTIC else [None]):
            if m == "random":
                order = np.random.default_rng(seed).permutation(len(texts))
                sel, tot = fill_budget(order, ntok, a.budget_tokens)
            elif m == "length_matched_random":
                ref = json.load(open(f"{out}/selections/zipfit_gzip_l6.json"))["ids"]
                sel, tot = length_matched(ref, ntok, a.budget_tokens, seed)
            elif m == "dsir":
                g = np.random.default_rng(seed).gumbel(size=len(texts))
                order = np.argsort(-(scores_cache["dsir"] + g))
                sel, tot = fill_budget(order, ntok, a.budget_tokens)
            else:
                order = np.argsort(-s, kind="stable")
                sel, tot = fill_budget(order, ntok, a.budget_tokens)
            name = m if seed is None else f"{m}_seed{seed}"
            lens = ntok[sel]
            rec = {"method": m, "selection_seed": seed, "ids": sel, "n_docs": len(sel), "tokens": int(tot),
                   "tok_len": {"mean": float(lens.mean()), "median": float(np.median(lens)), "p10": float(np.percentile(lens, 10)), "p90": float(np.percentile(lens, 90))},
                   "src_frac": {src: float(np.mean([pool[i]["src"] == src for i in sel])) for src in sorted({d["src"] for d in pool})},
                   "timing": timing}
            json.dump(rec, open(f"{out}/selections/{name}.json", "w"))
            runs.append({k: v for k, v in rec.items() if k != "ids"})
            print(f"[select] {name}: {len(sel)} docs, {tot:,} tok, median len {rec['tok_len']['median']:.0f}", flush=True)
        summary["methods"][m] = runs
        if m in scores_cache:
            # diagnostic: Spearman(score, length) on the whole pool + top-20 preview
            from scipy.stats import spearmanr
            summary["methods"][m][0]["spearman_score_vs_len"] = float(spearmanr(scores_cache[m], ntok).correlation)
            top = np.argsort(-s, kind="stable")[:20]
            summary["methods"][m][0]["top20"] = [{"id": int(i), "tok": int(ntok[i]), "preview": texts[i][:160]} for i in top]
    # overlap matrix (Jaccard) between selections
    sels = {f[:-5]: set(json.load(open(f"{out}/selections/{f}"))["ids"]) for f in sorted(os.listdir(f"{out}/selections"))}
    summary["jaccard"] = {a_: {b_: len(sels[a_] & sels[b_]) / max(1, len(sels[a_] | sels[b_])) for b_ in sels} for a_ in sels}
    summary["total_wall_s"] = time.time() - t0
    json.dump(summary, open(f"{out}/diagnostics/selection_summary.json", "w"), indent=2)
    print(f"[done] {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

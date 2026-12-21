#!/usr/bin/env python3
"""Exp 15 selection & diagnostics:
Compares length-deconfounded compression (ncd_ols_resid, zstd_dict_gain) and dense semantic retrieval
(embedding_knn, embedding_knn_lenmatched) on the exact frozen Exp 12/13 Lean 4 ProofNet# pool/split.
"""
import argparse, json, os, shutil, sys, time
import numpy as np
import zstandard as zstd
from scipy.stats import spearmanr, ks_2samp

HERE = os.path.dirname(os.path.abspath(__file__))
EXP13 = os.path.join(HERE, "..", "13_lean4_7b_powered_length_structure_start_13Dec2026")
EXP11 = os.path.join(HERE, "..", "11_tmlr_major_revision_phase1_start_29Nov2026")
sys.path.insert(0, EXP13)
sys.path.insert(0, EXP11)
from common import load_jsonl, strip_header, statement_doc
import select_and_diagnose as s11

N_BINS = 100
COPY_EXP13 = [
    "zipfit_gzip_l6", "gzip_level0_control", "ncd_top_lenstrat", "ncd_bottom_lenstrat",
    "length_matched_random_seed42", "length_matched_random_seed43", "length_matched_random_seed44",
    "random_seed42", "random_seed43", "random_seed44",
]


def strat(scores, ntok, budget, top=True):
    edges = np.quantile(ntok, np.linspace(0, 1, N_BINS + 1)[1:-1])
    bins = np.digitize(ntok, edges)
    frac = budget / ntok.sum()
    sel, tot = [], 0
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        o = idx[np.argsort(-scores[idx] if top else scores[idx], kind="stable")]
        quota = frac * ntok[idx].sum()
        got, t = [], 0
        for i in o:
            if t >= quota:
                break
            got.append(int(i))
            t += int(ntok[i])
        sel += got
        tot += t
    return sel, tot


def compute_ols_resid(scores, ntok):
    """Algebraic length deconfounding via OLS on [1, log(ntok), ntok, log(ntok)^2]."""
    log_l = np.log(np.maximum(ntok.astype(np.float64), 1.0))
    X = np.column_stack([np.ones_like(log_l), log_l, ntok.astype(np.float64), log_l ** 2])
    beta, _, _, _ = np.linalg.lstsq(X, scores.astype(np.float64), rcond=None)
    pred = X @ beta
    resid = scores - pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((scores - scores.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return resid, {"beta": [float(b) for b in beta], "r2": r2}


def compute_zstd_dict_gain(texts, targets, dict_size=112640, level=3):
    """Train a Zstd target dictionary exclusively on target_valid docs, then score each pool doc by
    normalized compression gain: (C_raw(x) - C_dict(x)) / C_raw(x)."""
    t0 = time.time()
    target_samples = [t.encode("utf-8") for t in targets]
    zdict = zstd.train_dictionary(dict_size, target_samples)
    c_raw = zstd.ZstdCompressor(level=level)
    c_dict = zstd.ZstdCompressor(level=level, dict_data=zdict)
    gains = np.empty(len(texts), dtype=np.float64)
    raw_sizes = np.empty(len(texts), dtype=np.int64)
    dict_sizes = np.empty(len(texts), dtype=np.int64)
    for i, t in enumerate(texts):
        b = t.encode("utf-8")
        sr = len(c_raw.compress(b))
        sd = len(c_dict.compress(b))
        raw_sizes[i] = sr
        dict_sizes[i] = sd
        gains[i] = (sr - sd) / max(sr, 1)
    wall = time.time() - t0
    return gains, {"wall_s": wall, "dict_bytes": len(zdict.as_bytes()), "level": level,
                   "mean_raw_bytes": float(raw_sizes.mean()), "mean_dict_bytes": float(dict_sizes.mean())}


def compute_bge_knn(texts, targets, model_name="BAAI/bge-base-en-v1.5", k=10, batch_size=128):
    """Encode pool & targets with BGE (CLS pooling + L2 norm) and score by mean top-k cosine similarity."""
    import torch
    from transformers import AutoTokenizer, AutoModel
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16 if device == "cuda" else torch.float32, attn_implementation="eager").to(device)
    model.eval()

    def encode(docs):
        embs = []
        with torch.no_grad():
            for i in range(0, len(docs), batch_size):
                batch = docs[i:i + batch_size]
                enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
                out = model(**enc)
                cls = out.last_hidden_state[:, 0].float()
                cls = torch.nn.functional.normalize(cls, p=2, dim=-1)
                embs.append(cls.cpu().numpy())
        return np.vstack(embs)

    t_emb = encode(targets)  # (M, D)
    p_emb = encode(texts)    # (N, D)
    # Compute cosine similarity matrix in chunks to keep RAM tiny
    k_eff = min(k, len(targets))
    scores_topk = np.empty(len(texts), dtype=np.float64)
    scores_top1 = np.empty(len(texts), dtype=np.float64)
    scores_mean = np.empty(len(texts), dtype=np.float64)
    t_T = t_emb.T  # (D, M)
    for i in range(0, len(texts), 4096):
        sim = p_emb[i:i + 4096] @ t_T  # (B, M)
        part = np.partition(sim, -k_eff, axis=1)[:, -k_eff:]
        scores_topk[i:i + 4096] = part.mean(axis=1)
        scores_top1[i:i + 4096] = sim.max(axis=1)
        scores_mean[i:i + 4096] = sim.mean(axis=1)
    wall = time.time() - t0
    return scores_topk, {
        "wall_s": wall, "model": model_name, "device": device, "k": k_eff,
        "spearman_topk_vs_top1": float(spearmanr(scores_topk, scores_top1).correlation),
        "spearman_topk_vs_mean": float(spearmanr(scores_topk, scores_mean).correlation),
    }


def save_sel(out, name, ids, ntok, extra=None):
    lens = ntok[ids]
    obj = {
        "method": name, "selection_seed": None, "ids": [int(x) for x in ids],
        "n_docs": len(ids), "tokens": int(lens.sum()),
        "tok_len": {"mean": float(lens.mean()), "median": float(np.median(lens))},
    }
    if extra:
        obj.update(extra)
    json.dump(obj, open(f"{out}/selections/{name}.json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp13_out", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--budget_tokens", type=int, default=2_000_000)
    a = ap.parse_args()
    out = a.out_dir
    for d in ("data", "selections", "diagnostics", "splits", "logs"):
        os.makedirs(f"{out}/{d}", exist_ok=True)
    for f in ("pool.jsonl", "target_valid.jsonl", "eval_test.jsonl"):
        shutil.copy(f"{a.exp13_out}/data/{f}", f"{out}/data/{f}")
    shutil.copy(f"{a.exp13_out}/splits/proofnet_split.json", f"{out}/splits/proofnet_split.json")
    for c in COPY_EXP13:
        shutil.copy(f"{a.exp13_out}/selections/{c}.json", f"{out}/selections/{c}.json")

    pool = load_jsonl(f"{out}/data/pool.jsonl")
    texts = [d["text"] for d in pool]
    valid = load_jsonl(f"{out}/data/target_valid.jsonl")
    targets = [statement_doc(r["nl"], strip_header(r["formal"])) for r in valid]

    zipfit_sc = np.load(f"{a.exp13_out}/diagnostics/zipfit_scores.npy")
    ntok = np.load(f"{a.exp13_out}/diagnostics/ntok.npy")

    # 1. OLS length-residualized gzip-6 NCD
    t0 = time.time()
    ols_resid, ols_meta = compute_ols_resid(zipfit_sc, ntok)
    ols_meta["wall_s"] = time.time() - t0
    sel_ols, _ = s11.fill_budget(np.argsort(-ols_resid, kind="stable"), ntok, a.budget_tokens)
    save_sel(out, "ncd_ols_resid", sel_ols, ntok, {"ols_r2": ols_meta["r2"]})
    np.save(f"{out}/diagnostics/ncd_ols_resid_scores.npy", ols_resid)

    # 2. Zstd target dictionary normalized compression gain
    zstd_gain, zstd_meta = compute_zstd_dict_gain(texts, targets)
    sel_zstd, _ = s11.fill_budget(np.argsort(-zstd_gain, kind="stable"), ntok, a.budget_tokens)
    save_sel(out, "zstd_dict_gain", sel_zstd, ntok, zstd_meta)
    np.save(f"{out}/diagnostics/zstd_dict_gain_scores.npy", zstd_gain)

    # Also compute length-stratified zstd_dict_gain for diagnostic comparison
    sel_zstd_ls, _ = strat(zstd_gain, ntok, a.budget_tokens, top=True)
    save_sel(out, "zstd_dict_lenstrat", sel_zstd_ls, ntok, {"n_bins": N_BINS})

    # 3. Dense Embedding-kNN (BGE-base-en-v1.5)
    bge_sc, bge_meta = compute_bge_knn(texts, targets)
    sel_bge, _ = s11.fill_budget(np.argsort(-bge_sc, kind="stable"), ntok, a.budget_tokens)
    save_sel(out, "embedding_knn", sel_bge, ntok, bge_meta)
    np.save(f"{out}/diagnostics/embedding_knn_scores.npy", bge_sc)

    # 4. Length-stratified Embedding-kNN
    sel_bge_ls, _ = strat(bge_sc, ntok, a.budget_tokens, top=True)
    save_sel(out, "embedding_knn_lenmatched", sel_bge_ls, ntok, {"n_bins": N_BINS})

    # Diagnostics
    score_map = {
        "zipfit_gzip_l6": zipfit_sc,
        "ncd_ols_resid": ols_resid,
        "zstd_dict_gain": zstd_gain,
        "embedding_knn": bge_sc,
    }
    sels = {f[:-5]: json.load(open(f"{out}/selections/{f}"))["ids"] for f in sorted(os.listdir(f"{out}/selections"))}
    rand42 = np.array(sels["random_seed42"])
    diag = {
        "pool_docs": len(texts),
        "pool_tokens": int(ntok.sum()),
        "spearman_vs_len": {k: float(spearmanr(v, ntok).correlation) for k, v in score_map.items()},
        "score_spearman_matrix": {
            k1: {k2: float(spearmanr(v1, v2).correlation) for k2, v2 in score_map.items()}
            for k1, v1 in score_map.items()
        },
        "meta": {"ols": ols_meta, "zstd_dict": zstd_meta, "bge": bge_meta},
        "selections": {},
        "jaccard_matrix": {},
    }
    key_arms = ["zipfit_gzip_l6", "ncd_top_lenstrat", "ncd_ols_resid", "zstd_dict_gain", "zstd_dict_lenstrat",
                "embedding_knn", "embedding_knn_lenmatched", "length_matched_random_seed42", "random_seed42"]
    for k in key_arms:
        ids = np.array(sels[k])
        ks = ks_2samp(ntok[ids], ntok[rand42])
        diag["selections"][k] = {
            "n_docs": int(len(ids)),
            "tokens": int(ntok[ids].sum()),
            "tok_median": float(np.median(ntok[ids])),
            "tok_mean": float(ntok[ids].mean()),
            "ks_vs_random42": float(ks.statistic),
            "src_frac_lean_workbook": float(np.mean([pool[i]["src"] == "lean_workbook" for i in ids])),
            "zipfit_mean": float(zipfit_sc[ids].mean()),
            "zstd_gain_mean": float(zstd_gain[ids].mean()),
            "bge_knn_mean": float(bge_sc[ids].mean()),
        }
    for k1 in key_arms:
        s1 = set(sels[k1])
        diag["jaccard_matrix"][k1] = {k2: round(len(s1 & set(sels[k2])) / max(len(s1 | set(sels[k2])), 1), 4) for k2 in key_arms}

    json.dump(diag, open(f"{out}/diagnostics/selection_summary.json", "w"), indent=2)
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()

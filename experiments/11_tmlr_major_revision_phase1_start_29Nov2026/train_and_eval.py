#!/usr/bin/env python3
"""ZIP-FIT Phase 1: LoRA fine-tune on one selection at a matched token budget,
then evaluate on the disjoint HumanEval-B split (82 problems, never used for
selection).  `--aggregate` mode builds results.md with paired bootstrap CIs.

Train mode   : python train_and_eval.py --out_dir D --model M --method zipfit_gzip_l6 --seed 42
Base model   : python train_and_eval.py --out_dir D --model M --method base --seed 42
Aggregate    : python train_and_eval.py --out_dir D --aggregate --results_md results.md
"""
import argparse, json, math, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SEQ = 1024
STOP = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\nassert"]
PRIMARY = "zipfit_gzip_l6"
CONTROLS = ["random", "length_matched_random", "gzip_level0_control", "bm25", "char_ngram_tfidf",
            "embedding_knn", "dsir", "zipfit_lz4_l0", "zipfit_sym_gzip_l6", "base"]


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def selection_file(out, method, seed):
    p = f"{out}/selections/{method}_seed{seed}.json"
    return p if os.path.exists(p) else f"{out}/selections/{method}.json"


# --------------------------------------------------------------------- training
def build_blocks(tok, texts):
    ids = []
    for x in tok(texts, add_special_tokens=False)["input_ids"]:
        ids.extend(x[:SEQ] + [tok.eos_token_id])
    n = len(ids) // SEQ
    return np.array(ids[: n * SEQ], dtype=np.int64).reshape(n, SEQ)


def train(model, tok, blocks, steps, bs, ga, lr, seed, log):
    import torch
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    model.train()
    order = torch.randperm(len(blocks), generator=g).tolist()
    ptr, losses = 0, []
    for step in range(steps):
        for _ in range(ga):
            idx = []
            for _ in range(bs):
                if ptr >= len(order):
                    order, ptr = torch.randperm(len(blocks), generator=g).tolist(), 0
                idx.append(order[ptr]); ptr += 1
            x = torch.tensor(blocks[idx], device=model.device)
            loss = model(input_ids=x, labels=x).loss / ga
            loss.backward(); losses.append(loss.item() * ga)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == steps - 1:
            print(f"[train] step {step+1}/{steps} loss {np.mean(losses[-ga*10:]):.4f} lr {sched.get_last_lr()[0]:.2e}", file=log, flush=True)
    return float(np.mean(losses[-ga * 10:]))


# ------------------------------------------------------------------- evaluation
def truncate(comp):
    cut = len(comp)
    for s in STOP:
        i = comp.find(s)
        if i != -1:
            cut = min(cut, i)
    return comp[:cut]


def run_test(prob, comp, timeout=10.0):
    prog = prob["prompt"] + comp + "\n\n" + prob["test"] + f"\n\ncheck({prob['entry_point']})\n"
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}
    # Sherlock's module-provided Python needs this to find libpython.
    if "LD_LIBRARY_PATH" in os.environ:
        env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "t.py"); open(f, "w").write(prog)
        try:
            r = subprocess.run([sys.executable, f], cwd=d, capture_output=True, timeout=timeout, env=env)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def pass_at_k(n, c, k):
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def generate(model, tok, prompts, n, temp, max_new, bs_prompts, seed):
    import torch
    torch.manual_seed(seed)
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(prompts), bs_prompts):
        chunk = prompts[i:i + bs_prompts]
        enc = tok(chunk, return_tensors="pt", padding=True).to(model.device)
        kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        kw.update(dict(do_sample=True, temperature=temp, top_p=0.95, num_return_sequences=n) if temp > 0 else dict(do_sample=False))
        with torch.no_grad():
            g = model.generate(**enc, **kw)
        g = g[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(g, skip_special_tokens=True)
        per = n if temp > 0 else 1
        for j in range(len(chunk)):
            outs.append([truncate(t) for t in texts[j * per:(j + 1) * per]])
    return outs


def ce_on_solutions(model, tok, probs):
    import torch
    model.eval(); tot, cnt, per = 0.0, 0, {}
    for p in probs:
        a = tok(p["prompt"], add_special_tokens=False)["input_ids"]
        b = tok(p["canonical_solution"], add_special_tokens=False)["input_ids"]
        x = torch.tensor([a + b], device=model.device)
        lab = torch.tensor([[-100] * len(a) + b], device=model.device)
        with torch.no_grad():
            l = model(input_ids=x, labels=lab).loss.item()
        per[p["task_id"]] = l; tot += l * len(b); cnt += len(b)
    return tot / cnt, per


def evaluate(model, tok, probs, n, temp, max_new, seed, log):
    control = probs[0]
    if not run_test(control, control["canonical_solution"]):
        raise RuntimeError(f"HumanEval executor failed the canonical control for {control['task_id']}")
    t0 = time.time()
    greedy = generate(model, tok, [p["prompt"] for p in probs], 1, 0.0, max_new, 16, seed)
    samples = generate(model, tok, [p["prompt"] for p in probs], n, temp, max_new, 4, seed)
    print(f"[eval] generation {time.time()-t0:.0f}s", file=log, flush=True)
    jobs = [(i, 'g', 0, c) for i, cs in enumerate(greedy) for c in cs] + [(i, 's', j, c) for i, cs in enumerate(samples) for j, c in enumerate(cs)]
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda j: run_test(probs[j[0]], j[3]), jobs))
    per = {}
    for (i, kind, j, c), ok in zip(jobs, res):
        d = per.setdefault(probs[i]["task_id"], {"greedy": None, "n": 0, "c": 0})
        if kind == 'g':
            d["greedy"] = bool(ok)
        else:
            d["n"] += 1; d["c"] += int(ok)
    for d in per.values():
        d["pass@1"] = pass_at_k(d["n"], d["c"], 1); d["pass@10"] = pass_at_k(d["n"], d["c"], 10)
    ce, ce_per = ce_on_solutions(model, tok, probs)
    for t, l in ce_per.items():
        per[t]["ce"] = l
    agg = {"pass@1": float(np.mean([d["pass@1"] for d in per.values()])),
           "pass@10": float(np.mean([d["pass@10"] for d in per.values()])),
           "greedy_pass@1": float(np.mean([d["greedy"] for d in per.values()])),
           "ce_canonical_solution": ce, "eval_s": time.time() - t0}
    return agg, per, {"greedy": greedy[:5], "samples_first": [s[0] for s in samples[:5]]}


def run_one(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    run_dir = f"{a.out_dir}/runs/{a.method}_seed{a.seed}"
    os.makedirs(run_dir, exist_ok=True)
    if os.path.exists(f"{run_dir}/result.json") and not a.force:
        print("already done", run_dir); return
    log = open(f"{run_dir}/log.txt", "a")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to("cuda" if torch.cuda.is_available() else "cpu")
    meta = {"method": a.method, "seed": a.seed, "model": a.model, "budget_tokens": a.budget_tokens, "seq": SEQ,
            "bs": a.bs, "ga": a.ga, "lr": a.lr, "lora_r": a.lora_r, "n_samples": a.n_samples, "temperature": a.temperature,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "harness": "custom PyTorch/HF LoRA trainer + HF generate + subprocess HumanEval executor (train_and_eval.py)"}
    t0 = time.time()
    if a.method != "base":
        from peft import LoraConfig, get_peft_model
        sel = json.load(open(selection_file(a.out_dir, a.method, a.seed)))
        pool = {d["id"]: d["text"] for d in load_jsonl(f"{a.out_dir}/data/pool.jsonl")}
        blocks = build_blocks(tok, [pool[i] for i in sel["ids"]])
        steps = a.budget_tokens // (SEQ * a.bs * a.ga)
        meta.update({"selection_file": os.path.basename(selection_file(a.out_dir, a.method, a.seed)), "n_docs": sel["n_docs"],
                     "selected_tokens": sel["tokens"], "n_blocks": int(len(blocks)), "steps": int(steps),
                     "trained_tokens": int(steps * SEQ * a.bs * a.ga)})
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        meta["final_train_loss"] = train(model, tok, blocks, steps, a.bs, a.ga, a.lr, a.seed, log)
        model = model.merge_and_unload()
        model.gradient_checkpointing_disable()
    meta["train_s"] = time.time() - t0
    model.eval(); model.config.use_cache = True
    probs = load_jsonl(f"{a.out_dir}/data/humaneval_B.jsonl")
    if a.limit_eval:
        probs = probs[: a.limit_eval]
    agg, per, ex = evaluate(model, tok, probs, a.n_samples, a.temperature, a.max_new_tokens, a.seed, log)
    json.dump({"meta": meta, "metrics": agg, "per_problem": per, "examples": ex}, open(f"{run_dir}/result.json", "w"), indent=1)
    print(f"[done] {a.method} seed {a.seed}: {agg}", file=log, flush=True)
    print(json.dumps({"meta": meta, "metrics": agg}))


# -------------------------------------------------------------------- aggregate
def paired_boot(x, y, B=10000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(x) - np.asarray(y); n = len(d)
    bs = d[rng.integers(0, n, (B, n))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))


def aggregate(a):
    runs = {}
    for r in sorted(os.listdir(f"{a.out_dir}/runs")):
        p = f"{a.out_dir}/runs/{r}/result.json"
        if os.path.exists(p):
            j = json.load(open(p)); runs.setdefault(j["meta"]["method"], []).append(j)
    if not runs:
        print("no results"); return
    tids = sorted(next(iter(runs.values()))[0]["per_problem"])
    def prob_mean(method, key):
        return np.array([np.mean([float(r["per_problem"][t][key]) for r in runs[method]]) for t in tids])
    rows, comps = [], []
    for m, rs in sorted(runs.items(), key=lambda kv: -np.mean([r["metrics"]["pass@1"] for r in kv[1]])):
        P1 = [r["metrics"]["pass@1"] for r in rs]; P10 = [r["metrics"]["pass@10"] for r in rs]
        G = [r["metrics"]["greedy_pass@1"] for r in rs]; CE = [r["metrics"]["ce_canonical_solution"] for r in rs]
        rows.append((m, len(rs), np.mean(P1), np.std(P1), np.mean(P10), np.std(P10), np.mean(G), np.mean(CE),
                     rs[0]["meta"].get("n_docs"), rs[0]["meta"].get("trained_tokens")))
    for ref in [PRIMARY, "random"]:
        if ref not in runs:
            continue
        for m in runs:
            if m == ref:
                continue
            for key in ("pass@1", "pass@10"):
                d, lo, hi, p = paired_boot(prob_mean(m, key), prob_mean(ref, key))
                comps.append((m, ref, key, d, lo, hi, p))
    # Holm over primary-vs-each pass@1 comparisons
    prim = sorted([c for c in comps if c[1] == PRIMARY and c[2] == "pass@1"], key=lambda c: c[6])
    holm = {}
    for i, c in enumerate(prim):
        holm[c[0]] = min(1.0, max([min(1.0, (len(prim) - j) * prim[j][6]) for j in range(i + 1)]))
    L = [f"# Results — ZIP-FIT Phase 1 (disjoint HumanEval-B, n=82)", "",
         f"**As of:** {time.strftime('%m-%d-%Y %H:%M %Z')}  ", f"**Model:** `{next(iter(runs.values()))[0]['meta']['model']}`  ",
         f"**Harness:** {next(iter(runs.values()))[0]['meta']['harness']}  ",
         f"**Runs found:** {sum(len(v) for v in runs.values())} (methods x seeds)", "",
         "## Per-method (mean ± sd over seeds)", "",
         "| Method | seeds | Pass@1 (n=20, unbiased) | Pass@10 | Greedy Pass@1 | CE on B solutions | docs | trained tokens |",
         "|---|---|---|---|---|---|---|---|"]
    for m, n, p1, s1, p10, s10, g, ce, nd, tt in rows:
        L.append(f"| `{m}` | {n} | {100*p1:.2f} ± {100*s1:.2f} | {100*p10:.2f} ± {100*s10:.2f} | {100*g:.2f} | {ce:.4f} | {nd} | {tt} |")
    L += ["", "## Paired bootstrap (problem-level, seeds averaged per problem, 10k resamples), Δ in pp", "",
          "| Method | vs | Metric | Δ | 95% CI | p (boot) | Holm p (vs primary, Pass@1) |", "|---|---|---|---|---|---|---|"]
    for m, ref, key, d, lo, hi, p in comps:
        h = f"{holm[m]:.4f}" if (ref == PRIMARY and key == "pass@1" and m in holm) else ""
        L.append(f"| `{m}` | `{ref}` | {key} | {100*d:+.2f} | [{100*lo:+.2f}, {100*hi:+.2f}] | {p:.4f} | {h} |")
    # preregistered decision
    dec = []
    for ctl in ["length_matched_random", "bm25", "random"]:
        c = [x for x in comps if x[0] == ctl and x[1] == PRIMARY and x[2] == "pass@1"]
        if c:
            _, _, _, d, lo, hi, _ = c[0]
            # comps store (ctl - primary); primary beats control iff hi < 0
            verdict = "PRIMARY BETTER (CI excludes 0)" if hi < 0 else ("CONTROL BETTER (CI excludes 0)" if lo > 0 else "NO SIGNIFICANT DIFFERENCE")
            dec.append(f"- `{PRIMARY}` vs `{ctl}`: Δ(primary−control) = {-100*d:+.2f} pp, CI [{-100*hi:+.2f}, {-100*lo:+.2f}] → **{verdict}**")
    L += ["", "## Preregistered decision (PREREG.md §4)", ""] + dec
    L += ["", "H* is SUPPORTED only if the primary beats BOTH `length_matched_random` and `bm25` with CIs excluding 0; otherwise NOT SUPPORTED (pivot per PREREG §5).", ""]
    os.makedirs(os.path.dirname(os.path.abspath(a.results_md)), exist_ok=True)
    open(a.results_md, "w").write("\n".join(L) + "\n")
    json.dump({"rows": rows, "comparisons": comps, "holm": holm}, open(f"{a.out_dir}/aggregate.json", "w"), indent=1, default=float)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--method"); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget_tokens", type=int, default=2_000_000)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--n_samples", type=int, default=20); ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max_new_tokens", type=int, default=384); ap.add_argument("--limit_eval", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--results_md", default="results.md")
    a = ap.parse_args()
    aggregate(a) if a.aggregate else run_one(a)


if __name__ == "__main__":
    main()

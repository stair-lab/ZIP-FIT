#!/usr/bin/env python3
"""Exp 12 GPU stage 2: greedy + n sampled autoformalizations of ProofNet#-test with vLLM."""
import argparse, json, os, time
from common import load_jsonl, extract_statement


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True); ap.add_argument("--model_dir", required=True)
    ap.add_argument("--method", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=16); ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max_tokens", type=int, default=256); ap.add_argument("--gpu_mem", type=float, default=0.3)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    run = f"{a.out_dir}/runs/{a.method}_seed{a.seed}"
    probs = load_jsonl(f"{a.out_dir}/data/eval_test.jsonl")
    llm = LLM(model=a.model_dir, dtype="bfloat16", seed=a.seed, gpu_memory_utilization=a.gpu_mem, max_model_len=2048, enforce_eager=False)
    stops = ["\nNatural language statement:", "\n\n"]
    t0 = time.time()
    g = llm.generate([p["prompt"] for p in probs], SamplingParams(n=1, temperature=0.0, max_tokens=a.max_tokens, stop=stops))
    s = llm.generate([p["prompt"] for p in probs], SamplingParams(n=a.n, temperature=a.temperature, top_p=0.95, max_tokens=a.max_tokens, stop=stops, seed=a.seed))
    out = []
    for p, gg, ss in zip(probs, g, s):
        rec = {"id": p["id"], "greedy": None, "samples": []}
        for kind, comp in [("greedy", gg.outputs[0].text)] + [("sample", o.text) for o in ss.outputs]:
            stmt, ok = extract_statement(comp)
            item = {"raw": comp, "stmt": stmt, "ok_shape": ok, "gen_tokens": None}
            if kind == "greedy":
                rec["greedy"] = item
            else:
                rec["samples"].append(item)
        out.append(rec)
    json.dump({"method": a.method, "seed": a.seed, "n": a.n, "temperature": a.temperature, "gen_s": time.time() - t0, "problems": out},
              open(f"{run}/generations.json", "w"))
    print(f"[gen] {a.method} seed {a.seed}: {len(out)} problems in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

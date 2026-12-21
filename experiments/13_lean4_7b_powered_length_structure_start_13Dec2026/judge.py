#!/usr/bin/env python3
"""Exp 12 GPU stage 3: blinded semantic-fidelity judge on every unique compiled (problem, statement) pair.
The judge sees only the NL statement, the gold ProofNet# formalization and the candidate (no method, seed or run id),
in a seeded random order. Controls: gold-vs-gold (expect FAITHFUL) and NL paired with another problem's gold (expect UNFAITHFUL)."""
import argparse, glob, hashlib, json, os, random, re, time
from common import load_jsonl, strip_header
from lean_check import key as ckey

TEMPLATE = """You are checking a Lean 4 autoformalization.

Natural-language statement:
{nl}

Reference Lean 4 formalization (known correct):
{gold}

Candidate Lean 4 formalization:
{cand}

Question: Is the candidate a faithful formalization of the natural-language statement, i.e. logically equivalent to the reference up to renaming, notation, or harmless restatement, with the same objects, hypotheses, quantifiers and conclusion? A candidate that is weaker, stronger, trivial, about different objects, or missing/adding hypotheses is UNFAITHFUL.
Reply in exactly this format:
REASON: <one or two sentences>
VERDICT: FAITHFUL or UNFAITHFUL"""


def jkey(pid, stmt):
    return hashlib.sha256((pid + "\x00" + stmt).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True); ap.add_argument("--judge_model", required=True)
    ap.add_argument("--max_tokens", type=int, default=512); ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu_mem", type=float, default=0.42)  # Exp 13: shared GPUs
    a = ap.parse_args()
    os.makedirs(f"{a.out_dir}/judge", exist_ok=True)
    cache_p = f"{a.out_dir}/judge/judge_cache.jsonl"
    cache = {}
    if os.path.exists(cache_p):
        for l in open(cache_p):
            r = json.loads(l); cache[r["key"]] = r
    comp = {}
    for l in open(f"{a.out_dir}/lean/compile_cache.jsonl"):
        r = json.loads(l); comp[r["key"]] = r["ok"]
    probs = load_jsonl(f"{a.out_dir}/data/eval_test.jsonl"); P = {p["id"]: p for p in probs}
    gold = {p["id"]: strip_header(p["formal"]) + " by sorry" for p in probs}
    items = {}
    for p in probs:  # controls
        items[jkey(p["id"], gold[p["id"]])] = (p["id"], gold[p["id"]], "control_gold")
    ids = [p["id"] for p in probs]
    for i, pid in enumerate(ids):
        other = gold[ids[(i + 1) % len(ids)]]
        items[jkey(pid, "MISMATCH\x00" + other)] = (pid, other, "control_mismatch")
    import re as _re
    def corrupt(st):  # A1 hard negatives: one meaning-changing edit (expect UNFAITHFUL)
        for x, y in (("≤", "<"), ("<", "≤"), ("≥", ">"), (">", "≥"), ("∀", "∃"), ("∃", "∀"), ("≠", "="), ("∧", "∨")):
            if x in st:
                return st.replace(x, y, 1)
        return None
    for p in probs:
        cg = corrupt(gold[p["id"]])
        if cg and cg != gold[p["id"]]:
            items[jkey(p["id"], "CORRUPT\x00" + cg)] = (p["id"], cg, "control_corrupt")
    for g in sorted(glob.glob(f"{a.out_dir}/runs/*/generations.json")):
        for rec in json.load(open(g))["problems"]:
            for it in [rec["greedy"]] + rec["samples"]:
                if it["ok_shape"] and comp.get(ckey(P[rec["id"]]["header"], it["stmt"])):
                    items.setdefault(jkey(rec["id"], it["stmt"]), (rec["id"], it["stmt"], "candidate"))
    need = [(k, v) for k, v in items.items() if k not in cache]
    random.Random(0).shuffle(need)
    print(f"[judge] items={len(items)} to_judge={len(need)}", flush=True)
    if need:
        from vllm import LLM, SamplingParams
        llm = LLM(model=a.judge_model, dtype="bfloat16", tensor_parallel_size=a.tp, max_model_len=4096, max_num_seqs=256, gpu_memory_utilization=a.gpu_mem, seed=0)
        tok = llm.get_tokenizer()
        def prompt(pid, cand):
            msg = [{"role": "user", "content": TEMPLATE.format(nl=P[pid]["nl"].strip(), gold=gold[pid], cand=cand)}]
            try:
                return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        t0 = time.time()
        outs = llm.generate([prompt(pid, cand) for _, (pid, cand, _) in need], SamplingParams(temperature=0.0, max_tokens=a.max_tokens))
        with open(cache_p, "a") as f:
            for (k, (pid, cand, kind)), o in zip(need, outs):
                txt = o.outputs[0].text
                m = re.search(r"VERDICT:\s*\**\s*(FAITHFUL|UNFAITHFUL)", txt)
                r = {"key": k, "id": pid, "kind": kind, "faithful": (m.group(1) == "FAITHFUL") if m else False, "parsed": bool(m), "reply": txt[-500:]}
                f.write(json.dumps(r) + "\n"); cache[k] = r
        print(f"[judge] judged {len(need)} in {time.time()-t0:.0f}s", flush=True)
    ctl = {kind: [cache[k]["faithful"] for k, v in items.items() if v[2] == kind] for kind in ("control_gold", "control_mismatch", "control_corrupt")}
    rep = {"judge_model": a.judge_model, "gold_faithful_rate": sum(ctl["control_gold"]) / len(ctl["control_gold"]),
           "mismatch_faithful_rate": sum(ctl["control_mismatch"]) / len(ctl["control_mismatch"]),
           "corrupt_faithful_rate": (sum(ctl["control_corrupt"]) / len(ctl["control_corrupt"])) if ctl["control_corrupt"] else None, "n_corrupt": len(ctl["control_corrupt"]),
           "unparsed": sum(not cache[k]["parsed"] for k in items), "n_items": len(items)}
    json.dump(rep, open(f"{a.out_dir}/judge/controls.json", "w"), indent=1)
    print(f"[judge] controls {rep}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Exp 12 GPU stage 1: LoRA fine-tune Qwen2.5-1.5B on one selection (trainer imported unchanged from Exp 11),
merge, save the merged model, and record CE of the gold ProofNet#-test formal statement given the NL prompt (diagnostic)."""
import argparse, json, os, time
import numpy as np
from common import load_jsonl, statement_doc, strip_header, eval_prompt
import train_and_eval as t11  # Exp 11: build_blocks, train, SEQ


def selection_file(out, method, seed):
    p = f"{out}/selections/{method}_seed{seed}.json"
    return p if os.path.exists(p) else f"{out}/selections/{method}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--budget_tokens", type=int, default=2_000_000)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--save_dir", required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    run = f"{a.out_dir}/runs/{a.method}_seed{a.seed}"; os.makedirs(run, exist_ok=True)
    log = open(f"{run}/log.txt", "a")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda")
    meta = {"method": a.method, "seed": a.seed, "model": a.model, "budget_tokens": a.budget_tokens, "seq": t11.SEQ, "bs": a.bs, "ga": a.ga,
            "lr": a.lr, "lora_r": a.lora_r, "gpu": torch.cuda.get_device_name(0), "host": os.uname().nodename,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "harness": "Exp 11 PyTorch/HF LoRA trainer (imported) + vLLM generation + Lean 4 v4.18 Mathlib compile + Qwen judge"}
    t0 = time.time()
    if a.method != "base":
        from peft import LoraConfig, get_peft_model
        sel = json.load(open(selection_file(a.out_dir, a.method, a.seed)))
        pool = {d["id"]: d["text"] for d in load_jsonl(f"{a.out_dir}/data/pool.jsonl")}
        blocks = t11.build_blocks(tok, [pool[i] for i in sel["ids"]])
        steps = a.budget_tokens // (t11.SEQ * a.bs * a.ga)
        meta.update({"selection_file": os.path.basename(selection_file(a.out_dir, a.method, a.seed)), "n_docs": sel["n_docs"],
                     "selected_tokens": sel["tokens"], "n_blocks": int(len(blocks)), "steps": int(steps),
                     "trained_tokens": int(steps * t11.SEQ * a.bs * a.ga)})
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        meta["final_train_loss"] = t11.train(model, tok, blocks, steps, a.bs, a.ga, a.lr, a.seed, log)
        model = model.merge_and_unload(); model.gradient_checkpointing_disable()
    meta["train_s"] = time.time() - t0
    model.eval()
    # diagnostic CE of the gold formal statement given the eval prompt (the paper's original style of metric)
    probs = load_jsonl(f"{a.out_dir}/data/eval_test.jsonl"); per, tot, cnt = {}, 0.0, 0
    for p in probs:
        x = tok(p["prompt"], add_special_tokens=False)["input_ids"]
        y = tok(strip_header(p["formal"]) + " by sorry\n", add_special_tokens=False)["input_ids"]
        ids = torch.tensor([x + y], device="cuda"); lab = torch.tensor([[-100] * len(x) + y], device="cuda")
        with torch.no_grad():
            l = model(input_ids=ids, labels=lab).loss.item()
        per[p["id"]] = l; tot += l * len(y); cnt += len(y)
    meta["ce_gold_test"] = tot / cnt
    model.save_pretrained(a.save_dir, safe_serialization=True); tok.save_pretrained(a.save_dir)
    json.dump({"meta": meta, "ce_per_problem": per}, open(f"{run}/train_meta.json", "w"), indent=1)
    print(f"[train_save] {a.method} seed {a.seed} done in {time.time()-t0:.0f}s ce={meta['ce_gold_test']:.4f}", file=log, flush=True)


if __name__ == "__main__":
    main()

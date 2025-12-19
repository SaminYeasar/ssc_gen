#!/usr/bin/env python3
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import random
import argparse
import json
import math
import re
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM


# -----------------------------
# Helpers: answer extraction
# -----------------------------
BOX_RE = re.compile(r"\\boxed\{([^}]*)\}")
NUM_RE = re.compile(r"[-+]?\d*\.?\d+")

def extract_last_number(text: str) -> Optional[str]:
    nums = NUM_RE.findall(text.replace(",", ""))
    if not nums:
        return None
    return nums[-1]

def extract_boxed_number(text: str) -> Optional[str]:
    m = BOX_RE.search(text)
    if not m:
        return None
    s = m.group(1)
    nums = NUM_RE.findall(s.replace(",", ""))
    return nums[-1] if nums else None

def extract_pred_answer(text: str) -> Optional[str]:
    # Priority: boxed, then "final answer is", then last number
    boxed = extract_boxed_number(text)
    if boxed is not None:
        return boxed

    lower = text.lower()
    # try after "final answer"
    idx = lower.rfind("final answer")
    if idx != -1:
        tail = text[idx:]
        n = extract_last_number(tail)
        if n is not None:
            return n

    return extract_last_number(text)

def extract_gsm8k_gold(answer_field: str) -> Optional[str]:
    # GSM8K answers typically contain "#### <number>"
    if "####" in answer_field:
        tail = answer_field.split("####")[-1].strip()
        n = extract_last_number(tail)
        return n
    return extract_last_number(answer_field)


# -----------------------------
# Scoring: avg logprob per generated token
# -----------------------------
@torch.no_grad()
def avg_logprob_of_completion(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    gen_ids: torch.Tensor,
) -> float:
    """
    Compute average logprob over generated tokens only.
    input_ids: (1, prompt_len)
    gen_ids:   (1, prompt_len + gen_len)
    """
    # logits for each position predict next token
    out = model(gen_ids)
    logits = out.logits  # (1, seq, vocab)
    # generated tokens start at prompt_len
    prompt_len = input_ids.shape[1]
    # we score tokens at positions [prompt_len .. end-1] as "next token" predictions
    # next-token targets are gen_ids[:, 1:]
    targets = gen_ids[:, 1:]  # (1, seq-1)
    logits = logits[:, :-1, :]  # align to targets

    # slice to generated region in targets space:
    # generated tokens correspond to targets positions [prompt_len-1 .. end-2]
    start = prompt_len - 1
    gen_targets = targets[:, start:]
    gen_logits  = logits[:, start:, :]

    log_probs = torch.log_softmax(gen_logits, dim=-1)
    token_lp = torch.gather(log_probs, dim=-1, index=gen_targets.unsqueeze(-1)).squeeze(-1)  # (1, gen_len)

    return float(token_lp.mean().item())


# -----------------------------
# Prompt building (chat template)
# -----------------------------
def build_prompt_text(tokenizer, system_prompt: str, question: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    # add_generation_prompt=True opens assistant turn
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# -----------------------------
# Main generation loop
# -----------------------------
import torch

@torch.no_grad()
def generate_best_of_n(
    model,
    tokenizer,
    prompt_text: str,
    gold_answer: str,
    total_generate: int = 50,
    chunk_size: int = 4,
    max_sample: int = 20,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 0,
):
    rng = random.Random(seed)

    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(model.device)

    correct_texts = []

    # fixed number of batches, no while loop
    for start in range(0, total_generate, chunk_size):
        n = min(chunk_size, total_generate - start)

        seq = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=n,
            pad_token_id=tokenizer.eos_token_id,
        )

        texts = tokenizer.batch_decode(seq, skip_special_tokens=True)

        if gold_answer is not None:
            for t in texts:
                pred = extract_pred_answer(t)
                if pred is not None and pred == gold_answer:
                    correct_texts.append(t)

    # randomly sample up to 20 (or fewer if not enough)
    if len(correct_texts) > max_sample:
        return rng.sample(correct_texts, max_sample)
    else:
        return correct_texts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--split", type=str, default="train", choices=["train", "test"])
    ap.add_argument("--start_idx", type=int, default=0)
    ap.add_argument("--num_questions", type=int, default=500)
    ap.add_argument("--rollouts_per_q", type=int, default=30)
    ap.add_argument("--best_of_n", type=int, default=20)
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--out", type=str, default="gsm8k_qwen2.5_3b_bestof_rollouts.json")
    args = ap.parse_args()

    # Tokenizer: IMPORTANT for decoder-only generation
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto",
        # attn_implementation="flash_attention_2"
    )
    model.eval()

    # You can customize this to your preferred instruction
    SYSTEM_PROMPT = (
        "For a given math problem, reason step-by-step.\n"
        "Each step must be minimal and start with 'STEP <n>:'.\n"
        "At the end, output the final answer on a new line in this exact format:\n"
        "The final answer is: \\boxed{ANSWER}\n"
    )

    ds = load_dataset("openai/gsm8k", "main", split=args.split)
    end_idx = min(args.start_idx + args.num_questions, len(ds))
    ds = ds.select(range(args.start_idx, end_idx))

    out_data: List[Dict[str, Any]] = []

    for i, ex in enumerate(ds):
        print(f'processing example:{i}/{len(ds)}')
        q = ex["question"]
        gold = extract_gsm8k_gold(ex["answer"])
        prompt_text = build_prompt_text(tokenizer, SYSTEM_PROMPT, q)

        rollouts = []
        debug_hits = 0

        rollouts = generate_best_of_n(
                model=model,
                tokenizer=tokenizer,
                prompt_text=prompt_text,
                gold_answer=gold,
                total_generate = args.rollouts_per_q,
                max_sample=args.best_of_n,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )

        out_data.append({
            "question": q,
            "answer": gold if gold is not None else "",
            "rollouts": rollouts,
        })

        print(f"[{i+1}/{len(ds)}] rollouts={len(rollouts)}")

    Path(args.out).write_text(json.dumps(out_data, indent=2))
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()

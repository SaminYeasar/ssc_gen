import json
import random
from pathlib import Path
import argparse
import torch
import wandb
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainerCallback,
)
from trl import SFTTrainer, SFTConfig
from dataclasses import dataclass
from typing import Optional

import re
from decimal import Decimal, InvalidOperation
BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")
GOLD_RE  = re.compile(r"####\s*([-+]?\d[\d,]*\.?\d*)")


@dataclass
class Verifier:
    tol: float = 1e-6

    def score(self, predicted_answer: Optional[str], ground_truth: str) -> float:
        try:
            if predicted_answer is None:
                return 0.0
            return 1.0 if abs(float(predicted_answer) - float(ground_truth)) < self.tol else 0.0
        except Exception:
            return 0.0

def extract_numeric_answer(text: str) -> Optional[str]:
    """Heuristic numerical answer extractor.
    Tries \boxed{}, 'FINAL ANSWER:', trailing number, 'answer:'.
    """
    t = text.strip()
    # Boxed pattern
    m = re.search(r"\\boxed\{\s*([-+]?\d+(?:\.\d+)?)\s*\}", t)
    if m:
        return m.group(1)
    # FINAL ANSWER pattern
    m = re.search(r"final\s*answer\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", t, flags=re.I)
    if m:
        return m.group(1)
    # 'answer:' pattern
    m = re.search(r"answer\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", t, flags=re.I)
    if m:
        return m.group(1)
    # last number in text
    m_iter = list(re.finditer(r"([-+]?\d+(?:\.\d+)?)", t))
    if m_iter:
        return m_iter[-1].group(1)
    return None

def build_texts(example, tokenizer):
    # prompt-only (for eval generations)
    prompt_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["question"]},
    ]
    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs,
        tokenize=False,
        add_generation_prompt=True,
    )

    # supervised SFT text
    sft_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["question"]},
        {"role": "assistant", "content": example["rollout"]},
    ]
    text = tokenizer.apply_chat_template(
        sft_msgs,
        tokenize=False,
        add_generation_prompt=False,
    )

    return {
        "text": text,
        "prompt_text": prompt_text,
    }


def formatting_func(batch):
    return batch["text"]




def extract_final_boxed(text: str):
    m = BOXED_RE.findall(text)
    return m[-1].replace(",", "").strip() if m else None

def extract_gold(answer_text: str):
    m = GOLD_RE.search(answer_text)
    return m.group(1).replace(",", "").strip() if m else None

def to_dec(x: str):
    try:
        return Decimal(x.strip().replace("$", ""))
    except (InvalidOperation, AttributeError):
        return None

def final_answer_correct(gen_text: str, g: str) -> bool:
    p = extract_final_boxed(gen_text)
    if p is None or g is None:
        return False
    pd, gd = to_dec(p), to_dec(g)
    return (pd is not None) and (gd is not None) and (pd == gd)

@torch.no_grad()
def eval_gsm8k_final_answer_accuracy(model, tokenizer, eval_ds, batch_size=8, max_new_tokens=256):
    model.eval()
    emb_device = model.get_input_embeddings().weight.device  # important for device_map="auto"

    prompts = eval_ds["prompt_text"]
    golds   = eval_ds["answer"]

    correct = 0
    total = len(prompts)

    incorrect_generation = []

    for i in range(0, total, batch_size):
        batch_prompts = prompts[i:i+batch_size]
        batch_golds   = golds[i:i+batch_size]

        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True).to(emb_device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            # do_sample=True,
            # temperature=0.7,
            # top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

        gen_only = outputs[:, inputs["input_ids"].shape[1]:]
        gens = tokenizer.batch_decode(gen_only, skip_special_tokens=True)

        for gen, gold in zip(gens, batch_golds):
            v = Verifier()
            pred = extract_numeric_answer(gen)
            score = v.score(predicted_answer=pred, ground_truth=gold)
            correct += score
            if score==0:
                incorrect_generation.append({"gen": gen,
                                             "pred": pred,
                                             "gt": gold
                                             })

    acc = correct / max(1, total)
    wandb.log(
            {"eval/gsm8k_final_answer_acc": acc},
            step=0,
        )

    return acc


class WandbEvalGenCallback(TrainerCallback):
    def __init__(self, tokenizer, eval_dataset, n=4, max_new_tokens=256, seed=0):
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.n = n
        self.max_new_tokens = max_new_tokens
        self.rng = random.Random(seed)

    def on_evaluate(self, args, state, control, model=None, **kwargs):
        if model is None or wandb.run is None:
            return

        model.eval()
        device = model.device

        idxs = [self.rng.randrange(len(self.eval_dataset)) for _ in range(self.n)]
        prompts = [self.eval_dataset[i]["prompt_text"] for i in idxs]

        with torch.no_grad():
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(device)

            outputs = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generations = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

        table = wandb.Table(columns=["step", "prompt", "generation"])
        for p, g in zip(prompts, generations):
            table.add_data(state.global_step, p, g)

        wandb.log({"Table/generations": table}, step=state.global_step)

SYSTEM_PROMPT = (
    "For a given math problem, reason step-by-step to solve a problem \n"
    "Stop generating sequence once reached to the final answer \n"
    "Return the final answer inside \\boxed{...}."
)


DATA_PATH = {"mcts_rollouts":"/home/mila/a/arnobsam/scratch/code/MCTS/gsm8k_mcts_rollouts.json",
             "BoN_rollouts": "/home/mila/a/arnobsam/scratch/code/MCTS/gsm8k_BoN_rollouts.json"
}





def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--seed", type=float, default=0)
    ap.add_argument("--experiment", type=str, default="mcts_rollouts")
    ap.add_argument("--max_seq_len", type=int, default=4096)
    args = ap.parse_args()


    assert args.experiment in ["mcts_rollouts","BoN_rollouts"]
    

    # -----------------------------
    # Initialize Model and Tokenizer
    # -----------------------------
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True,  padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token


    # -----------------------
    # Prepare dataset
    # -----------------------


    # Load raw JSON
    raw = json.loads(Path(DATA_PATH[args.experiment]).read_text())


    # Expand N-rollouts to N training data ans shuffle
    rng = random.Random(args.seed)
    raw_list = list(raw)          # ensure materialized

    n = len(raw_list)
    n_test = max(1, int(round(0.1 * n)))  # keep at least 1, optional
    
    
    # Note: we want to evaluate in-distribution performance due to limited data
    test_ex = raw_list[:n_test]
    train_ex = raw_list 

    def flatten_examples(examples, seed, validation=False):
        rng_local = random.Random(seed)
        rows = []
        for ex in examples:
            q = ex["question"]
            rollouts = list(ex["rollouts"])
            rng_local.shuffle(rollouts)  # shuffle rollouts within question
            
            if validation:
                rows.append({
                        "question": q,
                        "rollout_id": 0,
                        "rollout": rollouts[0],
                        "answer": ex["answer"],
                    })
            else:
                for i, r in enumerate(rollouts):
                    rows.append({
                        "question": q,
                        "rollout_id": i,
                        "rollout": r,
                        "answer": ex["answer"],
                    })
        return rows

    train_rows = flatten_examples(train_ex, args.seed + 1)
    rng.shuffle(train_rows)   # super important
    val_rows   = flatten_examples(test_ex,  args.seed + 2, validation=True)

    ds = DatasetDict(
        train=Dataset.from_list(train_rows),
        validation=Dataset.from_list(val_rows),
    )

    ds = ds.map(
    lambda ex: build_texts(ex, tokenizer),
    #remove_columns=ds["train"].column_names,
    desc="Building chat-formatted SFT text",
)   


    # -----------------------------
    # SFT training
    # -----------------------------
    sft_config = SFTConfig(
        output_dir="sft-math-rollouts",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=2e-5,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="no",
        bf16=torch.cuda.is_available(),
        report_to="wandb",
        run_name=f"gsm8k_{args.model}_sft_{args.experiment}",
        max_length=args.max_seq_len,
        packing=False,
    )

    wandb.init(
        project="synthetic_COT_gen",
        name=sft_config.run_name,
        config=sft_config.__dict__
    )


    # trainer
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        formatting_func=formatting_func,
        processing_class=tokenizer,
    )

    # callback for eval
    trainer.add_callback(
        WandbEvalGenCallback(
            tokenizer,
            ds["validation"],
            n=3,
            max_new_tokens=args.max_seq_len,
            seed=args.seed,
        )
    )


    acc = eval_gsm8k_final_answer_accuracy(trainer.model, 
                                     trainer.tokenizer, 
                                     ds["validation"], 
                                     batch_size=4, 
                                     max_new_tokens=args.max_seq_len)

    print('accuracry before training', acc)
    trainer.train()

    acc = eval_gsm8k_final_answer_accuracy(trainer.model, 
                                     trainer.tokenizer, 
                                     ds["validation"], 
                                     batch_size=4, 
                                     max_new_tokens=args.max_seq_len)

    print('accuracry after training', acc)

if __name__=="__main__":
    main()
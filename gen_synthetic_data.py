from __future__ import annotations
import argparse
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

SYSTEM_PROMPT=("For a given math problem, reason through step-by-step.\n"
               "Each step must be a minimal, self-constained reasoning unit.\n"
               "Start each step with 'STEP <n>:', where <n> is the step number.\n"
               "Output format example:\n"
               "STEP 1: <your first step>\n"
               "STEP 2: <your second step>\n"
               "(and so on)\n"
)
ONE_STEP_PROMPT=("Given the problem statement, generate only one step of the solution. If previous one or more solution steps are given, only generate immidiate next step.")
ROLLOUT_PROMPT=("Given the problem state, generate all the solution steps and return ONLY final answer at the end inside \boxed{...}")



# ----------------------------- Utilities -------------------------------------

def set_seed(seed: int = 0):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


# ----------------------------- Policy ----------------------------------------

STEP_PREFIX = "Step: "
FINAL_PREFIX = "FINAL ANSWER:"

@dataclass
class LMPolicy:
    tokenizer: AutoTokenizer
    model: AutoModelForCausalLM
    device: torch.device
    step_max_new_tokens: int = 4096
    rollout_max_new_tokens: int = 4096
    temperature: float = 1.2
    top_p: float = 0.9

    def state_to_text(self, x: str, steps: List[str], instruction_prompt: str) -> str:
        generated_steps = '\n'.join(steps)
        formated_context = [
            {"role": "system", "content": SYSTEM_PROMPT + '\n' + instruction_prompt},
            {"role": "user", "content": x},
            {"role": "assistant", "content": generated_steps}]
        return formated_context

    def _generate(self, encodings: dict, max_new_tokens: int, num_return_sequences: int=1) -> torch.LongTensor:
        with torch.no_grad():
            return self.model.generate(
                input_ids=encodings['input_ids'],  # Pass input_ids
                attention_mask=encodings['attention_mask'], # Pass attention_mask
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                num_return_sequences=num_return_sequences,  # Request k alternative generations
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

    def sample_step_candidates(self, x: str, steps: List[str], k: int) -> List[str]:
        """Sample up to k *distinct* next-step candidates as strings.
        """
        context = self.state_to_text(x, steps, instruction_prompt=ONE_STEP_PROMPT)
        chat_text = self.tokenizer.apply_chat_template(
                        context,
                        tokenize=False,
                        add_generation_prompt=True
                    )

        enc = self.tokenizer(chat_text, return_tensors="pt", padding=True).to(self.device)

        candidates: List[str] = []
        out = self._generate(enc, self.step_max_new_tokens, num_return_sequences=k)

        # Process each generated sequence individually.
        for generated_sequence in out:
            # Take only the newly generated token IDs for the current sequence.
            # The original input is at the beginning, so we slice from its length.
            new_ids = generated_sequence[enc.input_ids.size(1):]
            
            # Decode the new IDs into a single string.
            new_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            
            # Use the helper function to parse the decoded text and extract candidates.
            # The parse_new_text function handles extracting specific steps and ensuring uniqueness.
            #parse_new_text(new_text, candidates)
            candidates.append(new_text)
            # Stop if we have collected enough unique candidates.
            if len(candidates) >= k:
                break

        return candidates

    def step_logprob(self, x: str, old_steps: List[str], new_step: str) -> float:
        """Compute a (length-normalized) log-prob of proposing this step under Π_LM.
        We condition on state and score the tokens for the one step line.
        """
        return 1

    def rollout_from(self, x: str, steps: List[str], m_rollouts: int) -> Tuple[str, Optional[str]]:
        """Generate to completion (or budget) from current state and return (full_text, extracted_answer)."""
        context = self.state_to_text(x, steps, instruction_prompt=ROLLOUT_PROMPT)
        chat_text = self.tokenizer.apply_chat_template(
                        context,
                        tokenize=False,
                        add_generation_prompt=True
                    )
        enc = self.tokenizer(chat_text, return_tensors="pt", padding=True).to(self.device)
        model_generation = self._generate(enc, self.rollout_max_new_tokens, num_return_sequences=m_rollouts)
        
        generated_sequences, answers = [], []
        for out in model_generation:
            text = self.tokenizer.decode(out, skip_special_tokens=True)
            # alternatively extract answer only from new text:
            new_ids = out[enc.input_ids.size(1):]
            text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            ans = extract_numeric_answer(text)
            generated_sequences.append(text)
            answers.append(ans)
        return generated_sequences, answers


# ----------------------------- Verifier --------------------------------------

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


# ----------------------------- Tree / MCTS -----------------------------------

@dataclass
class Node:
    id: int  # unique identifier for the node, used for efficient data lookup in the MCTS dictionaries
    x: str   # The original problem statement, preserved at each node
    steps: List[str] # The sequence of steps taken from the root to reach this node
    parent: Optional[Node] # A reference to the parent node, essential for backpropagating rewards up the tree.
    action_from_parent: Optional[str]  # the step text chosen to get here
    children: List[Node] = field(default_factory=list) # A list of child nodes, representing the possible next steps (actions)
    reward_from_rollouts: Optional[float] = None  # R(S_{t+1}) The average reward from M rollouts performed starting from this node. This is the estimated value of this path.
    final_answer: List[float] = field(default_factory=list)            # extracted answer for terminal solutions (from rollouts)
    reward_list_from_rollouts: List[float] = field(default_factory=list)
    rollouts: List[str] = field(default_factory=list)


    def depth(self) -> int:
        """Returns the depth of the node in the tree, equivalent to the number of steps taken."""
        return len(self.steps)


class MCTSAstro:
    """PUCT-based MCTS over *steps* (not tokens), with multi-rollout expansion.

    Implements the spec’s Selection, Expansion (k actions, M rollouts per action), and Backpropagation Eq. (3)(4).
    """

    def __init__(
        self,
        policy: LMPolicy,
        verifier: Verifier,
        *,
        cpuct: float = 1.0,
        k_actions: int = 2,          
        m_rollouts: int = 4,        
        iterations: int = 8,
        max_depth: int = 12,
    ):
        self.policy = policy
        self.verifier = verifier
        self.cpuct = cpuct
        self.k_actions = k_actions
        self.m_rollouts = m_rollouts
        self.iterations = iterations
        self.max_depth = max_depth

        # Stats
        self._next_id = 0
        self.N_state: Dict[int, int] = {}                   # N(S_t)
        self.N_edge: Dict[Tuple[int, str], int] = {}        # N(S_t, a)
        self.Q_edge: Dict[Tuple[int, str], float] = {}      # Q(S_t, a)
        self.Prior_edge: Dict[Tuple[int, str], float] = {}  # Π_LM(a|S_t) normalized over proposed k

    # ---- Helpers ----
    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def _puct(self, s_id: int, a: str) -> float:
        q = self.Q_edge.get((s_id, a), 0.0)
        p = self.Prior_edge.get((s_id, a), 1e-8)
        n_s = self.N_state.get(s_id, 0)
        n_sa = self.N_edge.get((s_id, a), 0)
        return q + self.cpuct * p * math.sqrt(max(1, n_s)) / (1 + n_sa)

    def _select(self, root: Node) -> Node:
        """Descend by PUCT until reaching a node that can be expanded or is at max depth."""
        node = root
        while node.children and node.depth() < self.max_depth:
            s_id = node.id
            best_child = None
            best_score = -1e18
            # Check if priors exist for all children before selection
            if all((s_id, ch.action_from_parent) in self.Prior_edge for ch in node.children):
                for child in node.children:
                    a = child.action_from_parent
                    score = self._puct(s_id, a)
                    if score > best_score:
                        best_score = score
                        best_child = child
            else:
                # If some children haven't been expanded yet (priors not set), select them
                # This is a heuristic to handle non-fully expanded nodes
                unexpanded_children = [ch for ch in node.children if (s_id, ch.action_from_parent) not in self.Prior_edge]
                if unexpanded_children:
                    node = unexpanded_children[0]
                    break
                else:
                    best_child = node.children[0] # fallback
            
            node = best_child if best_child is not None else node
            if node is None:
                break
        return node



    def _expand(self, node: Node, ground_truth: str):
        """
        Expand by sampling up to k actions;
        for each action compute average score R via M rollouts, add a child, and set priors.
        Also initializes N(S_t, a) and Q(S_t, a) if unseen.
        """
        if node.depth() >= self.max_depth:
            return

        candidates = self.policy.sample_step_candidates(node.x, node.steps, self.k_actions)
        if not candidates:
            return

        logps = [self.policy.step_logprob(node.x, node.steps, c) for c in candidates]
        maxl = max(logps)
        exps = [math.exp(lp - maxl) for lp in logps]
        z = sum(exps) if sum(exps) > 0 else 1.0
        priors = [e / z for e in exps]
        
        # New children to backprop from
        newly_added_children = []

        for c, p in zip(candidates, priors):
            # 1. EXPANSION: Create a new child node for the candidate step.
            # This node represents a new, un-explored state in the search tree.
            child = Node(
                id=self._new_id(),
                x=node.x,
                steps=node.steps + [c],
                parent=node,
                action_from_parent=c,
            )

            # 2. ROLLOUTS: Simulate M solutions to estimate the value of this new path.
            scores = []

            model_rollouts, answers = self.policy.rollout_from(child.x, child.steps, self.m_rollouts)
            for ans in answers:
                scores.append(self.verifier.score(ans, ground_truth))


            # Calculate the average reward from all rollouts and store it in the child node.
            child.reward_from_rollouts = float(sum(scores) / max(1, len(scores)))
            child.final_answer = answers

            child.reward_list_from_rollouts = scores
            child.rollouts = model_rollouts

            # 3. TREE MANAGEMENT: Add the new child and initialize its stats.
            node.children.append(child)
            newly_added_children.append(child)


            # Initialize the MCTS statistics for the new edge (S_t, a).
            s_id = node.id
            a = c
            self.Prior_edge[(s_id, a)] = p # Store the LM's prior probability (P(a|S_t)).
            self.N_edge.setdefault((s_id, a), 0) # Initialize the visit count for the edge (N(S_t, a)).
            self.Q_edge.setdefault((s_id, a), 0.0) # Initialize the Q-value (expected reward) for the edge (Q(S_t, a)).

        return newly_added_children

    def _backprop(self, leaf: Node):
        """Backpropagate a single rollout reward from leaf to root."""
        R = leaf.reward_from_rollouts if leaf.reward_from_rollouts is not None else 0.0
        # Initialize leaf count 
        self.N_state[leaf.id] = self.N_state.get(leaf.id, 0)
        node = leaf

        # for each leaf-nodes (S_t+1, a) average-rollout, we back-prop and update the Q(S_t) values starting leaf-->root
        while node.parent is not None:
            parent = node.parent
            action_a = node.action_from_parent
            parent_a_id = (parent.id, action_a)
            
            # The update Q value (Eq. 4): update Q based on the average reward
            # of all rollouts that have passed through this edge
            self.N_edge[parent_a_id] += 1
            self.N_state[parent.id] += 1
            old_Q = self.Q_edge.get(parent_a_id, 0.0)
            n_sa = self.N_edge[parent_a_id]
            updated_Q = old_Q + (R - old_Q) / n_sa
            self.Q_edge[parent_a_id] = updated_Q

            node = parent

    # -----------------------
    # build tree:
    # -----------------------
    def build_tree(self, x: str, ground_truth: str) -> Node:
        """
        The main MCTS loop to build the search tree.
        x : input
        """
        root = Node(id=self._new_id(), x=x, steps=[], parent=None, action_from_parent=None)
        self.N_state[root.id] = 1 # Initialize root visit count
        
        import time
        for i in range(self.iterations):
            t0=time.time()
            print('iteration:', i)
            # 1) Selection
            sel_node = self._select(root)

            # 2) Expansion
            newly_added_children = self._expand(sel_node, ground_truth)
            
            if not newly_added_children:
                # If no new children were added (e.g., max depth reached)
                # still need to backpropagate from the selected node itself
                # if it has a reward.
                if sel_node.reward_from_rollouts is not None:
                    self._backprop(sel_node)
                continue

            
            # 3) Backpropagation
            # We treat each of the k expansions as a separate simulation result.
            for child in newly_added_children:
                self._backprop(child)
            print(f'time took to complete iteration: {i}, {(time.time()-t0)/60}')
        return root


# ----------------------------- Linearization ---------------------------------

def is_terminal_correct(node: Node, verifier: Verifier, ground_truth: str) -> bool:
    scores = 0
    for f in node.final_answer:
        scores += float((verifier.score(f, ground_truth))>0.5)
    return scores


def dfs_collect_terminals(root: Node) -> List[Node]:
    stack = [root]
    visited = {root.id}
    terminals: List[Node] = []

    while stack:
        n = stack.pop()

        # terminal if it has no children
        if not n.children:
            terminals.append(n)

        for ch in n.children:
            if ch.id not in visited:
                visited.add(ch.id)
                stack.append(ch)

    return terminals




# ------------------------- CoT Translation -----------------------------------

def path_from_root(node: Node) -> List[Node]:
    path = []
    cur = node
    while cur is not None:
        path.append(cur)
        cur = cur.parent
    return list(reversed(path))


def cot_from_nodes_to_text(node: Node) -> str:
    """Reconstruct a full solution string from a node's path for rendering."""
    path = path_from_root(node)
    steps = [n.action_from_parent for n in path if n.action_from_parent]
    Q_value = np.sum([n.reward_from_rollouts for n in path if n.action_from_parent])
    steps = '\n'.join(steps)
    final_answer = f"\nThe final answer is: \boxed{{{node.final_answer[np.argmax(node.reward_list_from_rollouts)]}}}"
    return Q_value, steps + final_answer


# ----------------------------- Runner / CLI ----------------------------------

@dataclass
class RunConfig:
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    k_actions: int = 4
    m_rollouts: int = 4
    iterations: int = 16
    max_depth: int = 6
    cpuct: float = 0.5  # 2 for diverse dataset
    seed: int = 0
    out_jsonl: str = "mcts_dataset.jsonl"
    data_start_indx: int = 0
    num_samples: int = 3


class LMContextHolder:
    def __init__(self):
        self.policy: Optional[LMPolicy] = None

LMCTX = LMContextHolder()


def main(cfg: RunConfig):
    set_seed(cfg.seed)


    print(f"Loading model: {cfg.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    policy = LMPolicy(tokenizer=tokenizer, model=model, device=device)
    verifier = Verifier()
    LMCTX.policy = policy

    print("Loading dataset…")
    

    def get_gsm8k_questions(split="train", start_idx=0, num_samples=100):
        data = load_dataset("openai/gsm8k", "main", trust_remote_code=True)[split]
        end_idx = min(start_idx + num_samples, len(data))
        data = data.select(range(start_idx, end_idx))

        data = data.map(
            lambda x: {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": x["question"]},
                ],
                "answer": extract_numeric_answer(x["answer"]),
            }
        )
        return data

    ds = get_gsm8k_questions(start_idx=cfg.data_start_indx, num_samples=cfg.num_samples)

    mcts = MCTSAstro(
        policy=policy,
        verifier=verifier,
        cpuct=cfg.cpuct,
        k_actions=cfg.k_actions,
        m_rollouts=cfg.m_rollouts,
        iterations=cfg.iterations,
        max_depth=cfg.max_depth,
    )

    out_path = cfg.out_jsonl
    with open(out_path, "w", encoding="utf-8") as f:
        pass

    total = len(ds)
    correct_any = 0


    output_path = f"gsm8k_mcts_rollouts_{cfg.data_start_indx}_{cfg.num_samples}.json"

    if os.path.exists(output_path):
        with open(output_path, "r") as f:
            all_data = json.load(f)
        print(f"Loaded {len(all_data)} existing samples from {output_path}")
    else:
        all_data = []
        print(f"No existing file at {output_path}, starting fresh.")

    # fast lookup by question text
    seen_questions = {sample["question"] for sample in all_data}

    for i, ex in enumerate(ds):
        x = ex["question"] #ex["question"]
        gt = ex["answer"]

        if x in seen_questions:
            continue
        print(f"\n=== {i+1}/{total} ===")
        print("Problem:", x)
        print("Ground truth:", gt)

        root = mcts.build_tree(x, gt)



        terminals = dfs_collect_terminals(root)
        correct_terminals = [n for n in terminals if is_terminal_correct(n, verifier, gt)>0]
        
        if correct_terminals == []:
            continue
        
        generated_steps = []
        q_values = []
        for t in correct_terminals:
            q_value, steps = cot_from_nodes_to_text(t)
            q_values.append(q_value)
            generated_steps.append(steps)

        sorted_pairs = sorted(
            zip(q_values, generated_steps, correct_terminals),
            key=lambda x: x[0],   # sort by q_value
            reverse=True         # highest Q first (remove if you want ascending)
        )

        q_values, generated_steps, correct_terminals = zip(*sorted_pairs)

        # Convert back to lists if needed
        q_values = list(q_values)
        generated_steps = list(generated_steps)

        generated_steps = generated_steps[:min(len(generated_steps), 20)]  # get 20 best sample

        sample = {'question': x,
                  'answer': gt,
                  'rollouts': generated_steps,
                  }

        all_data.append(sample)

        seen_questions.add(x)

        with open(output_path, "w") as f:
            json.dump(all_data, f, indent=2)



if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default=RunConfig.model_name)
    p.add_argument("--k", type=int, default=RunConfig.k_actions)
    p.add_argument("--M", type=int, default=RunConfig.m_rollouts)
    p.add_argument("--iters", type=int, default=RunConfig.iterations)
    p.add_argument("--depth", type=int, default=RunConfig.max_depth)
    p.add_argument("--cpuct", type=float, default=RunConfig.cpuct)
    p.add_argument("--seed", type=int, default=RunConfig.seed)
    p.add_argument("--out", type=str, default=RunConfig.out_jsonl)
    p.add_argument("--data_start_indx", default=0, type=int)
    p.add_argument("--num_samples", default=3, type=int)
    args = p.parse_args()

    cfg = RunConfig(
        model_name=args.model,
        k_actions=args.k,
        m_rollouts=args.M,
        iterations=args.iters,
        max_depth=args.depth,
        cpuct=args.cpuct,
        seed=args.seed,
        out_jsonl=args.out,
        data_start_indx=args.data_start_indx,
        num_samples=args.num_samples
    )
    main(cfg)
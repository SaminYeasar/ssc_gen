# Structured Reasoning Data Generation and SFT

This repository implements a pipeline for generating **structured synthetic reasoning data** and **Best-of-N (BoN)** samples, followed by **supervised fine-tuning (SFT)** of language models.

---

## Installation

Create and activate a Python environment, then install dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Directory Structure
```
├── gen_synthetic_data.py     # Structured CoT / MCTS rollout generation
├── gen_BoN_data.py           # Best-of-N data generation
├── sft.py                    # Supervised fine-tuning entry point
├── data/
│   ├── mcts_rollouts.json
│   └── BoN_rollouts.json
├── checkpoints/
│   ├── mcts_rollouts/
│   └── BoN_rollouts/
└── README.md
```
---

## Data Generation

(1) Structured Synthetic Chain-of-Thought (CoT)
This step generates structured reasoning trajectories (e.g., MCTS rollouts).
```
python gen_synthetic_data.py
```

(2) Best-of-N (BoN) Data

This step generates multiple candidate solutions per question and selects the best ones.
```
python gen_BoN_data.py
```

---

## Supervised Fine-Tuning (SFT)
- (1) structured-synthetic CoT: `python sft.py --experiment "mcts_rollouts"`
- (2) BoN: `python sft.py --experiment "BoN_rollouts"`
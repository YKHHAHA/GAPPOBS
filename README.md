# GAPPO+BS: Graph Reinforcement Learning Search for Cascading Fault-Chain Prediction

Source code and hyperparameter configurations for:
> *"A Graph Reinforcement Learning Search Framework for Predicting Fault Chains in Various Scale Power Systems"*

This archive contains the complete production code for **GAPPO+BS**, all **component and configuration ablations** (PPO without graph encoder, dense reward, masking disabled, reward normalization disabled, restricted action spaces, capacity generalization, beam-width/scoring ablations), all **seven external baselines** (`GRNN`, `Islanding`, `GCAPS`, `Q-learning`, `R-DQN`, `SAC`, `TD3`), all **five power-system benchmarks** (`DC IEEE-39`, `DC IEEE-118`, `DC IEEE-300`, `DC Italian`, `AC IEEE-39`), the **multi-worker GPU+CPU parallel evaluation benchmark**, and the complete **hyperparameter configurations** matching Tables A1 and A2 of the manuscript.

---

## 1. Directory Structure

```text
GAPPOBS/
├── README.md                  # Usage guide and experimental protocol
├── HYPERPARAMETERS.json       # Complete manifest of architectures, HPO spaces, budgets, and final hyperparameters
├── requirements.txt           # Tested Python package versions
├── run.py                     # Unified training & evaluation CLI
├── configs/
│   ├── gappo/                 # 5 GAPPO configs (DC39, DC118, DC300, DCIT, AC39)
│   ├── ablations/             # 10 ablation configs (PPO across 5 grids + DC39/DC118 Table 4 ablations)
│   └── baselines/             # 35 baseline configs (7 external baselines x 5 grids)
├── gappo_revision/            # Core GAPPO, GATv2, PPO, beam search, AC-CFM solver, and baseline implementations
├── legacy_dc/                 # DC cascading failure simulator, test-case definitions, and N-1 capacities
├── benchmark_parallel/        # Eight-worker CPU + batched GPU evaluation timing benchmark (Tables 6-7)
└── reference/                 # Prepared AC-CFM test cases and third-party license notices
```

---

## 2. Installation

Python 3.10 or 3.11 is recommended. Install PyTorch matching your CUDA runtime first if using a GPU, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Key tested versions (see `requirements.txt`):
- `numpy==1.23.5`, `scipy==1.15.2`, `PYPOWER==5.1.17`, `networkx==3.4.2`
- `torch==2.3.1`, `torch-geometric==2.6.1`

---

## 3. Shared Experimental Budgets

- **Training upper budget**: `250,000` actual environment interactions (`4` parallel workers x `25` steps/worker = `100` transitions/batch, `2,500` updates for on-policy methods).
- **Evaluation budget**: `2,446` actual environment interactions (`beam_width = 1,200` for GAPPO+BS; horizon `L = 3`; top-`1,200` distinct valid fault chains summed in STLL).
- All final model architectures, hyperparameters, and restricted candidate line IDs (DC IEEE-39 23 lines and DC IEEE-118 50 lines) are recorded in `HYPERPARAMETERS.json` and `configs/`.

Run `python run.py list-configs` to view all 50 configuration files.

---

## 4. Quick Start: Training & Evaluation

### 4.1 Train and evaluate GAPPO+BS

```bash
# Train GAPPO on DC IEEE-39 (supply any integer seed(s) via --seed or --seeds)
python run.py train --config configs/gappo/dc39_gappo.json --output runs/dc39_gappo --seed 0 --device cuda

# Evaluate with policy-guided beam search (width 1,200, budget 2,446)
python run.py evaluate --run runs/dc39_gappo/run_0 --output eval/dc39_gappo/run_0 --decoder beam --budget 2446 --width 1200 --device cpu

# Evaluate the same checkpoint under stochastic sampling
python run.py evaluate --run runs/dc39_gappo/run_0 --output eval/dc39_gappo/run_0 --decoder sample --budget 2446 --eval-seeds 0,1,2
```

### 4.2 Capacity generalization (Table 2) & Beam-width/scoring ablation (Fig. 5)

```bash
# Capacity multiplier 0.8 or 1.2 without retraining
python run.py evaluate --run runs/dc39_gappo/run_0 --output eval/dc39_cap08/run_0 --decoder beam --budget 2446 --width 1200 --capacity-multiplier 0.8

# Beam width 2,400 or 4,800, or realized-loss scoring
python run.py evaluate --run runs/dc39_gappo/run_0 --output eval/dc39_w2400/run_0 --decoder beam --budget 12000 --width 2400 --score log_probability
python run.py evaluate --run runs/dc39_gappo/run_0 --output eval/dc39_realized/run_0 --decoder beam --budget 120000 --width 1200 --score realized_loss
```

### 4.3 Train and evaluate any baseline or ablation

All 35 baseline configs (`configs/baselines/<grid>_<method>.json`) and 10 ablation configs (`configs/ablations/*.json`) work with the same CLI:

```bash
# GRNN on AC IEEE-39
python run.py train --config configs/baselines/ac39_grnn.json --output runs/ac39_grnn --seed 0 --device cuda
python run.py evaluate --run runs/ac39_grnn/run_0 --output eval/ac39_grnn/run_0 --decoder sample --budget 2446

# Islanding / GCAPS / Q-learning / R-DQN / SAC / TD3
python run.py train --config configs/baselines/dc300_qlearning.json --output runs/dc300_qlearning --seed 0 --device cuda
python run.py evaluate --run runs/dc300_qlearning/run_0 --output eval/dc300_qlearning/run_0 --decoder sample --budget 2446

# Restricted action-space ablations (DC39 23-line and DC118 50-line subsets)
python run.py train --config configs/ablations/dc39_gappo_restricted.json --output runs/dc39_restricted --seed 0 --device cuda
python run.py train --config configs/ablations/dc118_gappo_restricted.json --output runs/dc118_restricted --seed 0 --device cuda
```

### 4.4 Parallel GPU+CPU evaluation timing (Tables 6 and 7)

See `benchmark_parallel/PROTOCOL.md` and `benchmark_parallel/parallel_eval.py` for the eight-worker CPU + batched GPU evaluation timing protocol used in Section 5.6.

---

## 5. Third-Party Components and Licenses

- **AC-CFM prepared cases**: derived from the open-source AC-CFM simulator (see `reference/AC-CFM/LICENSE`).
- **GCAPS architecture reference**: adapted from GCAPS (see `reference/GCAPS/LICENSE` and `reference/GCAPS/SOURCE.md`).
- **PYPOWER power-flow routines**: see `reference/PYPOWER/LICENSE`.

# Deep RL Generalization in Autonomous Driving


## Overview

We use HighwayEnv and PPO (Stable-Baselines3) to study generalization in autonomous driving.

**Research questions:**

1. Does randomization in one traffic dimension improve generalization to unseen changes in another dimension?
2. How do uniform, adaptive and curriculum sampling affect out-of-distribution (OOD) generalization?

## Repository Structure

```text
configs/       # Environment and experiment configurations
src/
├── env.py     # Traffic environment
├── sampling.py # Scenario selection strategies
├── train.py   # PPO training
├── evaluate.py # Policy evaluation
└── metrics.py # Evaluation statistics
scripts/       # Experiment entry points
tests/         # Unit tests
results/       # Generated experiment outputs
```

## Experimental Design

**Traffic dimensions:**

- Density: low, medium, high, very_high.
- Driving style: conservative, normal, aggressive, very_aggressive.

Density is controlled through vehicle count and initial spacing. Driving style is controlled through IDM parameters. The very_high and very_aggressive levels are held out from training.

| Phase | Experiments |
| --- | --- |
| Baseline | Random policy, fixed PPO |
| Phase 1 | Fixed, density_only, style_only, joint |
| Phase 2 | Uniform, adaptive, curriculum |

Phase 1 and Phase 2 evaluate all 16 traffic scenarios using shared evaluation seeds starting at 10000. ID/OOD labels are determined by each model's training pool.

Phase 2 uses identical training pools and budgets across strategies. Equivalent models may be reused.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pytest tests/ -v
```

## Run Experiments

```bash
# Baseline
python3 -m scripts.run_baseline --seed 0

# Phase 1: fixed, density_only, style_only, joint
python3 -m scripts.run_phase1 --experiment density_only --seed 0

# Phase 2: uniform, adaptive, curriculum
python3 -m scripts.run_phase2 --strategy adaptive --seed 0
```

Use `--timesteps` and `--episodes` to override the default training budget and evaluation episode count.

All settings are defined in `configs/`. Existing training directories are not overwritten.

## Results

Each run saves model checkpoints, training logs, `metadata.json`, `episode_results.csv` and `summary.csv` under `results/`.

Evaluation metrics include reward, collision rate, collision-free completion rate, average speed and episode length.

Compare models on matched evaluation scenarios and across independent training seeds.

See `PROJECT_STATUS.md` for current progress.
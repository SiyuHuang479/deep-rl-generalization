# Deep RL Generalization in Autonomous Driving

## Overview

We use HighwayEnv and PPO (Stable-Baselines3) to study generalization in autonomous driving.

**Research questions:**

1. Does randomization in one traffic dimension improve generalization to unseen changes in another dimension?
2. How do uniform, adaptive and curriculum sampling affect out-of-distribution (OOD) generalization?

## Repository Structure

```text
configs/       # Environment, training and sampling configurations
src/           # Environment wrapper, scenario sampling, training and evaluation
scripts/       # Experiment runners and post-training analysis
tests/         # Unit and integration tests
results/       # Saved evaluation data, run metadata and local training artifacts
analysis/      # Derived comparisons, figures and policy diagnostics
```

## Experimental Design

Traffic density has four levels: `low`, `medium`, `high`, `very_high`.
Driving style has four levels: `conservative`, `normal`, `aggressive`, `very_aggressive`.
Density controls background vehicle count and initial spacing; style controls background vehicles' IDM/MOBIL parameters.
The `very_high` and `very_aggressive` levels are excluded from training.

| Experiment | Training scenarios |
| --- | --- |
| Fixed PPO | Medium density, normal style |
| Density Only | Low/medium/high density, normal style |
| Style Only | Medium density, conservative/normal/aggressive style |
| Joint / Uniform | All nine combinations of the three training densities and styles |
| Adaptive | Same nine scenarios, prioritizing lower estimated episode returns |
| Curriculum | Staged expansion to the same nine scenarios |

The PPO study uses training seeds **0 and 1**, a **100,000-step requested budget** per run, and CPU execution. PPO can finish its final rollout beyond the requested budget.
Phase 1 Joint is reused as Phase 2 Uniform, giving **12 distinct PPO training runs**. Fixed PPO is also reused for the baseline comparison with a random policy.

All Phase 1/2 models are evaluated deterministically on the same **eight scenarios**, with **30 episodes per scenario** and shared environment seeds **10000–10029**:

- Medium density with normal, conservative or aggressive style.
- Low or high density with normal style.
- Very-high density with normal style.
- Medium or very-high density with very-aggressive style.

The last three scenarios form the common held-out set. Per-model ID/OOD labels depend on that model's training pool; use the common held-out set for matched OOD comparisons across conditions.
The random/fixed-PPO baseline comparison uses 100 episodes in medium-density, normal-style traffic.

## Setup

Run commands from the repository root. The current local environment uses Python 3.14.4.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pytest tests/ -v
```

For a quick environment check without training or saved weights:

```bash
python3 -m pytest tests/test_highway_smoke.py -s
```

The check prints the observation shape, action space and accumulated reward while running random actions. It checks simulator operation; it does not reproduce trained-policy performance.

## Run Experiments

```bash
# Phase 1: repeat each experiment for --seed 0 and --seed 1.
python3 -m scripts.run_phase1 --experiment fixed --seed 0
python3 -m scripts.run_phase1 --experiment density_only --seed 0
python3 -m scripts.run_phase1 --experiment style_only --seed 0
python3 -m scripts.run_phase1 --experiment joint --seed 0

# Phase 2: Joint above supplies the Uniform comparator.
python3 -m scripts.run_phase2 --strategy adaptive --seed 0
python3 -m scripts.run_phase2 --strategy curriculum --seed 0

# After retraining both Fixed PPO seeds, evaluate them and the random policy.
# Requires the Fixed PPO seed-0 and seed-1 final model files.
python3 -m scripts.evaluate_baseline
```

`--timesteps` and `--episodes` override training and evaluation budgets on the training runners. Reduced budgets are useful for execution checks and do not reproduce the formal results.
An alternative `scripts.run_baseline` runner trains a separate fixed PPO baseline; it is unnecessary when reusing Phase 1 Fixed.

Training runners refuse to overwrite an existing run directory. To retrain the formal experiments, use a separate checkout with no existing target run directories, or preserve existing outputs elsewhere first.
Settings are defined in `configs/base.yaml`, `configs/phase1.yaml` and `configs/phase2.yaml`.

## Saved Outputs and Reproduction

Formal run data are under `results/phase1/<experiment>/seed_<seed>/` and `results/phase2/<strategy>/seed_<seed>/`. Uniform uses `results/phase1/joint/`.

| File | Contents |
| --- | --- |
| `metadata.json` | Actual training seed, configuration, training pool and sampler settings |
| `monitor.csv` | Per-episode training returns, lengths, scenarios and driving metrics |
| `episode_results.csv` | Evaluation seed, scenario, ID/OOD label, reward and driving metrics per episode |
| `summary.csv` | Per-scenario episode counts, mean/std reward, collision and completion rates, speed and length |

To regenerate aggregate comparisons and figures from the saved formal CSVs:

```bash
python3 -m scripts.investigate_results --output /tmp/rl-results-analysis
```

The saved aggregate CSVs are in `analysis/phase2/`: `performance.csv` contains overall and ID/OOD comparisons, `scenarios.csv` contains per-scenario comparisons, and `exposure.csv` contains training scenario exposure. The command above regenerates these files and comparison figures in the chosen output directory.

## Trained-Policy Demo

The demo runs a trained PPO policy on one traffic scenario and prints reward, collision/completion status, average speed (m/s) and episode length. It uses deterministic policy actions and consecutive environment seeds, and does not write evaluation files or update the policy.

Final **Adaptive and Curriculum PPO policies for seeds 0 and 1** are provided under `results/phase2/`. Run the demo immediately with Adaptive seed 0:

```bash
python3 -m scripts.demo --run-dir results/phase2/adaptive/seed_0 --density medium --style normal --episodes 2 --seed 10000
```

Example output:

```text
 seed density  style  total_reward  crashed  completed  average_speed  steps
10000  medium normal         29.73    False       True          21.88     40
10001  medium normal         30.33    False       True          21.88     40
```

Use `--run-dir results/phase2/curriculum/seed_0` to try Curriculum, or change either policy's directory to `seed_1`. Use `--density` and `--style` to select another traffic scenario.

Phase 1 final weights (Fixed, Density Only, Style Only and Joint/Uniform) are not supplied. Their saved evaluation results are included; retrain these policies with the commands in **Run Experiments** to run new policy evaluations. Intermediate checkpoints are not supplied.

You can also train a short example policy using a seed separate from the formal runs:

```bash
python3 -m scripts.run_phase1 --experiment fixed --seed 42 --timesteps 2048 --episodes 1
python3 -m scripts.demo --run-dir results/phase1/fixed/seed_42 --density medium --style normal --episodes 3 --seed 10000
```

The short training run demonstrates the pipeline; it does not reproduce the formal study's performance. Training also evaluates the example policy on the eight configured scenarios. Choose another training seed if the example run directory already exists.

The demo loads scenario settings from the selected run's `metadata.json` and policy weights from `ppo_model.zip`. Retraining with different software versions can produce different results.

## Historical Outputs

The following paths are development artifacts, separate from the formal results:

- `results/evaluations/random_baseline/`: earlier random-policy evaluation, superseded by `results/baseline/random/`.
- `results/logs/ppo_baseline/`: earlier PPO pilot training log.

Use `results/baseline/`, `results/phase1/` and `results/phase2/` for the current experiment comparisons.

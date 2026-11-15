# ECE1508H Deep RL Generalization — Project Status

**Last updated:** November 15, 2026  
**Current milestone:** Stage 0.2.3 completed; Stage 0.2.4 (independent PPO evaluation) is next.  
**Status:** Initial setup, random baseline and first PPO pilot completed. **No OOD experiments have been run yet.**

> This document records the implementation and results reported on November 15. The directory inventory below reflects the files created in the setup steps; verify against the actual repository when adding or moving files.

## 1. Project overview

**Research theme:** Generalization in Deep Reinforcement Learning for Autonomous Driving.

We use a PPO agent in `highway-v0` to investigate how training traffic conditions affect performance under unseen simulated traffic conditions.

- **RQ1 — Cross-factor generalization:** Does randomization of one traffic dimension (density or surrounding-vehicle driving style) improve robustness to changes in the other dimension?
- **RQ2 — Scenario selection:** How do training scenario selection strategies (uniform sampling, adaptive sampling, curriculum learning) affect out-of-distribution (OOD) generalization?
- **Optional extension:** Extreme-focused sampling, discussed during planning but not explicitly included among the final proposal's examples.

**RL formulation:** Ego vehicle = agent; HighwayEnv = environment; kinematic observations; discrete driving actions (lane changes, acceleration, deceleration, etc.); HighwayEnv driving reward; **PPO / Stable-Baselines3** = policy-learning algorithm.

**Important distinction:** We study generalization **within a simulator**, not real-world driving performance or sim-to-real transfer.

## 2. Progress at handoff

| Milestone | Status | Evidence / outcome |
| --- | --- | --- |
| Stage 0.1: repository and Python environment | ✅ Done | Local project, virtual environment, dependencies, GitHub repository setup and initial smoke test reported successful |
| Stage 0.2.1: fixed HighwayEnv factory | ✅ Done | `python -m src.environments.factory` passed; observation `(5, 5)`, `Discrete(5)`, 20 vehicles, duration 30 |
| Stage 0.2.2: random policy baseline | ✅ Done | 100 episodes, seed range 42–141; saved per-episode and summary CSV locally |
| Stage 0.2.3: initial PPO training | ✅ Done | 50,176 environment steps, 1,842 completed training episodes, final model saved |
| Stage 0.2.4: independently evaluate PPO | ⏭ Next | **Not implemented/run yet** |
| Stage 0.2.5: compare Random vs PPO | ⏳ Pending | Requires matching evaluation protocol |
| Stage 1: density/style scenario generator | ⏳ Pending | Only fixed baseline environment currently implemented |
| Phase 1 & Phase 2 research experiments | ⏳ Pending | No randomized training regimes or sampling strategies implemented yet |

## 3. Fixed baseline configuration

Source: `src/environments/factory.py`.

| Setting | Baseline |
| --- | --- |
| Gymnasium environment | `highway-v0` |
| Observation | `Kinematics` (smoke-test shape `(5, 5)`) |
| Action | `DiscreteMetaAction` (smoke-test space `Discrete(5)`) |
| Lane count | 4 |
| Background vehicle count | 20 |
| Background vehicle type | `highway_env.vehicle.behavior.IDMVehicle` |
| Episode duration | 30 simulated seconds |
| Reward | HighwayEnv default reward configuration |

`vehicles_count` is a controllable **vehicle-count proxy**, not a measured physical density. Later work must check that style and density modifications actually produce distinct traffic behavior.

### Random baseline — independent run

Command: `python -m experiments.evaluate_baseline`

- Episodes: **100** (environment / action-space seeds 42–141)
- Average episode reward: **10.151**
- Episode reward std.: **6.403**
- Collision rate: **93.0%**
- Collision-free completion rate: **7.0%**
- Mean ego-vehicle speed: **23.907 m/s**
- Mean episode length: **13.36 decision steps**

Local output paths (ignored by Git):

- `results/evaluations/random_baseline/episode_results.csv`
- `results/evaluations/random_baseline/summary.csv`

**Interpretation:** Random actions perform poorly under this configuration. Collision-free completion means surviving to the configured time limit, **not** reaching a geographic destination.

### PPO pilot — training results, NOT independent evaluation

Command: `python -m experiments.train_baseline`

- Algorithm: **PPO**, SB3 `MlpPolicy`, CPU, training seed 42
- Nominal training budget: 50,000 steps; actual: **50,176** (49 rollouts × 1,024 steps)
- Completed training episodes in CSV: **1,842**
- Last reported `rollout/ep_rew_mean`: **19.6**; `rollout/ep_len_mean`: **27.2**
- Last reported `explained_variance`: **0.506**; `approx_kl`: **0.0024169**; `clip_fraction`: **0.018**
- Model reported saved: `results/models/ppo_baseline/ppo_final.zip`
- Training CSV: `results/logs/ppo_baseline/training_episodes.csv`

Training CSV analysis (per-episode averages grouped by training step):

| Training step interval | Episodes | Mean reward | Mean length |
| --- | ---: | ---: | ---: |
| (0, 10k] | 455 | 15.78 | 21.93 |
| (10k, 20k] | 346 | 20.25 | 28.96 |
| (20k, 30k] | 342 | 20.52 | 29.19 |
| (30k, 40k] | 341 | 21.04 | 29.35 |
| (40k, 50,176] | 358 | 20.47 | 28.41 |

First 100 completed episodes: reward **11.02**, length **14.79**. Last 100: reward **19.63**, length **27.23**. This indicates learning progress, with some fluctuations near the end; it does **not** establish final OOD robustness or collision rate.

**Do not compare PPO training reward directly to Random baseline evaluation reward as if these were matched test results.** PPO still needs an evaluation run under the same protocol. Also, the previous random evaluation seeds overlap the training seed range; for the eventual research study, predefine a separate held-out seed range.

## 4. Project folder & file guide

```text
 deep-rl-generalization/
 ├── README.md                         # Research overview and setup instructions
 ├── requirements.txt                  # Python dependencies (currently unpinned)
 ├── .gitignore                        # Excludes .venv, model ZIPs, experiment outputs, etc.
 ├── .venv/                            # Local Python environment (NOT committed)
 │
 ├── src/
 │   ├── environments/
 │   │   └── factory.py                # Fixed highway-v0 config + make_env() + smoke test
 │   ├── agents/                       # Reserved for agent utilities; may currently be empty
 │   ├── samplers/                     # Reserved for future sampling strategies
 │   └── metrics.py                    # EpisodeResult, metric summary, CSV saving
 │
 ├── experiments/
 │   ├── evaluate_baseline.py          # 100-episode random-policy baseline
 │   └── train_baseline.py             # 50k-step PPO pilot, checkpoints, train logging
 │
 ├── configs/                           # Reserved for future YAML/experiment configs
 ├── tests/
 │   └── test_highway_smoke.py         # Basic highway-v0 reset/step test
 ├── notebooks/                         # Reserved for experiment analysis
 │
 └── results/                            # Local outputs; most contents are gitignored
     ├── models/
     │   └── ppo_baseline/
     │       ├── ppo_final.zip         # Trained weights; NOT committed
     │       └── checkpoints/          # Periodic model snapshots; NOT committed
     ├── logs/
     │   └── ppo_baseline/
     │       ├── training_episodes.csv # Episode-level PPO training data; NOT committed
     │       └── PPO_fixed_1/         # TensorBoard logs; NOT committed
     └── evaluations/
         └── random_baseline/
             ├── episode_results.csv  # Random baseline details; NOT committed
             └── summary.csv          # Random baseline summary; NOT committed
```

**Main code flow:** `factory.make_env()` creates the simulator → `evaluate_baseline.py` runs a random policy and calls `metrics.save_results()` → `train_baseline.py` wraps the same simulator in `Monitor`, trains PPO, and writes checkpoints / logs.

**Reusability:** Extend `factory.py` for scenario configurations; reuse `metrics.py` for the upcoming PPO evaluator and all later Phase 1/2 comparisons. Avoid duplicating metric definitions across scripts.

## 5. Next milestone — Stage 0.2.4: evaluate trained PPO

1. Implement a PPO evaluation script (suggested: `experiments/evaluate_ppo.py`) that loads `results/models/ppo_baseline/ppo_final.zip`.
2. Use `model.predict(obs, deterministic=True)` with the **same fixed environment** and the metrics from `src/metrics.py`.
3. Evaluate on 100 episodes, initially matching Random's 42–141 seeds for an engineering smoke comparison; for publication-style conclusions rerun both policies using a strictly held-out evaluation seed set.
4. Record per-episode reward, length, speed, crash and collision-free completion; save CSVs under `results/evaluations/ppo_baseline/`.
5. Compare PPO vs Random on identical environment configurations and seeds. Optionally evaluate 30k/40k/50k PPO checkpoints to check whether the last policy is best.
6. If promising, proceed to Stage 1 and implement configurable density, driving styles, and episode-level scenario sampling.

## 6. Later research roadmap

- **Stage 1 — Scenario generation:** controllable Low/Medium/High vehicle count and Conservative/Normal/Aggressive background behaviors; validate that changes truly take effect; define train/monitor/OOD validation/final test splits.
- **Phase 1 — Cross-factor study:** train A fixed/fixed, B density-random/fixed-style, C fixed-density/style-random, D both-random; evaluate density-only, style-only and compound OOD shifts.
- **Phase 2 — Scenario selection:** on a common scenario pool, compare Uniform (can reuse D when configuration matches), Adaptive (training-monitor feedback only), and Curriculum; optional Extreme-Focused experiment. Match total environment interaction budgets and multiple seeds.
- **Final analysis:** collision-free completion, average speed, return, generalization gap and learning efficiency, with uncertainty across runs.

## 7. Handoff / reproducibility notes

- The Git repository holds code, not the `.venv` or trained checkpoints. A new teammate must install requirements and rerun training to generate `ppo_final.zip`, or receive that checkpoint separately.
- Current `requirements.txt` has unpinned packages: installs might resolve different versions later. Consider adding a lockfile / pinned environment before formal multi-seed experiments.
- Avoid committing training artifacts, large models, local secrets or the virtual environment.
- All new code should have **clear English docstrings and explanatory comments** so teammates can understand module purpose and assumptions quickly.
- For teammate installation commands, see **`TEAM_QUICKSTART.md`**.

# Team Quickstart — Deep RL Generalization

**For teammates starting from a fresh GitHub clone.** Tested setup was originally performed on macOS with Python 3.11, `uv`, HighwayEnv and Stable-Baselines3. Commands below assume macOS/Linux shell; Windows uses different virtual-environment activation commands.

## 1. Clone the repo

> Replace `<OWNER>` with the actual GitHub username/organization owning the private repo. Ask a collaborator for GitHub repository access first.

```bash
git clone https://github.com/<OWNER>/deep-rl-generalization.git
cd deep-rl-generalization
```

If you already have the repository locally:

```bash
cd ~/Documents/deep-rl-generalization  # adjust if your clone lives elsewhere
git pull --ff-only origin main
```

## 2. Prepare Python and the virtual environment

Check tools:

```bash
python3 --version
git --version
uv --version
```

If `uv` is missing on macOS and Homebrew is installed:

```bash
brew install uv
```

Create and activate a fresh Python 3.11 environment:

```bash
uv python install 3.11
uv venv --python 3.11 .venv
source .venv/bin/activate
python --version
```

Install dependencies from the repository's requirements file:

```bash
uv pip install -r requirements.txt
```

Sanity check imports:

```bash
python -c "import highway_env, gymnasium, stable_baselines3, torch; print('Core imports OK')"
```

In VS Code, select **Python: Select Interpreter** → `.venv/bin/python`.

> If `uv` is unavailable, use `python3.11 -m venv .venv`, activate it, then `python -m pip install -r requirements.txt` (assuming Python 3.11 and pip are installed).

## 3. Verify the simulator and tests

Run these from the **repository root** with `.venv` active:

```bash
python -m src.environments.factory
python -m pytest tests/ -v
```

Expect: `highway-v0` starts, observation shape `(5, 5)`, discrete 5-action space, and tests pass. Episode reward and collision may vary in random simulation.

## 4. Reproduce the Random Agent baseline

```bash
python -m experiments.evaluate_baseline
```

This runs 100 episodes using environment seeds 42–141 and writes:

```text
results/evaluations/random_baseline/episode_results.csv
results/evaluations/random_baseline/summary.csv
```

**Previously observed on Nov 15, 2026:** collision rate 93%, completion rate 7%, mean reward 10.151, mean speed 23.907 m/s. These are reference results, not exact cross-platform guarantees.

## 5. Train the first PPO model (optional, but needed for future evaluation)

```bash
python -m experiments.train_baseline
```

Configuration from the current script: PPO with `MlpPolicy`, fixed 20-background-vehicle traffic configuration, seed 42, CPU, 50k requested steps (50,176 actual with 1,024-step rollouts).

Model and logs appear locally in:

```text
results/models/ppo_baseline/ppo_final.zip
results/models/ppo_baseline/checkpoints/
results/logs/ppo_baseline/training_episodes.csv
results/logs/ppo_baseline/PPO_fixed_1/
```

Training can be significantly slower on CPU. The initial run reported approximately 18 FPS and about 45 minutes elapsed. Use TensorBoard to inspect logs:

```bash
tensorboard --logdir results/logs/ppo_baseline
```

Then open `http://localhost:6006` on your own machine.

**Important:** Models/logs are intentionally excluded by `.gitignore`; a teammate who only clones the repository will **not** have the trained PPO weights or CSV outputs. Retrain locally or coordinate a separate checkpoint transfer if needed.

## 6. What is done vs. what is next?

| Status | Work |
| --- | --- |
| ✅ Done | Project setup, HighwayEnv factory, random-policy baseline, initial 50k PPO training |
| ⏭ Next | Evaluate trained PPO using the **same** metrics and environment as Random |
| ⏳ Later | Implement density/style scenario generator, Phase 1 cross-factor study, Phase 2 uniform/adaptive/curriculum studies |

### Suggested next coding task

Create `experiments/evaluate_ppo.py` that:

1. Loads `results/models/ppo_baseline/ppo_final.zip`.
2. Uses `src.environments.factory.make_env()` and existing `src.metrics.EpisodeResult` / `save_results()`.
3. Runs 100 inference episodes with deterministic PPO actions.
4. Records crashes, collision-free completion, episode rewards, speeds and episode lengths.
5. Saves results to `results/evaluations/ppo_baseline/` for a Random-vs-PPO comparison.

Initially using the same seed set as Random is useful for smoke comparison. **For formal project results, use a new held-out seed set for both agents**; training used seed 42.

## 7. File map (read these first)

| File | Why it matters |
| --- | --- |
| `README.md` | Overall research problem and package setup |
| `src/environments/factory.py` | **Start here:** fixed simulator configuration and `make_env()` |
| `src/metrics.py` | Shared episode result format and summary CSV writer |
| `experiments/evaluate_baseline.py` | Baseline random policy evaluation, good template for PPO evaluator |
| `experiments/train_baseline.py` | PPO model training, checkpoints, training metrics callback |
| `tests/test_highway_smoke.py` | Quick verification that simulator works |
| `requirements.txt` | Python dependencies |
| `PROJECT_STATUS.md` | Full progress log, measured results, future experiment plan |

`src/samplers/`, `src/agents/`, `configs/` and `notebooks/` were created for future work; they may still be empty. These empty directories may not appear on GitHub.

## 8. Git collaboration workflow

Before starting work:

```bash
git switch main
git pull --ff-only origin main
```

Use a branch for your changes:

```bash
git switch -c feature/ppo-evaluation
# Edit files and run tests...
python -m pytest tests/ -v
git status
git add .
git commit -m "Add PPO baseline evaluation"
git push -u origin feature/ppo-evaluation
```

Open a pull request on GitHub to merge your branch into `main` after review. Do not commit `.venv`, model checkpoints, generated logs or private files. Add comments and docstrings explaining unfamiliar RL or scenario-sampling logic.

## 9. Troubleshooting

- `ModuleNotFoundError`: activate `.venv`, reinstall with `uv pip install -r requirements.txt`, run commands from the repo root using `python -m ...`.
- `No module named pytest`: make sure dependencies were installed in this `.venv`.
- VS Code import warnings: choose `.venv/bin/python` as interpreter.
- Missing `ppo_final.zip`: this is normal after cloning; model files are ignored by Git. Run PPO training or request a separate model transfer.
- `Permission denied` on cloning private repo: ask the repository owner to add you as a collaborator, then authenticate GitHub CLI or Git credentials.

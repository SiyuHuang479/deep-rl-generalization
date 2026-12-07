
"""
Stage 0.2.3 — PPO Baseline Training.

Train the first PPO agent in a fixed HighwayEnv environment.

Purpose:
    1. Verify that PPO can learn a driving policy.
    2. Establish a reusable training pipeline for later experiments.
    3. Save checkpoints and training logs for evaluation.

Run from the project root:
    python -m experiments.train_baseline

View training logs:
    tensorboard --logdir results/logs/
"""

from pathlib import Path

import numpy as np
import pandas as pd

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from src.environments.factory import make_env


# ---------------------------------------------------------
# 1. Experiment Configuration
# ---------------------------------------------------------

# We start with a small pilot experiment before running
# longer training sessions in Phase 1 and Phase 2.
TOTAL_TIMESTEPS = 50_000

# Fix the random seed for reproducible training.
SEED = 42

# Save model checkpoints every 10,000 training steps.
CHECKPOINT_FREQUENCY = 10_000

# PPO hyperparameters.
# These are reasonable starting values, not optimized settings.
PPO_CONFIG = {
    "learning_rate": 3e-4,
    "n_steps": 1024,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
}

# Output directories.
MODEL_DIR = Path("results/models/ppo_baseline")
LOG_DIR = Path("results/logs/ppo_baseline")
CHECKPOINT_DIR = MODEL_DIR / "checkpoints"

FINAL_MODEL_PATH = MODEL_DIR / "ppo_final"


# ---------------------------------------------------------
# 2. Training Metrics Callback
# ---------------------------------------------------------

class TrainingMetricsCallback(BaseCallback):
    """
    Record episode-level training metrics.

    Stable-Baselines3 already logs PPO statistics to TensorBoard.
    This callback additionally stores completed episode rewards
    and lengths in a CSV file for later analysis.

    Note:
        These are training metrics, not held-out evaluation
        results. We will implement separate evaluation later.
    """

    def __init__(self, output_path: Path, verbose: int = 0):
        super().__init__(verbose)

        self.output_path = output_path
        self.episode_results = []

    def _on_step(self) -> bool:
        """
        Called after each environment interaction.

        The Monitor wrapper adds episode information to
        `info["episode"]` whenever an episode finishes.
        """

        infos = self.locals.get("infos", [])

        for info in infos:
            if "episode" not in info:
                continue

            episode_info = info["episode"]

            self.episode_results.append({
                "episode": len(self.episode_results) + 1,
                "timesteps": self.num_timesteps,
                "reward": float(episode_info["r"]),
                "length": int(episode_info["l"]),
            })

        return True

    def _on_training_end(self) -> None:
        """Save collected episode metrics after training."""

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        df = pd.DataFrame(
            self.episode_results,
            columns=["episode", "timesteps", "reward", "length"],
        )

        df.to_csv(self.output_path, index=False)

        print(
            f"\nSaved {len(df)} training episodes to "
            f"{self.output_path}"
        )


# ---------------------------------------------------------
# 3. Create Fixed Training Environment
# ---------------------------------------------------------

def create_training_env():
    """
    Build the fixed HighwayEnv environment.

    We use the same environment configuration as the
    random baseline to make comparisons consistent.

    Monitor records episode rewards, lengths, and durations.
    """

    env = make_env()

    # Seed the environment and action space.
    env.reset(seed=SEED)
    env.action_space.seed(SEED)

    # Wrap with Monitor so SB3 can record episode statistics.
    env = Monitor(env)

    return env


# ---------------------------------------------------------
# 4. PPO Training
# ---------------------------------------------------------

def train():
    """Initialize PPO, train the agent, and save the results."""

    print("=" * 60)
    print("Stage 0.2.3 — PPO Baseline Training")
    print("=" * 60)

    print(f"Total timesteps: {TOTAL_TIMESTEPS:,}")
    print(f"Training seed: {SEED}")
    print("Environment: highway-v0")
    print("Policy: MlpPolicy")
    print()

    # Create output directories.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # Set NumPy, PyTorch, and Python random seeds.
    set_random_seed(SEED)

    env = create_training_env()

    try:
        # Initialize an Actor-Critic PPO agent.
        #
        # MlpPolicy uses feedforward neural networks:
        #   Actor:  observation -> action probabilities
        #   Critic: observation -> estimated state value
        #
        # We use CPU because the observations are low-dimensional.
        model = PPO(
            policy="MlpPolicy",
            env=env,
            seed=SEED,
            device="cpu",
            verbose=1,
            tensorboard_log=str(LOG_DIR),
            **PPO_CONFIG,
        )

        # Save intermediate policy checkpoints.
        checkpoint_callback = CheckpointCallback(
            save_freq=CHECKPOINT_FREQUENCY,
            save_path=str(CHECKPOINT_DIR),
            name_prefix="ppo",
            verbose=1,
        )

        # Record completed episode rewards and lengths.
        metrics_callback = TrainingMetricsCallback(
            output_path=LOG_DIR / "training_episodes.csv"
        )

        # Train PPO using the fixed driving environment.
        #
        # PPO repeatedly:
        #   1. Collects trajectories from HighwayEnv.
        #   2. Estimates advantages and returns.
        #   3. Updates the actor and critic networks.
        #
        # The training timesteps may slightly exceed the target
        # because PPO collects complete rollout batches.
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=[checkpoint_callback, metrics_callback],
            tb_log_name="PPO_fixed",
            progress_bar=False,
        )

        # Save the final trained model.
        # SB3 automatically adds the ".zip" extension.
        model.save(str(FINAL_MODEL_PATH))

        print("\n" + "=" * 60)
        print("Training Completed")
        print("=" * 60)
        print(f"Final model: {FINAL_MODEL_PATH}.zip")
        print(f"Checkpoints: {CHECKPOINT_DIR}")
        print(f"Training logs: {LOG_DIR}")

    finally:
        env.close()


if __name__ == "__main__":
    train()

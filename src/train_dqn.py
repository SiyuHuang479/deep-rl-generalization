"""Vanilla DQN training with the same environment and logs as PPO."""
import json
from pathlib import Path

import stable_baselines3
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from torch import nn

from src.env import make_env


def train_dqn_agent(config, sampler, output_dir, seed):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    hp = config["training"]
    env = Monitor(
        make_env(config, sampler=sampler),
        filename=str(output_dir / "monitor.csv"),
        info_keywords=("density", "style", "crashed", "completed", "average_speed"),
    )
    try:
        model = DQN(
            "MlpPolicy", env, seed=seed, verbose=1,
            device=hp["device"],
            tensorboard_log=str(output_dir / "tensorboard"),
            policy_kwargs={"net_arch": hp["net_arch"], "activation_fn": nn.ReLU},
            **{key: hp[key] for key in (
                "learning_rate", "buffer_size", "learning_starts", "batch_size",
                "gamma", "train_freq", "gradient_steps", "target_update_interval",
                "tau", "exploration_fraction", "exploration_initial_eps",
                "exploration_final_eps", "max_grad_norm",
            )},
        )
        metadata = {
            "algorithm": "DQN", "variant": "vanilla", "seed": seed,
            "stable_baselines3_version": stable_baselines3.__version__,
            "config": config,
            "policy": "MlpPolicy", "activation_fn": "ReLU",
            "training_scenarios": [vars(s) for s in sampler.choices],
            "strategy": sampler.strategy,
        }
        metadata_path = output_dir / "metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2))
        callback = CheckpointCallback(
            save_freq=hp["checkpoint_freq"],
            save_path=str(output_dir / "checkpoints"), name_prefix="dqn",
        )
        model.learn(total_timesteps=hp["total_timesteps"], callback=callback)
        model.save(str(output_dir / "dqn_model"))
        metadata["actual_timesteps"] = model.num_timesteps
        metadata_path.write_text(json.dumps(metadata, indent=2))
        return model
    finally:
        env.close()

"""Shared PPO training entry point and periodic OOD evaluation."""
from pathlib import Path
import json
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from src.env import make_env
from src.evaluate import evaluate_agent


class PeriodicEvaluation(BaseCallback):
    def __init__(self, config, test_scenarios, output_dir, frequency, episodes):
        super().__init__()
        self.config, self.test_scenarios = config, test_scenarios
        self.output_dir = Path(output_dir)
        self.frequency = int(frequency)
        self.episodes = int(episodes)
        self.next_eval = self.frequency
        self.records = []

    def _on_step(self):
        if self.num_timesteps < self.next_eval:
            return True
        df = evaluate_agent(self.model, self.config, self.test_scenarios, self.episodes)
        df["timesteps"] = self.num_timesteps
        self.records.extend(df.to_dict("records"))
        pd.DataFrame(self.records).to_csv(self.output_dir / "learning_curve.csv", index=False)
        self.next_eval += self.frequency
        return True


def train_agent(config, sampler, test_scenarios, output_dir, seed=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hp = config["training"]
    seed = int(hp["seed"] if seed is None else seed)
    env = Monitor(make_env(config, sampler=sampler), filename=str(output_dir / "monitor.csv"))
    callback = PeriodicEvaluation(config, test_scenarios, output_dir,
                                  hp["eval_freq"], hp["eval_episodes"])
    try:
        model = PPO("MlpPolicy", env, seed=seed, verbose=1,
                    n_steps=int(hp["n_steps"]), batch_size=int(hp["batch_size"]),
                    learning_rate=float(hp["learning_rate"]), gamma=float(hp["gamma"]),
                    device=hp.get("device", "cpu"),
                    tensorboard_log=str(output_dir / "tensorboard"))
        model.learn(total_timesteps=int(hp["total_timesteps"]), callback=callback)
        model.save(str(output_dir / "ppo_model"))
        with (output_dir / "metadata.json").open("w") as f:
            json.dump({"seed": seed, "training": hp, "training_scenarios":
                       [vars(s) for s in sampler.choices], "strategy": sampler.strategy}, f, indent=2)
        return model
    finally:
        env.close()

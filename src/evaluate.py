"""Evaluate a trained policy in deterministic, fixed-factor test scenarios."""
import numpy as np
import pandas as pd
from src.env import make_env


def evaluate_agent(model, config, test_scenarios, episodes=5, seed=10000):
    rows = []
    for index, scenario in enumerate(test_scenarios):
        env = make_env(config, scenario=scenario)
        try:
            for episode in range(episodes):
                # Same evaluation seeds across all models for paired comparisons.
                obs, _ = env.reset(seed=seed + index * 1000 + episode)
                done = False
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                rows.append({"density": scenario.density, "style": scenario.style,
                             "episode": episode, "eval_seed": seed + index * 1000 + episode,
                             **info["episode_summary"]})
        finally:
            env.close()
    return pd.DataFrame(rows)

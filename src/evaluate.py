"""Evaluate PPO or a random policy (model=None) on fixed scenarios."""
import pandas as pd
from src.env import make_env


def evaluate_agent(model, config, test_scenarios, episodes=10, seed=10000,
                   train_scenarios=None):
    rows = []
    train_scenarios = set(train_scenarios or [])
    for scenario in test_scenarios:
        env = make_env(config, scenario=scenario)
        try:
            for episode in range(episodes):
                eval_seed = seed + episode
                obs, _ = env.reset(seed=eval_seed)
                env.action_space.seed(eval_seed)
                done = False
                while not done:
                    action = (env.action_space.sample() if model is None else
                              model.predict(obs, deterministic=True)[0])
                    obs, _, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                rows.append({'episode': episode + 1, 'seed': eval_seed,
                             'distribution': 'ID' if scenario in train_scenarios else 'OOD',
                             **info['episode_summary']})
        finally:
            env.close()
    return pd.DataFrame(rows)

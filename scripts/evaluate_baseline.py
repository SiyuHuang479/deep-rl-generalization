"""Evaluate random and trained PPO baselines without retraining."""

import json
from pathlib import Path

from stable_baselines3 import PPO

from src.sampling import Scenario
from src.evaluate import evaluate_agent
from src.metrics import save_results


def main():
    fixed_dir = Path("results/phase1/fixed")
    output_dir = Path("results/baseline")

    runs = [fixed_dir / f"seed_{s}" for s in [0, 1]]

    # Use the exact configurations of the trained models.
    metadata = [
        json.loads((run / "metadata.json").read_text())
        for run in runs
    ]

    config = metadata[0]["config"]

    assert all(m["config"] == config for m in metadata)

    # Verify that both trained models exist before evaluation.
    for run in runs:
        if not (run / "ppo_model.zip").is_file():
            raise FileNotFoundError(run / "ppo_model.zip")

    scenario = Scenario(
        config["scenario"]["density"],
        config["scenario"]["style"],
    )

    episodes = config["evaluation"]["baseline_episodes"]
    eval_seed = config["evaluation"]["seed"]

    # Evaluate the random policy.
    print("Evaluating random baseline...", flush=True)

    df = evaluate_agent(
        None,
        config,
        [scenario],
        episodes=episodes,
        seed=eval_seed,
        train_scenarios=[scenario],
    )

    print(save_results(df, output_dir / "random"))

    # Evaluate the two existing fixed PPO models.
    for seed, run in zip([0, 1], runs):
        print(f"Evaluating PPO seed {seed}...", flush=True)

        model = PPO.load(
            str(run / "ppo_model.zip"),
            device="cpu",
        )

        df = evaluate_agent(
            model,
            config,
            [scenario],
            episodes=episodes,
            seed=eval_seed,
            train_scenarios=[scenario],
        )

        print(
            save_results(
                df,
                output_dir / "ppo" / f"seed_{seed}",
            )
        )

    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2)
    )

    print("Baseline evaluation completed.")


if __name__ == "__main__":
    main()
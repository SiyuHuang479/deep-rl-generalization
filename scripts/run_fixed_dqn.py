"""Train Fixed DQN and evaluate using the Fixed PPO protocols."""
import argparse
from pathlib import Path

import yaml

from src.evaluate import evaluate_agent
from src.metrics import save_results
from src.sampling import Scenario, ScenarioSampler
from src.train_dqn import train_dqn_agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--episodes", type=int, help="Override both evaluation episode counts")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.timesteps is not None and args.timesteps <= 0:
        parser.error("--timesteps must be positive")
    if args.episodes is not None and args.episodes <= 0:
        parser.error("--episodes must be positive")

    config = yaml.safe_load(Path("configs/base.yaml").read_text())
    # Replace the PPO settings; preserve its environment and evaluation settings.
    config["training"] = yaml.safe_load(Path("configs/dqn.yaml").read_text())["training"]
    if args.timesteps is not None:
        config["training"]["total_timesteps"] = args.timesteps
    fixed = Scenario(config["scenario"]["density"], config["scenario"]["style"])
    sampler = ScenarioSampler([fixed], seed=args.seed)
    output = args.output_dir or Path("results/baseline/dqn") / f"seed_{args.seed}"
    model = train_dqn_agent(config, sampler, output, seed=args.seed)
    protocols = [
        ("fixed", [fixed], config["evaluation"]["baseline_episodes"]),
        ("generalization", [Scenario(**s) for s in config["evaluation"]["scenarios"]],
         config["evaluation"]["episodes"]),
    ]
    for name, scenarios, episodes in protocols:
        frame = evaluate_agent(
            model, config, scenarios,
            episodes=args.episodes if args.episodes is not None else episodes,
            seed=config["evaluation"]["seed"], train_scenarios=[fixed],
        )
        print(name, flush=True)
        print(save_results(frame, output / name).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

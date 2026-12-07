"""Usage: python -m scripts.run_baseline --timesteps 100000"""
import argparse
from pathlib import Path
import yaml
from src.sampling import Scenario, ScenarioSampler
from src.train import train_agent
from src.evaluate import evaluate_agent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    config = yaml.safe_load(Path("configs/base.yaml").read_text())
    if args.timesteps is not None:
        config["training"]["total_timesteps"] = args.timesteps
    scenario = Scenario(config["scenario"]["density"], config["scenario"]["style"])
    sampler = ScenarioSampler([scenario], seed=args.seed)
    out = Path("results/baseline")
    model = train_agent(config, sampler, [scenario], out, seed=args.seed)
    evaluate_agent(model, config, [scenario], episodes=10).to_csv(out / "final_eval.csv", index=False)


if __name__ == "__main__":
    main()

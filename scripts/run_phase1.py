"""Usage: python -m scripts.run_phase1 --experiment density_only --seed 0"""
import argparse
from pathlib import Path
import yaml
from src.sampling import Scenario, scenarios, ScenarioSampler
from src.train import train_agent
from src.evaluate import evaluate_agent
from src.metrics import save_results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", choices=["fixed", "density_only", "style_only", "joint"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--episodes", type=int)
    args = p.parse_args()
    config = yaml.safe_load(Path("configs/base.yaml").read_text())
    phase = yaml.safe_load(Path("configs/phase1.yaml").read_text())
    if args.timesteps is not None:
        config["training"]["total_timesteps"] = args.timesteps
    train_cfg = phase["experiments"][args.experiment]
    train_scenarios = scenarios(train_cfg["densities"], train_cfg["styles"])
    # Load the shared evaluation scenarios from base.yaml.
    # All experimental groups must use identical test scenarios
    # to ensure fair and consistent comparisons.
    test_scenarios = [
        Scenario(
            density=item["density"],
            style=item["style"],
        )
        for item in config["evaluation"]["scenarios"]
    ]
    sampler = ScenarioSampler(train_scenarios, seed=args.seed)
    out = Path("results/phase1") / args.experiment / f"seed_{args.seed}"
    model = train_agent(config, sampler, out, seed=args.seed)
    df = evaluate_agent(model, config, test_scenarios,
                        args.episodes or config["evaluation"]["episodes"],
                        config["evaluation"]["seed"], train_scenarios)
    print(save_results(df, out).to_string(index=False))


if __name__ == "__main__":
    main()

"""Usage: python -m scripts.run_phase2 --strategy adaptive --seed 0"""
import argparse
from pathlib import Path
import yaml
from src.sampling import scenarios, ScenarioSampler
from src.train import train_agent
from src.evaluate import evaluate_agent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", choices=["uniform", "adaptive", "curriculum"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=None)
    args = p.parse_args()
    config = yaml.safe_load(Path("configs/base.yaml").read_text())
    phase = yaml.safe_load(Path("configs/phase2.yaml").read_text())
    if args.timesteps is not None:
        config["training"]["total_timesteps"] = args.timesteps
    train_cfg = phase["training_scenarios"]
    train_scenarios = scenarios(train_cfg["densities"], train_cfg["styles"])
    test_cfg = phase["evaluation"]
    test_scenarios = scenarios(test_cfg["densities"], test_cfg["styles"])
    # Curriculum stages use an approximate episode budget; monitor actual episode counts.
    estimated_episodes = max(1, config["training"]["total_timesteps"] // config["scenario"]["duration"])
    sampler = ScenarioSampler(train_scenarios, strategy=args.strategy, seed=args.seed,
                              adaptive=phase.get("adaptive"), curriculum=phase.get("curriculum"),
                              estimated_episodes=estimated_episodes)
    out = Path("results/phase2") / args.strategy / f"seed_{args.seed}"
    model = train_agent(config, sampler, test_scenarios, out, seed=args.seed)
    evaluate_agent(model, config, test_scenarios, episodes=10).to_csv(out / "final_eval.csv", index=False)


if __name__ == "__main__":
    main()

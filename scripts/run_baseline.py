"""Run random and fixed PPO baselines on the same evaluation episodes."""
import argparse
from pathlib import Path
import yaml
from src.sampling import Scenario, ScenarioSampler
from src.train import train_agent
from src.evaluate import evaluate_agent
from src.metrics import save_results


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--timesteps', type=int)
    p.add_argument('--episodes', type=int)
    args = p.parse_args()
    config = yaml.safe_load(Path('configs/base.yaml').read_text())
    if args.timesteps is not None:
        config['training']['total_timesteps'] = args.timesteps
    scenario = Scenario(config['scenario']['density'], config['scenario']['style'])
    choices = [scenario]
    out = Path('results/baseline') / f'seed_{args.seed}'
    model = train_agent(config, ScenarioSampler(choices, seed=args.seed), out / 'ppo', args.seed)
    for name, policy in [('random', None), ('ppo', model)]:
        df = evaluate_agent(policy, config, choices,
                            args.episodes or config['evaluation']['baseline_episodes'],
                            config['evaluation']['seed'], choices)
        print(save_results(df, out / name).to_string(index=False))


if __name__ == '__main__':
    main()

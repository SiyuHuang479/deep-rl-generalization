"""Run a saved PPO policy on one seeded traffic scenario and print episode metrics."""

import argparse
import json
from pathlib import Path

from stable_baselines3 import PPO

from src.evaluate import evaluate_agent
from src.sampling import Scenario


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True,
                        help='PPO training directory containing metadata.json and ppo_model.zip')
    parser.add_argument('--density', default='medium')
    parser.add_argument('--style', default='normal')
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--seed', type=int, default=10000,
                        help='First environment seed; incremented for each episode')
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error('--episodes must be positive and --seed nonnegative')
    metadata_path = args.run_dir / 'metadata.json'
    model_path = args.run_dir / 'ppo_model.zip'
    for path in (metadata_path, model_path):
        if not path.is_file():
            parser.error(f'Missing {path}. Supply a completed PPO run or train one with scripts.run_phase1.')
    metadata = json.loads(metadata_path.read_text())
    config = metadata['config']
    if args.density not in config['scenario']['vehicles_count']:
        parser.error(f'Unknown density: {args.density}')
    if args.style not in config['scenario']['styles']:
        parser.error(f'Unknown style: {args.style}')
    model = PPO.load(model_path, device='cpu')
    results = evaluate_agent(
        model, config, [Scenario(args.density, args.style)],
        episodes=args.episodes, seed=args.seed,
        train_scenarios=[Scenario(**s) for s in metadata['training_scenarios']],
    )
    columns = ['seed', 'density', 'style', 'total_reward', 'crashed',
               'completed', 'average_speed', 'steps']
    print(results[columns].to_string(index=False, float_format=lambda value: f'{value:.2f}'))


if __name__ == '__main__':
    main()

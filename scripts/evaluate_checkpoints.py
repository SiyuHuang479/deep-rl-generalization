"""Evaluate saved policies on a balanced, fixed validation pool; never train.

Defaults: four Member C runs, 20k/40k/60k/80k/final policies,
nine training-pool scenarios, and ten seeds starting at 20000.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.env import make_env
from src.metrics import save_results
from src.sampling import Scenario, scenarios


def checkpoint_path(run, checkpoint):
    if checkpoint == 'final':
        return run / 'ppo_model.zip'
    try:
        step = int(checkpoint)
    except ValueError as exc:
        raise ValueError('Checkpoints must be positive step counts or final') from exc
    if step <= 0:
        raise ValueError('Checkpoint steps must be positive')
    return run / 'checkpoints' / f'rl_model_{step}_steps.zip'


def evaluate(model, config, pool, seeds, training_pool):
    rows, counts = [], []
    for scenario in pool:
        env = make_env(config, scenario=scenario)
        try:
            for seed in seeds:
                obs, _ = env.reset(seed=seed)
                actions = {name: 0 for name in env.unwrapped.action_type.actions.values()}
                while True:
                    action = int(model.predict(obs, deterministic=True)[0])
                    actions[env.unwrapped.action_type.actions[action]] += 1
                    obs, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        break
                rows.append(dict(episode=seed-seeds[0]+1, seed=seed,
                    distribution='ID' if scenario in training_pool else 'OOD',
                    **info['episode_summary']))
                counts.append(dict(density=scenario.density, style=scenario.style,
                                   seed=seed, **actions))
        finally:
            env.close()
    return pd.DataFrame(rows), pd.DataFrame(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dirs', nargs='+', type=Path, default=[
        Path(f'results/phase2/{strategy}/seed_{seed}')
        for strategy in ['adaptive', 'curriculum'] for seed in [0, 1]])
    parser.add_argument('--checkpoints', nargs='+', default=['20000','40000','60000','80000','final'])
    parser.add_argument('--episodes', type=int, default=10, help='Episodes per scenario')
    parser.add_argument('--seed-start', type=int, default=20000)
    parser.add_argument('--densities', nargs='+', choices=['low','medium','high'], default=['low','medium','high'])
    parser.add_argument('--styles', nargs='+', choices=['conservative','normal','aggressive'], default=['conservative','normal','aggressive'])
    parser.add_argument('--output', type=Path, default=Path('analysis/checkpoint_validation'))
    parser.add_argument('--resume', action='store_true', help='Skip completed jobs with identical manifests')
    parser.add_argument('--dry-run', action='store_true', help='Validate files and print workload without loading models')
    args = parser.parse_args()
    if args.episodes < 1 or args.seed_start < 0:
        parser.error('episodes must be positive and seed-start nonnegative')
    for field in ['run_dirs','checkpoints','densities','styles']:
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f'Duplicate entries in {field}')
    pool = scenarios(args.densities, args.styles)
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    jobs = []
    for run in args.run_dirs:
        metadata = json.loads((run / 'metadata.json').read_text())
        test = metadata['config']['evaluation']
        forbidden = set(range(test['seed'], test['seed'] + test['episodes'])) | {metadata['seed']}
        if forbidden.intersection(seeds):
            parser.error('Validation seeds overlap recorded training/final-test seeds')
        for checkpoint in args.checkpoints:
            model_path = checkpoint_path(run, checkpoint)
            if not model_path.is_file():
                parser.error(f'Missing saved model: {model_path}')
            target = args.output / run.parent.parent.name / run.parent.name / run.name / checkpoint
            manifest = dict(model=str(model_path.resolve()),
                model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                config=metadata['config'], training_scenarios=metadata['training_scenarios'],
                scenarios=[vars(s) for s in pool], seeds=seeds, deterministic=True)
            if target.exists():
                previous = target / 'validation_metadata.json'
                if not args.resume:
                    parser.error(f'Output exists: {target}; use --resume or another --output')
                if not previous.exists() or json.loads(previous.read_text()) != manifest:
                    parser.error(f'Existing output has a different/incomplete manifest: {target}')
            jobs.append((run, checkpoint, model_path, metadata, target, manifest))
    print(f'{len(jobs)} policy evaluations x {len(pool)} scenarios x {len(seeds)} episodes = '
          f'{len(jobs)*len(pool)*len(seeds)} episodes', flush=True)
    if args.dry_run:
        for _, _, path, _, target, _ in jobs:
            print(f'{path} -> {target}')
        return
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    aggregates = []
    for run, checkpoint, path, metadata, target, manifest in jobs:
        complete = all((target / name).exists() for name in ['episode_results.csv','summary.csv','action_counts.csv','model_steps.json'])
        if not complete:
            print(f'Evaluating {path}', flush=True)
            model = PPO.load(path, device='cpu')
            training_pool = {Scenario(**s) for s in metadata['training_scenarios']}
            frame, actions = evaluate(model, metadata['config'], pool, seeds, training_pool)
            target.mkdir(parents=True, exist_ok=True)
            (target / 'validation_metadata.json').write_text(json.dumps(manifest, indent=2))
            save_results(frame, target)
            actions.to_csv(target / 'action_counts.csv', index=False)
            (target / 'model_steps.json').write_text(json.dumps(dict(actual_steps=model.num_timesteps)))
        else:
            frame = pd.read_csv(target / 'episode_results.csv')
            actions = pd.read_csv(target / 'action_counts.csv')
        actual_steps = json.loads((target / 'model_steps.json').read_text())['actual_steps']
        action_columns = ['LANE_LEFT','IDLE','LANE_RIGHT','FASTER','SLOWER']
        assert len(frame) == len(pool)*len(seeds)
        assert int(actions[action_columns].to_numpy().sum()) == int(frame.steps.sum())
        aggregates.append(dict(phase=run.parent.parent.name, experiment=run.parent.name,
            training_seed=metadata['seed'], checkpoint=checkpoint, actual_steps=actual_steps,
            episodes=len(frame), collision_rate=frame.crashed.mean(),
            completion_rate=frame.completed.mean(), reward=frame.total_reward.mean(),
            speed=frame.average_speed.mean(),
            slower_action_share=actions.SLOWER.sum()/frame.steps.sum()))
        pd.DataFrame(aggregates).to_csv(args.output / 'checkpoint_summary.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary = pd.DataFrame(aggregates)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for (phase, experiment, seed), group in summary.groupby(['phase','experiment','training_seed']):
        group = group.sort_values('actual_steps')
        for ax, metric in zip(axes, ['reward','collision_rate','slower_action_share']):
            ax.plot(group.actual_steps, group[metric], marker='o', label=f'{phase}/{experiment}/{seed}')
            ax.set_xlabel('Saved model interaction steps')
            ax.set_title(metric.replace('_', ' '))
            ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output / 'checkpoint_curves.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()

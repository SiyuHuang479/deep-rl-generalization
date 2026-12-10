"""Summarize formal runs and optionally replay saved Phase 2 policies.

Run: python -m scripts.investigate_results --replay --episodes 3
Writes separate analysis artifacts; never changes formal experiment results.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(out):
    runs, exposures, summaries, frames = [], [], [], []
    configs = []
    for path in sorted(Path('results').glob('phase*/*/seed_*')):
        if not (path / 'episode_results.csv').exists():
            continue
        phase, experiment, seed = path.parts[-3:]
        seed = int(seed.split('_')[1])
        meta = json.loads((path / 'metadata.json').read_text())
        assert meta['seed'] == seed, path
        configs.append(meta['config'])
        df = pd.read_csv(path / 'episode_results.csv')
        assert len(df) == 240 and not df.duplicated(['density', 'style', 'seed']).any(), path
        assert set(df.seed) == set(range(10000, 10030)), path
        saved_summary = pd.read_csv(path / 'summary.csv').set_index(['density', 'style'])
        for scenario, subset in df.groupby(['density', 'style']):
            saved = saved_summary.loc[scenario]
            assert int(saved.num_episodes) == len(subset), path
            assert np.isclose(saved.collision_rate, subset.crashed.mean()), path
            assert np.isclose(saved.average_episode_reward, subset.total_reward.mean()), path
        key = dict(phase=phase, experiment=experiment, training_seed=seed)
        frames.append(df.assign(**key))
        # Common held-out set makes Phase 1 comparisons meaningful despite
        # experiment-specific ID/OOD labels.
        df['common_heldout'] = (df.density == 'very_high') | (df['style'] == 'very_aggressive')
        for label, subset in [('all', df), ('ID', df[df.distribution == 'ID']),
                              ('OOD', df[df.distribution == 'OOD']),
                              ('common_heldout', df[df.common_heldout])]:
            runs.append(dict(**key, subset=label, episodes=len(subset),
                             collision_rate=subset.crashed.mean(),
                             completion_rate=subset.completed.mean(),
                             reward=subset.total_reward.mean(), speed=subset.average_speed.mean()))
        for (density, style), subset in df.groupby(['density', 'style']):
            summaries.append(dict(**key, density=density, style=style,
                                  collision_rate=subset.crashed.mean(), reward=subset.total_reward.mean()))
        monitor = pd.read_csv(path / 'monitor.csv', comment='#')
        for (density, style), subset in monitor.groupby(['density', 'style']):
            exposures.append(dict(**key, density=density, style=style,
                                  episodes=len(subset), steps=int(subset.l.sum()),
                                  episode_share=len(subset) / len(monitor),
                                  step_share=subset.l.sum() / monitor.l.sum(),
                                  mean_training_reward=subset.r.mean()))
    # Config.training.seed may remain a default; the actual seed is top-level.
    (out / 'validation.json').write_text(json.dumps(dict(runs=len(configs),
        identical_configs=all(c == configs[0] for c in configs)), indent=2))
    pd.DataFrame(runs).to_csv(out / 'performance.csv', index=False)
    pd.DataFrame(summaries).to_csv(out / 'scenarios.csv', index=False)
    pd.DataFrame(exposures).to_csv(out / 'exposure.csv', index=False)
    pd.concat(frames).to_csv(out / 'all_evaluations.csv', index=False)


def replay(out, episodes, resume=False):
    import torch
    from stable_baselines3 import PPO
    from src.env import make_env
    from src.sampling import Scenario
    torch.set_num_threads(1)
    paths = sorted(Path('results/phase2').glob('*/seed_*/ppo_model.zip'))
    models, hashes = {}, {}
    for path in paths:
        name = f'{path.parent.parent.name}_{path.parent.name}'
        models[name] = PPO.load(path, device='cpu')
        state = models[name].policy.state_dict()
        hashes[name] = hashlib.sha256(b''.join(v.cpu().numpy().tobytes() for v in state.values())).hexdigest()
    (out / 'policy_hashes.json').write_text(json.dumps(hashes, indent=2))
    config = json.loads((paths[0].parent / 'metadata.json').read_text())['config']
    records = pd.read_csv(out / 'replay_episodes.csv').to_dict('records') if resume and (out / 'replay_episodes.csv').exists() else []
    steps = pd.read_csv(out / 'replay_steps.csv').to_dict('records') if resume and (out / 'replay_steps.csv').exists() else []
    for density, style in [('medium', 'conservative'), ('high', 'normal'), ('very_high', 'normal')]:
        for seed in range(10000, 10000 + episodes):
            completed = {r['model'] for r in records if r['density'] == density and r['style'] == style and r['seed'] == seed}
            if set(models).union({'constant_4'}).issubset(completed):
                continue
            for name, model in list(models.items()) + [('constant_4', 4)]:
                env = make_env(config, scenario=Scenario(density, style))
                try:
                    obs, _ = env.reset(seed=seed)
                    trajectory = []
                    actions = []
                    while True:
                        action = int(model.predict(obs, deterministic=True)[0]) if name in models else model
                        ego = env.unwrapped.vehicle
                        steps.append(dict(model=name, density=density, style=style, seed=seed,
                                          step=len(actions), action=action,
                                          action_name=env.unwrapped.action_type.actions[action],
                                          x=float(ego.position[0]), y=float(ego.position[1]),
                                          speed=float(ego.speed), target_speed=float(ego.target_speed),
                                          lane=int(ego.lane_index[2]), target_lane=int(ego.target_lane_index[2])))
                        actions.append(action)
                        obs, reward, terminated, truncated, info = env.step(action)
                        ego = env.unwrapped.vehicle
                        trajectory.append([*ego.position.tolist(), float(ego.speed), float(reward), float(ego.crashed)])
                        if terminated or truncated:
                            break
                    result = dict(model=name, density=density, style=style, seed=seed,
                                  **{k:v for k,v in info['episode_summary'].items() if k not in ['density','style']},
                                  actions=json.dumps(actions),
                                  trajectory_hash=hashlib.sha256(np.asarray(trajectory).tobytes()).hexdigest())
                    if name in models:
                        path = next(p for p in paths if f'{p.parent.parent.name}_{p.parent.name}' == name)
                        old = pd.read_csv(path.parent / 'episode_results.csv')
                        old = old[(old.density == density) & (old['style'] == style) & (old.seed == seed)].iloc[0]
                        result['matches_saved_metrics'] = all(np.isclose(float(result[k]), float(old[k]), atol=1e-9, rtol=0)
                            for k in ['total_reward', 'steps', 'crashed', 'completed', 'average_speed'])
                    records.append(result)
                finally:
                    env.close()
            print(f'Replayed {density}/{style}, seed {seed}', flush=True)
            pd.DataFrame(records).to_csv(out / 'replay_episodes.csv', index=False)
            pd.DataFrame(steps).to_csv(out / 'replay_steps.csv', index=False)
    results = pd.DataFrame(records)
    controls = results[results.model == 'constant_4'][['density','style','seed','trajectory_hash']]
    comparisons = results[results.model.isin(models)].merge(controls,
        on=['density','style','seed'], suffixes=('', '_always_slower'))
    comparisons['matches_always_slower_trajectory'] = comparisons.trajectory_hash == comparisons.trajectory_hash_always_slower
    comparisons.to_csv(out / 'replay_comparison.csv', index=False)


def plot_results(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scenario = pd.read_csv(out / 'scenarios.csv')
    performance = pd.read_csv(out / 'performance.csv')
    exposure = pd.read_csv(out / 'exposure.csv')
    order = ['fixed', 'density_only', 'style_only', 'joint', 'adaptive', 'curriculum']
    scenario['scenario'] = scenario.density + ' / ' + scenario['style']
    matrix = scenario.groupby(['experiment', 'scenario']).collision_rate.mean().unstack().reindex(order)
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(matrix.to_numpy() * 100, vmin=0, vmax=100, cmap='YlOrRd')
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=35, ha='right')
    ax.set_yticks(range(len(order)), order)
    for i in range(len(order)):
        for j in range(len(matrix.columns)):
            ax.text(j, i, f'{matrix.iloc[i,j]*100:.1f}%', ha='center', va='center')
    ax.set_title('Collision rate by scenario (mean of two training seeds)')
    fig.colorbar(im, ax=ax, label='Collision rate (%)')
    fig.tight_layout()
    fig.savefig(out / 'collision_scenarios.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, field, title in zip(axes, ['collision_rate', 'reward'], ['OOD collision rate (%)', 'OOD episode reward']):
        for i, exp in enumerate(['joint', 'adaptive', 'curriculum']):
            rows = performance[(performance.experiment == exp) & (performance.subset == 'OOD')].sort_values('training_seed')
            values = rows[field].to_numpy() * (100 if field == 'collision_rate' else 1)
            ax.scatter([i-.07, i+.07], values, label=exp)
            ax.plot([i-.2, i+.2], [values.mean()]*2, color='black')
        ax.set_xticks([0,1,2], ['Uniform (Joint)', 'Adaptive', 'Curriculum'])
        ax.set_title(title)
        ax.grid(axis='y', alpha=.3)
    fig.suptitle('Each dot is one training seed; black line is the two-seed mean')
    fig.tight_layout()
    fig.savefig(out / 'phase2_comparison.png', dpi=180)
    plt.close(fig)
    exposure['scenario'] = exposure.density + ' / ' + exposure['style']
    data = exposure[exposure.experiment.isin(['joint','adaptive','curriculum'])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, field, title in zip(axes, ['episode_share', 'step_share'], ['Share of completed training episodes (%)', 'Share of training interaction steps (%)']):
        matrix = data.groupby(['experiment','scenario'])[field].mean().unstack().reindex(['joint','adaptive','curriculum'])
        ax.imshow(matrix.to_numpy()*100, cmap='Blues', vmin=0, vmax=50, aspect='auto')
        ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=55, ha='right', fontsize=8)
        ax.set_yticks(range(3), ['Uniform','Adaptive','Curriculum'])
        for i in range(3):
            for j in range(len(matrix.columns)):
                ax.text(j, i, f'{matrix.iloc[i,j]*100:.1f}', ha='center', va='center', fontsize=8)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out / 'scenario_exposure.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Reuse completed diagnostic replay groups')
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--output', type=Path, default=Path('analysis/phase2'))
    args = parser.parse_args()
    if not 1 <= args.episodes <= 30:
        parser.error('--episodes must be between 1 and 30')
    args.output.mkdir(parents=True, exist_ok=True)
    summarize(args.output)
    plot_results(args.output)
    if args.replay:
        replay(args.output, args.episodes, args.resume)


if __name__ == '__main__':
    main()

"""One CSV schema for all evaluation runs."""
from pathlib import Path


def save_results(df, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / 'episode_results.csv', index=False)
    summary = df.groupby(['density', 'style', 'distribution'], sort=False).agg(
        num_episodes=('total_reward', 'size'),
        average_episode_reward=('total_reward', 'mean'),
        std_episode_reward=('total_reward', lambda x: x.std(ddof=0)),
        collision_rate=('crashed', 'mean'),
        collision_free_completion_rate=('completed', 'mean'),
        average_speed=('average_speed', 'mean'),
        average_episode_length=('steps', 'mean'),
    ).reset_index()
    summary.to_csv(output_dir / 'summary.csv', index=False)
    return summary

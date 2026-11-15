
"""Shared evaluation metrics for HighwayEnv agents."""

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


@dataclass
class EpisodeResult:
    episode: int
    seed: int
    total_reward: float
    steps: int
    crashed: bool
    completed: bool
    average_speed: float


def summarize_episodes(results: list[EpisodeResult]) -> dict:
    """Calculate aggregate metrics across evaluation episodes."""
    if not results:
        raise ValueError("Cannot summarize an empty list of episodes.")

    df = pd.DataFrame([asdict(result) for result in results])

    return {
        "num_episodes": len(df),
        "average_episode_reward": float(df["total_reward"].mean()),
        "std_episode_reward": float(df["total_reward"].std(ddof=0)),
        "collision_rate": float(df["crashed"].mean()),
        "collision_free_completion_rate": float(df["completed"].mean()),
        "average_speed": float(df["average_speed"].mean()),
        "average_episode_length": float(df["steps"].mean()),
    }


def save_results(
    results: list[EpisodeResult],
    output_dir: str | Path,
) -> dict:
    """Save episode-level results and their aggregate summary."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    episode_df = pd.DataFrame([asdict(result) for result in results])
    episode_df.to_csv(output_dir / "episode_results.csv", index=False)

    summary = summarize_episodes(results)
    pd.DataFrame([summary]).to_csv(
        output_dir / "summary.csv",
        index=False,
    )

    return summary


"""
Stage 0.2.2 — Random Agent Baseline Evaluation.

Evaluate an untrained random agent in a fixed HighwayEnv
environment for multiple episodes.

Run:
    python -m experiments.evaluate_baseline
"""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.environments.factory import make_env
from src.metrics import EpisodeResult, save_results


NUM_EPISODES = 100
BASE_SEED = 42

OUTPUT_DIR = Path("results/evaluations/random_baseline")


def evaluate_random_agent(
    num_episodes: int = NUM_EPISODES,
    base_seed: int = BASE_SEED,
) -> list[EpisodeResult]:
    """Evaluate a random policy over multiple episodes."""

    results = []

    env = make_env()

    try:
        for episode in range(num_episodes):
            seed = base_seed + episode

            # Reset environment and seed the action sampler.
            obs, info = env.reset(seed=seed)
            env.action_space.seed(seed)

            total_reward = 0.0
            steps = 0
            speeds = []

            terminated = False
            truncated = False

            while not (terminated or truncated):
                # Random policy: no learning or trained model.
                action = env.action_space.sample()

                obs, reward, terminated, truncated, info = env.step(
                    action
                )

                total_reward += float(reward)
                steps += 1

                # Ego vehicle speed in meters per second.
                speed = float(env.unwrapped.vehicle.speed)
                speeds.append(speed)

            crashed = bool(env.unwrapped.vehicle.crashed)

            # HighwayEnv's configured simulation duration.
            duration = float(env.unwrapped.config["duration"])
            elapsed_time = float(env.unwrapped.time)

            # Completion requires surviving the full time limit.
            completed = (
                not crashed
                and elapsed_time >= duration - 1e-6
            )

            average_speed = (
                float(np.mean(speeds)) if speeds else 0.0
            )

            result = EpisodeResult(
                episode=episode + 1,
                seed=seed,
                total_reward=total_reward,
                steps=steps,
                crashed=crashed,
                completed=completed,
                average_speed=average_speed,
            )

            results.append(result)

            # Print progress every 10 episodes.
            if (episode + 1) % 10 == 0:
                recent = results[-10:]

                recent_collision_rate = np.mean(
                    [r.crashed for r in recent]
                )

                print(
                    f"Episode {episode + 1:3d}/{num_episodes} | "
                    f"Recent collision rate: "
                    f"{recent_collision_rate:.1%}"
                )

    finally:
        env.close()

    return results


def main():
    print("=" * 55)
    print("Stage 0.2.2 — Random Agent Baseline")
    print("=" * 55)

    print(f"Number of episodes: {NUM_EPISODES}")
    print(f"Base seed: {BASE_SEED}")
    print("Policy: Random")
    print("Environment: highway-v0")
    print()

    results = evaluate_random_agent()

    summary = save_results(
        results=results,
        output_dir=OUTPUT_DIR,
    )

    print("\n" + "=" * 55)
    print("Evaluation Summary")
    print("=" * 55)

    print(f"Episodes:             {summary['num_episodes']}")
    print(
        f"Avg episode reward:   "
        f"{summary['average_episode_reward']:.3f}"
    )
    print(
        f"Std episode reward:   "
        f"{summary['std_episode_reward']:.3f}"
    )
    print(
        f"Collision rate:       "
        f"{summary['collision_rate']:.1%}"
    )
    print(
        f"Completion rate:      "
        f"{summary['collision_free_completion_rate']:.1%}"
    )
    print(
        f"Average speed:        "
        f"{summary['average_speed']:.3f} m/s"
    )
    print(
        f"Average episode steps:"
        f" {summary['average_episode_length']:.2f}"
    )

    print("\nSaved results:")
    print(f"  {OUTPUT_DIR / 'episode_results.csv'}")
    print(f"  {OUTPUT_DIR / 'summary.csv'}")

    print("\nRandom baseline evaluation completed!")


if __name__ == "__main__":
    main()
